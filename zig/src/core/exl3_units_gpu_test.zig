//! EXL3 tensor-unit grouped matmul against route32 sums and an independent FP64 decode oracle, then the full
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_metal");
const ex = @import("exl3_projection.zig");
const format = ex.format;

const E: usize = 6;
const CAP: u32 = 512;
const PAIRS: usize = 19;

const UnitsArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };
const CompactArgs = extern struct { experts: u32, gu_tiles: u32, down_tiles: u32 };

const UnitsPipes = struct {
    gu: mtl.Pipeline,
    down: mtl.Pipeline,
    compact: mtl.Pipeline,

    fn deinit(u: *UnitsPipes) void {
        u.gu.deinit();
        u.down.deinit();
        u.compact.deinit();
    }
};

fn loadUnitsPipes(device: mtl.Device) !UnitsPipes {
    const lib = try mtl.Library.fromSource(device, src.experts_exl3_units, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var u: UnitsPipes = undefined;
    u.gu = try mtl.Pipeline.init(device, lib, "tf_exl3_gu_units", false);
    errdefer u.gu.deinit();
    u.down = try mtl.Pipeline.init(device, lib, "tf_exl3_down_units", false);
    errdefer u.down.deinit();
    u.compact = try mtl.Pipeline.init(device, lib, "tf_exl3_units_compact", false);
    errdefer u.compact.deinit();
    if (u.gu.maxThreads() < 256 or u.down.maxThreads() < 256 or u.compact.maxThreads() < 32)
        return error.ExpertLaunchLimit;
    return u;
}

const Case = struct {
    k: usize,
    n: usize,
    mats: [E]ex.Matrix,
    bufs: std.ArrayList(mtl.Buffer),
    descriptors: mtl.Buffer,
    x16: mtl.Buffer,
    xbf: mtl.Buffer,
    routes: mtl.Buffer,
    counts: mtl.Buffer,
    members: mtl.Buffer,
    meta: mtl.Buffer,
    sums32: mtl.Buffer,
    sums_u: mtl.Buffer,
    y_a: mtl.Buffer,
    y_b: mtl.Buffer,
    scratch: mtl.Buffer,

    fn deinit(c: *Case, gpa: std.mem.Allocator) void {
        for (c.bufs.items) |b| b.deinit();
        c.bufs.deinit(gpa);
        c.descriptors.deinit();
        c.x16.deinit();
        c.xbf.deinit();
        c.routes.deinit();
        c.counts.deinit();
        c.members.deinit();
        c.meta.deinit();
        c.sums32.deinit();
        c.sums_u.deinit();
        c.y_a.deinit();
        c.y_b.deinit();
        c.scratch.deinit();
    }
};

fn addBuf(c: *Case, gpa: std.mem.Allocator, b: mtl.Buffer) !void {
    try c.bufs.append(gpa, b);
}

fn f16v(rnd: std.Random, lo: f32, hi: f32) f16 {
    return @floatCast(lo + rnd.float(f32) * (hi - lo));
}

fn bf16v(rnd: std.Random, lo: f32, hi: f32) u16 {
    const v = lo + rnd.float(f32) * (hi - lo);
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

/// Six experts over mixed widths and all three codebooks (odd halves only with mul1, as the loader requires), random
fn build(gpa: std.mem.Allocator, device: mtl.Device, k: usize, n: usize, seed: u64) !Case {
    var c: Case = undefined;
    c.k = k;
    c.n = n;
    c.bufs = .empty;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const halves_choices = [_]u16{ 6, 8, 5, 7, 10, 12 };
    const book_choices = [_]format.Codebook{ .inst3, .mcg, .mul1, .inst3, .mul1, .mcg };
    errdefer c.deinit(gpa);
    for (0..E) |i| {
        const halves = halves_choices[i];
        const book: format.Codebook = if (halves % 2 == 1) .mul1 else book_choices[i];
        const words = @as(usize, halves) * 8 * (k / 16) * (n / 16);
        const trellis = try device.buffer(words * 2, mtl.ResourceOptions.shared);
        try addBuf(&c, gpa, trellis);
        for (trellis.slice(i16, words), 0..) |*w, j| w.* = if (j % 3 == 0) 0 else rnd.int(i16);
        const suh = try device.buffer(k * 2, mtl.ResourceOptions.shared);
        try addBuf(&c, gpa, suh);
        for (suh.slice(f16, k)) |*v| v.* = f16v(rnd, 0.5, 1.5);
        const svh = try device.buffer(n * 2, mtl.ResourceOptions.shared);
        try addBuf(&c, gpa, svh);
        for (svh.slice(f16, n)) |*v| v.* = f16v(rnd, 0.5, 1.5);
        const bias = try device.buffer(n * 2, mtl.ResourceOptions.shared);
        try addBuf(&c, gpa, bias);
        for (bias.slice(f16, n)) |*v| v.* = f16v(rnd, -0.25, 0.25);
        c.mats[i] = .{
            .trellis = .{ .buffer = trellis },
            .suh = .{ .buffer = suh },
            .svh = .{ .buffer = svh },
            .bias = .{ .buffer = bias },
            .k = k,
            .n = n,
            .width = .{ .halves = halves },
            .codebook = book,
        };
    }
    c.descriptors = try device.buffer(E * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    errdefer c.descriptors.deinit();
    {
        const descs = c.descriptors.slice(ex.ExpertDescriptor, E);
        for (0..E) |i| descs[i] = try ex.descriptor(c.mats[i]);
    }
    c.x16 = try device.buffer(PAIRS * k * 2, mtl.ResourceOptions.shared);
    errdefer c.x16.deinit();
    for (c.x16.slice(f16, PAIRS * k)) |*v| v.* = f16v(rnd, -2, 2);
    c.xbf = try device.buffer(PAIRS * k * 2, mtl.ResourceOptions.shared);
    errdefer c.xbf.deinit();
    for (c.xbf.slice(u16, PAIRS * k)) |*v| v.* = bf16v(rnd, -2, 2);
    c.routes = try device.buffer(PAIRS * 4, mtl.ResourceOptions.shared);
    errdefer c.routes.deinit();
    // Experts 0..E-2 share the pairs; expert E-1 stays empty for the inactive-expert path.
    for (c.routes.slice(u32, PAIRS), 0..) |*v, p| v.* = @intCast((p * 2 + 1) % (E - 1));
    c.counts = try device.buffer(E * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer c.counts.deinit();
    c.members = try device.buffer(E * @as(usize, CAP) * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer c.members.deinit();
    c.meta = try device.buffer(ex.units_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer c.meta.deinit();
    c.sums32 = try device.buffer(PAIRS * n * 4, mtl.ResourceOptions.shared);
    errdefer c.sums32.deinit();
    c.sums_u = try device.buffer(PAIRS * n * 4, mtl.ResourceOptions.shared);
    errdefer c.sums_u.deinit();
    c.y_a = try device.buffer(PAIRS * n * 4, mtl.ResourceOptions.shared);
    errdefer c.y_a.deinit();
    c.y_b = try device.buffer(PAIRS * n * 4, mtl.ResourceOptions.shared);
    errdefer c.y_b.deinit();
    c.scratch = try device.buffer(try ex.scratchBytes(k, n, PAIRS), mtl.ResourceOptions.shared);
    errdefer c.scratch.deinit();
    // Host-side group plan, same layout the tf_ink2_group kernels emit.
    {
        const routes_u = c.routes.slice(u32, PAIRS);
        const counts = c.counts.slice(u32, E);
        const members = c.members.slice(u32, E * @as(usize, CAP));
        @memset(counts, 0);
        @memset(members, 0);
        for (routes_u, 0..) |e, p| {
            const slot = counts[e];
            if (slot < CAP) members[@as(usize, e) * @as(usize, CAP) + @as(usize, slot)] = @intCast(p);
            counts[e] = @min(slot + 1, CAP);
        }
    }
    @memset(c.meta.slice(u32, ex.units_meta_words), 0);
    @memset(c.sums32.slice(f32, PAIRS * n), 0);
    @memset(c.sums_u.slice(f32, PAIRS * n), 0);
    @memset(c.y_a.slice(f32, PAIRS * n), 0);
    @memset(c.y_b.slice(f32, PAIRS * n), 0);
    @memset(c.scratch.slice(u8, c.scratch.length()), 0);
    return c;
}

fn complete(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder) !void {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.Exl3UnitsGpuFailure;
}

fn compact(e: mtl.ComputeEncoder, pipes: UnitsPipes, counts: mtl.Buffer, meta: mtl.Buffer, experts_n: u32, tiles: u32) void {
    e.setPipeline(pipes.compact);
    e.setBuffer(counts, 0, 0);
    e.setBuffer(meta, 0, 1);
    e.setValue(CompactArgs{ .experts = experts_n, .gu_tiles = tiles, .down_tiles = tiles }, 2);
    e.dispatchThreads(.{ .width = 32 }, .{ .width = 32 });
}

fn route32(e: mtl.ComputeEncoder, p: *const ex.Pipelines, x: mtl.Buffer, sums: mtl.Buffer, routes: mtl.Buffer, descriptors: mtl.Buffer, k: u32, n: u32, pairs: u32, experts_n: u32) void {
    e.setPipeline(p.route32.?);
    e.setBuffer(x, 0, 0);
    e.setBuffer(x, 0, 1); // indexed mode never reads the trellis argument
    e.setBuffer(sums, 0, 2);
    e.setValue(ex.Args{
        .k = k,
        .n = n,
        .rows = pairs,
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = experts_n,
        .x_stride = k,
        .y_stride = n,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    }, 3);
    e.setBuffer(routes, 0, 4);
    e.setBuffer(descriptors, 0, 5);
    e.setBuffer(p.lut, 0, 6);
    e.dispatchGroups(.{ .width = n / 32, .height = pairs }, .{ .width = 32 });
}

fn units(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, x: mtl.Buffer, lut: mtl.Buffer, descriptors: mtl.Buffer, counts: mtl.Buffer, members: mtl.Buffer, meta: mtl.Buffer, sums: mtl.Buffer, k: u32, n: u32, cap: u32, experts_n: u32, arg_word: u32) void {
    e.setPipeline(pipe);
    e.setBuffer(x, 0, 0);
    e.setBuffer(lut, 0, 1);
    e.setBuffer(descriptors, 0, 2);
    e.setBuffer(counts, 0, 3);
    e.setBuffer(members, 0, 4);
    e.setBuffer(meta, ex.units_active_word * @sizeOf(u32), 5);
    e.setBuffer(sums, 0, 6);
    e.setValue(UnitsArgs{ .k = k, .n = n, .cap = cap, .experts = experts_n }, 7);
    e.dispatchIndirect(meta, @as(usize, arg_word) * @sizeOf(u32), .{ .width = 256 });
}

fn expertsView(c: *const Case) ex.Experts {
    return .{ .descriptors = .{ .buffer = c.descriptors }, .count = E, .k = c.k, .n = c.n };
}

fn rowsView(c: *const Case) ex.Rows {
    return .{
        .count = PAIRS,
        .x_stride = c.k,
        .y_stride = c.n,
        .output = .f32,
        .routes = .{ .ids = .{ .buffer = c.routes } },
    };
}

fn unitsLaunch(pipes: UnitsPipes, c: *const Case, down: bool) ex.UnitsLaunch {
    return .{
        .pipeline = if (down) pipes.down else pipes.gu,
        .counts = .{ .buffer = c.counts },
        .members = .{ .buffer = c.members },
        .meta = c.meta,
        .arg_word = if (down) ex.units_down_arg_word else ex.units_gu_arg_word,
        .cap = CAP,
        .experts = E,
    };
}

/// Unpack one expert's weights on the host and dot every pair's rotated fp16 row in fp64.
fn oracle(c: *const Case, gpa: std.mem.Allocator, e: usize, out: []f64) !void {
    const m = c.mats[e];
    const words = m.width.tileWords() * (m.k / 16) * (m.n / 16);
    const unpacked = try gpa.alloc(f16, m.k * m.n);
    defer gpa.free(unpacked);
    format.unpack(m.width, m.codebook, m.trellis.buffer.slice(i16, words), m.k / 16, m.n / 16, unpacked);
    const x = c.x16.slice(f16, PAIRS * c.k);
    const routes = c.routes.slice(u32, PAIRS);
    @memset(out, 0);
    for (routes, 0..) |r, p| {
        if (r != @as(u32, @intCast(e))) continue;
        const xr = x[p * c.k ..][0..c.k];
        for (0..c.n) |col| {
            var sum: f64 = 0;
            for (0..c.k) |j| sum += @as(f64, @floatCast(xr[j])) * @as(f64, @floatCast(unpacked[j * c.n + col]));
            out[p * c.n + col] = sum;
        }
    }
}

test "EXL3 units matmul matches route32 sums and the FP64 oracle" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    var proj = try ex.Pipelines.load(device);
    defer proj.deinit();
    if (proj.route32 == null) return error.SkipZigTest;
    var pipes = try loadUnitsPipes(device);
    defer pipes.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const gpa = std.testing.allocator;
    const oracle_buf = try gpa.alloc(f64, PAIRS * 2304);
    defer gpa.free(oracle_buf);
    var worst32 = Oracle{ .abs = 0, .rel = 0 };
    var worst_u = Oracle{ .abs = 0, .rel = 0 };
    var worst_pair = Oracle{ .abs = 0, .rel = 0 };
    const cases = [_]struct { k: usize, n: usize, seed: u64 }{
        .{ .k = 2304, .n = 1152, .seed = 0x65786c33 },
        .{ .k = 1152, .n = 2304, .seed = 0x65786c34 },
        .{ .k = 1152, .n = 1152, .seed = 0x65786c35 },
    };
    for (cases) |shape| {
        var c = try build(gpa, device, shape.k, shape.n, shape.seed);
        defer c.deinit(gpa);
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (c.mats) |m| ex.useMatrix(e, m);
        compact(e, pipes, c.counts, c.meta, E, @intCast(shape.n / 32));
        e.barrier();
        route32(e, &proj, c.x16, c.sums32, c.routes, c.descriptors, @intCast(shape.k), @intCast(shape.n), PAIRS, E);
        e.barrier();
        units(e, pipes.gu, c.x16, proj.lut, c.descriptors, c.counts, c.members, c.meta, c.sums_u, @intCast(shape.k), @intCast(shape.n), CAP, E, ex.units_gu_arg_word);
        try complete(cb, e);
        // The compact kernel's meta: gu args at word 0, active experts at word 4, down args at 136.
        const meta = c.meta.slice(u32, ex.units_meta_words);
        try std.testing.expectEqual(@as(u32, @intCast(shape.n / 32)), meta[ex.units_gu_arg_word]);
        try std.testing.expectEqual(@as(u32, 1), meta[ex.units_gu_arg_word + 2]);
        try std.testing.expectEqual(@as(u32, @intCast(shape.n / 32)), meta[ex.units_down_arg_word]);
        const nactive = meta[ex.units_gu_arg_word + 1];
        try std.testing.expectEqual(@as(u32, E - 1), nactive);
        for (0..nactive) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), meta[ex.units_active_word + i]);
        const got32 = c.sums32.slice(f32, PAIRS * shape.n);
        const gotu = c.sums_u.slice(f32, PAIRS * shape.n);
        for (0..E) |ei| {
            try oracle(&c, gpa, ei, oracle_buf);
            const route_of = c.routes.slice(u32, PAIRS);
            for (oracle_buf[0 .. PAIRS * shape.n], 0..) |want, idx| {
                if (route_of[idx / shape.n] != @as(u32, @intCast(ei))) continue;
                const a = got32[idx];
                const b = gotu[idx];
                const w = @as(f64, want);
                const e32 = @abs(@as(f64, a) - w);
                const eu = @abs(@as(f64, b) - w);
                const scale = @max(@abs(w), 1e-3);
                if (e32 > worst32.abs) worst32.abs = e32;
                if (eu > worst_u.abs) worst_u.abs = eu;
                if (e32 / scale > worst32.rel) worst32.rel = e32 / scale;
                if (eu / scale > worst_u.rel) worst_u.rel = eu / scale;
                const pair = @abs(@as(f64, b) - @as(f64, a));
                if (pair > worst_pair.abs) worst_pair.abs = pair;
            }
        }
    }
    std.debug.print("exl3 units vs route32: max_abs={d}  route32-vs-fp64: max_abs={d} rel={d}  units-vs-fp64: max_abs={d} rel={d}\n", .{ worst_pair.abs, worst32.abs, worst32.rel, worst_u.abs, worst_u.rel });
    // route32's compensated order tracks the FP64 oracle.
    try std.testing.expect(worst32.rel < 1e-3);
    try std.testing.expect(worst_pair.abs < 1e-3);
    try std.testing.expect(worst_u.abs < 1e-2);
}

const Oracle = struct { abs: f64 = 0, rel: f64 = 0 };

test "encodeUnitsIndexed matches encodeIndexed end to end" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    var proj = try ex.Pipelines.load(device);
    defer proj.deinit();
    if (proj.route32 == null) return error.SkipZigTest;
    var pipes = try loadUnitsPipes(device);
    defer pipes.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const gpa = std.testing.allocator;
    var c = try build(gpa, device, 1152, 1152, 0x65786c36);
    defer c.deinit(gpa);
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    for (c.mats) |m| ex.useMatrix(e, m);
    compact(e, pipes, c.counts, c.meta, E, 1152 / 32);
    e.barrier();
    const rows = rowsView(&c);
    const scratch = ex.View{ .buffer = c.scratch };
    try ex.encodeIndexed(&proj, e, expertsView(&c), .{ .buffer = c.xbf }, .{ .buffer = c.y_a }, scratch, rows);
    e.barrier();
    try ex.encodeUnitsIndexed(&proj, e, expertsView(&c), .{ .buffer = c.xbf }, .{ .buffer = c.y_b }, scratch, rows, unitsLaunch(pipes, &c, false));
    try complete(cb, e);
    const a = c.y_a.slice(f32, PAIRS * 1152);
    const b = c.y_b.slice(f32, PAIRS * 1152);
    var worst: f64 = 0;
    for (a, b) |x, y| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    std.debug.print("exl3 encode units-vs-indexed max_abs={d}\n", .{worst});
    try std.testing.expect(worst < 0.05);
}

// ===== Fused epilogue qualification: rotate_out->SwiGLU/combine chains vs the fused kernels. =====

const EpiPipes = struct {
    swiglu: mtl.Pipeline,
    combine: mtl.Pipeline,
    swiglu_epi: mtl.Pipeline,
    combine_epi: mtl.Pipeline,

    fn deinit(p: *EpiPipes) void {
        p.swiglu.deinit();
        p.combine.deinit();
        p.swiglu_epi.deinit();
        p.combine_epi.deinit();
    }
};

fn loadEpiPipes(device: mtl.Device) !EpiPipes {
    const ulib = try mtl.Library.fromSource(device, src.experts_exl3_units, mtl.CompileOptions.mlx());
    defer ulib.deinit();
    var opts = mtl.CompileOptions.mlx();
    opts.math_functions = .precise;
    const slib = try mtl.Library.fromSource(device, src.experts_exl3, opts);
    defer slib.deinit();
    var p: EpiPipes = undefined;
    p.swiglu = try mtl.Pipeline.init(device, slib, "inkling2_exp_swiglu", false);
    errdefer p.swiglu.deinit();
    p.combine = try mtl.Pipeline.init(device, slib, "inkling2_exp_combine", false);
    errdefer p.combine.deinit();
    p.swiglu_epi = try mtl.Pipeline.init(device, ulib, "tf_exl3_units_swiglu", false);
    errdefer p.swiglu_epi.deinit();
    p.combine_epi = try mtl.Pipeline.init(device, ulib, "tf_exl3_units_combine", false);
    errdefer p.combine_epi.deinit();
    return p;
}

const SwigluArgs = extern struct { pairs: u32, inter: u32, gate_cap: f32, up_cap: f32 };
const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };

// The unfused rotate_out stage on one sums plane -> one bf16 plane (indexed mode, pairs rows).
fn rotOut(e: mtl.ComputeEncoder, p: *const ex.Pipelines, sums: mtl.Buffer, routes: mtl.Buffer, descriptors: mtl.Buffer, y: mtl.Buffer, n: u32, pairs: u32, experts_n: u32) void {
    e.setPipeline(p.rotate_out);
    e.setBuffer(sums, 0, 0);
    e.setBuffer(sums, 0, 1); // indexed mode reads sv through descriptors; slot fillers
    e.setBuffer(sums, 0, 2);
    e.setBuffer(y, 0, 3);
    e.setValue(ex.Args{
        .k = n,
        .n = n,
        .rows = pairs,
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = experts_n,
        .x_stride = n,
        .y_stride = n,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    }, 4);
    e.setBuffer(sums, 0, 5); // output_ids absent
    e.setBuffer(routes, 0, 6);
    e.setBuffer(descriptors, 0, 7);
    e.dispatchGroups(.{ .width = n / 128, .height = pairs }, .{ .width = 32 });
}

test "fused units epilogues match the rotate_out -> swiglu/combine chains bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    var proj = try ex.Pipelines.load(device);
    defer proj.deinit();
    var pipes = try loadUnitsPipes(device);
    defer pipes.deinit();
    var epi = try loadEpiPipes(device);
    defer epi.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const gpa = std.testing.allocator;
    const n: usize = 1152;
    const topk: u32 = 4;
    const rows: u32 = 3;
    var c = try build(gpa, device, 1152, 1152, 0x65786c37);
    defer c.deinit(gpa);
    // Route the first rows*topk pairs' gammas; the rest go unused by the combine test.
    const gammas = try device.buffer(PAIRS * 4, mtl.ResourceOptions.shared);
    defer gammas.deinit();
    {
        var prng = std.Random.DefaultPrng.init(0x65786c38);
        for (gammas.slice(f32, PAIRS)) |*v| v.* = 0.05 + prng.random().float(f32) * 0.9;
    }
    const rot_a = try device.buffer(PAIRS * n * 2, mtl.ResourceOptions.shared);
    defer rot_a.deinit();
    const rot_b = try device.buffer(PAIRS * n * 2, mtl.ResourceOptions.shared);
    defer rot_b.deinit();
    const act_a = try device.buffer(PAIRS * n * 2, mtl.ResourceOptions.shared);
    defer act_a.deinit();
    const act_b = try device.buffer(PAIRS * n * 2, mtl.ResourceOptions.shared);
    defer act_b.deinit();
    const out_a = try device.buffer(rows * n * 2, mtl.ResourceOptions.shared);
    defer out_a.deinit();
    const out_b = try device.buffer(rows * n * 2, mtl.ResourceOptions.shared);
    defer out_b.deinit();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    for (c.mats) |m| ex.useMatrix(e, m);
    compact(e, pipes, c.counts, c.meta, E, @intCast(n / 32));
    e.barrier();
    // Two sums planes stand in for the gate and up projections' outputs.
    route32(e, &proj, c.x16, c.sums32, c.routes, c.descriptors, @intCast(c.k), @intCast(n), PAIRS, E);
    e.barrier();
    units(e, pipes.gu, c.x16, proj.lut, c.descriptors, c.counts, c.members, c.meta, c.sums_u, @intCast(c.k), @intCast(n), CAP, E, ex.units_gu_arg_word);
    e.barrier();
    // Unfused chain A: rotate_out x2 -> SwiGLU; rotate_out -> combine.
    rotOut(e, &proj, c.sums32, c.routes, c.descriptors, rot_a, @intCast(n), PAIRS, E);
    e.barrier();
    rotOut(e, &proj, c.sums_u, c.routes, c.descriptors, rot_b, @intCast(n), PAIRS, E);
    e.barrier();
    e.setPipeline(epi.swiglu);
    e.setBuffer(rot_a, 0, 0);
    e.setBuffer(rot_b, 0, 1);
    e.setBuffer(act_a, 0, 2);
    e.setValue(SwigluArgs{ .pairs = PAIRS, .inter = @intCast(n), .gate_cap = 30.0, .up_cap = 60.0 }, 3);
    e.dispatchThreads(.{ .width = PAIRS * n }, .{ .width = 256 });
    e.barrier();
    e.setPipeline(epi.combine);
    e.setBuffer(rot_b, 0, 0);
    e.setBuffer(c.routes, 0, 1);
    e.setBuffer(gammas, 0, 2);
    e.setBuffer(out_a, 0, 3);
    e.setValue(CombineArgs{ .rows = rows, .topk = topk, .hidden = @intCast(n), .experts = E }, 4);
    e.dispatchThreads(.{ .width = n, .height = rows }, .{ .width = 256 });
    e.barrier();
    // Fused chain B: one launch each.
    e.setPipeline(epi.swiglu_epi);
    e.setBuffer(c.sums32, 0, 0);
    e.setBuffer(c.sums_u, 0, 1);
    e.setBuffer(c.descriptors, 0, 2);
    e.setBuffer(c.descriptors, 0, 3);
    e.setBuffer(c.routes, 0, 4);
    e.setBuffer(act_b, 0, 5);
    e.setValue(SwigluArgs{ .pairs = PAIRS, .inter = @intCast(n), .gate_cap = 30.0, .up_cap = 60.0 }, 6);
    e.dispatchGroups(.{ .width = n / 128, .height = PAIRS }, .{ .width = 64 });
    e.barrier();
    e.setPipeline(epi.combine_epi);
    e.setBuffer(c.sums_u, 0, 0);
    e.setBuffer(c.descriptors, 0, 1);
    e.setBuffer(c.routes, 0, 2);
    e.setBuffer(gammas, 0, 3);
    e.setBuffer(out_b, 0, 4);
    e.setValue(CombineArgs{ .rows = rows, .topk = topk, .hidden = @intCast(n), .experts = E }, 5);
    e.dispatchGroups(.{ .width = n / 128, .height = rows }, .{ .width = 256 });
    try complete(cb, e);
    // Bitwise equality: every rotated value rounds through bf16 at the same point in both chains.
    const aa = act_a.slice(u16, PAIRS * n);
    const bb = act_b.slice(u16, PAIRS * n);
    var act_diffs: usize = 0;
    var first_act: usize = 0;
    for (aa, bb, 0..) |x, y, i| {
        if (x != y) {
            if (act_diffs == 0) first_act = i;
            act_diffs += 1;
        }
    }
    const oa = out_a.slice(u16, rows * n);
    const ob = out_b.slice(u16, rows * n);
    var out_diffs: usize = 0;
    var first_out: usize = 0;
    for (oa, ob, 0..) |x, y, i| {
        if (x != y) {
            if (out_diffs == 0) first_out = i;
            out_diffs += 1;
        }
    }
    std.debug.print("exl3 fused epilogues vs chains: act_diffs={d} out_diffs={d}\n", .{ act_diffs, out_diffs });
    if (act_diffs != 0) std.debug.print("  first act diff at {d}: {x} vs {x}\n", .{ first_act, aa[first_act], bb[first_act] });
    if (out_diffs != 0) std.debug.print("  first out diff at {d}: {x} vs {x}\n", .{ first_out, oa[first_out], ob[first_out] });
    try std.testing.expectEqual(@as(usize, 0), act_diffs);
    try std.testing.expectEqual(@as(usize, 0), out_diffs);
}
