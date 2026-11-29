//! TF_INK_K3_FAST on the GPU, on the Inkling 2 Mini EXL3 pack's own weights.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3_load = @import("core").exl3_load;
const config = @import("../config.zig");
const xs = @import("experts_exl3.zig");
const experts = @import("experts.zig");
const glue = @import("glue.zig");
const stage_prof = @import("stage_prof.zig");

const View = xs.View;
const H = glue.hidden;
const E = glue.experts;
const TOP = glue.top;
const max_rows = 512;
const row_counts = [_]u32{ 1, 2, 7, 16, 64, 512 };
/// Store layer i holds the pack's layer pack_layers[i].
const pack_layers = [_]u32{ 5, 9, 10, 0 };
const proj_names = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
const part_names = [_][]const u8{ "trellis", "suh", "svh", "su", "sv", "bias" };

const Mode = enum { base, k3, both, broken_k3, broken_k2 };
const modes = [_]Mode{ .base, .k3, .both, .broken_k3, .broken_k2 };
const Routes = enum { uniform, pool, same };
/// decode6's first-stream extraction; the K3 control Store shifts it one bit off.
const k3_needle = "w[e]      = lut[cb + ushort(pp >> sh)];";
const k3_swap = "w[e]      = lut[cb + ushort(pp >> (sh + 1u))];";
/// The halves-4 fast decode's first extraction; the both-on control Store shifts it one bit off.
const k2_needle = "w[0] = lut[cb + ushort(p >> 30u)];";
const k2_swap = "w[0] = lut[cb + ushort(p >> 29u)];";

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

/// Name the pack layer `real`'s expert tensors (loaded under "pack<real>.") as Store layer `slot`.
fn alias(cp: *ck.Checkpoint, slot: usize, real: u32) !void {
    for (0..E) |e| for (proj_names) |proj| {
        for (part_names) |part| try aliasOne(cp, slot, real, e, proj, part);
        for (exl3_load.markers) |m| try aliasOne(cp, slot, real, e, proj, m.name);
    };
}

fn aliasOne(cp: *ck.Checkpoint, slot: usize, real: u32, e: usize, proj: []const u8, part: []const u8) !void {
    var from: [256]u8 = undefined;
    var to: [256]u8 = undefined;
    const have = try std.fmt.bufPrint(&from, "pack{d}.model.llm.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ real, real, e, proj, part });
    if (!cp.has(have)) return;
    try cp.set(try std.fmt.bufPrint(&to, "model.llm.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ slot, e, proj, part }), try cp.get(have));
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    cp: ck.Checkpoint,
    stores: [modes.len]xs.Store,
    experts: experts.Pipelines,
    glue: glue.Pipelines,
    x: mtl.Buffer,
    ids: mtl.Buffer,
    weights: mtl.Buffer,
    router_w: mtl.Buffer,
    router_b: mtl.Buffer,
    out: [modes.len]mtl.Buffer,

    fn init(r: *Rig, gpa: std.mem.Allocator, io: std.Io) !void {
        const home = @import("sys").getenv("HOME") orelse "";
        const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
        defer gpa.free(dir);
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const text = std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(1 << 24)) catch |err| {
            std.debug.print("k3 fast gpu test needs the EXL3 pack: cannot read {s} ({s})\n", .{ config_path, @errorName(err) });
            return error.PackMissing;
        };
        defer gpa.free(text);
        var why: config.Why = .{};
        var c = config.parse(gpa, text, &why) catch |err| {
            std.debug.print("k3 fast gpu test: {s}\n", .{why.text()});
            return err;
        };
        try std.testing.expect(c.text.hidden == H and c.text.experts == E and c.text.topk == TOP);
        c.text.layers = pack_layers.len;

        r.device = try mtl.Device.init();
        errdefer r.device.deinit();
        r.queue = try r.device.queue();
        errdefer r.queue.deinit();
        r.cp = ck.Checkpoint.init(gpa);
        errdefer r.cp.deinit();
        for (pack_layers, 0..) |real, slot| {
            const path = try std.fmt.allocPrintSentinel(gpa, "{s}/exl3-layer-{d:0>2}.safetensors", .{ dir, real }, 0);
            defer gpa.free(path);
            var prefix: [16]u8 = undefined;
            try r.cp.addFile(r.device, path, try std.fmt.bufPrint(&prefix, "pack{d}.", .{real}));
            try alias(&r.cp, slot, real);
        }
        // Each mode is its own Store over the same weights; nothing here is read from the environment.
        const shipped = @import("inkling2_exl3_metal").experts_exl3_units;
        for ([_][]const u8{ k3_needle, k2_needle }) |needle| if (std.mem.indexOf(u8, shipped, needle) == null) {
            std.debug.print("k3 fast gpu test: the units source has no fast decode line ({s})\n", .{needle});
            return error.NoFastDecode;
        };
        const broken_k3 = try std.mem.replaceOwned(u8, gpa, shipped, k3_needle, k3_swap);
        defer gpa.free(broken_k3);
        const broken_k2 = try std.mem.replaceOwned(u8, gpa, shipped, k2_needle, k2_swap);
        defer gpa.free(broken_k2);
        var made: usize = 0;
        errdefer for (r.stores[0..made]) |*s| s.deinit();
        for (modes) |mode| {
            r.stores[made] = try xs.Store.loadWith(gpa, r.device, &r.cp, &c, max_rows, .{
                .shared_scratch = true,
                .rot_hoist = true,
                .gu_par = true,
                .k2_fast = mode == .both or mode == .broken_k2,
                .k3_fast = mode != .base,
                .units_source = switch (mode) {
                    .broken_k3 => broken_k3,
                    .broken_k2 => broken_k2,
                    else => null,
                },
            });
            made += 1;
        }
        r.experts = try experts.Pipelines.load(r.device);
        errdefer r.experts.deinit();
        r.glue = try glue.Pipelines.load(r.device);
        errdefer r.glue.deinit();
        const shared = mtl.ResourceOptions.shared;
        r.x = try r.device.buffer(max_rows * H * 2, shared);
        r.ids = try r.device.buffer(max_rows * TOP * 4, shared);
        r.weights = try r.device.buffer(max_rows * TOP * 4, shared);
        r.router_w = try r.device.buffer(E * H * 2, shared);
        r.router_b = try r.device.buffer(E * 4, shared);
        for (&r.out) |*o| o.* = try r.device.buffer(max_rows * H * 2, shared);
    }

    fn deinit(r: *Rig) void {
        for (r.out) |o| o.deinit();
        r.router_b.deinit();
        r.router_w.deinit();
        r.weights.deinit();
        r.ids.deinit();
        r.x.deinit();
        r.glue.deinit();
        r.experts.deinit();
        for (&r.stores) |*s| s.deinit();
        r.cp.deinit();
        r.queue.deinit();
        r.device.deinit();
    }

    fn store(r: *Rig, mode: Mode) *xs.Store {
        return &r.stores[@backingInt(mode)];
    }

    /// One layer visit's expert stage as forward_layers.visit encodes it.
    fn pass(r: *Rig, mode: Mode, layer: u32, rows: u32) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const s = r.store(mode);
        var st: stage_prof.Stages = .{ .queue = r.queue, .split = false };
        const e = st.enc();
        errdefer e.end();
        const x = View{ .buffer = r.x, .offset = 0 };
        const ids = View{ .buffer = r.ids, .offset = 0 };
        _ = try s.encodeRotates(e, layer, x, rows);
        e.barrier();
        var groups: ?xs.Groups = null;
        if (!s.wantsUnits(rows)) return error.NotTheUnitsPath;
        {
            const g = s.groups() orelse return error.NoGroupPlan;
            try experts.groupPairs(&r.experts, e, .{ .buf = r.ids, .off = 0 }, .{ .buf = g.counts.buffer, .off = g.counts.offset }, .{ .buf = g.members.buffer, .off = g.members.offset }, g.cap, rows * s.topk, s.experts);
            e.barrier();
            groups = g;
        }
        try s.encode(&st, layer, x, ids, .{ .buffer = r.weights, .offset = 0 }, .{ .buffer = r.out[@backingInt(mode)], .offset = 0 }, rows, groups);
        e.end();
        const cb = st.cb.?;
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("k3 fast gpu test: {s}\n", .{msg});
            return error.GpuFailed;
        }
    }

    /// A BF16 plane of a mode's Store scratch: 0 gate, 1 up, 2 SwiGLU.
    fn plane(r: *Rig, mode: Mode, which: usize, n: usize) []const u16 {
        const s = r.store(mode);
        const base: [*]const u8 = s.scratch.contents() + s.planes[which];
        return @as([*]const u16, @ptrCast(@alignCast(base)))[0..n];
    }

    fn output(r: *Rig, mode: Mode, rows: u32) []const u16 {
        return r.out[@backingInt(mode)].slice(u16, @as(usize, rows) * H);
    }
};

const Case = struct { layer: u32, rows: u32, routes: Routes, fused: bool };

fn same(what: []const u8, mode: Mode, c: Case, want: []const u16, got: []const u16) !void {
    const at = std.mem.indexOfDiff(u16, want, got) orelse return;
    std.debug.print("MISMATCH {s} ({s} vs shipped): pack layer={d} rows={d} routes={s} fused_epilogue={} first differing index={d} shipped=0x{x:0>4} fast=0x{x:0>4}\n", .{ what, @tagName(mode), pack_layers[c.layer], c.rows, @tagName(c.routes), c.fused, at, want[at], got[at] });
    return error.FastDecodeMismatch;
}

/// Each row's TOP distinct experts with weights summing to one.
fn fillRoutes(rnd: std.Random, ids: []u32, weights: []f32, rows: u32, routes: Routes) void {
    var all: [E]u32 = undefined;
    for (&all, 0..) |*v, i| v.* = @intCast(i);
    rnd.shuffle(u32, &all);
    const span: usize = switch (routes) {
        .uniform => E,
        .pool => 12,
        .same => TOP,
    };
    for (0..rows) |row| {
        rnd.shuffle(u32, all[0..span]);
        @memcpy(ids[row * TOP ..][0..TOP], all[0..TOP]);
        var sum: f32 = 0;
        const w = weights[row * TOP ..][0..TOP];
        for (w) |*v| {
            v.* = 0.02 + rnd.float(f32);
            sum += v.*;
        }
        for (w) |*v| v.* /= sum;
    }
}

fn fill(r: *Rig, rnd: std.Random, rows: u32, routes: Routes) void {
    const pairs = @as(usize, rows) * TOP;
    // Normed residual rows are near unit variance.
    for (r.x.slice(u16, @as(usize, rows) * H)) |*v| v.* = bf16(rnd.floatNorm(f32));
    fillRoutes(rnd, r.ids.slice(u32, pairs), r.weights.slice(f32, pairs), rows, routes);
}

fn runCase(r: *Rig, rnd: std.Random, c: Case) !void {
    const pairs = @as(usize, c.rows) * TOP;
    const inter: usize = r.stores[0].inter;
    fill(r, rnd, c.rows, c.routes);
    for (&r.stores) |*s| s.fused_epi = c.fused;
    try r.pass(.base, c.layer, c.rows);
    for ([_]Mode{ .k3, .both }) |mode| {
        try r.pass(mode, c.layer, c.rows);
        if (!c.fused) {
            try same("gate plane", mode, c, r.plane(.base, 0, pairs * inter), r.plane(mode, 0, pairs * inter));
            try same("up plane", mode, c, r.plane(.base, 1, pairs * inter), r.plane(mode, 1, pairs * inter));
        }
        try same("swiglu plane", mode, c, r.plane(.base, 2, pairs * inter), r.plane(mode, 2, pairs * inter));
        try same("mlp output", mode, c, r.output(.base, c.rows), r.output(mode, c.rows));
    }
}

/// The comparison can fire, and a Store's option compiles its fast decode in as the code that runs.
fn control(r: *Rig, rnd: std.Random, mode: Mode, layer: u32) !usize {
    const rows: u32 = 7;
    fill(r, rnd, rows, .uniform);
    for (&r.stores) |*s| s.fused_epi = true;
    try r.pass(.base, layer, rows);
    try r.pass(mode, layer, rows);
    return std.mem.indexOfDiff(u16, r.output(.base, rows), r.output(mode, rows)) orelse {
        std.debug.print("k3 fast gpu test: the {s} control matched the shipped output on pack layer {d}: its fast decode did not run\n", .{ @tagName(mode), pack_layers[layer] });
        return error.ControlDidNotFire;
    };
}

test "exl3 k3 fast: the halves-6 fast decode, alone and with the halves-4 one, matches the shipped expert stage bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var rig: Rig = undefined;
    try rig.init(std.testing.allocator, std.testing.io);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x4b33fa57);
    const rnd = prng.random();

    const fired_k3 = try control(&rig, rnd, .broken_k3, 0);
    const fired_k2 = try control(&rig, rnd, .broken_k2, 3);
    var cases: usize = 0;
    for (0..pack_layers.len) |layer| for (row_counts) |rows| for ([_]Routes{ .uniform, .pool, .same }) |routes| {
        for ([_]bool{ true, false }) |fused| try runCase(&rig, rnd, .{ .layer = @intCast(layer), .rows = rows, .routes = routes, .fused = fused });
        cases += 1;
    };
    std.debug.print("halves-6 fast decode (K3 alone, and K2+K3 both on) vs shipped decode, both off: bitwise equal over {d} cases each (pack layers 5, 9, 10, 0; rows 1, 2, 7, 16, 64, 512; uniform, pooled and same-set routes; fused and unfused epilogues); K3 off-by-one-shift control differed at output index {d} on layer 5, K2 off-by-one-shift control (both on) at {d} on layer 0\n", .{ cases, fired_k3, fired_k2 });
}
