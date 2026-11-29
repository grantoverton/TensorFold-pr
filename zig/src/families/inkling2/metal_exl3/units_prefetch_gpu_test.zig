//! TF_INK_UNITS_PREFETCH on the GPU: one-step raw-word prefetch in the K2/K6/K4 loops vs shipped, bitwise.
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
/// Pack layers covering all formats: 0 (halves-4), 5 (halves-6), 10 (mixed 4/6), 16 (halves-8).
const pack_layers = [_]u32{ 0, 5, 10, 16 };
const proj_names = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
const part_names = [_][]const u8{ "trellis", "suh", "svh", "su", "sv", "bias" };

const Mode = enum { base, pf, broken };
const modes = [_]Mode{ .base, .pf, .broken };
const Routes = enum { uniform, pool, same };
/// One shift of each prefetch loop's LUT half, a bit off in the control Store (none is in the shipped decodes).
const needles = [_][2][]const u8{
    .{ "ushort(f4 >> 30u)", "ushort(f4 >> 31u)" },
    .{ "ushort(f6 >> 45u)", "ushort(f6 >> 44u)" },
    .{ "ushort(f8a >> 28u)", "ushort(f8a >> 27u)" },
};

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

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
            std.debug.print("units prefetch gpu test needs the EXL3 pack: cannot read {s} ({s})\n", .{ config_path, @errorName(err) });
            return error.PackMissing;
        };
        defer gpa.free(text);
        var why: config.Why = .{};
        var c = config.parse(gpa, text, &why) catch |err| {
            std.debug.print("units prefetch gpu test: {s}\n", .{why.text()});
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
        const shipped = @import("inkling2_exl3_metal").experts_exl3_units;
        var broken = try gpa.dupe(u8, shipped);
        defer gpa.free(broken);
        for (needles) |n| {
            if (std.mem.count(u8, broken, n[0]) != 1) return error.NoPrefetchLoop;
            const next = try std.mem.replaceOwned(u8, gpa, broken, n[0], n[1]);
            gpa.free(broken);
            broken = next;
        }
        var made: usize = 0;
        errdefer for (r.stores[0..made]) |*s| s.deinit();
        for (modes) |mode| {
            r.stores[made] = try xs.Store.loadWith(gpa, r.device, &r.cp, &c, max_rows, .{
                .shared_scratch = true,
                .rot_hoist = true,
                .gu_par = true,
                .k2_fast = true,
                .k3_fast = true,
                .k4_fast = true,
                .k6_fast = true,
                .units_per_halves = true,
                .units_prefetch = mode != .base,
                .units_source = if (mode == .broken) broken else null,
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
        if (!s.wantsUnits(rows)) return error.NotTheUnitsPath;
        const g = s.groups() orelse return error.NoGroupPlan;
        try experts.groupPairs(&r.experts, e, .{ .buf = r.ids, .off = 0 }, .{ .buf = g.counts.buffer, .off = g.counts.offset }, .{ .buf = g.members.buffer, .off = g.members.offset }, g.cap, rows * s.topk, s.experts);
        e.barrier();
        try s.encode(&st, layer, x, ids, .{ .buffer = r.weights, .offset = 0 }, .{ .buffer = r.out[@backingInt(mode)], .offset = 0 }, rows, g);
        e.end();
        const cb = st.cb.?;
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("units prefetch gpu test: {s}\n", .{msg});
            return error.GpuFailed;
        }
    }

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
    std.debug.print("MISMATCH {s} ({s} vs base): pack layer={d} rows={d} routes={s} fused={} idx={d} want=0x{x:0>4} got=0x{x:0>4}\n", .{ what, @tagName(mode), pack_layers[c.layer], c.rows, @tagName(c.routes), c.fused, at, want[at], got[at] });
    return error.PrefetchMismatch;
}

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
    for (r.x.slice(u16, @as(usize, rows) * H)) |*v| v.* = bf16(rnd.floatNorm(f32));
    fillRoutes(rnd, r.ids.slice(u32, pairs), r.weights.slice(f32, pairs), rows, routes);
}

fn runCase(r: *Rig, rnd: std.Random, c: Case) !void {
    const pairs = @as(usize, c.rows) * TOP;
    const inter: usize = r.stores[0].inter;
    fill(r, rnd, c.rows, c.routes);
    for (&r.stores) |*s| s.fused_epi = c.fused;
    try r.pass(.base, c.layer, c.rows);
    for ([_]Mode{.pf}) |mode| {
        try r.pass(mode, c.layer, c.rows);
        if (!c.fused) {
            try same("gate plane", mode, c, r.plane(.base, 0, pairs * inter), r.plane(mode, 0, pairs * inter));
            try same("up plane", mode, c, r.plane(.base, 1, pairs * inter), r.plane(mode, 1, pairs * inter));
        }
        try same("swiglu plane", mode, c, r.plane(.base, 2, pairs * inter), r.plane(mode, 2, pairs * inter));
        try same("mlp output", mode, c, r.output(.base, c.rows), r.output(mode, c.rows));
    }
}

fn control(r: *Rig, rnd: std.Random, layer: u32) !usize {
    const rows: u32 = 7;
    fill(r, rnd, rows, .uniform);
    for (&r.stores) |*s| s.fused_epi = true;
    try r.pass(.base, layer, rows);
    try r.pass(.broken, layer, rows);
    return std.mem.indexOfDiff(u16, r.output(.base, rows), r.output(.broken, rows)) orelse return error.ControlDidNotFire;
}

test "exl3 units prefetch: one-step raw-word prefetch in the K2/K6/K4 per-format loops matches the shipped stage bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var rig: Rig = undefined;
    try rig.init(std.testing.allocator, std.testing.io);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x70726566);
    const rnd = prng.random();

    // Store slots 0, 1 and 3 hold pack layers 0 (halves 4), 5 (halves 6) and 16 (halves 8): one loop each.
    var fired: [3]usize = undefined;
    for (&fired, [_]u32{ 0, 1, 3 }) |*f, slot| f.* = try control(&rig, rnd, slot);
    var cases: usize = 0;
    for (0..pack_layers.len) |layer| for (row_counts) |rows| for ([_]Routes{ .uniform, .pool, .same }) |routes| {
        for ([_]bool{ true, false }) |fused| try runCase(&rig, rnd, .{ .layer = @intCast(layer), .rows = rows, .routes = routes, .fused = fused });
        cases += 1;
    };
    std.debug.print("units prefetch (K2/K6/K4 loops, with rot_hoist+gu_par+K2+K3+K4+K6+per_halves) vs prefetch off: bitwise equal over {d} cases (layers 0, 5, 10, 16; rows 1, 2, 7, 16, 64, 512; uniform, pooled, same routes; fused and unfused); controls differed at idx {d}, {d}, {d} on layers 0, 5, 16\n", .{ cases, fired[0], fired[1], fired[2] });
}
