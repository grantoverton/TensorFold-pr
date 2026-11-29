//! TF_INK_ROUTER_WIDE on the GPU.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const glue = @import("glue.zig");

const H = glue.hidden;
const E = glue.experts;
const TOP = glue.top;

fn bf16v(rnd: std.Random, lo: f32, hi: f32) u16 {
    const v = lo + rnd.float(f32) * (hi - lo);
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: glue.Pipelines,
    x: mtl.Buffer,
    weight: mtl.Buffer,
    bias: mtl.Buffer,
    scores: mtl.Buffer,
    ids_a: mtl.Buffer,
    weights_a: mtl.Buffer,
    ids_b: mtl.Buffer,
    weights_b: mtl.Buffer,

    fn init() !Rig {
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        var pipes = try glue.Pipelines.load(device);
        errdefer pipes.deinit();
        const opts = mtl.ResourceOptions.shared;
        return .{
            .device = device,
            .queue = queue,
            .pipes = pipes,
            .x = try device.buffer(glue.max_rows * H * 2, opts),
            .weight = try device.buffer(E * H * 2, opts),
            .bias = try device.buffer(E * 4, opts),
            .scores = try device.buffer(glue.max_rows * E * 4, opts),
            .ids_a = try device.buffer(glue.max_rows * TOP * 4, opts),
            .weights_a = try device.buffer(glue.max_rows * TOP * 4, opts),
            .ids_b = try device.buffer(glue.max_rows * TOP * 4, opts),
            .weights_b = try device.buffer(glue.max_rows * TOP * 4, opts),
        };
    }

    fn deinit(r: *Rig) void {
        r.x.deinit();
        r.weight.deinit();
        r.bias.deinit();
        r.scores.deinit();
        r.ids_a.deinit();
        r.weights_a.deinit();
        r.ids_b.deinit();
        r.weights_b.deinit();
        r.pipes.deinit();
        r.queue.deinit();
        r.device.deinit();
    }

    fn ref(b: mtl.Buffer) glue.Ref {
        return .{ .buf = b, .off = 0 };
    }

    /// One pass each way into two command buffers; returns ids/weights bitwise equal.
    fn check(r: *const Rig, rows: u32) !bool {
        const cb = r.queue.commandBuffer();
        const e = cb.compute(.serial);
        glue.router(&r.pipes, e, ref(r.x), ref(r.weight), ref(r.bias), ref(r.ids_a), ref(r.weights_a), rows);
        e.end();
        cb.commit();
        cb.wait();
        const cb2 = r.queue.commandBuffer();
        const e2 = cb2.compute(.serial);
        glue.routerWide(&r.pipes, e2, ref(r.x), ref(r.weight), ref(r.scores), ref(r.bias), ref(r.ids_b), ref(r.weights_b), rows);
        e2.end();
        cb2.commit();
        cb2.wait();
        const n = @as(usize, rows) * TOP;
        if (!std.mem.eql(u32, r.ids_a.slice(u32, n), r.ids_b.slice(u32, n))) return false;
        const wa = r.weights_a.slice(u32, n);
        const wb = r.weights_b.slice(u32, n);
        return std.mem.eql(u32, wa, wb);
    }
};

fn runCase(r: *const Rig, rows: u32) !void {
    if (!try r.check(rows)) {
        const n = @as(usize, rows) * TOP;
        const ia = r.ids_a.slice(u32, n);
        const ib = r.ids_b.slice(u32, n);
        const wa = r.weights_a.slice(f32, n);
        const wb = r.weights_b.slice(f32, n);
        for (0..n) |i| {
            if (ia[i] != ib[i] or wa[i] != wb[i])
                std.debug.print("DIFF rows={d} slot={d}: single id={d} w={d} | wide id={d} w={d}\n", .{ rows, i, ia[i], wa[i], ib[i], wb[i] });
        }
        return error.RouterMismatch;
    }
}

fn fillWeights(rnd: std.Random, w: []u16, bias: []f32) void {
    for (w) |*v| v.* = bf16v(rnd, -0.05, 0.05);
    for (bias) |*v| v.* = rnd.float(f32) * 0.1 - 0.05;
}

fn fillX(rnd: std.Random, x: []u16) void {
    for (x) |*v| v.* = bf16v(rnd, -1.5, 1.5);
}

test "wide router matches the single launch bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var rig = try Rig.init();
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rnd = prng.random();
    const x = rig.x.slice(u16, glue.max_rows * H);
    const w = rig.weight.slice(u16, E * H);
    const bias = rig.bias.slice(f32, E);

    for ([_]u32{ 1, 2, 5, 16 }) |rows| {
        fillWeights(rnd, w, bias);
        for (0..200) |_| {
            fillX(rnd, x[0 .. @as(usize, rows) * H]);
            try runCase(&rig, rows);
        }

        // Exact tie: experts 5 and 77 score identically and aim at the top.
        fillWeights(rnd, w, bias);
        fillX(rnd, x[0 .. @as(usize, rows) * H]);
        for (0..@as(usize, rows)) |row| {
            const xr = x[row * H .. row * H + H];
            @memcpy(w[5 * H .. 5 * H + H], xr);
            @memcpy(w[77 * H .. 77 * H + H], xr);
        }
        bias[5] = 0.5;
        bias[77] = 0.5;
        try runCase(&rig, rows);

        // A NaN key takes the serial fallback branch.
        fillWeights(rnd, w, bias);
        fillX(rnd, x[0 .. @as(usize, rows) * H]);
        bias[9] = std.math.nan(f32);
        try runCase(&rig, rows);

        // Every key equal: the lowest ids win.
        fillWeights(rnd, w, bias);
        fillX(rnd, x[0 .. @as(usize, rows) * H]);
        for (1..E) |e| @memcpy(w[e * H .. e * H + H], w[0..H]);
        for (bias) |*v| v.* = 0.25;
        try runCase(&rig, rows);
    }
    std.debug.print("router wide vs single: bitwise equal for all cases\n", .{});
}
