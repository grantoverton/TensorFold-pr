//! TF_INK_WIDE_AR on the GPU.
const std = @import("std");
const mtl = @import("metal");
const glue = @import("glue.zig");
const wide = @import("glue_wide.zig");

const H = glue.hidden;
const max_rows = wide.max_rows;

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: glue.Pipelines,
    w: wide.Wide,
    blocks: mtl.Buffer,
    partial_f: mtl.Buffer,
    partial_b: mtl.Buffer,
    queries: mtl.Buffer,
    out_a: mtl.Buffer,
    out_b: mtl.Buffer,

    fn init() !Rig {
        const device = try mtl.Device.init();
        const queue = try device.queue();
        const opts = mtl.ResourceOptions.shared;
        return .{
            .device = device,
            .queue = queue,
            .pipes = try glue.Pipelines.load(device),
            .w = try wide.Wide.load(device),
            .blocks = try device.buffer(max_rows * 4 * H * 2, opts),
            .partial_f = try device.buffer(max_rows * H * 4, opts),
            .partial_b = try device.buffer(max_rows * H * 2, opts),
            .queries = try device.buffer(3 * H * 4, opts),
            .out_a = try device.buffer(3 * max_rows * H * 4, opts),
            .out_b = try device.buffer(3 * max_rows * H * 4, opts),
        };
    }

    fn deinit(r: *Rig) void {
        inline for (.{ "blocks", "partial_f", "partial_b", "queries", "out_a", "out_b" }) |name| @field(r, name).deinit();
        r.w.deinit();
        r.pipes.deinit();
        r.queue.deinit();
        r.device.deinit();
    }

    fn ref(b: mtl.Buffer) glue.Ref {
        return .{ .buf = b, .off = 0 };
    }

    /// The shipped launch into out_a and the wide pair into out_b, a command buffer each.
    fn check(r: *const Rig, sources: u32, queries: u32, rows: u32, is_bf16: bool) ?usize {
        const n = @as(usize, queries) * rows * H;
        @memset(r.out_a.slice(u32, n), 0xa5a5a5a5);
        @memset(r.out_b.slice(u32, n), 0x5a5a5a5a);
        const partial = ref(if (is_bf16) r.partial_b else r.partial_f);
        const cb = r.queue.commandBuffer();
        const e = cb.compute(.serial);
        if (is_bf16)
            glue.arRowsBf16(&r.pipes, e, ref(r.blocks), partial, ref(r.queries), ref(r.out_a), sources, queries, rows)
        else
            glue.arRows(&r.pipes, e, ref(r.blocks), partial, ref(r.queries), ref(r.out_a), sources, queries, rows);
        e.end();
        cb.commit();
        cb.wait();
        const cb2 = r.queue.commandBuffer();
        const e2 = cb2.compute(.concurrent);
        wide.arRows(&r.w, e2, ref(r.blocks), partial, ref(r.queries), ref(r.out_b), sources, queries, rows, is_bf16);
        e2.end();
        cb2.commit();
        cb2.wait();
        const a = r.out_a.slice(u32, n);
        const b = r.out_b.slice(u32, n);
        for (a, b, 0..) |x, y, i| if (x != y) return i;
        return null;
    }
};

var cases: usize = 0;

fn runAll(r: *const Rig, rows: u32, what: []const u8) !void {
    for ([_]u32{ 1, 2, 3, 4, 5 }) |sources| for ([_]u32{ 1, 3 }) |queries| for ([_]bool{ false, true }) |is_bf16| {
        cases += 1;
        if (r.check(sources, queries, rows, is_bf16)) |i| {
            const a = r.out_a.slice(u32, i + 1)[i];
            const b = r.out_b.slice(u32, i + 1)[i];
            std.debug.print("DIFF {s} rows={d} sources={d} queries={d} bf16={} at q={d} row={d} d={d}: shipped=0x{x:0>8} wide=0x{x:0>8}\n", .{ what, rows, sources, queries, is_bf16, i / H / rows, (i / H) % rows, i % H, a, b });
            return error.WideArMismatch;
        }
    };
}

const Data = struct {
    blocks: []u16,
    pf: []f32,
    pb: []u16,
    q: []f32,

    fn random(d: Data, rnd: std.Random, rows: usize, scale: f32) void {
        for (d.blocks[0 .. rows * 4 * H]) |*v| v.* = bf16((rnd.float(f32) * 2 - 1) * scale);
        for (d.pf[0 .. rows * H]) |*v| v.* = (rnd.float(f32) * 2 - 1) * scale;
        for (d.pb[0 .. rows * H]) |*v| v.* = bf16((rnd.float(f32) * 2 - 1) * scale);
        for (d.q) |*v| v.* = (rnd.float(f32) * 2 - 1) * 4;
    }
};

test "wide attention-residual mix matches the shipped launch bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var rig = try Rig.init();
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x5eed0a12);
    const rnd = prng.random();
    const d = Data{
        .blocks = rig.blocks.slice(u16, max_rows * 4 * H),
        .pf = rig.partial_f.slice(f32, max_rows * H),
        .pb = rig.partial_b.slice(u16, max_rows * H),
        .q = rig.queries.slice(f32, 3 * H),
    };
    for ([_]u32{ 1, 2, 5, 16, 64 }) |rows| {
        const reps: usize = if (rows <= 5) 24 else 6;
        for (0..reps) |rep| {
            d.random(rnd, rows, if (rep % 3 == 0) 1.5 else if (rep % 3 == 1) 40.0 else 0.01);
            try runAll(&rig, rows, "random");
        }
        // A zero source: its inverse RMS is rsqrt(eps) and its dot is zero. Then every source zero.
        d.random(rnd, rows, 1.5);
        @memset(d.blocks[0 .. rows * H], 0);
        for (0..rows) |row| @memset(d.blocks[(row * 4 + 1) * H ..][0..H], 0);
        try runAll(&rig, rows, "zero block");
        @memset(d.blocks[0 .. rows * 4 * H], 0);
        @memset(d.pf[0 .. rows * H], 0);
        @memset(d.pb[0 .. rows * H], 0);
        try runAll(&rig, rows, "all zero");
        // Tied sources: every block slot of a row holds the same values, and the partial matches them.
        d.random(rnd, rows, 1.5);
        for (0..rows) |row| {
            const first = d.blocks[row * 4 * H ..][0..H];
            for (1..4) |slot| @memcpy(d.blocks[(row * 4 + slot) * H ..][0..H], first);
            @memcpy(d.pb[row * H ..][0..H], first);
            for (d.pf[row * H ..][0..H], first) |*f, b| f.* = @bitCast(@as(u32, b) << 16);
        }
        try runAll(&rig, rows, "tied");
        // A NaN in one block and in the partial of the last row; an infinity in another.
        d.random(rnd, rows, 1.5);
        d.blocks[(rows - 1) * 4 * H + 17] = 0x7fc0;
        try runAll(&rig, rows, "nan block");
        d.random(rnd, rows, 1.5);
        d.pf[(rows - 1) * H + 300] = std.math.nan(f32);
        d.pb[(rows - 1) * H + 300] = 0x7fc0;
        try runAll(&rig, rows, "nan partial");
        d.random(rnd, rows, 1.5);
        d.blocks[H + 5] = 0x7f80;
        d.q[2] = -std.math.inf(f32);
        try runAll(&rig, rows, "inf");
    }
    std.debug.print("wide ar vs shipped: bitwise equal for all {d} cases\n", .{cases});
}
