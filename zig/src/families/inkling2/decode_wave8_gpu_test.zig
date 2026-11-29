//! Metal GPU 0-ULP parity and microbenchmark for Decode Wave 8 high-grid loop controllers.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const loop = @import("metal_exl3/loop.zig");
const small_fuse = @import("metal_exl3/small_fuse.zig");
const loop_w8 = @import("metal_exl3/decode_loop_w8.zig");

const H: u32 = 2304;
const RANK: u32 = 64;
const shared = mtl.ResourceOptions.shared;

fn fillBf16(buf: mtl.Buffer, count: usize, scale: f32) void {
    const p: [*]u16 = @ptrCast(@alignCast(buf.contents()));
    for (0..count) |i| {
        const s: i32 = @as(i32, @intCast((i * 17 + 13) % 41)) - 20;
        const v: f32 = @as(f32, @floatFromInt(s)) * scale * 0.05;
        p[i] = @truncate(@as(u32, @bitCast(v)) >> 16);
    }
}

fn fillF32(buf: mtl.Buffer, count: usize, scale: f32) void {
    const p: [*]f32 = @ptrCast(@alignCast(buf.contents()));
    for (0..count) |i| {
        const s: i32 = @as(i32, @intCast((i * 19 + 7) % 37)) - 18;
        p[i] = @as(f32, @floatFromInt(s)) * scale * 0.05;
    }
}

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
}

fn submit(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("decode_wave8_gpu_test: {s}", .{msg});
        return error.GpuFailed;
    }
}

test "decode wave 8 gpu: high-grid loop controllers 0-ULP parity + bench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    var lp = try loop.Pipelines.load(dev);
    defer lp.deinit();
    var sf = try small_fuse.Pipelines.load(dev, .{ .ar_norm = true, .router = true, .gate_norm = true });
    defer sf.deinit();
    var lw8 = try loop_w8.Pipelines.load(dev);
    defer lw8.deinit();

    const max_r: usize = 64;
    const b_h = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_h.deinit();
    const b_m = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_m.deinit();
    const b_down = try dev.buffer(3 * RANK * 2 * H * 2, shared);
    defer b_down.deinit();
    const b_fgt = try dev.buffer(3 * H * RANK * 2, shared);
    defer b_fgt.deinit();
    const b_gn = try dev.buffer(3 * H * RANK * 2, shared);
    defer b_gn.deinit();
    const b_nw = try dev.buffer(3 * H * 2, shared);
    defer b_nw.deinit();
    const b_gat_c = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_gat_c.deinit();
    const b_gat_t = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_gat_t.deinit();
    const b_out_c = try dev.buffer(3 * max_r * H * 2, shared);
    defer b_out_c.deinit();
    const b_out_t = try dev.buffer(3 * max_r * H * 2, shared);
    defer b_out_t.deinit();

    fillF32(b_h, 3 * max_r * H, 1.0);
    fillF32(b_m, 3 * max_r * H, 1.0);
    fillBf16(b_down, 3 * RANK * 2 * H, 0.25);
    fillBf16(b_fgt, 3 * H * RANK, 0.25);
    fillBf16(b_gn, 3 * H * RANK, 0.25);
    fillBf16(b_nw, 3 * H, 1.0);

    std.debug.print("\n=== BENCH W8 LOOP CONTROLLERS (24-visit equiv ms) ===\n", .{});
    const iters: usize = 24;
    for ([_]u32{ 1, 2, 4, 7, 8, 16, 32, 56 }) |rows| {
        for ([_]u32{ 3, 1 }) |roles| {
            var lgates: [3]loop.Gate = undefined;
            var broles: [3]small_fuse.BlendRole = undefined;
            var items: [3]loop_w8.RoleItem = undefined;
            for (0..roles) |ri| {
                const ho = ri * max_r * H * 4;
                const doff = ri * RANK * 2 * H * 2;
                const woff = ri * H * RANK * 2;
                const noff = ri * H * 2;
                const oo = ri * max_r * H * 2;
                lgates[ri] = .{ .h = .{ .buf = b_h, .off = ho }, .m = .{ .buf = b_m, .off = ho }, .down = .{ .buf = b_down, .off = doff }, .forget = .{ .buf = b_fgt, .off = woff }, .gain = .{ .buf = b_gn, .off = woff }, .out = .{ .buf = b_gat_c, .off = ho } };
                broles[ri] = .{ .h = .{ .buf = b_h, .off = ho }, .m = .{ .buf = b_m, .off = ho }, .forget = .{ .buf = b_fgt, .off = woff }, .gain = .{ .buf = b_gn, .off = woff }, .nw = .{ .buf = b_nw, .off = noff }, .out = .{ .buf = b_out_c, .off = oo } };
                items[ri] = .{ .h = .{ .buf = b_h, .off = ho }, .m = .{ .buf = b_m, .off = ho }, .down = .{ .buf = b_down, .off = doff }, .forget = .{ .buf = b_fgt, .off = woff }, .gain = .{ .buf = b_gn, .off = woff }, .gated = .{ .buf = b_gat_t, .off = ho }, .norm_w = .{ .buf = b_nw, .off = noff }, .out = .{ .buf = b_out_t, .off = oo } };
            }
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            loop.gatesEach(&lp, e, lgates[0..roles], rows, H);
            e.barrier();
            const z = loop.gatesPrepZeta(&lp, e, lgates[0..roles], rows, H);
            small_fuse.blendNorm(&sf, e, broles[0..roles], .{ .buf = z.zeta.buf, .off = z.zeta.off }, rows, H, z.scratch_stride);
            e.barrier();
            lw8.encodeLoopRoles(&lp, e, items[0..roles], rows, H);
            e.end();
            try submit(cb);
            for (0..roles) |ri| {
                const oo = ri * max_r * H;
                try t.expectEqualSlices(u32, b_gat_c.slice(u32, 3 * max_r * H)[oo .. oo + rows * H], b_gat_t.slice(u32, 3 * max_r * H)[oo .. oo + rows * H]);
                try t.expectEqualSlices(u16, b_out_c.slice(u16, 3 * max_r * H)[oo .. oo + rows * H], b_out_t.slice(u16, 3 * max_r * H)[oo .. oo + rows * H]);
            }
            var ts = std.mem.zeroes([2]f64);
            for (0..2) |pass| {
                for (0..2) |arm| {
                    const cb1 = q.commandBuffer();
                    const e1 = cb1.compute(.serial);
                    for (0..iters) |_| {
                        if (arm == 0) {
                            const z1 = loop.gatesPrepZeta(&lp, e1, lgates[0..roles], rows, H);
                            small_fuse.blendNorm(&sf, e1, broles[0..roles], .{ .buf = z1.zeta.buf, .off = z1.zeta.off }, rows, H, z1.scratch_stride);
                        } else lw8.encodeLoopRoles(&lp, e1, items[0..roles], rows, H);
                        e1.barrier();
                    }
                    e1.end();
                    const t0 = nowMs();
                    try submit(cb1);
                    if (pass == 1) ts[arm] = (nowMs() - t0) * (24.0 / @as(f64, iters));
                }
            }
            std.debug.print("rows={d:2} roles={d} | ctrl={d:.2}ms | w8={d:.2}ms ({d:.2}x)\n", .{ rows, roles, ts[0], ts[1], ts[0] / ts[1] });
        }
    }
}
