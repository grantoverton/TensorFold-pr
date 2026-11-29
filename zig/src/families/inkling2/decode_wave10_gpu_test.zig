//! Metal GPU 0-ULP parity and microbench for Decode Wave 10 Levers 1-3 (tree_conv_fuse, gnr_gated, prep).
const std = @import("std");
const mtl = @import("metal");
const decode_gnr = @import("metal_exl3/decode_gate_norm_router.zig");
const gnr_w10 = @import("metal_exl3/decode_gnr_w10.zig");
const prep_w10 = @import("metal_exl3/decode_prep_w10.zig");
const aux_w9 = @import("metal_exl3/decode_aux_w9.zig");
const glue = @import("metal_exl3/glue.zig");
const glue_wide = @import("metal_exl3/glue_wide.zig");
const loop = @import("metal_exl3/loop.zig");
const loop_w8 = @import("metal_exl3/decode_loop_w8.zig");

const H: u32 = 2304;
const E: u32 = 128;
const TOPK: u32 = 8;
const RANK: u32 = 64;
const shared = mtl.ResourceOptions.shared;

var rng_s: u32 = 0x9E3779B9;
fn nextU32() u32 {
    var x = rng_s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_s = x;
    return x;
}
fn randF32(scale: f32) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast(nextU32() & 0xFFFF)) - 32768)) * (scale / 32768.0);
}
fn f32ToBf16(f: f32) u16 {
    const u: u32 = @bitCast(f);
    return @intCast((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}
fn fillBf16(buf: mtl.Buffer, n: usize, scale: f32) void {
    for (buf.slice(u16, n)) |*v| v.* = f32ToBf16(randF32(scale));
}
fn fillF32(buf: mtl.Buffer, n: usize, scale: f32) void {
    for (buf.slice(f32, n)) |*v| v.* = randF32(scale);
}
fn fillF16(buf: mtl.Buffer, n: usize, scale: f32) void {
    for (buf.slice(f16, n)) |*v| v.* = @floatCast(randF32(scale));
}
fn submit(cb: mtl.CommandBuffer) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("decode_wave10_gpu_test: {s}", .{msg});
        return error.GpuFailed;
    }
    return cb.gpuSeconds() * 1e6;
}
const Diff = struct { max_abs: f64 = 0.0, max_ulp: u32 = 0 };
fn mergeDiff(d: *Diff, o: Diff) void {
    d.max_abs = @max(d.max_abs, o.max_abs);
    d.max_ulp = @max(d.max_ulp, o.max_ulp);
}
fn checkU16Eq(a: mtl.Buffer, b: mtl.Buffer, n: usize, label: []const u8, is_bf16: bool) !Diff {
    const sa = a.slice(u16, n);
    const sb = b.slice(u16, n);
    var d: Diff = .{};
    for (0..n) |i| if (sa[i] != sb[i]) {
        const fa: f32 = if (is_bf16) @bitCast(@as(u32, sa[i]) << 16) else @floatCast(@as(f16, @bitCast(sa[i])));
        const fb: f32 = if (is_bf16) @bitCast(@as(u32, sb[i]) << 16) else @floatCast(@as(f16, @bitCast(sb[i])));
        const ulp: u32 = @intCast(@abs(@as(i32, sa[i]) - @as(i32, sb[i])));
        d.max_abs = @max(d.max_abs, @abs(@as(f64, fa) - @as(f64, fb)));
        d.max_ulp = @max(d.max_ulp, ulp);
        std.debug.print("FAIL {s} u16[{d}]: ref=0x{x} cand=0x{x} diff={d:.6} ulp={d}\n", .{ label, i, sa[i], sb[i], d.max_abs, ulp });
        return error.ParityMismatch;
    };
    return d;
}
fn checkU32Eq(a: mtl.Buffer, b: mtl.Buffer, n: usize, label: []const u8, is_f32: bool) !Diff {
    const sa = a.slice(u32, n);
    const sb = b.slice(u32, n);
    var d: Diff = .{};
    for (0..n) |i| if (sa[i] != sb[i]) {
        const ulp: u32 = @intCast(@abs(@as(i64, sa[i]) - @as(i64, sb[i])));
        if (is_f32) {
            const fa: f32 = @bitCast(sa[i]);
            const fb: f32 = @bitCast(sb[i]);
            d.max_abs = @max(d.max_abs, @abs(@as(f64, fa) - @as(f64, fb)));
        }
        d.max_ulp = @max(d.max_ulp, ulp);
        std.debug.print("FAIL {s} u32[{d}]: ref=0x{x} cand=0x{x} ulp={d}\n", .{ label, i, sa[i], sb[i], ulp });
        return error.ParityMismatch;
    };
    return d;
}

test "decode wave 10 gpu: lever 2 gnr_gated_w10 0-ULP parity and M3U microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    var ref_gnr = try decode_gnr.Pipelines.load(dev);
    defer ref_gnr.deinit();
    var w9 = try aux_w9.Pipelines.load(dev);
    defer w9.deinit();
    var lp = try loop.Pipelines.loadForOneTg(dev, 64, true, false);
    defer lp.deinit();
    var lw8 = try loop_w8.Pipelines.load(dev);
    defer lw8.deinit();
    var w10 = try gnr_w10.Pipelines.load(dev);
    defer w10.deinit();

    const max_r: usize = 64;
    const m_stride: u32 = 4 * H;
    const b_blocks = try dev.buffer(max_r * 4 * H * 2, shared);
    defer b_blocks.deinit();
    const b_part = try dev.buffer(max_r * H * 4, shared);
    defer b_part.deinit();
    const b_q = try dev.buffer(H * 4, shared);
    defer b_q.deinit();
    const b_msg = try dev.buffer(max_r * m_stride * 4, shared);
    defer b_msg.deinit();
    const b_down = try dev.buffer(RANK * 2 * H * 2, shared);
    defer b_down.deinit();
    const b_fgt = try dev.buffer(H * RANK * 2, shared);
    defer b_fgt.deinit();
    const b_gn = try dev.buffer(H * RANK * 2, shared);
    defer b_gn.deinit();
    const b_ar_r = try dev.buffer(max_r * H * 4, shared);
    defer b_ar_r.deinit();
    const b_ar_c = try dev.buffer(max_r * H * 4, shared);
    defer b_ar_c.deinit();
    const b_gat_r = try dev.buffer(max_r * H * 4, shared);
    defer b_gat_r.deinit();
    const b_gat_c = try dev.buffer(max_r * H * 4, shared);
    defer b_gat_c.deinit();
    const b_nw = try dev.buffer(H * 2, shared);
    defer b_nw.deinit();
    const b_rw = try dev.buffer(E * H * 2, shared);
    defer b_rw.deinit();
    const b_rb = try dev.buffer(E * 4, shared);
    defer b_rb.deinit();
    const b_sug = try dev.buffer(H * 2, shared);
    defer b_sug.deinit();
    const b_suu = try dev.buffer(H * 2, shared);
    defer b_suu.deinit();
    const b_scores = try dev.buffer(max_r * E * 4, shared);
    defer b_scores.deinit();
    const b_norm_r = try dev.buffer(max_r * H * 2, shared);
    defer b_norm_r.deinit();
    const b_norm_c = try dev.buffer(max_r * H * 2, shared);
    defer b_norm_c.deinit();
    const b_ids_r = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids_r.deinit();
    const b_ids_c = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids_c.deinit();
    const b_wt_r = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_wt_r.deinit();
    const b_wt_c = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_wt_c.deinit();
    const b_rg_r = try dev.buffer(max_r * H * 2, shared);
    defer b_rg_r.deinit();
    const b_rg_c = try dev.buffer(max_r * H * 2, shared);
    defer b_rg_c.deinit();
    const b_ru_r = try dev.buffer(max_r * H * 2, shared);
    defer b_ru_r.deinit();
    const b_ru_c = try dev.buffer(max_r * H * 2, shared);
    defer b_ru_c.deinit();

    fillBf16(b_blocks, max_r * 4 * H, 1.0);
    fillF32(b_part, max_r * H, 1.0);
    fillF32(b_q, H, 0.5);
    fillF32(b_msg, max_r * m_stride, 0.75);
    fillBf16(b_down, RANK * 2 * H, 0.15);
    fillBf16(b_fgt, H * RANK, 0.15);
    fillBf16(b_gn, H * RANK, 0.15);
    fillBf16(b_nw, H, 1.0);
    fillBf16(b_rw, E * H, 0.5);
    fillF32(b_rb, E, 0.25);
    fillF16(b_sug, H, 1.0);
    fillF16(b_suu, H, 1.0);

    // Warmup GPU clocks before timing rows=1.
    {
        const cb = q.commandBuffer();
        const e = cb.compute(.concurrent);
        for (0..16) |_| {
            w10.encodeGatedMlpArGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_msg }, .{ .buf = b_ar_c }, 5, 16, m_stride);
            e.barrier();
            w10.encodeGatedLoopNormRouter(&lp, e, .{ .buf = b_ar_c }, .{ .buf = b_msg }, .{ .buf = b_down }, .{ .buf = b_fgt }, .{ .buf = b_gn }, .{ .buf = b_gat_c }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_c }, .{ .buf = b_scores }, .{ .buf = b_ids_c }, .{ .buf = b_wt_c }, null, 16, m_stride);
            e.barrier();
        }
        e.end();
        _ = try submit(cb);
    }

    var diff: Diff = .{};
    const iters: usize = 32;
    const rows_list = [_]u32{ 1, 2, 4, 7, 8, 16, 32, 56 };
    var tbl: [rows_list.len][8]f64 = undefined;
    for (rows_list, 0..) |rows, ri| {
        const items_r = [1]loop_w8.RoleItem{.{ .h = .{ .buf = b_ar_r }, .m = .{ .buf = b_msg }, .down = .{ .buf = b_down }, .forget = .{ .buf = b_fgt }, .gain = .{ .buf = b_gn }, .gated = .{ .buf = b_gat_r }, .norm_w = .{ .buf = b_nw }, .out = .{ .buf = b_norm_r } }};
        for ([_]u32{ 3, 5 }) |sources| {
            for ([_]bool{ false, true }) |with_rot| {
                for ([_]bool{ false, true }) |signs| {
                    if (!with_rot and signs) continue;
                    const rot_r: ?decode_gnr.RotInputs = if (with_rot) .{ .su_g = .{ .buf = b_sug }, .su_u = .{ .buf = b_suu }, .rot_g = .{ .buf = b_rg_r }, .rot_u = .{ .buf = b_ru_r }, .signs = signs } else null;
                    const rot_c: ?gnr_w10.RotInputs = if (with_rot) .{ .su_g = .{ .buf = b_sug }, .su_u = .{ .buf = b_suu }, .rot_g = .{ .buf = b_rg_c }, .rot_u = .{ .buf = b_ru_c }, .signs = signs } else null;
                    const cb = q.commandBuffer();
                    const e = cb.compute(.concurrent);
                    w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_ar_r }, sources, 1, rows, false);
                    e.barrier();
                    lw8.encodeLoopGates(&lp, e, &items_r, rows, m_stride);
                    e.barrier();
                    ref_gnr.encodeNormRouter(e, .{ .buf = b_gat_r }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_r }, .{ .buf = b_ids_r }, .{ .buf = b_wt_r }, rot_r, rows);
                    e.barrier();
                    w10.encodeGatedMlpArGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_msg }, .{ .buf = b_ar_c }, sources, rows, m_stride);
                    e.barrier();
                    w10.encodeGatedLoopNormRouter(&lp, e, .{ .buf = b_ar_c }, .{ .buf = b_msg }, .{ .buf = b_down }, .{ .buf = b_fgt }, .{ .buf = b_gn }, .{ .buf = b_gat_c }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_c }, .{ .buf = b_scores }, .{ .buf = b_ids_c }, .{ .buf = b_wt_c }, rot_c, rows, m_stride);
                    e.end();
                    _ = try submit(cb);
                    mergeDiff(&diff, try checkU32Eq(b_ar_r, b_ar_c, rows * H, "gnr_w10.mlp_ar", true));
                    mergeDiff(&diff, try checkU32Eq(b_gat_r, b_gat_c, rows * H, "gnr_w10.mlp_gated", true));
                    if (!with_rot) mergeDiff(&diff, try checkU16Eq(b_norm_r, b_norm_c, rows * H, "gnr_w10.mlp_normed", true));
                    mergeDiff(&diff, try checkU32Eq(b_ids_r, b_ids_c, rows * TOPK, "gnr_w10.ids", false));
                    mergeDiff(&diff, try checkU32Eq(b_wt_r, b_wt_c, rows * TOPK, "gnr_w10.weights", true));
                    if (with_rot) {
                        mergeDiff(&diff, try checkU16Eq(b_rg_r, b_rg_c, rows * H, "gnr_w10.rot_g", false));
                        mergeDiff(&diff, try checkU16Eq(b_ru_r, b_ru_c, rows * H, "gnr_w10.rot_u", false));
                    }
                }
            }
        }
        const rot_b: gnr_w10.RotInputs = .{ .su_g = .{ .buf = b_sug }, .su_u = .{ .buf = b_suu }, .rot_g = .{ .buf = b_rg_c }, .rot_u = .{ .buf = b_ru_c }, .signs = false };
        const zl = loop.zetaRef(&lp);
        const zeta_ref: gnr_w10.Ref = .{ .buf = zl.buf, .off = zl.off };
        // Standalone loop_gates+norm_router (norot & rot) vs w10.encodeGatedLoopNormRouter.
        const t_lnr_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                lw8.encodeLoopGates(&lp, e, &items_r, rows, m_stride);
                e.barrier();
                ref_gnr.encodeNormRouter(e, .{ .buf = b_gat_r }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_r }, .{ .buf = b_ids_r }, .{ .buf = b_wt_r }, null, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_lnr_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w10.encodeGatedLoopNormRouter(&lp, e, .{ .buf = b_ar_c }, .{ .buf = b_msg }, .{ .buf = b_down }, .{ .buf = b_fgt }, .{ .buf = b_gn }, .{ .buf = b_gat_c }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_c }, .{ .buf = b_scores }, .{ .buf = b_ids_c }, .{ .buf = b_wt_c }, null, rows, m_stride);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_lrt_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                lw8.encodeLoopGates(&lp, e, &items_r, rows, m_stride);
                e.barrier();
                ref_gnr.encodeNormRouter(e, .{ .buf = b_gat_r }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_r }, .{ .buf = b_ids_r }, .{ .buf = b_wt_r }, rot_b, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_lrt_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w10.encodeGatedLoopNormRouter(&lp, e, .{ .buf = b_ar_c }, .{ .buf = b_msg }, .{ .buf = b_down }, .{ .buf = b_fgt }, .{ .buf = b_gn }, .{ .buf = b_gat_c }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_c }, .{ .buf = b_scores }, .{ .buf = b_ids_c }, .{ .buf = b_wt_c }, rot_b, rows, m_stride);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        // 2) Full 36-visit gated residual + gate_norm + router (norot & rot)
        const t_fnr_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_ar_r }, 5, 1, rows, false);
                e.barrier();
                lw8.encodeLoopGates(&lp, e, &items_r, rows, m_stride);
                e.barrier();
                ref_gnr.encodeNormRouter(e, .{ .buf = b_gat_r }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_r }, .{ .buf = b_ids_r }, .{ .buf = b_wt_r }, null, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_fnr_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w10.encodeGatedMlpArGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_msg }, .{ .buf = b_ar_c }, 5, rows, m_stride);
                e.barrier();
                w10.encodeGatedLoopNormRouter(&lp, e, .{ .buf = b_ar_c }, .{ .buf = b_msg }, .{ .buf = b_down }, .{ .buf = b_fgt }, .{ .buf = b_gn }, .{ .buf = b_gat_c }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_c }, .{ .buf = b_scores }, .{ .buf = b_ids_c }, .{ .buf = b_wt_c }, null, rows, m_stride);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_frt_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_ar_r }, 5, 1, rows, false);
                e.barrier();
                lw8.encodeLoopGates(&lp, e, &items_r, rows, m_stride);
                e.barrier();
                ref_gnr.encodeNormRouter(e, .{ .buf = b_gat_r }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_r }, .{ .buf = b_ids_r }, .{ .buf = b_wt_r }, rot_b, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_frt_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w10.encodeGatedMlpArGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part }, .{ .buf = b_q }, .{ .buf = b_msg }, .{ .buf = b_ar_c }, 5, rows, m_stride);
                e.barrier();
                w10.encodeGatedLoopNormRouter(&lp, e, .{ .buf = b_ar_c }, .{ .buf = b_msg }, .{ .buf = b_down }, .{ .buf = b_fgt }, .{ .buf = b_gn }, .{ .buf = b_gat_c }, .{ .buf = b_nw }, .{ .buf = b_rw }, .{ .buf = b_rb }, .{ .buf = b_norm_c }, .{ .buf = b_scores }, .{ .buf = b_ids_c }, .{ .buf = b_wt_c }, rot_b, rows, m_stride);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        _ = zeta_ref;
        tbl[ri] = .{ t_lnr_r, t_lnr_c, t_lrt_r, t_lrt_c, t_fnr_r, t_fnr_c, t_frt_r, t_frt_c };
    }
    std.debug.print("\n=== LEVER 2: TF_INK_GNR_GATED_W10 (max_abs={d:.1}, max_ulp={d}, M3U) ===\n", .{ diff.max_abs, diff.max_ulp });
    std.debug.print("rows | loop+gnr_norot(us)   | loop+gnr_rot(us)     | full_36v_norot(us)   | full_36v_rot(us)\n", .{});
    for (rows_list, 0..) |rows, ri| {
        const r = tbl[ri];
        std.debug.print("{d:4} | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x)\n", .{
            rows, r[0], r[1], r[0] / r[1], r[2], r[3], r[2] / r[3], r[4], r[5], r[4] / r[5], r[6], r[7], r[6] / r[7],
        });
    }
}

test {
    _ = @import("decode_wave10_gpu_prep_test.zig");
    _ = @import("decode_wave10_gpu_tree_test.zig");
}
