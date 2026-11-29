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

test "decode wave 10 gpu: lever 3 prep_w10 0-ULP parity and M3U microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    var g = try glue.Pipelines.loadWith(dev, .{ .fuse_ungated_norm = true });
    defer g.deinit();
    var gw = try glue_wide.Wide.load(dev);
    defer gw.deinit();
    var w9 = try aux_w9.Pipelines.load(dev);
    defer w9.deinit();
    var lp = try loop.Pipelines.loadForOneTg(dev, 64, true, false);
    defer lp.deinit();
    var lw8 = try loop_w8.Pipelines.load(dev);
    defer lw8.deinit();
    var pw10 = try prep_w10.Pipelines.load(dev);
    defer pw10.deinit();

    const max_r: usize = 64;
    const b_blocks = try dev.buffer(max_r * 4 * H * 2, shared);
    defer b_blocks.deinit();
    const b_part_f = try dev.buffer(max_r * H * 4, shared);
    defer b_part_f.deinit();
    const b_part_b = try dev.buffer(max_r * H * 2, shared);
    defer b_part_b.deinit();
    const b_q3 = try dev.buffer(3 * H * 4, shared);
    defer b_q3.deinit();
    const b_nw0 = try dev.buffer(H * 2, shared);
    defer b_nw0.deinit();
    const b_nw1 = try dev.buffer(H * 2, shared);
    defer b_nw1.deinit();
    const b_nw2 = try dev.buffer(H * 2, shared);
    defer b_nw2.deinit();
    const b_ar_r = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_ar_r.deinit();
    const b_ar_c = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_ar_c.deinit();
    const b_o0_r = try dev.buffer(max_r * H * 2, shared);
    defer b_o0_r.deinit();
    const b_o1_r = try dev.buffer(max_r * H * 2, shared);
    defer b_o1_r.deinit();
    const b_o2_r = try dev.buffer(max_r * H * 2, shared);
    defer b_o2_r.deinit();
    const b_o0_c = try dev.buffer(max_r * H * 2, shared);
    defer b_o0_c.deinit();
    const b_o1_c = try dev.buffer(max_r * H * 2, shared);
    defer b_o1_c.deinit();
    const b_o2_c = try dev.buffer(max_r * H * 2, shared);
    defer b_o2_c.deinit();
    const m_stride: u32 = 4 * H;
    const b_msg = try dev.buffer(max_r * m_stride * 4, shared);
    defer b_msg.deinit();
    const b_down = try dev.buffer(3 * RANK * 2 * H * 2, shared);
    defer b_down.deinit();
    const b_fgt = try dev.buffer(3 * H * RANK * 2, shared);
    defer b_fgt.deinit();
    const b_gn = try dev.buffer(3 * H * RANK * 2, shared);
    defer b_gn.deinit();
    const b_gat_r = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_gat_r.deinit();
    const b_gat_c = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_gat_c.deinit();

    fillBf16(b_blocks, max_r * 4 * H, 1.0);
    fillF32(b_part_f, max_r * H, 1.0);
    fillBf16(b_part_b, max_r * H, 1.0);
    fillF32(b_q3, 3 * H, 0.5);
    fillBf16(b_nw0, H, 1.0);
    fillBf16(b_nw1, H, 1.0);
    fillBf16(b_nw2, H, 1.0);
    fillF32(b_msg, max_r * m_stride, 0.75);
    fillBf16(b_down, 3 * RANK * 2 * H, 0.15);
    fillBf16(b_fgt, 3 * H * RANK, 0.15);
    fillBf16(b_gn, 3 * H * RANK, 0.15);

    const nws = [3]prep_w10.Ref{ .{ .buf = b_nw0 }, .{ .buf = b_nw1 }, .{ .buf = b_nw2 } };
    const outs_r = [3]prep_w10.Ref{ .{ .buf = b_o0_r }, .{ .buf = b_o1_r }, .{ .buf = b_o2_r } };
    const outs_c = [3]prep_w10.Ref{ .{ .buf = b_o0_c }, .{ .buf = b_o1_c }, .{ .buf = b_o2_c } };
    // Warmup GPU clocks.
    {
        const cb = q.commandBuffer();
        const e = cb.compute(.concurrent);
        for (0..16) |_| {
            pw10.encodeArBf16Norm(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, nws, outs_c, 5, 3, 16);
            e.barrier();
        }
        e.end();
        _ = try submit(cb);
    }

    var diff: Diff = .{};
    const iters: usize = 32;
    const rows_list = [_]u32{ 1, 2, 4, 7, 8, 16, 32, 56 };
    var tbl: [rows_list.len][14]f64 = undefined;
    for (rows_list, 0..) |rows, ri| {
        for ([_]u32{ 2, 5 }) |sources| {
            for ([_]u32{ 1, 3 }) |nq| {
                for ([_]bool{ false, true }) |bf16| {
                    const part_buf = if (bf16) b_part_b else b_part_f;
                    const cb = q.commandBuffer();
                    const e = cb.compute(.concurrent);
                    glue_wide.arRows(&gw, e, .{ .buf = b_blocks }, .{ .buf = part_buf }, .{ .buf = b_q3 }, .{ .buf = b_ar_r }, sources, nq, rows, bf16);
                    e.barrier();
                    pw10.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = part_buf }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, sources, nq, rows, bf16);
                    e.end();
                    _ = try submit(cb);
                    mergeDiff(&diff, try checkU32Eq(b_ar_r, b_ar_c, nq * rows * H, "prep_w10.arMix", true));
                }
                {
                    const cb = q.commandBuffer();
                    const e = cb.compute(.concurrent);
                    glue.arBf16NormReg(&g, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .{ .buf = b_nw0 }, .{ .buf = b_nw1 }, .{ .buf = b_nw2 } }, .{ .{ .buf = b_o0_r }, .{ .buf = b_o1_r }, .{ .buf = b_o2_r } }, sources, nq, rows);
                    e.barrier();
                    pw10.encodeArBf16Norm(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, nws, outs_c, sources, nq, rows);
                    e.end();
                    _ = try submit(cb);
                    for (0..nq) |qi| mergeDiff(&diff, try checkU16Eq(outs_r[qi].buf, outs_c[qi].buf, rows * H, "prep_w10.arBf16Norm", true));
                }
                {
                    var items_r: [3]loop_w8.RoleItem = undefined;
                    var items_c: [3]loop_w8.RoleItem = undefined;
                    for (0..3) |role| {
                        const sr = if (nq == 1) 0 else role;
                        items_r[role] = .{ .h = .{ .buf = b_ar_r, .off = sr * rows * H * 4 }, .m = .{ .buf = b_msg, .off = role * H * 4 }, .down = .{ .buf = b_down, .off = role * RANK * 2 * H * 2 }, .forget = .{ .buf = b_fgt, .off = role * H * RANK * 2 }, .gain = .{ .buf = b_gn, .off = role * H * RANK * 2 }, .gated = .{ .buf = b_gat_r, .off = role * rows * H * 4 }, .norm_w = .{ .buf = nws[role].buf }, .out = .{ .buf = outs_r[role].buf } };
                        items_c[role] = items_r[role];
                        items_c[role].h = .{ .buf = b_ar_c, .off = sr * rows * H * 4 };
                        items_c[role].gated = .{ .buf = b_gat_c, .off = role * rows * H * 4 };
                        items_c[role].out = .{ .buf = outs_c[role].buf };
                    }
                    const cb = q.commandBuffer();
                    const e = cb.compute(.concurrent);
                    glue_wide.arRows(&gw, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_r }, sources, nq, rows, true);
                    e.barrier();
                    lw8.encodeLoopRoles(&lp, e, &items_r, rows, m_stride);
                    e.barrier();
                    pw10.encodeArMixGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, .{ .buf = b_msg, .off = 0 }, .{ .buf = b_msg, .off = H * 4 }, .{ .buf = b_msg, .off = 2 * H * 4 }, sources, nq, rows, m_stride);
                    e.barrier();
                    lw8.encodeLoopAfterGates(&lp, e, &items_c, rows, m_stride);
                    e.end();
                    _ = try submit(cb);
                    mergeDiff(&diff, try checkU32Eq(b_ar_r, b_ar_c, nq * rows * H, "prep_w10.gated.ar", true));
                    mergeDiff(&diff, try checkU32Eq(b_gat_r, b_gat_c, 3 * rows * H, "prep_w10.gated.out", true));
                    for (0..3) |role| mergeDiff(&diff, try checkU16Eq(outs_r[role].buf, outs_c[role].buf, rows * H, "prep_w10.gated.norm", true));
                }
            }
        }
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            glue.normBf16(&g, e, .{ .buf = b_part_b }, .{ .buf = b_nw0 }, .{ .buf = b_o0_r }, rows);
            e.barrier();
            pw10.encodeNormBf16(e, .{ .buf = b_part_b }, .{ .buf = b_nw0 }, .{ .buf = b_o0_c }, rows);
            e.end();
            _ = try submit(cb);
            mergeDiff(&diff, try checkU16Eq(b_o0_r, b_o0_c, rows * H, "prep_w10.normBf16", true));
        }

        const t_q1_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_r }, 5, 1, rows, true);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_q1_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                pw10.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 1, rows, true);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_q3_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                if (aux_w9.Pipelines.canArMix(rows, 3)) w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_r }, 5, 3, rows, true) else glue_wide.arRows(&gw, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_r }, 5, 3, rows, true);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_q3_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                pw10.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 3, rows, true);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_u1_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                glue.arBf16NormReg(&g, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .{ .buf = b_nw0 }, .{ .buf = b_nw1 }, .{ .buf = b_nw2 } }, .{ .{ .buf = b_o0_r }, .{ .buf = b_o1_r }, .{ .buf = b_o2_r } }, 5, 1, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_u1_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                pw10.encodeArBf16Norm(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, nws, outs_c, 5, 1, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_u3_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                glue.arBf16NormReg(&g, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .{ .buf = b_nw0 }, .{ .buf = b_nw1 }, .{ .buf = b_nw2 } }, .{ .{ .buf = b_o0_r }, .{ .buf = b_o1_r }, .{ .buf = b_o2_r } }, 5, 3, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_u3_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                pw10.encodeArBf16Norm(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, nws, outs_c, 5, 3, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_l0_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                glue.normBf16(&g, e, .{ .buf = b_part_b }, .{ .buf = b_nw0 }, .{ .buf = b_o0_r }, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_l0_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                pw10.encodeNormBf16(e, .{ .buf = b_part_b }, .{ .buf = b_nw0 }, .{ .buf = b_o0_c }, rows);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        var items1: [3]loop_w8.RoleItem = undefined;
        var items3: [3]loop_w8.RoleItem = undefined;
        for (0..3) |role| {
            items1[role] = .{ .h = .{ .buf = b_ar_c, .off = 0 }, .m = .{ .buf = b_msg, .off = role * H * 4 }, .down = .{ .buf = b_down, .off = role * RANK * 2 * H * 2 }, .forget = .{ .buf = b_fgt, .off = role * H * RANK * 2 }, .gain = .{ .buf = b_gn, .off = role * H * RANK * 2 }, .gated = .{ .buf = b_gat_c, .off = role * rows * H * 4 }, .norm_w = .{ .buf = nws[role].buf }, .out = .{ .buf = outs_c[role].buf } };
            items3[role] = items1[role];
            items3[role].h = .{ .buf = b_ar_c, .off = role * rows * H * 4 };
        }
        const t_g1_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 1, rows, true);
                e.barrier();
                lw8.encodeLoopRoles(&lp, e, &items1, rows, m_stride);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_g1_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                if (rows <= 8) {
                    pw10.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 1, rows, true);
                    e.barrier();
                    lw8.encodeLoopRoles(&lp, e, &items1, rows, m_stride);
                } else {
                    pw10.encodeArMixGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, .{ .buf = b_msg, .off = 0 }, .{ .buf = b_msg, .off = H * 4 }, .{ .buf = b_msg, .off = 2 * H * 4 }, 5, 1, rows, m_stride);
                    e.barrier();
                    lw8.encodeLoopAfterGates(&lp, e, &items1, rows, m_stride);
                }
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_g3_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                if (aux_w9.Pipelines.canArMix(rows, 3)) w9.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 3, rows, true) else glue_wide.arRows(&gw, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 3, rows, true);
                e.barrier();
                lw8.encodeLoopRoles(&lp, e, &items3, rows, m_stride);
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_g3_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.concurrent);
            for (0..iters) |_| {
                if (rows <= 8) {
                    pw10.encodeArMix(e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, 5, 3, rows, true);
                    e.barrier();
                    lw8.encodeLoopRoles(&lp, e, &items3, rows, m_stride);
                } else {
                    pw10.encodeArMixGates(&lp, e, .{ .buf = b_blocks }, .{ .buf = b_part_b }, .{ .buf = b_q3 }, .{ .buf = b_ar_c }, .{ .buf = b_msg, .off = 0 }, .{ .buf = b_msg, .off = H * 4 }, .{ .buf = b_msg, .off = 2 * H * 4 }, 5, 3, rows, m_stride);
                    e.barrier();
                    lw8.encodeLoopAfterGates(&lp, e, &items3, rows, m_stride);
                }
                e.barrier();
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        tbl[ri] = .{ t_q1_r, t_q1_c, t_q3_r, t_q3_c, t_u1_r, t_u1_c, t_u3_r, t_u3_c, t_l0_r, t_l0_c, t_g1_r, t_g1_c, t_g3_r, t_g3_c };
    }
    std.debug.print("\n=== LEVER 3: TF_INK_PREP_W10 (max_abs={d:.1}, max_ulp={d}, M3U) ===\n", .{ diff.max_abs, diff.max_ulp });
    std.debug.print("rows | ar_q1(us)            | ar_q3(us)            | ungt_q1(us)          | ungt_q3(us)          | l0_norm(us)          | gated_q1(us)         | gated_q3(us)\n", .{});
    for (rows_list, 0..) |rows, ri| {
        const r = tbl[ri];
        std.debug.print("{d:4} | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x) | {d:5.1}->{d:5.1} ({d:4.2}x)\n", .{
            rows,
            r[0],
            r[1],
            r[0] / r[1],
            r[2],
            r[3],
            r[2] / r[3],
            r[4],
            r[5],
            r[4] / r[5],
            r[6],
            r[7],
            r[6] / r[7],
            r[8],
            r[9],
            r[8] / r[9],
            r[10],
            r[11],
            r[10] / r[11],
            r[12],
            r[13],
            r[12] / r[13],
        });
    }
}
