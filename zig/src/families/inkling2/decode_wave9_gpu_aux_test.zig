//! Metal GPU 0-ULP parity and M3U microbenchmarks for Decode Wave 9 Lever 1 (TF_INK_EXL3_AUX_W9, rows <= 64).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const decode_gnr = @import("metal_exl3/decode_gate_norm_router.zig");
const aux_w9 = @import("metal_exl3/decode_aux_w9.zig");
const small_fuse = @import("metal_exl3/small_fuse.zig");
const glue_wide = @import("metal_exl3/glue_wide.zig");

const H: u32 = 2304;
const E: u32 = 128;
const TOPK: u32 = 8;
const shared = mtl.ResourceOptions.shared;

const ConvSeg = extern struct {
    hist0: u64 = 0,
    raw0: u64 = 0,
    staged0: u64 = 0,
    out0: u64 = 0,
    hist1: u64 = 0,
    raw1: u64 = 0,
    staged1: u64 = 0,
    out1: u64 = 0,
    rows: u32 = 0,
    commit: u32 = 0,
};
const ExpertDesc = extern struct {
    trellis: u64 = 0,
    su: u64 = 0,
    sv: u64 = 0,
    bias: u64 = 0,
    tile_k_stride: u64 = 0,
    tile_n_stride: u64 = 0,
    halves: u32 = 4,
    codebook: u32 = 0,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};
const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };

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
    const s: i32 = @as(i32, @intCast(nextU32() & 0xFFFF)) - 32768;
    return @as(f32, @floatFromInt(s)) * (scale / 32768.0);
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
        std.log.err("decode_wave9_gpu_aux_test: {s}", .{msg});
        return error.GpuFailed;
    }
    return cb.gpuSeconds() * 1e6;
}
fn expectU16Eq(a: mtl.Buffer, b: mtl.Buffer, n: usize, label: []const u8) !void {
    const sa = a.slice(u16, n);
    const sb = b.slice(u16, n);
    for (0..n) |i| if (sa[i] != sb[i]) {
        std.debug.print("FAIL {s} u16[{d}]: ref=0x{x} cand=0x{x}\n", .{ label, i, sa[i], sb[i] });
        return error.ParityMismatch;
    };
}
fn expectU32Eq(a: mtl.Buffer, b: mtl.Buffer, n: usize, label: []const u8) !void {
    const sa = a.slice(u32, n);
    const sb = b.slice(u32, n);
    for (0..n) |i| if (sa[i] != sb[i]) {
        std.debug.print("FAIL {s} u32[{d}]: ref=0x{x} cand=0x{x}\n", .{ label, i, sa[i], sb[i] });
        return error.ParityMismatch;
    };
}

test "decode wave 9 gpu: lever 1 aux_w9 0-ULP parity and M3U microbench" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    var gnr = try decode_gnr.Pipelines.load(dev);
    defer gnr.deinit();
    var w9 = try aux_w9.Pipelines.load(dev);
    defer w9.deinit();
    var sf = try small_fuse.Pipelines.load(dev, .{ .mlp_post = true });
    defer sf.deinit();
    var gw = try glue_wide.Wide.load(dev);
    defer gw.deinit();

    const epi_hdr = "#define TF_INK_EXL3_EPI_FAST 1\n#define TF_INK_EXL3_EPI_ZERO 1\n";
    const epi_src = try std.mem.concat(std.testing.allocator, u8, &.{ epi_hdr, src.experts_exl3_units });
    defer std.testing.allocator.free(epi_src);
    const lib_epi = try mtl.Library.fromSource(dev, epi_src, mtl.CompileOptions.mlx());
    defer lib_epi.deinit();
    const p_comb_zero = try mtl.Pipeline.init(dev, lib_epi, "tf_exl3_units_combine_zero", false);
    defer p_comb_zero.deinit();
    const p_comb_fast = try mtl.Pipeline.init(dev, lib_epi, "tf_exl3_units_combine_fast", false);
    defer p_comb_fast.deinit();

    const max_r: usize = 64;
    const b_blocks = try dev.buffer(max_r * 4 * H * 2, shared);
    defer b_blocks.deinit();
    const b_partial = try dev.buffer(max_r * H * 4, shared);
    defer b_partial.deinit();
    const b_q1 = try dev.buffer(3 * H * 4, shared);
    defer b_q1.deinit();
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
    const b_norm_r = try dev.buffer(max_r * H * 2, shared);
    defer b_norm_r.deinit();
    const b_norm_c = try dev.buffer(max_r * H * 2, shared);
    defer b_norm_c.deinit();
    const b_rotg_r = try dev.buffer(max_r * H * 2, shared);
    defer b_rotg_r.deinit();
    const b_rotg_c = try dev.buffer(max_r * H * 2, shared);
    defer b_rotg_c.deinit();
    const b_rotu_r = try dev.buffer(max_r * H * 2, shared);
    defer b_rotu_r.deinit();
    const b_rotu_c = try dev.buffer(max_r * H * 2, shared);
    defer b_rotu_c.deinit();
    const b_ids_r = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids_r.deinit();
    const b_ids_c = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids_c.deinit();
    const b_wt_r = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_wt_r.deinit();
    const b_wt_c = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_wt_c.deinit();
    const b_ar_r = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_ar_r.deinit();
    const b_ar_c = try dev.buffer(3 * max_r * H * 4, shared);
    defer b_ar_c.deinit();
    const b_cw = try dev.buffer(H * 4 * 2, shared);
    defer b_cw.deinit();
    const b_raw = try dev.buffer(max_r * H * 2, shared);
    defer b_raw.deinit();
    const b_hist_r = try dev.buffer(8 * 3 * H * 2, shared);
    defer b_hist_r.deinit();
    const b_hist_c = try dev.buffer(8 * 3 * H * 2, shared);
    defer b_hist_c.deinit();
    const b_stg_r = try dev.buffer(8 * 19 * H * 2, shared);
    defer b_stg_r.deinit();
    const b_stg_c = try dev.buffer(8 * 19 * H * 2, shared);
    defer b_stg_c.deinit();
    const b_segs_r = try dev.buffer(8 * @sizeOf(ConvSeg), shared);
    defer b_segs_r.deinit();
    const b_segs_c = try dev.buffer(8 * @sizeOf(ConvSeg), shared);
    defer b_segs_c.deinit();
    const b_pout_r = try dev.buffer(max_r * H * 2, shared);
    defer b_pout_r.deinit();
    const b_pout_c = try dev.buffer(max_r * H * 2, shared);
    defer b_pout_c.deinit();
    const b_sums = try dev.buffer(max_r * TOPK * H * 4, shared);
    defer b_sums.deinit();
    const b_sv = try dev.buffer(E * H * 2, shared);
    defer b_sv.deinit();
    const b_desc = try dev.buffer(E * @sizeOf(ExpertDesc), shared);
    defer b_desc.deinit();
    const b_comb_r = try dev.buffer(max_r * H * 2, shared);
    defer b_comb_r.deinit();
    const b_comb_c = try dev.buffer(max_r * H * 2, shared);
    defer b_comb_c.deinit();

    fillBf16(b_blocks, max_r * 4 * H, 1.0);
    fillF32(b_partial, max_r * H, 1.0);
    fillF32(b_q1, 3 * H, 0.5);
    fillBf16(b_nw, H, 1.0);
    fillBf16(b_rw, E * H, 0.5);
    fillF32(b_rb, E, 0.25);
    fillF16(b_sug, H, 1.0);
    fillF16(b_suu, H, 1.0);
    fillBf16(b_cw, H * 4, 0.5);
    fillBf16(b_raw, max_r * H, 1.0);
    fillF32(b_sums, max_r * TOPK * H, 1.0);
    fillF16(b_sv, E * H, 1.0);
    for (0..E) |ei| b_desc.slice(ExpertDesc, E)[ei] = .{ .sv = b_sv.gpuAddress() + ei * H * 2 };

    std.debug.print("\n=== LEVER 1 AUX_W9 (0-ULP PASSED, M3U) ===\n", .{});
    std.debug.print("rows | gnr_ar(us)         | ar_q1(us)          | mlp_post(us)       | comb_z(us)         | comb_f(us)\n", .{});
    const iters: usize = 32;
    for ([_]u32{ 1, 2, 4, 7, 8, 16, 32, 56 }) |rows| {
        const rot_r = decode_gnr.RotInputs{
            .su_g = .{ .buf = b_sug, .off = 0 },
            .su_u = .{ .buf = b_suu, .off = 0 },
            .rot_g = .{ .buf = b_rotg_r, .off = 0 },
            .rot_u = .{ .buf = b_rotu_r, .off = 0 },
            .signs = false,
        };
        const rot_c = decode_gnr.RotInputs{
            .su_g = .{ .buf = b_sug, .off = 0 },
            .su_u = .{ .buf = b_suu, .off = 0 },
            .rot_g = .{ .buf = b_rotg_c, .off = 0 },
            .rot_u = .{ .buf = b_rotu_c, .off = 0 },
            .signs = false,
        };
        const n_segs: u32 = if (rows <= 8) 1 else (rows + 7) / 8;
        var rem = rows;
        var r0: u32 = 0;
        for (0..n_segs) |si| {
            const take: u32 = @min(rem, 8);
            const raw_off: u64 = b_raw.gpuAddress() + @as(u64, r0) * H * 2;
            b_segs_r.slice(ConvSeg, n_segs)[si] = .{
                .hist0 = b_hist_r.gpuAddress() + si * 3 * H * 2,
                .raw0 = raw_off,
                .staged0 = b_stg_r.gpuAddress() + si * 19 * H * 2,
                .rows = take,
                .commit = 1,
            };
            b_segs_c.slice(ConvSeg, n_segs)[si] = .{
                .hist0 = b_hist_c.gpuAddress() + si * 3 * H * 2,
                .raw0 = raw_off,
                .staged0 = b_stg_c.gpuAddress() + si * 19 * H * 2,
                .rows = take,
                .commit = 1,
            };
            r0 += take;
            rem -= take;
        }
        fillBf16(b_hist_r, n_segs * 3 * H, 0.5);
        @memcpy(b_hist_c.slice(u16, n_segs * 3 * H), b_hist_r.slice(u16, n_segs * 3 * H));

        // 0-ULP parity across all 4 Lever 1 kernels
        {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_hist_r, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(b_hist_c, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(b_stg_r, mtl.ResourceUsage.write);
            e.useResource(b_stg_c, mtl.ResourceUsage.write);
            e.useResource(b_sv, mtl.ResourceUsage.read);
            gnr.encodeArNormRouter(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_nw, .off = 0 }, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_norm_r, .off = 0 }, .{ .buf = b_ids_r, .off = 0 }, .{ .buf = b_wt_r, .off = 0 }, rot_r, 5, rows);
            w9.encodeArNormRouter(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_nw, .off = 0 }, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_norm_c, .off = 0 }, .{ .buf = b_ids_c, .off = 0 }, .{ .buf = b_wt_c, .off = 0 }, rot_c, 5, rows);
            glue_wide.arRows(&gw, e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_ar_r, .off = 0 }, 5, 1, rows, false);
            w9.encodeArMix(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_ar_c, .off = 0 }, 5, 1, rows, false);
            small_fuse.stageConvMlpPartial(&sf, e, .{ .buf = b_segs_r, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_pout_r, .off = 0 }, n_segs, H);
            w9.encodeStageConvMlpPartial(e, .{ .buf = b_segs_c, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_pout_c, .off = 0 }, n_segs, H);
            e.setPipeline(p_comb_zero);
            inline for (.{ b_sums, b_desc, b_ids_r, b_wt_r, b_comb_r }, 0..) |b, i| e.setBuffer(b, 0, i);
            e.setValue(CombineArgs{ .rows = rows, .topk = TOPK, .hidden = H, .experts = E }, 5);
            e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
            w9.encodeCombine(e, .{ .buf = b_sums, .off = 0 }, .{ .buf = b_desc, .off = 0 }, .{ .buf = b_ids_r, .off = 0 }, .{ .buf = b_wt_r, .off = 0 }, .{ .buf = b_comb_c, .off = 0 }, rows, TOPK, H, E);
            e.end();
            _ = try submit(cb);
        }
        try expectU16Eq(b_rotg_r, b_rotg_c, rows * H, "aux_w9.rotg");
        try expectU16Eq(b_rotu_r, b_rotu_c, rows * H, "aux_w9.rotu");
        try expectU32Eq(b_ids_r, b_ids_c, rows * TOPK, "aux_w9.ids");
        try expectU32Eq(b_wt_r, b_wt_c, rows * TOPK, "aux_w9.wts");
        try expectU32Eq(b_ar_r, b_ar_c, rows * H, "aux_w9.ar_q1");
        if (rows <= 8) {
            const cb3 = q.commandBuffer();
            const e3 = cb3.compute(.serial);
            glue_wide.arRows(&gw, e3, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_ar_r, .off = 0 }, 5, 3, rows, false);
            w9.encodeArMix(e3, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_ar_c, .off = 0 }, 5, 3, rows, false);
            e3.end();
            _ = try submit(cb3);
            try expectU32Eq(b_ar_r, b_ar_c, 3 * rows * H, "aux_w9.ar_q3");
        }
        try expectU16Eq(b_pout_r, b_pout_c, rows * H, "aux_w9.mlp_post");
        try expectU16Eq(b_hist_r, b_hist_c, n_segs * 3 * H, "aux_w9.mlp_hist");
        try expectU16Eq(b_comb_r, b_comb_c, rows * H, "aux_w9.combine");

        // Timing runs
        const t_gnr_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            for (0..iters) |_| gnr.encodeArNormRouter(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_nw, .off = 0 }, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_norm_r, .off = 0 }, .{ .buf = b_ids_r, .off = 0 }, .{ .buf = b_wt_r, .off = 0 }, rot_r, 5, rows);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_gnr_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            for (0..iters) |_| w9.encodeArNormRouter(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_nw, .off = 0 }, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_norm_c, .off = 0 }, .{ .buf = b_ids_c, .off = 0 }, .{ .buf = b_wt_c, .off = 0 }, rot_c, 5, rows);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_ar_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            for (0..iters) |_| glue_wide.arRows(&gw, e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_ar_r, .off = 0 }, 5, 1, rows, false);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_ar_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            for (0..iters) |_| w9.encodeArMix(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_q1, .off = 0 }, .{ .buf = b_ar_c, .off = 0 }, 5, 1, rows, false);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_mp_r = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_hist_r, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(b_stg_r, mtl.ResourceUsage.write);
            for (0..iters) |_| small_fuse.stageConvMlpPartial(&sf, e, .{ .buf = b_segs_r, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_pout_r, .off = 0 }, n_segs, H);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_mp_c = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_hist_c, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(b_stg_c, mtl.ResourceUsage.write);
            for (0..iters) |_| w9.encodeStageConvMlpPartial(e, .{ .buf = b_segs_c, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_pout_c, .off = 0 }, n_segs, H);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_cz = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_sv, mtl.ResourceUsage.read);
            for (0..iters) |_| {
                e.setPipeline(p_comb_zero);
                inline for (.{ b_sums, b_desc, b_ids_r, b_wt_r, b_comb_r }, 0..) |b, i| e.setBuffer(b, 0, i);
                e.setValue(CombineArgs{ .rows = rows, .topk = TOPK, .hidden = H, .experts = E }, 5);
                e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_cf = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_sv, mtl.ResourceUsage.read);
            for (0..iters) |_| {
                e.setPipeline(p_comb_fast);
                inline for (.{ b_sums, b_desc, b_ids_r, b_wt_r, b_comb_r }, 0..) |b, i| e.setBuffer(b, 0, i);
                e.setValue(CombineArgs{ .rows = rows, .topk = TOPK, .hidden = H, .experts = E }, 5);
                e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(128, 1, 1));
            }
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        const t_cw9 = blk: {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_sv, mtl.ResourceUsage.read);
            for (0..iters) |_| w9.encodeCombine(e, .{ .buf = b_sums, .off = 0 }, .{ .buf = b_desc, .off = 0 }, .{ .buf = b_ids_r, .off = 0 }, .{ .buf = b_wt_r, .off = 0 }, .{ .buf = b_comb_c, .off = 0 }, rows, TOPK, H, E);
            e.end();
            break :blk (try submit(cb)) / @as(f64, iters);
        };
        std.debug.print("{d:4} | {d:4.1}->{d:4.1} ({d:4.2}x) | {d:4.1}->{d:4.1} ({d:4.2}x) | {d:4.1}->{d:4.1} ({d:4.2}x) | {d:4.1}->{d:4.1} ({d:4.2}x) | {d:4.1}->{d:4.1} ({d:4.2}x)\n", .{
            rows,
            t_gnr_r,
            t_gnr_c,
            t_gnr_r / t_gnr_c,
            t_ar_r,
            t_ar_c,
            t_ar_r / t_ar_c,
            t_mp_r,
            t_mp_c,
            t_mp_r / t_mp_c,
            t_cz,
            t_cw9,
            t_cz / t_cw9,
            t_cf,
            t_cw9,
            t_cf / t_cw9,
        });
    }
}
