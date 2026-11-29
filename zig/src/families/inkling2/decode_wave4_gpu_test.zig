//! Live Metal GPU 0-ULP bit-exact parity tests for Decode Wave 4 Levers 1-4 against shipped control kernels.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const sources = @import("kernel_sources");
const glue = @import("metal_exl3/glue.zig");
const experts = @import("metal_exl3/experts.zig");
const small_fuse = @import("metal_exl3/small_fuse.zig");
const ap = @import("metal_exl3/attention_plan.zig");
const gnr = @import("metal_exl3/decode_gate_norm_router.zig");
const exl3_w4 = @import("metal_exl3/experts_exl3_decode_w4.zig");
const gqa3_v2 = @import("metal_exl3/attention_gqa3_v2.zig");
const t = std.testing;
const shared = mtl.ResourceOptions.shared;
const H: u32 = 2304;
const E: u32 = 128;
const TOPK: u32 = 8;
const D: u32 = 128;
const HEADS: u32 = 24;
const KV_HEADS: u32 = 8;
const EXTENT: u32 = 1024;
const REL: u32 = 16;
const units_meta_words: usize = 144;
const Exl3RotArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32 = 0,
    codebook: u32 = 0,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    output_f32: u32 = 0,
    input_ids: u32 = 0,
    output_ids: u32 = 0,
    routed: u32 = 0,
    expert_id: u32 = 0,
    repeat: u32 = 1,
    indexed: u32 = 0,
    experts: u32 = 0,
    x_stride: u64 = H,
    y_stride: u64 = H,
    tile_k_stride: u64 = 0,
    tile_n_stride: u64 = 0,
};
fn encRotShared(rot_p: mtl.Pipeline, e: mtl.ComputeEncoder, su: mtl.Buffer, signs: bool, x: mtl.Buffer, dst: mtl.Buffer, rows: u32) void {
    e.setPipeline(rot_p);
    e.setBuffer(x, 0, 0);
    e.setBuffer(su, 0, 1);
    e.setBuffer(dst, 0, 2);
    e.setValue(Exl3RotArgs{ .k = H, .n = H, .rows = rows, .su_signs = @intFromBool(signs) }, 3);
    e.setBuffer(dst, 0, 4);
    e.setBuffer(dst, 0, 5);
    e.setBuffer(dst, 0, 6);
    e.dispatchGroups(mtl.Size.of(H / 128, rows, 1), mtl.Size.of(32, 1, 1));
}
const SpNormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 = 1e-6 };
const CompactArgs = extern struct { experts: u32, gu_tiles: u32, down_tiles: u32 };
const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };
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
var rng_state: u32 = 0x517CC1B7;
fn nextU32() u32 {
    var x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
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
fn fillBf16(buf: mtl.Buffer, count: usize, scale: f32, bias: f32) void {
    const s = buf.slice(u16, count);
    for (s) |*v| v.* = f32ToBf16(bias + randF32(scale));
}
fn fillF32(buf: mtl.Buffer, count: usize, scale: f32, bias: f32) void {
    const s = buf.slice(f32, count);
    for (s) |*v| v.* = bias + randF32(scale);
}
fn submit(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("decode_wave4_gpu_test: {s}", .{msg});
        return error.GpuFailed;
    }
}
test "decode wave 4 gpu: lever 1 ar_norm_router_rot and norm_router_rot 0-ULP parity" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var gp = try glue.Pipelines.loadWith(dev, .{ .fuse_ungated_norm = true });
    defer gp.deinit();
    const ex_lib = try mtl.Library.fromSource(dev, src.experts_exl3_units, mtl.CompileOptions.mlx());
    defer ex_lib.deinit();
    const rot_p = try mtl.Pipeline.init(dev, ex_lib, "tf_exl3_rotate_in", false);
    defer rot_p.deinit();
    var dp = try gnr.Pipelines.load(dev);
    defer dp.deinit();
    const sp_lib = try mtl.Library.fromSource(dev, sources.spark25_glue, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
    defer sp_lib.deinit();
    const sp_norm = try mtl.Pipeline.init(dev, sp_lib, "sp_norm", false);
    defer sp_norm.deinit();
    const max_r: usize = 64;
    const b_blocks = try dev.buffer(max_r * 4 * H * 2, shared);
    defer b_blocks.deinit();
    const b_partial = try dev.buffer(max_r * H * 4, shared);
    defer b_partial.deinit();
    const b_gated = try dev.buffer(max_r * H * 4, shared);
    defer b_gated.deinit();
    const b_query = try dev.buffer(H * 4, shared);
    defer b_query.deinit();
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
    const b_norm_c = try dev.buffer(max_r * H * 2, shared);
    defer b_norm_c.deinit();
    const b_norm_t = try dev.buffer(max_r * H * 2, shared);
    defer b_norm_t.deinit();
    const b_scores = try dev.buffer(max_r * E * 4, shared);
    defer b_scores.deinit();
    const b_ids_c = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids_c.deinit();
    const b_ids_t = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids_t.deinit();
    const b_w_c = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_w_c.deinit();
    const b_w_t = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_w_t.deinit();
    const b_rg_c = try dev.buffer(max_r * H * 2, shared);
    defer b_rg_c.deinit();
    const b_rg_t = try dev.buffer(max_r * H * 2, shared);
    defer b_rg_t.deinit();
    const b_ru_c = try dev.buffer(max_r * H * 2, shared);
    defer b_ru_c.deinit();
    const b_ru_t = try dev.buffer(max_r * H * 2, shared);
    defer b_ru_t.deinit();
    fillBf16(b_blocks, max_r * 4 * H, 0.7, 0.0);
    fillF32(b_partial, max_r * H, 0.7, 0.0);
    fillF32(b_gated, max_r * H, 0.8, 0.0);
    fillF32(b_query, H, 0.5, 0.0);
    fillBf16(b_nw, H, 0.25, 1.0);
    fillBf16(b_rw, E * H, 0.15, 0.0);
    fillF32(b_rb, E, 0.08, 0.0);
    for (b_sug.slice(u16, H), b_suu.slice(u16, H)) |*g, *u| {
        g.* = if ((nextU32() & 1) != 0) 0xBC00 else 0x3C00;
        u.* = if ((nextU32() & 1) != 0) 0xBC00 else 0x3C00;
    }
    for ([_]u32{ 1, 7, 16, 48, 64 }) |rows| {
        for ([_]u32{ 1, 2, 4, 5 }) |sources_n| {
            for ([_]bool{ true, false }) |with_rot| {
                const cb = q.commandBuffer();
                const e = cb.compute(.serial);
                const nw_ref: glue.Ref = .{ .buf = b_nw, .off = 0 };
                const nc_ref: glue.Ref = .{ .buf = b_norm_c, .off = 0 };
                glue.arNormReg(&gp, e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_query, .off = 0 }, .{ nw_ref, nw_ref, nw_ref }, .{ nc_ref, nc_ref, nc_ref }, sources_n, 1, rows);
                e.barrier();
                glue.routerWide(&gp, e, nc_ref, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_scores, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_ids_c, .off = 0 }, .{ .buf = b_w_c, .off = 0 }, rows);
                if (with_rot) {
                    encRotShared(rot_p, e, b_sug, false, b_norm_c, b_rg_c, rows);
                    encRotShared(rot_p, e, b_suu, false, b_norm_c, b_ru_c, rows);
                }
                e.barrier();
                const rot_in: ?gnr.RotInputs = if (with_rot) .{
                    .su_g = .{ .buf = b_sug, .off = 0 },
                    .su_u = .{ .buf = b_suu, .off = 0 },
                    .rot_g = .{ .buf = b_rg_t, .off = 0 },
                    .rot_u = .{ .buf = b_ru_t, .off = 0 },
                    .signs = false,
                } else null;
                dp.encodeArNormRouter(e, .{ .buf = b_blocks, .off = 0 }, .{ .buf = b_partial, .off = 0 }, .{ .buf = b_query, .off = 0 }, nw_ref, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_norm_t, .off = 0 }, .{ .buf = b_ids_t, .off = 0 }, .{ .buf = b_w_t, .off = 0 }, rot_in, sources_n, rows);
                e.end();
                try submit(cb);
                try t.expectEqualSlices(u32, b_ids_c.slice(u32, rows * TOPK), b_ids_t.slice(u32, rows * TOPK));
                try t.expectEqualSlices(u32, b_w_c.slice(u32, rows * TOPK), b_w_t.slice(u32, rows * TOPK));
                if (with_rot) {
                    try t.expectEqualSlices(u16, b_rg_c.slice(u16, rows * H), b_rg_t.slice(u16, rows * H));
                    try t.expectEqualSlices(u16, b_ru_c.slice(u16, rows * H), b_ru_t.slice(u16, rows * H));
                } else {
                    try t.expectEqualSlices(u16, b_norm_c.slice(u16, rows * H), b_norm_t.slice(u16, rows * H));
                }
            }
        }
        for ([_]bool{ true, false }) |with_rot| {
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(sp_norm);
            e.setBuffer(b_gated, 0, 0);
            e.setBuffer(b_nw, 0, 1);
            e.setValue(SpNormArgs{ .rows = rows, .width = H }, 2);
            e.setBuffer(b_norm_c, 0, 3);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            glue.routerWide(&gp, e, .{ .buf = b_norm_c, .off = 0 }, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_scores, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_ids_c, .off = 0 }, .{ .buf = b_w_c, .off = 0 }, rows);
            if (with_rot) {
                encRotShared(rot_p, e, b_sug, true, b_norm_c, b_rg_c, rows);
                encRotShared(rot_p, e, b_suu, true, b_norm_c, b_ru_c, rows);
            }
            e.barrier();
            const rot_in: ?gnr.RotInputs = if (with_rot) .{
                .su_g = .{ .buf = b_sug, .off = 0 },
                .su_u = .{ .buf = b_suu, .off = 0 },
                .rot_g = .{ .buf = b_rg_t, .off = 0 },
                .rot_u = .{ .buf = b_ru_t, .off = 0 },
                .signs = true,
            } else null;
            dp.encodeNormRouter(e, .{ .buf = b_gated, .off = 0 }, .{ .buf = b_nw, .off = 0 }, .{ .buf = b_rw, .off = 0 }, .{ .buf = b_rb, .off = 0 }, .{ .buf = b_norm_t, .off = 0 }, .{ .buf = b_ids_t, .off = 0 }, .{ .buf = b_w_t, .off = 0 }, rot_in, rows);
            e.end();
            try submit(cb);
            try t.expectEqualSlices(u32, b_ids_c.slice(u32, rows * TOPK), b_ids_t.slice(u32, rows * TOPK));
            try t.expectEqualSlices(u32, b_w_c.slice(u32, rows * TOPK), b_w_t.slice(u32, rows * TOPK));
            if (with_rot) {
                try t.expectEqualSlices(u16, b_rg_c.slice(u16, rows * H), b_rg_t.slice(u16, rows * H));
                try t.expectEqualSlices(u16, b_ru_c.slice(u16, rows * H), b_ru_t.slice(u16, rows * H));
            } else {
                try t.expectEqualSlices(u16, b_norm_c.slice(u16, rows * H), b_norm_t.slice(u16, rows * H));
            }
        }
    }
}
test "decode wave 4 gpu: lever 2 1-TG ballot group+compact 0-ULP parity" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var ex_p = try experts.Pipelines.load(dev);
    defer ex_p.deinit();
    const u_lib = try mtl.Library.fromSource(dev, src.experts_exl3_units, mtl.CompileOptions.mlx());
    defer u_lib.deinit();
    const p_compact = try mtl.Pipeline.init(dev, u_lib, "tf_exl3_units_compact", false);
    defer p_compact.deinit();
    var w4p = try exl3_w4.Pipelines.load(dev, true, false);
    defer w4p.deinit();
    const cap: u32 = 512;
    const b_ids = try dev.buffer(512 * 4, shared);
    defer b_ids.deinit();
    const b_cnt_c = try dev.buffer(E * 4, shared);
    defer b_cnt_c.deinit();
    const b_cnt_t = try dev.buffer(E * 4, shared);
    defer b_cnt_t.deinit();
    const b_mem_c = try dev.buffer(E * cap * 4, shared);
    defer b_mem_c.deinit();
    const b_mem_t = try dev.buffer(E * cap * 4, shared);
    defer b_mem_t.deinit();
    const b_meta_c = try dev.buffer(units_meta_words * 4, shared);
    defer b_meta_c.deinit();
    const b_meta_t = try dev.buffer(units_meta_words * 4, shared);
    defer b_meta_t.deinit();
    for ([_]u32{ 1, 4, 7, 16, 32, 48, 64 }) |rows| {
        const pairs = rows * TOPK;
        for (b_ids.slice(u32, pairs), 0..) |*id, i| id.* = @intCast((nextU32() +% @as(u32, @intCast(i * 17))) % E);
        @memset(b_meta_c.slice(u32, units_meta_words), 0);
        @memset(b_meta_t.slice(u32, units_meta_words), 0);
        const cb = q.commandBuffer();
        const e = cb.compute(.serial);
        try experts.groupPairs(&ex_p, e, .{ .buf = b_ids, .off = 0 }, .{ .buf = b_cnt_c, .off = 0 }, .{ .buf = b_mem_c, .off = 0 }, cap, pairs, E);
        e.barrier();
        e.setPipeline(p_compact);
        e.setBuffer(b_cnt_c, 0, 0);
        e.setBuffer(b_meta_c, 0, 1);
        e.setValue(CompactArgs{ .experts = E, .gu_tiles = 36, .down_tiles = 72 }, 2);
        e.dispatchThreads(mtl.Size.of(32, 1, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        w4p.encodeGroupCompact1Tg(e, .{ .buf = b_ids, .off = 0 }, .{ .buf = b_cnt_t, .off = 0 }, .{ .buf = b_mem_t, .off = 0 }, b_meta_t, pairs, cap, E, 36, 72);
        e.end();
        try submit(cb);
        const cc = b_cnt_c.slice(u32, E);
        const ct = b_cnt_t.slice(u32, E);
        try t.expectEqualSlices(u32, cc, ct);
        const mc = b_mem_c.slice(u32, E * cap);
        const mt = b_mem_t.slice(u32, E * cap);
        for (0..E) |ex| {
            const n = cc[ex];
            try t.expectEqualSlices(u32, mc[ex * cap .. ex * cap + n], mt[ex * cap .. ex * cap + n]);
        }
        try t.expectEqualSlices(u32, b_meta_c.slice(u32, units_meta_words), b_meta_t.slice(u32, units_meta_words));
    }
}
test "decode wave 4 gpu: lever 3 combine+mlp_post r1 and 2x8 0-ULP parity" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const u_lib = try mtl.Library.fromSource(dev, src.experts_exl3_units, mtl.CompileOptions.mlx());
    defer u_lib.deinit();
    const p_cb_c = try mtl.Pipeline.init(dev, u_lib, "tf_exl3_units_combine", false);
    defer p_cb_c.deinit();
    var sfp = try small_fuse.Pipelines.load(dev, .{ .mlp_post = true });
    defer sfp.deinit();
    var w4p = try exl3_w4.Pipelines.load(dev, false, true);
    defer w4p.deinit();
    const max_r: usize = 64;
    const b_sums = try dev.buffer(max_r * TOPK * H * 4, shared);
    defer b_sums.deinit();
    const b_sv = try dev.buffer(E * H * 2, shared);
    defer b_sv.deinit();
    const b_bias = try dev.buffer(E * H * 2, shared);
    defer b_bias.deinit();
    const b_desc = try dev.buffer(E * @sizeOf(ExpertDesc), shared);
    defer b_desc.deinit();
    const b_ids = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_ids.deinit();
    const b_gm = try dev.buffer(max_r * TOPK * 4, shared);
    defer b_gm.deinit();
    const b_mout = try dev.buffer(max_r * H * 2, shared);
    defer b_mout.deinit();
    const b_cwt = try dev.buffer(H * 4 * 2, shared);
    defer b_cwt.deinit();
    const b_part = try dev.buffer(max_r * H * 4, shared);
    defer b_part.deinit();
    const b_p_c = try dev.buffer(max_r * H * 2, shared);
    defer b_p_c.deinit();
    const b_p_t = try dev.buffer(max_r * H * 2, shared);
    defer b_p_t.deinit();
    const b_hist0 = try dev.buffer(8 * 3 * H * 2, shared);
    defer b_hist0.deinit();
    const b_hist_c = try dev.buffer(8 * 3 * H * 2, shared);
    defer b_hist_c.deinit();
    const b_hist_t = try dev.buffer(8 * 3 * H * 2, shared);
    defer b_hist_t.deinit();
    const b_stg_c = try dev.buffer(8 * 19 * H * 2, shared);
    defer b_stg_c.deinit();
    const b_stg_t = try dev.buffer(8 * 19 * H * 2, shared);
    defer b_stg_t.deinit();
    const b_segs_c = try dev.buffer(8 * @sizeOf(ConvSeg), shared);
    defer b_segs_c.deinit();
    const b_segs_t = try dev.buffer(8 * @sizeOf(ConvSeg), shared);
    defer b_segs_t.deinit();
    fillF32(b_sums, max_r * TOPK * H, 2.0, 0.0);
    for (b_sv.slice(u16, E * H), b_bias.slice(u16, E * H)) |*sv, *bi| {
        sv.* = if ((nextU32() & 1) != 0) 0xBC00 else 0x3C00;
        bi.* = if ((nextU32() & 1) != 0) 0x3800 else 0xB400;
    }
    fillBf16(b_cwt, H * 4, 0.5, 0.0);
    fillF32(b_part, max_r * H, 1.0, 0.0);
    fillBf16(b_hist0, 8 * 3 * H, 0.6, 0.0);
    for (0..max_r) |r| {
        for (0..TOPK) |k| {
            b_ids.slice(u32, max_r * TOPK)[r * TOPK + k] = @intCast((r * 7 + k * 13) % E);
            b_gm.slice(f32, max_r * TOPK)[r * TOPK + k] = 0.25 + 0.1 * @as(f32, @floatFromInt(k));
        }
    }
    for (b_desc.slice(ExpertDesc, E), 0..) |*d, ex| {
        d.* = .{
            .sv = b_sv.gpuAddress() + ex * H * 2,
            .bias = b_bias.gpuAddress() + ex * H * 2,
            .sv_signs = @intCast(ex & 1),
            .has_bias = @intCast((ex >> 1) & 1),
        };
    }
    const shapes = [_][]const u32{ &.{1}, &.{ 1, 1, 1, 1, 1, 1, 1, 1 }, &.{7}, &.{ 1, 7, 3, 2 }, &.{ 6, 6, 6, 6, 6, 6, 6, 6 } };
    for (shapes) |seg_rows| {
        for ([_]u32{ 0, 1 }) |commit| {
            var total: u32 = 0;
            var max_sr: u32 = 0;
            for (seg_rows, 0..) |nr, si| {
                max_sr = @max(max_sr, nr);
                const sc: ConvSeg = .{
                    .hist0 = b_hist_c.gpuAddress() + si * 3 * H * 2,
                    .raw0 = b_mout.gpuAddress() + @as(u64, total) * H * 2,
                    .staged0 = b_stg_c.gpuAddress() + si * 19 * H * 2,
                    .rows = nr,
                    .commit = commit,
                };
                b_segs_c.slice(ConvSeg, 8)[si] = sc;
                var st = sc;
                st.hist0 = b_hist_t.gpuAddress() + si * 3 * H * 2;
                st.staged0 = b_stg_t.gpuAddress() + si * 19 * H * 2;
                b_segs_t.slice(ConvSeg, 8)[si] = st;
                total += nr;
            }
            @memcpy(b_hist_c.slice(u16, 8 * 3 * H), b_hist0.slice(u16, 8 * 3 * H));
            @memcpy(b_hist_t.slice(u16, 8 * 3 * H), b_hist0.slice(u16, 8 * 3 * H));
            @memset(b_stg_c.slice(u16, 8 * 19 * H), 0);
            @memset(b_stg_t.slice(u16, 8 * 19 * H), 0);
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.useResource(b_sv, mtl.ResourceUsage.read);
            e.useResource(b_bias, mtl.ResourceUsage.read);
            e.useResource(b_hist_c, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(b_stg_c, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.useResource(b_mout, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.setPipeline(p_cb_c);
            e.setBuffer(b_sums, 0, 0);
            e.setBuffer(b_desc, 0, 1);
            e.setBuffer(b_ids, 0, 2);
            e.setBuffer(b_gm, 0, 3);
            e.setBuffer(b_mout, 0, 4);
            e.setValue(CombineArgs{ .rows = total, .topk = TOPK, .hidden = H, .experts = E }, 5);
            e.dispatchGroups(mtl.Size.of(H / 128, total, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            small_fuse.stageConvMlpPartial(&sfp, e, .{ .buf = b_segs_c, .off = 0 }, .{ .buf = b_cwt, .off = 0 }, .{ .buf = b_mout, .off = 0 }, .{ .buf = b_part, .off = 0 }, .{ .buf = b_p_c, .off = 0 }, seg_rows.len, H);
            e.barrier();
            const res_bufs = [_]mtl.Buffer{ b_hist_t, b_stg_t };
            w4p.encodeCombineMlpPost(e, .{ .buf = b_sums, .off = 0 }, .{ .buf = b_desc, .off = 0 }, .{ .buf = b_ids, .off = 0 }, .{ .buf = b_gm, .off = 0 }, .{
                .conv_segs = .{ .buf = b_segs_t, .off = 0 },
                .conv_weight = .{ .buf = b_cwt, .off = 0 },
                .partial = .{ .buf = b_part, .off = 0 },
                .p_out = .{ .buf = b_p_t, .off = 0 },
                .raw_base = b_mout.gpuAddress(),
                .n_segs = @intCast(seg_rows.len),
                .max_seg_rows = max_sr,
                .res_bufs = &res_bufs,
            }, TOPK, H, E);
            e.end();
            try submit(cb);
            try t.expectEqualSlices(u16, b_p_c.slice(u16, total * H), b_p_t.slice(u16, total * H));
            try t.expectEqualSlices(u16, b_hist_c.slice(u16, seg_rows.len * 3 * H), b_hist_t.slice(u16, seg_rows.len * 3 * H));
            try t.expectEqualSlices(u16, b_stg_c.slice(u16, seg_rows.len * 19 * H), b_stg_t.slice(u16, seg_rows.len * 19 * H));
        }
    }
}

test {
    _ = @import("decode_wave4_gpu_gqa_test.zig");
}
