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
test "decode wave 4 gpu: lever 4 GQA3 V2 rel_table, single/batched attend, merge/xsum 0-ULP parity" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const att_lib = try mtl.Library.fromSource(dev, src.attention, mtl.CompileOptions.mlx());
    defer att_lib.deinit();
    const gqa_lib = try mtl.Library.fromSource(dev, src.attention_gqa3, mtl.CompileOptions.mlx());
    defer gqa_lib.deinit();
    const pf_lib = try mtl.Library.fromSource(dev, src.attention_prep_fuse, mtl.CompileOptions.mlx());
    defer pf_lib.deinit();
    const p_rel_c = try mtl.Pipeline.init(dev, pf_lib, "tf_ink2_rel_table_from_raw", false);
    defer p_rel_c.deinit();
    const p_gqa_c = try mtl.Pipeline.init(dev, gqa_lib, "tf_ink2_attn_scalar_gqa", false);
    defer p_gqa_c.deinit();
    const p_gqab_c = try mtl.Pipeline.init(dev, gqa_lib, "tf_ink2_attn_scalar_gqa_batched", false);
    defer p_gqab_c.deinit();
    const p_mrg_c = try mtl.Pipeline.init(dev, att_lib, "tf_ink2_merge", false);
    defer p_mrg_c.deinit();
    var v2 = try gqa3_v2.Pipelines.load(dev);
    defer v2.deinit();
    const max_r: usize = 64;
    const stride: u32 = 64;
    const ring: u32 = 5120;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    // Part A: rel_table_from_raw_v2 vs tf_ink2_rel_table_from_raw.
    const b_rraw = try dev.buffer(max_r * HEADS * REL * 2, shared);
    defer b_rraw.deinit();
    const b_rscale = try dev.buffer(HEADS * REL * 2, shared);
    defer b_rscale.deinit();
    const b_rproj = try dev.buffer(REL * EXTENT * 2, shared);
    defer b_rproj.deinit();
    const b_rpos = try dev.buffer(max_r * 4, shared);
    defer b_rpos.deinit();
    const b_tab_c = try dev.buffer(max_r * HEADS * EXTENT * 2, shared);
    defer b_tab_c.deinit();
    const b_tab_t = try dev.buffer(max_r * HEADS * EXTENT * 2, shared);
    defer b_tab_t.deinit();
    fillBf16(b_rraw, max_r * HEADS * REL, 0.8, 0.0);
    fillBf16(b_rscale, HEADS * REL, 0.2, 1.0);
    fillBf16(b_rproj, REL * EXTENT, 0.3, 0.0);
    const prep_c: ap.Prep = .{};
    for ([_]u32{ 1, 7, 32, 64 }) |rows| {
        for (0..rows) |r| b_rpos.slice(i32, max_r)[r] = @as(i32, switch (r % 5) {
            0 => 0,
            1 => 15,
            2 => 64,
            3 => 1023,
            else => 2048,
        });
        for ([_]bool{ false, true }) |is_global| {
            const rr: ap.Rows = .{ .rows = rows, .heads = HEADS, .kv_heads = KV_HEADS, .last_pos = 2048, .streams = if (rows > 32) 8 else 1 };
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(p_rel_c);
            e.setBuffer(b_rraw, 0, 0);
            e.setBuffer(b_rscale, 0, 1);
            e.setBuffer(b_rpos, 0, 2);
            e.setBuffer(b_rproj, 0, 3);
            e.setBuffer(b_tab_c, 0, 4);
            e.setValue(ap.RelTableFromRawArgs{ .heads = HEADS, .global = @intFromBool(is_global), .rel_clip = prep_c.rel_clip, .floor_pos = prep_c.floor, .alpha = prep_c.alpha }, 5);
            e.dispatchGroups(mtl.Size.of(rows * HEADS, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            v2.encodeRelTable(e, rr, is_global, prep_c, .{ .buf = b_rpos, .off = 0 }, .{ .buf = b_rraw, .off = 0 }, .{ .buf = b_rscale, .off = 0 }, .{ .buf = b_rproj, .off = 0 }, .{ .buf = b_tab_t, .off = 0 });
            e.end();
            try submit(cb);
            const tc = b_tab_c.slice(u16, rows * HEADS * EXTENT);
            const tt = b_tab_t.slice(u16, rows * HEADS * EXTENT);
            for (0..rows) |r| {
                const lim: usize = @min(EXTENT, @as(usize, @intCast(b_rpos.slice(i32, max_r)[r])) + 1);
                for (0..HEADS) |h| {
                    const base = (r * HEADS + h) * EXTENT;
                    try t.expectEqualSlices(u16, tc[base .. base + lim], tt[base .. base + lim]);
                }
            }
        }
    }
    // Part B: single-segment and batched GQA3 V2 + merge_w7_dec.
    const b_q = try dev.buffer(max_r * HEADS * D * 2, shared);
    defer b_q.deinit();
    const b_kc = try dev.buffer(KV_HEADS * ring * D * 2, shared);
    defer b_kc.deinit();
    const b_vc = try dev.buffer(KV_HEADS * ring * D * 2, shared);
    defer b_vc.deinit();
    const b_segs = try dev.buffer(8 * @sizeOf(ap.Seg), shared);
    defer b_segs.deinit();
    const b_rseg = try dev.buffer(max_r * 4, shared);
    defer b_rseg.deinit();
    const b_po_c = try dev.buffer(max_r * HEADS * stride * D * 4, shared);
    defer b_po_c.deinit();
    const b_po_t = try dev.buffer(max_r * HEADS * stride * D * 4, shared);
    defer b_po_t.deinit();
    const b_pml_c = try dev.buffer(max_r * HEADS * stride * 8, shared);
    defer b_pml_c.deinit();
    const b_pml_t = try dev.buffer(max_r * HEADS * stride * 8, shared);
    defer b_pml_t.deinit();
    const b_sink = try dev.buffer(max_r * HEADS * 2, shared);
    defer b_sink.deinit();
    const b_gate = try dev.buffer(max_r * HEADS * D * 2, shared);
    defer b_gate.deinit();
    const b_out_c = try dev.buffer(max_r * HEADS * D * 2, shared);
    defer b_out_c.deinit();
    const b_out_t = try dev.buffer(max_r * HEADS * D * 2, shared);
    defer b_out_t.deinit();
    fillBf16(b_q, max_r * HEADS * D, 0.5, 0.0);
    fillBf16(b_kc, KV_HEADS * ring * D, 0.5, 0.0);
    fillBf16(b_vc, KV_HEADS * ring * D, 0.5, 0.0);
    fillBf16(b_tab_c, max_r * HEADS * EXTENT, 0.4, 0.0);
    fillBf16(b_sink, max_r * HEADS, 0.5, 0.0);
    fillBf16(b_gate, max_r * HEADS * D, 1.0, 0.0);
    // Single-segment sliding/global edge cases (pos0=1054 sliding boundary, 5118 ring wrap, 2047 chunk double).
    const single_cases = [_]struct { rows: u32, pos0: u32, window: u32, chunk: u32 }{
        .{ .rows = 1, .pos0 = 15, .window = 1024, .chunk = 32 },
        .{ .rows = 7, .pos0 = 64, .window = 1024, .chunk = 32 },
        .{ .rows = 7, .pos0 = 1054, .window = 1024, .chunk = 32 },
        .{ .rows = 8, .pos0 = 5118, .window = 1024, .chunk = 32 },
        .{ .rows = 7, .pos0 = 2047, .window = 0, .chunk = 0 },
        .{ .rows = 16, .pos0 = 3000, .window = 0, .chunk = 0 },
    };
    for (single_cases) |sc| {
        const last_pos = sc.pos0 + sc.rows - 1;
        b_segs.slice(ap.Seg, 8)[0] = .{ .row0 = 0, .n = @intCast(sc.rows), .p0 = @intCast(sc.pos0), .off = 0 };
        for (0..sc.rows) |r| {
            b_rpos.slice(i32, max_r)[r] = @intCast(sc.pos0 + @as(u32, @intCast(r)));
            b_rseg.slice(i32, max_r)[r] = 0;
        }
        const rr: ap.Rows = .{ .rows = sc.rows, .heads = HEADS, .kv_heads = KV_HEADS, .last_pos = last_pos, .streams = 1 };
        const lay: ap.Layer = .{ .window = sc.window, .ring = ring, .chunk = sc.chunk, .tau = sc.window == 0 };
        const launch = try ap.attendWith(rr, lay, stride, max_r * HEADS * stride * ap.subs, .{ .gqa3 = true });
        const meta: gqa3_v2.RowMeta = .{ .pos = .{ .buf = b_rpos, .off = 0 }, .seg_of = .{ .buf = b_rseg, .off = 0 }, .segs = .{ .buf = b_segs, .off = 0 } };
        const kv: gqa3_v2.Cache = .{ .k = .{ .buf = b_kc, .off = 0 }, .v = .{ .buf = b_vc, .off = 0 } };
        const cb = q.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(p_gqa_c);
        for ([_]mtl.Buffer{ b_q, b_kc, b_vc, b_tab_c, b_segs, b_po_c, b_pml_c, b_rpos, b_rseg }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(ap.AttnArgs{ .heads = HEADS, .kv_heads = KV_HEADS, .ring = ring, .window = sc.window, .chunk = sc.chunk, .c0 = 0, .chunks = stride, .scale = scale, .rows = sc.rows, .chunk_max = 0 }, 9);
        e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        e.setPipeline(p_mrg_c);
        for ([_]mtl.Buffer{ b_po_c, b_pml_c, b_sink, b_gate, b_rpos, b_out_c }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(ap.MergeArgs{ .heads = HEADS, .window = sc.window, .chunk = sc.chunk, .c0 = 0, .chunks = stride, .subs = 1, .chunk_max = 0 }, 6);
        e.dispatchGroups(mtl.Size.of(sc.rows * HEADS, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        v2.encodeSingle(e, rr, lay, launch, 0, scale, meta, .{ .buf = b_q, .off = 0 }, kv, .{ .buf = b_tab_c, .off = 0 }, .{ .buf = b_po_t, .off = 0 }, .{ .buf = b_pml_t, .off = 0 });
        e.barrier();
        v2.encodeMerge(e, rr, lay, launch, 0, meta, .{ .buf = b_po_t, .off = 0 }, .{ .buf = b_pml_t, .off = 0 }, .{ .buf = b_sink, .off = 0 }, .{ .buf = b_gate, .off = 0 }, .{ .buf = b_out_t, .off = 0 });
        e.end();
        try submit(cb);
        try t.expectEqualSlices(u16, b_out_c.slice(u16, sc.rows * HEADS * D), b_out_t.slice(u16, sc.rows * HEADS * D));
    }
    // Multi-segment batched GQA3 V2 + merge_w7_dec with mixed odd/even row counts (total = 48 rows).
    const b_rows = [_]u32{ 1, 7, 4, 3, 6, 8, 5, 14 };
    const b_p0s = [_]u32{ 12, 1054, 5118, 2046, 300, 1024, 999, 2500 };
    for ([_]u32{ 1024, 0 }) |window| {
        const chunk: u32 = if (window > 0) 32 else 0;
        var specs: [8]ap.BatchedSegSpec = undefined;
        var caches: [8]gqa3_v2.BatchedCache = undefined;
        var bsegs: [8]ap.BatchedSeg = undefined;
        var row0: u32 = 0;
        var max_lp: u32 = 0;
        for (b_rows, b_p0s, 0..) |nr, p0, si| {
            const lp = p0 + nr - 1;
            max_lp = @max(max_lp, lp);
            const lay: ap.Layer = .{ .window = window, .ring = ring, .chunk = chunk, .tau = window == 0 };
            specs[si] = .{ .rows = nr, .pos0 = p0, .last_pos = lp, .layer = lay };
            caches[si] = .{ .k = .{ .buf = b_kc, .off = 0 }, .v = .{ .buf = b_vc, .off = 0 }, .row0 = @intCast(row0), .n = @intCast(nr), .p0 = @intCast(p0), .ring = ring };
            bsegs[si] = .{ .k_cache = b_kc.gpuAddress(), .v_cache = b_vc.gpuAddress(), .row0 = @intCast(row0), .n = @intCast(nr), .p0 = @intCast(p0), .ring = ring };
            for (0..nr) |r| b_rpos.slice(i32, max_r)[row0 + r] = @intCast(p0 + @as(u32, @intCast(r)));
            row0 += nr;
        }
        const batch = ap.planBatched(&specs, HEADS, KV_HEADS, stride, 0).?;
        const all_rr: ap.Rows = .{ .rows = row0, .heads = HEADS, .kv_heads = KV_HEADS, .last_pos = max_lp, .streams = 8 };
        const lay0: ap.Layer = .{ .window = window, .ring = ring, .chunk = chunk, .tau = window == 0 };
        const m_launch = try ap.attendWith(all_rr, lay0, stride, 0, .{ .gqa3 = true });
        const meta0: gqa3_v2.RowMeta = .{ .pos = .{ .buf = b_rpos, .off = 0 }, .seg_of = .{ .buf = b_rseg, .off = 0 }, .segs = .{ .buf = b_segs, .off = 0 } };
        const cb = q.commandBuffer();
        const e = cb.compute(.serial);
        e.useResource(b_kc, mtl.ResourceUsage.read);
        e.useResource(b_vc, mtl.ResourceUsage.read);
        e.setPipeline(p_gqab_c);
        e.setBuffer(b_q, 0, 0);
        e.setBuffer(b_tab_c, 0, 1);
        e.setBytes(std.mem.sliceAsBytes(&bsegs), 2);
        e.setBuffer(b_po_c, 0, 3);
        e.setBuffer(b_pml_c, 0, 4);
        e.setBuffer(b_rpos, 0, 5);
        e.setValue(ap.AttnArgs{ .heads = HEADS, .kv_heads = KV_HEADS, .ring = 8, .window = window, .chunk = chunk, .c0 = 0, .chunks = stride, .scale = scale, .rows = row0, .chunk_max = 0 }, 6);
        e.dispatchGroups(mtl.Size.of(batch.grid[0], batch.grid[1], 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        e.setPipeline(p_mrg_c);
        for ([_]mtl.Buffer{ b_po_c, b_pml_c, b_sink, b_gate, b_rpos, b_out_c }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(ap.MergeArgs{ .heads = HEADS, .window = window, .chunk = chunk, .c0 = 0, .chunks = stride, .subs = 1, .chunk_max = 0 }, 6);
        e.dispatchGroups(mtl.Size.of(row0 * HEADS, 1, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        try v2.encodeBatched(e, batch, HEADS, KV_HEADS, stride, 0, scale, .{ .buf = b_rpos, .off = 0 }, &bsegs, &caches, .{ .buf = b_q, .off = 0 }, .{ .buf = b_tab_c, .off = 0 }, .{ .buf = b_po_t, .off = 0 }, .{ .buf = b_pml_t, .off = 0 });
        e.barrier();
        v2.encodeMerge(e, all_rr, lay0, m_launch, 0, meta0, .{ .buf = b_po_t, .off = 0 }, .{ .buf = b_pml_t, .off = 0 }, .{ .buf = b_sink, .off = 0 }, .{ .buf = b_gate, .off = 0 }, .{ .buf = b_out_t, .off = 0 });
        e.end();
        try submit(cb);
        try t.expectEqualSlices(u16, b_out_c.slice(u16, row0 * HEADS * D), b_out_t.slice(u16, row0 * HEADS * D));
    }
}
