//! Standalone Metal GPU parity tests for DFlash2 batched attend, sharded exact top-32 and affine-8 projections.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const plan = @import("../dflash2_plan.zig");
const df2_q8 = @import("dflash2_q8.zig");

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn f32FromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

const all_kernels = [_][:0]const u8{
    "df_embed",      "df_norm",            "df_norm16",          "df_prep",       "df_conv",
    "df_silu",       "df_topk",            "df_walk",            "df_draft_vec",  "df_merge_vec",
    "df_prep_batch", "df_draft_vec_batch", "df_merge_vec_batch", "df_topk_shard", "df_topk_merge",
};

fn buildLibrary(device: mtl.Device) !mtl.Library {
    return mtl.Library.fromSource(device, @import("inkling2_exl3_metal").inkling2_dflash2, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
}

test "df2 fast gpu: batched attend matches serial attend bit for bit across 8 lanes" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try buildLibrary(device);
    defer lib.deinit();
    for (all_kernels) |kname| {
        const p = try mtl.Pipeline.init(device, lib, kname, false);
        p.deinit();
    }
    const p_prep = try mtl.Pipeline.init(device, lib, "df_prep", false);
    defer p_prep.deinit();
    const p_dvec = try mtl.Pipeline.init(device, lib, "df_draft_vec", false);
    defer p_dvec.deinit();
    const p_mvec = try mtl.Pipeline.init(device, lib, "df_merge_vec", false);
    defer p_mvec.deinit();
    const p_prep_b = try mtl.Pipeline.init(device, lib, "df_prep_batch", false);
    defer p_prep_b.deinit();
    const p_dvec_b = try mtl.Pipeline.init(device, lib, "df_draft_vec_batch", false);
    defer p_dvec_b.deinit();
    const p_mvec_b = try mtl.Pipeline.init(device, lib, "df_merge_vec_batch", false);
    defer p_mvec_b.deinit();

    const n_blocks: usize = 8;
    const block: usize = 8;
    const rows: usize = n_blocks * block;
    const heads: u32 = 16;
    const kv_heads: u32 = 4;
    const window: u32 = 1024;
    const ring: u32 = 1152;
    const qw: usize = heads * 128;
    const kvw: usize = kv_heads * 128;
    const qkv_stride: usize = qw + 2 * kvw;
    const nblk: usize = ring / 128 + 1;
    const ring_bytes: usize = @as(usize, ring) * kvw * 2;
    const eps: f32 = 1e-6;
    const theta: f32 = 1e4;

    const qkv = try device.buffer(rows * qkv_stride * 2, mtl.ResourceOptions.shared);
    defer qkv.deinit();
    const q_norm = try device.buffer(128 * 2, mtl.ResourceOptions.shared);
    defer q_norm.deinit();
    const k_norm = try device.buffer(128 * 2, mtl.ResourceOptions.shared);
    defer k_norm.deinit();
    const q_ser = try device.buffer(rows * qw * 2, mtl.ResourceOptions.shared);
    defer q_ser.deinit();
    const q_bat = try device.buffer(rows * qw * 2, mtl.ResourceOptions.shared);
    defer q_bat.deinit();
    const o_ser = try device.buffer(rows * qw * 2, mtl.ResourceOptions.shared);
    defer o_ser.deinit();
    const o_bat = try device.buffer(rows * qw * 2, mtl.ResourceOptions.shared);
    defer o_bat.deinit();
    const pm = try device.buffer(@as(usize, heads) * rows * nblk * 4, mtl.ResourceOptions.shared);
    defer pm.deinit();
    const pl = try device.buffer(@as(usize, heads) * rows * nblk * 4, mtl.ResourceOptions.shared);
    defer pl.deinit();
    const po = try device.buffer(@as(usize, heads) * rows * nblk * 128 * 4, mtl.ResourceOptions.shared);
    defer po.deinit();

    var prng = std.Random.DefaultPrng.init(0xdf2b_a7c4);
    const rnd = prng.random();
    for (qkv.slice(u16, rows * qkv_stride)) |*x| x.* = bf16FromF32(rnd.floatNorm(f32) * 0.5);
    for (q_norm.slice(u16, 128)) |*x| x.* = bf16FromF32(0.8 + rnd.float(f32) * 0.4);
    for (k_norm.slice(u16, 128)) |*x| x.* = bf16FromF32(0.8 + rnd.float(f32) * 0.4);

    var ks_ser: [n_blocks]mtl.Buffer = undefined;
    var vs_ser: [n_blocks]mtl.Buffer = undefined;
    var ks_bat: [n_blocks]mtl.Buffer = undefined;
    var vs_bat: [n_blocks]mtl.Buffer = undefined;
    for (0..n_blocks) |s| {
        ks_ser[s] = try device.buffer(ring_bytes, mtl.ResourceOptions.shared);
        vs_ser[s] = try device.buffer(ring_bytes, mtl.ResourceOptions.shared);
        ks_bat[s] = try device.buffer(ring_bytes, mtl.ResourceOptions.shared);
        vs_bat[s] = try device.buffer(ring_bytes, mtl.ResourceOptions.shared);
        for (ks_ser[s].slice(u16, ring * kvw)) |*x| x.* = bf16FromF32(rnd.floatNorm(f32) * 0.5);
        for (vs_ser[s].slice(u16, ring * kvw)) |*x| x.* = bf16FromF32(rnd.floatNorm(f32) * 0.5);
    }
    defer for (0..n_blocks) |s| {
        ks_ser[s].deinit();
        vs_ser[s].deinit();
        ks_bat[s].deinit();
        vs_bat[s].deinit();
    };

    const anchors = [n_blocks]u64{ 0, 17, 127, 128, 500, 1023, 1500, 2300 };
    const froms = [n_blocks]u64{ 0, 0, 64, 0, 250, 0, 1200, 1800 };
    const PArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, stride: u32, q_off: u32, k_off: u32, v_off: u32, ring: u32, eps: f32, theta: f32 };
    const VArgs = extern struct { rows: u32, pos0: u32, heads: u32, groups: u32, blocks: u32, first: u32, hi: u32, window: u32, ring: u32, scale: f32, from: u32 };
    const MArgs = extern struct { rows: u32, pos: u32, heads: u32, groups: u32, topk: u32, scale: f32, sel: u32, all: u32 };

    for ([_]bool{ false, true }) |from_clamp| {
        for (0..n_blocks) |s| {
            @memcpy(ks_bat[s].contents()[0..ring_bytes], ks_ser[s].contents()[0..ring_bytes]);
            @memcpy(vs_bat[s].contents()[0..ring_bytes], vs_ser[s].contents()[0..ring_bytes]);
        }
        @memset(q_ser.contents()[0 .. rows * qw * 2], 0);
        @memset(q_bat.contents()[0 .. rows * qw * 2], 0);
        @memset(o_ser.contents()[0 .. rows * qw * 2], 0);
        @memset(o_bat.contents()[0 .. rows * qw * 2], 0);

        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        for (0..n_blocks) |s| {
            const row = s * block;
            const d = plan.blkDesc(0, 0, anchors[s], froms[s], block, window, from_clamp, row);
            const pa = PArgs{ .rows = block, .heads = heads, .kv_heads = kv_heads, .pos0 = d.anchor, .stride = @intCast(qkv_stride), .q_off = 0, .k_off = @intCast(qw), .v_off = @intCast(qw + kvw), .ring = ring, .eps = eps, .theta = theta };
            e.setPipeline(p_prep);
            e.setBuffer(qkv, row * qkv_stride * 2, 0);
            e.setBuffer(q_norm, 0, 1);
            e.setBuffer(k_norm, 0, 2);
            e.setValue(pa, 3);
            e.setBuffer(q_ser, row * qw * 2, 4);
            e.setBuffer(ks_ser[s], 0, 5);
            e.setBuffer(vs_ser[s], 0, 6);
            e.dispatchGroups(mtl.Size.of(heads + kv_heads, block, 1), mtl.Size.of(32, 1, 1));

            const va = VArgs{ .rows = block, .pos0 = d.anchor, .heads = heads, .groups = kv_heads, .blocks = d.blocks, .first = d.first, .hi = d.hi, .window = window, .ring = ring, .scale = 1.0 / @sqrt(128.0), .from = d.from };
            e.setPipeline(p_dvec);
            e.setBuffer(q_ser, row * qw * 2, 0);
            e.setBuffer(ks_ser[s], 0, 1);
            e.setBuffer(vs_ser[s], 0, 2);
            e.setValue(va, 3);
            e.setBuffer(pm, 0, 4);
            e.setBuffer(pl, 0, 5);
            e.setBuffer(po, 0, 6);
            e.dispatchGroups(mtl.Size.of(kv_heads, block, d.blocks), mtl.Size.of(32, heads / kv_heads, 1));

            const ma = MArgs{ .rows = block, .pos = 0, .heads = heads, .groups = kv_heads, .topk = d.blocks, .scale = 0, .sel = 0, .all = 0 };
            e.setPipeline(p_mvec);
            e.setBuffer(pm, 0, 0);
            e.setBuffer(pl, 0, 1);
            e.setBuffer(po, 0, 2);
            e.setValue(ma, 3);
            e.setBuffer(o_ser, row * qw * 2, 4);
            e.dispatchGroups(mtl.Size.of(heads, block, 1), mtl.Size.of(32, 1, 1));
        }

        var descs: [n_blocks]plan.BlkDesc = undefined;
        var ids: [n_blocks * 2]mtl.objc.Id = undefined;
        var max_blocks: u32 = 1;
        for (0..n_blocks) |s| {
            descs[s] = plan.blkDesc(ks_bat[s].gpuAddress(), vs_bat[s].gpuAddress(), anchors[s], froms[s], block, window, from_clamp, s * block);
            if (descs[s].blocks > max_blocks) max_blocks = descs[s].blocks;
            ids[s * 2] = ks_bat[s].id;
            ids[s * 2 + 1] = vs_bat[s].id;
        }
        const desc_bytes = std.mem.sliceAsBytes(&descs);
        e.useResources(&ids, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.setPipeline(p_prep_b);
        e.setBuffer(qkv, 0, 0);
        e.setBuffer(q_norm, 0, 1);
        e.setBuffer(k_norm, 0, 2);
        e.setValue(plan.PrepBatchArgs{ .rows = block, .heads = heads, .kv_heads = kv_heads, .stride = @intCast(qkv_stride), .q_off = 0, .k_off = @intCast(qw), .v_off = @intCast(qw + kvw), .ring = ring, .n_blocks = n_blocks, .eps = eps, .theta = theta }, 3);
        e.setBytes(desc_bytes, 4);
        e.setBuffer(q_bat, 0, 5);
        e.dispatchGroups(mtl.Size.of(heads + kv_heads, block, n_blocks), mtl.Size.of(32, 1, 1));
        e.barrier();
        e.setPipeline(p_dvec_b);
        e.setBuffer(q_bat, 0, 0);
        e.setValue(plan.DvecBatchArgs{ .rows = block, .heads = heads, .groups = kv_heads, .max_blocks = max_blocks, .window = window, .ring = ring, .n_blocks = n_blocks, .scale = 1.0 / @sqrt(128.0) }, 1);
        e.setBytes(desc_bytes, 2);
        e.setBuffer(pm, 0, 3);
        e.setBuffer(pl, 0, 4);
        e.setBuffer(po, 0, 5);
        e.dispatchGroups(mtl.Size.of(kv_heads, block, @as(usize, max_blocks) * n_blocks), mtl.Size.of(32, heads / kv_heads, 1));
        e.setPipeline(p_mvec_b);
        e.setBuffer(pm, 0, 0);
        e.setBuffer(pl, 0, 1);
        e.setBuffer(po, 0, 2);
        e.setValue(plan.MvecBatchArgs{ .rows = block, .heads = heads, .max_blocks = max_blocks, .n_blocks = n_blocks }, 3);
        e.setBytes(desc_bytes, 4);
        e.setBuffer(o_bat, 0, 5);
        e.dispatchGroups(mtl.Size.of(heads, block, n_blocks), mtl.Size.of(32, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        try std.testing.expectEqualSlices(u8, q_ser.contents()[0 .. rows * qw * 2], q_bat.contents()[0 .. rows * qw * 2]);
        try std.testing.expectEqualSlices(u8, o_ser.contents()[0 .. rows * qw * 2], o_bat.contents()[0 .. rows * qw * 2]);
        for (0..n_blocks) |s| {
            try std.testing.expectEqualSlices(u8, ks_ser[s].contents()[0..ring_bytes], ks_bat[s].contents()[0..ring_bytes]);
            try std.testing.expectEqualSlices(u8, vs_ser[s].contents()[0..ring_bytes], vs_bat[s].contents()[0..ring_bytes]);
        }
    }
}

test "df2 fast gpu: sharded top-32 matches 3-pass df_topk bit for bit across shortlist and full vocab" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try buildLibrary(device);
    defer lib.deinit();
    const p_topk = try mtl.Pipeline.init(device, lib, "df_topk", false);
    defer p_topk.deinit();
    const p_shard = try mtl.Pipeline.init(device, lib, "df_topk_shard", false);
    defer p_shard.deinit();
    const p_merge = try mtl.Pipeline.init(device, lib, "df_topk_merge", false);
    defer p_merge.deinit();

    const max_rows: usize = 56;
    const max_stride: usize = 200064;
    const max_chunks: usize = (200058 + 2047) / 2048;
    const max_second: usize = (max_chunks * 32 + 2047) / 2048;

    const logits = try device.buffer(max_rows * max_stride * 2, mtl.ResourceOptions.shared);
    defer logits.deinit();
    const map_buf = try device.buffer(32768 * 4, mtl.ResourceOptions.shared);
    defer map_buf.deinit();
    const tv = try device.buffer(max_rows * max_chunks * 32 * 4, mtl.ResourceOptions.shared);
    defer tv.deinit();
    const ti = try device.buffer(max_rows * max_chunks * 32 * 4, mtl.ResourceOptions.shared);
    defer ti.deinit();
    const tv2 = try device.buffer(max_rows * max_second * 32 * 4, mtl.ResourceOptions.shared);
    defer tv2.deinit();
    const ti2 = try device.buffer(max_rows * max_second * 32 * 4, mtl.ResourceOptions.shared);
    defer ti2.deinit();
    const uv_ref = try device.buffer(max_rows * 32 * 4, mtl.ResourceOptions.shared);
    defer uv_ref.deinit();
    const ui_ref = try device.buffer(max_rows * 32 * 4, mtl.ResourceOptions.shared);
    defer ui_ref.deinit();
    const uv_fast = try device.buffer(max_rows * 32 * 4, mtl.ResourceOptions.shared);
    defer uv_fast.deinit();
    const ui_fast = try device.buffer(max_rows * 32 * 4, mtl.ResourceOptions.shared);
    defer ui_fast.deinit();

    for (map_buf.slice(u32, 32768), 0..) |*x, i| x.* = @intCast(i * 6 + 1);
    const TArgs = extern struct { n: u32, stride: u32, chunks: u32, from_ids: u32 };
    const Case = struct { n: u32, stride: u32, rows: usize, mapped: bool };
    const cases = [_]Case{
        .{ .n = 1024, .stride = 1024, .rows = 7, .mapped = false },
        .{ .n = 32768, .stride = 32768, .rows = 56, .mapped = true },
        .{ .n = 200058, .stride = 200064, .rows = 7, .mapped = false },
        .{ .n = 200058, .stride = 200064, .rows = 56, .mapped = false },
    };
    var prng = std.Random.DefaultPrng.init(0xdf27_0932);
    const rnd = prng.random();
    for (cases) |tc| {
        const lslice = logits.slice(u16, tc.rows * tc.stride);
        for (0..tc.rows) |r| {
            const row = lslice[r * tc.stride ..][0..tc.stride];
            for (row) |*x| x.* = bf16FromF32(rnd.floatNorm(f32) * 3.0);
            row[0] = bf16FromF32(-std.math.inf(f32));
            for (0..40) |k| row[(k * 199 + r * 7) % tc.n] = bf16FromF32(12.5);
            if (tc.n < tc.stride) for (row[tc.n..]) |*x| {
                x.* = bf16FromF32(999.0);
            };
        }
        const chunks: u32 = (tc.n + 2047) / 2048;
        const second: u32 = (chunks * 32 + 2047) / 2048;
        const shards = plan.topkShards(tc.n, chunks);
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(p_topk);
        e.setBuffer(logits, 0, 0);
        e.setBuffer(tv, 0, 1);
        e.setBuffer(if (tc.mapped) map_buf else ti, 0, 2);
        e.setValue(TArgs{ .n = tc.n, .stride = tc.stride, .chunks = chunks, .from_ids = if (tc.mapped) 2 else 0 }, 3);
        e.setBuffer(tv, 0, 4);
        e.setBuffer(ti, 0, 5);
        e.dispatchGroups(mtl.Size.of(chunks, tc.rows, 1), mtl.Size.of(1024, 1, 1));
        e.setValue(TArgs{ .n = chunks * 32, .stride = chunks * 32, .chunks = second, .from_ids = 1 }, 3);
        e.setBuffer(tv, 0, 1);
        e.setBuffer(ti, 0, 2);
        e.setBuffer(tv2, 0, 4);
        e.setBuffer(ti2, 0, 5);
        e.dispatchGroups(mtl.Size.of(second, tc.rows, 1), mtl.Size.of(1024, 1, 1));
        e.setValue(TArgs{ .n = second * 32, .stride = second * 32, .chunks = 1, .from_ids = 1 }, 3);
        e.setBuffer(tv2, 0, 1);
        e.setBuffer(ti2, 0, 2);
        e.setBuffer(uv_ref, 0, 4);
        e.setBuffer(ui_ref, 0, 5);
        e.dispatchGroups(mtl.Size.of(1, tc.rows, 1), mtl.Size.of(1024, 1, 1));

        e.setPipeline(p_shard);
        e.setBuffer(logits, 0, 0);
        e.setBuffer(map_buf, 0, 1);
        e.setValue(plan.TopkShardArgs{ .n = tc.n, .stride = tc.stride, .shards = shards, .from_map = @intFromBool(tc.mapped) }, 2);
        if (shards == 1) {
            e.setBuffer(uv_fast, 0, 3);
            e.setBuffer(ui_fast, 0, 4);
            e.dispatchGroups(mtl.Size.of(1, tc.rows, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setBuffer(tv, 0, 3);
            e.setBuffer(ti, 0, 4);
            e.dispatchGroups(mtl.Size.of(shards, tc.rows, 1), mtl.Size.of(256, 1, 1));
            e.setPipeline(p_merge);
            e.setBuffer(tv, 0, 0);
            e.setBuffer(ti, 0, 1);
            e.setValue(plan.TopkMergeArgs{ .shards = shards }, 2);
            e.setBuffer(uv_fast, 0, 3);
            e.setBuffer(ui_fast, 0, 4);
            e.dispatchGroups(mtl.Size.of(1, tc.rows, 1), mtl.Size.of(32, 1, 1));
        }
        e.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        try std.testing.expectEqualSlices(u8, uv_ref.contents()[0 .. tc.rows * 32 * 4], uv_fast.contents()[0 .. tc.rows * 32 * 4]);
        try std.testing.expectEqualSlices(u8, ui_ref.contents()[0 .. tc.rows * 32 * 4], ui_fast.contents()[0 .. tc.rows * 32 * 4]);
    }
}

test "df2 fast gpu: dflash2_q8 Store and Head match CPU fp32 reference on Metal GPU" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const rows: usize = 16;
    const k: usize = 256;
    const n_lin: usize = 128;
    const n_head: usize = 90;
    const w_lin = try device.buffer(n_lin * k * 2, mtl.ResourceOptions.shared);
    defer w_lin.deinit();
    const w_head = try device.buffer(n_head * k * 2, mtl.ResourceOptions.shared);
    defer w_head.deinit();
    const x_buf = try device.buffer(rows * k * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const y_lin = try device.buffer(rows * n_lin * 2, mtl.ResourceOptions.shared);
    defer y_lin.deinit();
    const y_head = try device.buffer(rows * 128 * 2, mtl.ResourceOptions.shared);
    defer y_head.deinit();

    var prng = std.Random.DefaultPrng.init(0xdf28_0008);
    const rnd = prng.random();
    for (w_lin.slice(u16, n_lin * k)) |*v| v.* = bf16FromF32(rnd.floatNorm(f32) * 0.1);
    for (w_head.slice(u16, n_head * k)) |*v| v.* = bf16FromF32(rnd.floatNorm(f32) * 0.1);
    for (x_buf.slice(u16, rows * k)) |*v| v.* = bf16FromF32(rnd.floatNorm(f32) * 0.5);

    var t_lin = ck.Tensor{ .buffer = w_lin, .offset = 0, .bytes = n_lin * k * 2, .dtype = .bf16, .rank = 2 };
    t_lin.shape[0] = n_lin;
    t_lin.shape[1] = k;
    var t_head = ck.Tensor{ .buffer = w_head, .offset = 0, .bytes = n_head * k * 2, .dtype = .bf16, .rank = 2 };
    t_head.shape[0] = n_head;
    t_head.shape[1] = k;

    var slots: [df2_q8.max_slots]?ck.Tensor = @splat(null);
    slots[df2_q8.Slot.fc] = t_lin;
    var store = try df2_q8.Store.load(gpa, device, &slots);
    defer store.deinit();
    var head = try df2_q8.Head.load(gpa, device, t_head, n_head, null);
    defer head.deinit();

    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    try std.testing.expect(store.project(e, df2_q8.Slot.fc, .{ .buf = x_buf }, .{ .buf = y_lin }, rows));
    head.project(e, .{ .buf = x_buf }, .{ .buf = y_head }, rows);
    e.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);

    const xs = x_buf.slice(u16, rows * k);
    const wls = w_lin.slice(u16, n_lin * k);
    const yls = y_lin.slice(u16, rows * n_lin);
    var max_lin_err: f32 = 0;
    for (0..rows) |r| for (0..n_lin) |c| {
        var acc: f32 = 0;
        for (0..k) |j| acc += f32FromBf16(xs[r * k + j]) * f32FromBf16(wls[c * k + j]);
        max_lin_err = @max(max_lin_err, @abs(f32FromBf16(yls[r * n_lin + c]) - acc));
    };
    try std.testing.expect(max_lin_err < 3e-2);

    const whs = w_head.slice(u16, n_head * k);
    const yhs = y_head.slice(u16, rows * head.stride());
    var max_head_err: f32 = 0;
    for (0..rows) |r| for (0..n_head) |c| {
        var acc: f32 = 0;
        for (0..k) |j| acc += f32FromBf16(xs[r * k + j]) * f32FromBf16(whs[c * k + j]);
        max_head_err = @max(max_head_err, @abs(f32FromBf16(yhs[r * head.stride() + c]) - acc));
    };
    try std.testing.expect(max_head_err < 3e-2);

    var store4 = try df2_q8.Store.loadBits(gpa, device, &slots, 4);
    defer store4.deinit();
    var head4 = try df2_q8.Head.loadBits(gpa, device, t_head, n_head, null, 4);
    defer head4.deinit();
    const cb4 = queue.commandBuffer();
    const e4 = cb4.compute(.serial);
    try std.testing.expect(store4.project(e4, df2_q8.Slot.fc, .{ .buf = x_buf }, .{ .buf = y_lin }, rows));
    head4.project(e4, .{ .buf = x_buf }, .{ .buf = y_head }, rows);
    e4.end();
    cb4.commit();
    cb4.wait();
    try std.testing.expect(cb4.failure() == null);
    var max_lin4_err: f32 = 0;
    for (0..rows) |r| for (0..n_lin) |c| {
        var acc: f32 = 0;
        for (0..k) |j| acc += f32FromBf16(xs[r * k + j]) * f32FromBf16(wls[c * k + j]);
        max_lin4_err = @max(max_lin4_err, @abs(f32FromBf16(yls[r * n_lin + c]) - acc));
    };
    try std.testing.expect(max_lin4_err < 0.5);
    const yhs4 = y_head.slice(u16, rows * head4.stride());
    var max_head4_err: f32 = 0;
    for (0..rows) |r| for (0..n_head) |c| {
        var acc: f32 = 0;
        for (0..k) |j| acc += f32FromBf16(xs[r * k + j]) * f32FromBf16(whs[c * k + j]);
        max_head4_err = @max(max_head4_err, @abs(f32FromBf16(yhs4[r * head4.stride() + c]) - acc));
    };
    try std.testing.expect(max_head4_err < 0.5);
}
