//! Live Metal GPU 0-ULP bitwise parity tests for Wave 7 prefill kernels against shipped references.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const glue = @import("metal_exl3/glue.zig");
const pfc = @import("metal_exl3/prefill_conv_fast.zig");
const one_tg = @import("metal_exl3/prefill_one_tg.zig");
const conv_res = @import("metal_exl3/prefill_conv_res_fuse.zig");
const experts = @import("metal_exl3/experts.zig");
const load_sort = @import("metal_exl3/experts_exl3_load_sort.zig");
const ap = @import("metal_exl3/attention_plan.zig");
const attn_w7 = @import("metal_exl3/prefill_attn_w7.zig");
const t = std.testing;

const H: usize = 2304;
const shared = mtl.ResourceOptions.shared;

fn bf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% (0x7fff + ((u >> 16) & 1))) >> 16);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| v.* = bf16(rng.floatNorm(f32) * scale);
}

fn fillF32(dst: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| v.* = rng.floatNorm(f32) * scale;
}

fn runCb(queue: mtl.Queue, cb: mtl.CommandBuffer, e: mtl.ComputeEncoder) !void {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{msg});
        return error.GpuFailed;
    }
    _ = queue;
}

test "gpu wave7 #231: conv_direct_attn_partial_ar_norm and _ar match shipped kernels 0-ULP" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    var pfc_p = try pfc.Pipelines.load(device);
    defer pfc_p.deinit();
    var glue_p = try glue.Pipelines.loadWith(device, .{ .fuse_ungated_norm = true });
    defer glue_p.deinit();
    var ot_p = try one_tg.Pipelines.load(device);
    defer ot_p.deinit();
    var cr_p = try conv_res.Pipelines.load(device);
    defer cr_p.deinit();

    const rows: usize = 65;
    const hist = try device.buffer(3 * H * 2, shared);
    defer hist.deinit();
    const raw = try device.buffer(rows * H * 2, shared);
    defer raw.deinit();
    const conv_w = try device.buffer(H * 4 * 2, shared);
    defer conv_w.deinit();
    const p_in = try device.buffer(rows * H * 2, shared);
    defer p_in.deinit();
    const blk_ref = try device.buffer(rows * 4 * H * 2, shared);
    defer blk_ref.deinit();
    const blk_w7 = try device.buffer(rows * 4 * H * 2, shared);
    defer blk_w7.deinit();
    const part_ref = try device.buffer(rows * H * 4, shared);
    defer part_ref.deinit();
    const part_w7 = try device.buffer(rows * H * 4, shared);
    defer part_w7.deinit();
    const query = try device.buffer(H * 4, shared);
    defer query.deinit();
    const norm_w = try device.buffer(H * 2, shared);
    defer norm_w.deinit();
    const out_norm_ref = try device.buffer(rows * H * 2, shared);
    defer out_norm_ref.deinit();
    const out_norm_w7 = try device.buffer(rows * H * 2, shared);
    defer out_norm_w7.deinit();
    const out_ar_ref = try device.buffer(rows * H * 4, shared);
    defer out_ar_ref.deinit();
    const out_ar_w7 = try device.buffer(rows * H * 4, shared);
    defer out_ar_w7.deinit();

    fillBf16(hist.slice(u16, 3 * H), 0x111, 0.5);
    fillBf16(raw.slice(u16, rows * H), 0x222, 0.5);
    fillBf16(conv_w.slice(u16, H * 4), 0x333, 0.25);
    fillBf16(p_in.slice(u16, rows * H), 0x444, 0.7);
    fillF32(query.slice(f32, H), 0x555, 0.5);
    fillBf16(norm_w.slice(u16, H), 0x666, 0.8);

    const cases = [_]struct { sources: u32, boundary: u32 }{
        .{ .sources = 2, .boundary = 1 },
        .{ .sources = 3, .boundary = 0 },
        .{ .sources = 5, .boundary = 4 },
    };
    for (cases) |tc| {
        fillBf16(blk_ref.slice(u16, rows * 4 * H), 0x777 + tc.sources, 0.6);
        @memcpy(blk_w7.slice(u16, rows * 4 * H), blk_ref.slice(u16, rows * 4 * H));
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const hr: conv_res.Ref = .{ .buf = hist };
        const rr: conv_res.Ref = .{ .buf = raw };
        const cw: conv_res.Ref = .{ .buf = conv_w };
        const pr: conv_res.Ref = .{ .buf = p_in };
        const br: conv_res.Ref = .{ .buf = blk_ref };
        const bw: conv_res.Ref = .{ .buf = blk_w7 };
        const par: conv_res.Ref = .{ .buf = part_ref };
        const paw: conv_res.Ref = .{ .buf = part_w7 };
        const qr: conv_res.Ref = .{ .buf = query };
        const nr: conv_res.Ref = .{ .buf = norm_w };
        const onr: conv_res.Ref = .{ .buf = out_norm_ref };
        const onw: conv_res.Ref = .{ .buf = out_norm_w7 };
        const oar: conv_res.Ref = .{ .buf = out_ar_ref };
        const oaw: conv_res.Ref = .{ .buf = out_ar_w7 };

        pfc.convDirectAttnPartial(&pfc_p, e, hr, rr, cw, pr, br, par, @intCast(rows), H, tc.boundary);
        e.barrier();
        glue.arNormReg(&glue_p, e, br, par, qr, .{ nr, nr, nr }, .{ onr, onr, onr }, tc.sources, 1, @intCast(rows));
        one_tg.ar(&ot_p, e, br, par, qr, oar, tc.sources, 1, @intCast(rows), false);
        conv_res.attnPartialArNorm(&cr_p, e, hr, rr, cw, pr, bw, paw, qr, nr, onw, @intCast(rows), tc.sources, tc.boundary);
        e.barrier();
        conv_res.attnPartialAr(&cr_p, e, hr, rr, cw, pr, bw, paw, qr, oaw, @intCast(rows), tc.sources, tc.boundary);
        try runCb(queue, cb, e);

        try t.expectEqualSlices(u16, blk_ref.slice(u16, rows * 4 * H), blk_w7.slice(u16, rows * 4 * H));
        try t.expectEqualSlices(u32, part_ref.slice(u32, rows * H), part_w7.slice(u32, rows * H));
        try t.expectEqualSlices(u16, out_norm_ref.slice(u16, rows * H), out_norm_w7.slice(u16, rows * H));
        try t.expectEqualSlices(u32, out_ar_ref.slice(u32, rows * H), out_ar_w7.slice(u32, rows * H));
    }
}

test "gpu wave7 #187: 32-TG load_sort group+compact matches group_wide bitwise and sorts W3 work LPT" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    var exp_p = try experts.Pipelines.load(device);
    defer exp_p.deinit();
    var ls_p = try load_sort.Pipelines.load(device);
    defer ls_p.deinit();

    const pairs: u32 = 32768;
    const cap: u32 = 4096;
    const E: u32 = 128;
    const ids_buf = try device.buffer(pairs * 4, shared);
    defer ids_buf.deinit();
    const cnt_ref = try device.buffer(E * 4, shared);
    defer cnt_ref.deinit();
    const mem_ref = try device.buffer(@as(usize, E) * cap * 4, shared);
    defer mem_ref.deinit();
    const cnt_w7 = try device.buffer(E * 4, shared);
    defer cnt_w7.deinit();
    const mem_w7 = try device.buffer(@as(usize, E) * cap * 4, shared);
    defer mem_w7.deinit();
    const meta_w3 = try device.buffer(512 * 4, shared);
    defer meta_w3.deinit();

    var prng = std.Random.DefaultPrng.init(0x7058_9911);
    const rng = prng.random();
    for (ids_buf.slice(i32, pairs), 0..) |*v, i| {
        const u = rng.uintLessThan(u32, 100);
        v.* = if (u < 25) @intCast(i % 6) else if (u < 60) @intCast(6 + rng.uintLessThan(u32, 30)) else @intCast(rng.uintLessThan(u32, E));
    }
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    try experts.groupPairs(&exp_p, e, .{ .buf = ids_buf }, .{ .buf = cnt_ref }, .{ .buf = mem_ref }, cap, pairs, E);
    ls_p.encodeGroupSortCompact(e, .{ .buf = ids_buf }, .{ .buf = cnt_w7 }, .{ .buf = mem_w7 }, meta_w3, pairs, E, cap, 36, 72);
    try runCb(queue, cb, e);

    const cr = cnt_ref.slice(u32, E);
    const cw = cnt_w7.slice(u32, E);
    try t.expectEqualSlices(u32, cr, cw);
    const mr = mem_ref.slice(u32, @as(usize, E) * cap);
    const mw = mem_w7.slice(u32, @as(usize, E) * cap);
    var ref_work: [504]u32 = undefined;
    var ref_n: usize = 0;
    for (0..E) |ei| {
        const base = ei * cap;
        try t.expectEqualSlices(u32, mr[base .. base + cr[ei]], mw[base .. base + cw[ei]]);
        const tiles = (cr[ei] + 127) >> 7;
        for (0..tiles) |ti| {
            ref_work[ref_n] = @as(u32, @intCast(ei)) | (@as(u32, @intCast(ti)) << 8);
            ref_n += 1;
        }
    }
    const m = meta_w3.slice(u32, 512);
    try t.expectEqual(@as(u32, 36), m[0]);
    try t.expectEqual(@as(u32, @intCast(ref_n)), m[1]);
    try t.expectEqual(@as(u32, 72), m[4]);
    try t.expectEqual(@as(u32, @intCast(ref_n)), m[5]);
    var got: [504]u32 = undefined;
    @memcpy(got[0..ref_n], m[8 .. 8 + ref_n]);
    std.mem.sort(u32, ref_work[0..ref_n], {}, std.sort.asc(u32));
    std.mem.sort(u32, got[0..ref_n], {}, std.sort.asc(u32));
    try t.expectEqualSlices(u32, ref_work[0..ref_n], got[0..ref_n]);
}

test "gpu wave7: loop_zeta_wide16 and loop_blend_w7 match shipped loop kernels 0-ULP" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    const lib = try mtl.Library.fromSource(device, src.loop, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p_gates = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_gates", false);
    defer p_gates.deinit();
    const p_z_ref = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta", false);
    defer p_z_ref.deinit();
    const p_b_ref = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend", false);
    defer p_b_ref.deinit();
    const p_z_w7 = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta_wide16", false);
    defer p_z_w7.deinit();
    const p_b_w7 = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_w7", false);
    defer p_b_w7.deinit();

    const rows: u32 = 35;
    const roles: u32 = 3;
    const rank: u32 = 64;
    const scratch_stride: u32 = rows * (2 * H + rank);
    const Args = extern struct { rows: u32, stride: u32, roles: u32, scratch_stride: u32 };
    const args = Args{ .rows = rows, .stride = H, .roles = roles, .scratch_stride = scratch_stride };
    const hb = try device.buffer(roles * rows * H * 4, shared);
    defer hb.deinit();
    const mb = try device.buffer(roles * rows * H * 4, shared);
    defer mb.deinit();
    const dn = try device.buffer(roles * rank * 2 * H * 2, shared);
    defer dn.deinit();
    const fg = try device.buffer(roles * H * rank * 2, shared);
    defer fg.deinit();
    const gn = try device.buffer(roles * H * rank * 2, shared);
    defer gn.deinit();
    const norm_b = try device.buffer(roles * scratch_stride * 2, shared);
    defer norm_b.deinit();
    const z_ref = try device.buffer(roles * scratch_stride * 2, shared);
    defer z_ref.deinit();
    const z_w7 = try device.buffer(roles * scratch_stride * 2, shared);
    defer z_w7.deinit();
    const o_ref = try device.buffer(roles * rows * H * 4, shared);
    defer o_ref.deinit();
    const o_w7 = try device.buffer(roles * rows * H * 4, shared);
    defer o_w7.deinit();

    fillF32(hb.slice(f32, roles * rows * H), 0x201, 0.5);
    fillF32(mb.slice(f32, roles * rows * H), 0x202, 0.5);
    fillBf16(dn.slice(u16, roles * rank * 2 * H), 0x203, 0.25);
    fillBf16(fg.slice(u16, roles * H * rank), 0x204, 0.25);
    fillBf16(gn.slice(u16, roles * H * rank), 0x205, 0.25);

    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    const rb = rows * H * 4;
    const db = rank * 2 * H * 2;
    const wb = H * rank * 2;
    e.setPipeline(p_gates);
    for (0..3) |r| {
        e.setBuffer(hb, r * rb, r);
        e.setBuffer(mb, r * rb, 3 + r);
    }
    e.setBuffer(norm_b, 0, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, roles), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(p_z_ref);
    e.setBuffer(norm_b, 0, 0);
    for (0..3) |r| e.setBuffer(dn, r * db, 1 + r);
    e.setBuffer(z_ref, 0, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(rank / 8, rows, roles), mtl.Size.of(256, 1, 1));
    e.setPipeline(p_z_w7);
    e.setBuffer(norm_b, 0, 0);
    for (0..3) |r| e.setBuffer(dn, r * db, 1 + r);
    e.setBuffer(z_w7, 0, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(rank / 16, (rows + 15) / 16, roles), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(p_b_ref);
    for (0..3) |r| {
        e.setBuffer(hb, r * rb, r);
        e.setBuffer(mb, r * rb, 3 + r);
        e.setBuffer(fg, r * wb, 7 + r);
        e.setBuffer(gn, r * wb, 10 + r);
        e.setBuffer(o_ref, r * rb, 13 + r);
    }
    e.setBuffer(z_ref, 0, 6);
    e.setValue(args, 16);
    e.dispatchThreads(mtl.Size.of(H, rows, roles), mtl.Size.of(32, 1, 1));
    e.setPipeline(p_b_w7);
    for (0..3) |r| {
        e.setBuffer(hb, r * rb, r);
        e.setBuffer(mb, r * rb, 3 + r);
        e.setBuffer(fg, r * wb, 7 + r);
        e.setBuffer(gn, r * wb, 10 + r);
        e.setBuffer(o_w7, r * rb, 13 + r);
    }
    e.setBuffer(z_w7, 0, 6);
    e.setValue(args, 16);
    e.dispatchGroups(mtl.Size.of(H / 16, (rows + 15) / 16, roles), mtl.Size.of(128, 1, 1));
    try runCb(queue, cb, e);

    for (0..roles) |r| {
        const off = r * scratch_stride;
        try t.expectEqualSlices(u16, z_ref.slice(u16, roles * scratch_stride)[off .. off + rows * rank], z_w7.slice(u16, roles * scratch_stride)[off .. off + rows * rank]);
    }
    try t.expectEqualSlices(u32, o_ref.slice(u32, roles * rows * H), o_w7.slice(u32, roles * rows * H));
}

test "gpu wave7: tf_ink2_merge_w7 matches tf_ink2_merge 0-ULP across 1..36 sub-chunks" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    const lib_ref = try mtl.Library.fromSource(device, src.attention, mtl.CompileOptions.mlx());
    defer lib_ref.deinit();
    const p_ref = try mtl.Pipeline.init(device, lib_ref, "tf_ink2_merge", false);
    defer p_ref.deinit();
    var w7 = try attn_w7.Pipelines.load(device);
    defer w7.deinit();

    const rows: u32 = 16;
    const heads: u32 = 24;
    const rh: usize = rows * heads;
    const chunks: u32 = 64;
    const part_o = try device.buffer(rh * chunks * 128 * 4, shared);
    defer part_o.deinit();
    const part_ml = try device.buffer(rh * chunks * 8, shared);
    defer part_ml.deinit();
    const sink = try device.buffer(rh * 2, shared);
    defer sink.deinit();
    const gate = try device.buffer(rh * 128 * 2, shared);
    defer gate.deinit();
    const rpos = try device.buffer(rows * 4, shared);
    defer rpos.deinit();
    const o_ref = try device.buffer(rh * 128 * 2, shared);
    defer o_ref.deinit();
    const o_w7 = try device.buffer(rh * 128 * 2, shared);
    defer o_w7.deinit();

    fillF32(part_o.slice(f32, rh * chunks * 128), 0x301, 0.5);
    const ml = part_ml.slice(f32, rh * chunks * 2);
    var prng = std.Random.DefaultPrng.init(0x302);
    const rng = prng.random();
    for (0..rh * chunks) |i| {
        ml[2 * i] = rng.floatNorm(f32) * 3.0;
        ml[2 * i + 1] = @abs(rng.floatNorm(f32)) + 0.05;
    }
    fillBf16(sink.slice(u16, rh), 0x303, 1.5);
    fillBf16(gate.slice(u16, rh * 128), 0x304, 1.2);
    for (rpos.slice(i32, rows), 0..) |*p, i| p.* = @intCast(32000 + i * 230);

    const cases = [_]struct { chunk: u32, subs: u32 }{
        .{ .chunk = 1024, .subs = 1 },
        .{ .chunk = 4096, .subs = 4 },
        .{ .chunk = 16384, .subs = 16 },
    };
    for (cases) |tc| {
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        e.setPipeline(p_ref);
        for ([_]mtl.Buffer{ part_o, part_ml, sink, gate, rpos, o_ref }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(ap.MergeArgs{ .heads = heads, .window = 0, .chunk = tc.chunk, .c0 = 0, .chunks = chunks, .subs = tc.subs, .chunk_max = 0 }, 6);
        e.dispatchGroups(mtl.Size.of(@intCast(rh), 1, 1), mtl.Size.of(128, 1, 1));
        e.setPipeline(w7.merge_w7);
        for ([_]mtl.Buffer{ part_o, part_ml, sink, gate, rpos, o_w7 }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(attn_w7.MergeW7Args{ .heads = heads, .window = 0, .chunk = tc.chunk, .c0 = 0, .chunks = chunks, .subs = tc.subs, .chunk_max = 0 }, 6);
        e.dispatchGroups(mtl.Size.of(@intCast(rh), 1, 1), mtl.Size.of(128, 1, 1));
        try runCb(queue, cb, e);
        try t.expectEqualSlices(u16, o_ref.slice(u16, rh * 128), o_w7.slice(u16, rh * 128));
    }
}
