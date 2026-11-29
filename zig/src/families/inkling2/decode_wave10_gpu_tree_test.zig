//! Metal GPU 0-ULP parity and microbench for Decode Wave 10 Lever 1 (TF_INK_TREE_CONV_FUSE_W10).
const std = @import("std");
const mtl = @import("metal");
const df2_tree = @import("dflash2_tree.zig");
const tree_ops = @import("metal_exl3/tree_ops.zig");
const tree_w10 = @import("metal_exl3/decode_tree_conv_w10.zig");

const H: u32 = 2304;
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

var rng_s: u32 = 0xD1B54A35;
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
fn submit(cb: mtl.CommandBuffer) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("decode_wave10_gpu_tree_test: {s}", .{msg});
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

fn treeParentsFor(n: u32, deep: bool, out: *[16]i32) []const i32 {
    const p1 = [_]i32{-1};
    const p2 = [_]i32{ -1, 0 };
    const p4 = [_]i32{ -1, 0, 0, 1 };
    const p7 = [_]i32{ -1, 0, 1, 0, 2, 3, 4 };
    const p8_branch = [_]i32{ -1, 0, 0, 1, 1, 2, 3, 5 };
    const p8_deep = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6 };
    const p16 = [_]i32{ -1, 0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 8, 9, 10, 11 };
    const chosen: []const i32 = switch (n) {
        1 => &p1,
        2 => &p2,
        4 => &p4,
        7 => &p7,
        8 => if (deep) &p8_deep else &p8_branch,
        else => &p16,
    };
    @memcpy(out[0..chosen.len], chosen);
    return out[0..chosen.len];
}

test "decode wave 10 gpu: lever 1 tree_conv_fuse_w10 0-ULP parity" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();

    var to_ref = try tree_ops.Pipelines.load(dev);
    defer to_ref.deinit();
    var tw10 = try tree_w10.Pipelines.load(dev);
    defer tw10.deinit();

    const max_r: usize = 64;
    const max_segs: usize = 8;
    const b_raw = try dev.buffer(max_r * H * 2, shared);
    defer b_raw.deinit();
    const b_cw = try dev.buffer(H * 4 * 2, shared);
    defer b_cw.deinit();
    const b_pin = try dev.buffer(max_r * H * 2, shared);
    defer b_pin.deinit();
    const b_part_in = try dev.buffer(max_r * H * 4, shared);
    defer b_part_in.deinit();
    const b_blk_r = try dev.buffer(max_r * 4 * H * 2, shared);
    defer b_blk_r.deinit();
    const b_blk_c = try dev.buffer(max_r * 4 * H * 2, shared);
    defer b_blk_c.deinit();
    const b_part_r = try dev.buffer(max_r * H * 4, shared);
    defer b_part_r.deinit();
    const b_part_c = try dev.buffer(max_r * H * 4, shared);
    defer b_part_c.deinit();
    const b_pout_r = try dev.buffer(max_r * H * 2, shared);
    defer b_pout_r.deinit();
    const b_pout_c = try dev.buffer(max_r * H * 2, shared);
    defer b_pout_c.deinit();
    const b_hist_init = try dev.buffer(max_segs * 3 * H * 2, shared);
    defer b_hist_init.deinit();
    const b_hist_r = try dev.buffer(max_segs * 3 * H * 2, shared);
    defer b_hist_r.deinit();
    const b_hist_c = try dev.buffer(max_segs * 3 * H * 2, shared);
    defer b_hist_c.deinit();
    const b_stg_r = try dev.buffer(max_segs * 19 * H * 2, shared);
    defer b_stg_r.deinit();
    const b_stg_c = try dev.buffer(max_segs * 19 * H * 2, shared);
    defer b_stg_c.deinit();
    const b_segs_r = try dev.buffer(max_segs * @sizeOf(ConvSeg), shared);
    defer b_segs_r.deinit();
    const b_segs_c = try dev.buffer(max_segs * @sizeOf(ConvSeg), shared);
    defer b_segs_c.deinit();
    const b_tsegs = try dev.buffer(max_segs * @sizeOf(df2_tree.TreeSeg), shared);
    defer b_tsegs.deinit();

    fillBf16(b_raw, max_r * H, 0.5);
    fillBf16(b_cw, H * 4, 0.5);
    fillBf16(b_pin, max_r * H, 1.0);
    fillF32(b_part_in, max_r * H, 1.0);
    fillBf16(b_hist_init, max_segs * 3 * H, 1.0);

    const cases = [_]struct { rows: u32, segs: u32, seg_r: u32, deep: bool }{
        .{ .rows = 1, .segs = 1, .seg_r = 1, .deep = false },
        .{ .rows = 2, .segs = 1, .seg_r = 2, .deep = false },
        .{ .rows = 4, .segs = 1, .seg_r = 4, .deep = false },
        .{ .rows = 7, .segs = 1, .seg_r = 7, .deep = false },
        .{ .rows = 8, .segs = 1, .seg_r = 8, .deep = false },
        .{ .rows = 8, .segs = 1, .seg_r = 8, .deep = true },
        .{ .rows = 16, .segs = 1, .seg_r = 16, .deep = false },
        .{ .rows = 32, .segs = 4, .seg_r = 8, .deep = false },
        .{ .rows = 56, .segs = 7, .seg_r = 8, .deep = false },
    };

    for (cases) |cs| {
        const rows = cs.rows;
        const n_segs = cs.segs;
        const ts_slice = b_tsegs.slice(df2_tree.TreeSeg, max_segs);
        var pbuf: [16]i32 = undefined;
        const parents = treeParentsFor(cs.seg_r, cs.deep, &pbuf);
        const meta = try df2_tree.buildMeta(parents, 64);
        for (0..n_segs) |si| ts_slice[si] = meta.toSeg(@intCast(si * cs.seg_r));

        inline for (.{ 0, 1 }) |commit_v| {
            inline for (.{ 0, 2 }) |boundary_v| {
                const seg_r_sl = b_segs_r.slice(ConvSeg, max_segs);
                const seg_c_sl = b_segs_c.slice(ConvSeg, max_segs);
                for (0..n_segs) |si| {
                    const row0 = si * cs.seg_r;
                    seg_r_sl[si] = .{ .hist0 = b_hist_r.gpuAddress() + si * 3 * H * 2, .raw0 = b_raw.gpuAddress() + row0 * H * 2, .staged0 = b_stg_r.gpuAddress() + si * 19 * H * 2, .rows = cs.seg_r, .commit = commit_v };
                    seg_c_sl[si] = .{ .hist0 = b_hist_c.gpuAddress() + si * 3 * H * 2, .raw0 = b_raw.gpuAddress() + row0 * H * 2, .staged0 = b_stg_c.gpuAddress() + si * 19 * H * 2, .rows = cs.seg_r, .commit = commit_v };
                }
                const resetHist = struct {
                    fn f(init: mtl.Buffer, hr: mtl.Buffer, hc: mtl.Buffer, sr: mtl.Buffer, sc: mtl.Buffer, br: mtl.Buffer, bc: mtl.Buffer, ns: usize, rr: usize) void {
                        @memcpy(hr.slice(u16, ns * 3 * H), init.slice(u16, ns * 3 * H));
                        @memcpy(hc.slice(u16, ns * 3 * H), init.slice(u16, ns * 3 * H));
                        @memset(sr.slice(u16, ns * 19 * H), 0xA5A5);
                        @memset(sc.slice(u16, ns * 19 * H), 0xA5A5);
                        @memset(br.slice(u16, rr * 4 * H), 0x5A5A);
                        @memset(bc.slice(u16, rr * 4 * H), 0x5A5A);
                    }
                }.f;

                resetHist(b_hist_init, b_hist_r, b_hist_c, b_stg_r, b_stg_c, b_blk_r, b_blk_c, n_segs, rows);
                {
                    const cb = q.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResources(&.{ b_hist_r.id, b_hist_c.id, b_stg_r.id, b_stg_c.id, b_raw.id }, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
                    tree_ops.stageConvMlpPartialTree(&to_ref, e, .{ .buf = b_segs_r, .off = 0 }, .{ .buf = b_tsegs, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_part_in, .off = 0 }, .{ .buf = b_pout_r, .off = 0 }, n_segs, H);
                    tw10.encodeStageConvMlpPartialTree(e, .{ .buf = b_segs_c, .off = 0 }, .{ .buf = b_tsegs, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_part_in, .off = 0 }, .{ .buf = b_pout_c, .off = 0 }, n_segs, H);
                    e.end();
                    _ = try submit(cb);
                    try expectU16Eq(b_pout_r, b_pout_c, rows * H, "tree_mlp_post.p_out");
                    try expectU16Eq(b_stg_r, b_stg_c, n_segs * 19 * H, "tree_mlp_post.staged");
                    try expectU16Eq(b_hist_r, b_hist_c, n_segs * 3 * H, "tree_mlp_post.hist");
                }

                resetHist(b_hist_init, b_hist_r, b_hist_c, b_stg_r, b_stg_c, b_blk_r, b_blk_c, n_segs, rows);
                {
                    const cb = q.commandBuffer();
                    const e = cb.compute(.concurrent);
                    e.useResources(&.{ b_hist_r.id, b_hist_c.id, b_stg_r.id, b_stg_c.id, b_raw.id }, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
                    tree_ops.stageConvAttnPartialTree(&to_ref, e, .{ .buf = b_segs_r, .off = 0 }, .{ .buf = b_tsegs, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_pin, .off = 0 }, .{ .buf = b_blk_r, .off = 0 }, .{ .buf = b_part_r, .off = 0 }, n_segs, H, boundary_v);
                    tw10.encodeStageConvAttnPartialTree(e, .{ .buf = b_segs_c, .off = 0 }, .{ .buf = b_tsegs, .off = 0 }, .{ .buf = b_cw, .off = 0 }, .{ .buf = b_raw, .off = 0 }, .{ .buf = b_pin, .off = 0 }, .{ .buf = b_blk_c, .off = 0 }, .{ .buf = b_part_c, .off = 0 }, n_segs, H, boundary_v);
                    e.end();
                    _ = try submit(cb);
                    try expectU32Eq(b_part_r, b_part_c, rows * H, "tree_attn_post.partial");
                    try expectU16Eq(b_blk_r, b_blk_c, rows * 4 * H, "tree_attn_post.blocks");
                    try expectU16Eq(b_stg_r, b_stg_c, n_segs * 19 * H, "tree_attn_post.staged");
                    try expectU16Eq(b_hist_r, b_hist_c, n_segs * 3 * H, "tree_attn_post.hist");
                }
            }
        }
    }
}
