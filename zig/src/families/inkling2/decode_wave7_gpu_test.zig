//! Live Metal GPU 0-ULP bit-exact parity test for Decode Wave 7 TF_INK_DECODE_CB_BATCH group_compact_w7.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const experts = @import("metal_exl3/experts.zig");
const cb_w7 = @import("metal_exl3/experts_exl3_cb_w7.zig");
const t = std.testing;
const shared = mtl.ResourceOptions.shared;

const H: u32 = 2304;
const INTER: u32 = 1152;
const E: u32 = 128;
const UNITS_META_WORDS: usize = 144;
const UNITS_ACTIVE_WORD: usize = 16;
const CompactArgs = extern struct { experts: u32, gu_tiles: u32, down_tiles: u32 };

fn submit(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("decode_wave7_gpu_test: {s}", .{msg});
        return error.GpuFailed;
    }
}

var rng_state: u64 = 0x9e3779b97f4a7c15;
fn nextU32() u32 {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return @truncate(rng_state);
}

test "decode wave 7 gpu: lever 4a group_compact_w7 0-ULP parity across tile_w 32 and 64" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var exp = try experts.Pipelines.load(dev);
    defer exp.deinit();
    const u_lib = try mtl.Library.fromSource(dev, src.experts_exl3_units, mtl.CompileOptions.mlx());
    defer u_lib.deinit();
    const p_cmp = try mtl.Pipeline.init(dev, u_lib, "tf_exl3_units_compact", false);
    defer p_cmp.deinit();
    var gw7 = try cb_w7.GroupW7.load(dev);
    defer gw7.deinit();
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
    const b_meta_c = try dev.buffer(UNITS_META_WORDS * 4, shared);
    defer b_meta_c.deinit();
    const b_meta_t = try dev.buffer(UNITS_META_WORDS * 4, shared);
    defer b_meta_t.deinit();
    for ([_]u32{ 8, 56, 112, 224, 256, 384, 448, 512 }) |pairs| {
        for ([_]u32{ 0, 1, 2 }) |pat| {
            const ids = b_ids.slice(u32, pairs);
            for (ids, 0..) |*v, i| {
                v.* = switch (pat) {
                    0 => nextU32() % E,
                    1 => 42,
                    else => @intCast((i * 17) % E),
                };
            }
            const tw: u32 = if ((pat & 1) == 0) 64 else 32;
            const gu_tiles = INTER / tw;
            const dn_tiles = H / tw;
            @memset(b_meta_c.slice(u32, UNITS_META_WORDS), 0);
            @memset(b_meta_t.slice(u32, UNITS_META_WORDS), 0);
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            try experts.groupPairs(&exp, e, .{ .buf = b_ids, .off = 0 }, .{ .buf = b_cnt_c, .off = 0 }, .{ .buf = b_mem_c, .off = 0 }, cap, pairs, E);
            e.barrier();
            e.setPipeline(p_cmp);
            e.setBuffer(b_cnt_c, 0, 0);
            e.setBuffer(b_meta_c, 0, 1);
            e.setValue(CompactArgs{ .experts = E, .gu_tiles = gu_tiles, .down_tiles = dn_tiles }, 2);
            e.dispatchThreads(mtl.Size.of(32, 1, 1), mtl.Size.of(32, 1, 1));
            e.barrier();
            gw7.encode(e, .{ .buf = b_ids, .off = 0 }, .{ .buf = b_cnt_t, .off = 0 }, .{ .buf = b_mem_t, .off = 0 }, b_meta_t, pairs, cap, E, gu_tiles, dn_tiles);
            e.end();
            try submit(cb);
            try t.expectEqualSlices(u32, b_cnt_c.slice(u32, E), b_cnt_t.slice(u32, E));
            const mc = b_meta_c.slice(u32, UNITS_META_WORDS);
            const mt = b_meta_t.slice(u32, UNITS_META_WORDS);
            try t.expectEqualSlices(u32, mc[0..9], mt[0..9]);
            const n_act = mc[1];
            try t.expectEqualSlices(u32, mc[UNITS_ACTIVE_WORD..][0..n_act], mt[UNITS_ACTIVE_WORD..][0..n_act]);
            for (0..E) |ex| {
                const c = b_cnt_c.slice(u32, E)[ex];
                if (c > 0) {
                    const base = ex * cap;
                    try t.expectEqualSlices(u32, b_mem_c.slice(u32, E * cap)[base..][0..c], b_mem_t.slice(u32, E * cap)[base..][0..c]);
                }
            }
        }
    }
}
