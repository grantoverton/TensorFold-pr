//! Host unit tests for Inkling 2 Mini on-GPU histogram sampling math, PRNG, eligibility and accept.
const std = @import("std");
const lanes = @import("lanes");
const sp = @import("sample_plan.zig");
const sref = @import("sample_ref.zig");

const t = std.testing;
const gpa = t.allocator;

test "canGpuSample requires enabled flag, valid positive temperature and no host-only features" {
    const valid: lanes.Sampling = .{ .seed = 7, .temperature = 0.7, .top_k = 40, .top_p = 0.95, .min_p = 0.05 };
    try t.expect(!sp.canGpuSample(false, valid, false, false, false, false));
    try t.expect(sp.canGpuSample(true, valid, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, null, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = 0.0 }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = -0.1 }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = std.math.nan(f64) }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = std.math.inf(f64) }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = 0.7, .top_p = -0.1 }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = 0.7, .min_p = -0.01 }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, .{ .seed = 7, .temperature = 0.7, .min_p = 1.1 }, false, false, false, false));
    try t.expect(!sp.canGpuSample(true, valid, true, false, false, false));
    try t.expect(!sp.canGpuSample(true, valid, false, true, false, false));
    try t.expect(!sp.canGpuSample(true, valid, false, false, true, false));
    try t.expect(!sp.canGpuSample(true, valid, false, false, false, true));
}

test "SplitMix64 keyBase and raceUniform match lanes.gpu_full bit for bit and stay deterministic" {
    const seeds = [_]u64{ 0, 1, 42, 0x1234_5678_9abc_def0, (@as(u64, 1) << 63) | 99 };
    const positions = [_]u32{ 0, 1, 17, 1024, 99999 };
    const ids = [_]u32{ 0, 1, 7, 1023, 199999, 200057 };
    for (seeds) |seed| for (positions) |pos| {
        const kb = sp.keyBase(seed, pos);
        for (ids) |id| {
            const u = sp.raceUniform(kb, id);
            try t.expect(u > 0.0 and u < 1.0);
            try t.expectEqual(lanes.gpu_full.raceUniform(seed, pos, id), u);
            try t.expectEqual(u, sp.raceUniform(sp.keyBase(seed, pos), id));
        }
    };
}

test "floatKey and histBin preserve strict monotonic ordering across negative, zero and tail values" {
    const vals = [_]f32{ -30.0, -20.5, -1.0, -0.0, 0.0, 0.001, 1.0, 15.0, 30.0 };
    for (0..vals.len - 1) |i| {
        try t.expect(sp.floatKey(vals[i]) < sp.floatKey(vals[i + 1]));
        try t.expectEqual(@as(u32, @bitCast(vals[i])), @as(u32, @bitCast(sp.keyToFloat(sp.floatKey(vals[i])))));
    }
    const rmax: f32 = 12.0;
    try t.expectEqual(@as(usize, 0), sp.histBin(rmax, rmax));
    try t.expectEqual(@as(usize, sp.hist_bins - 1), sp.histBin(rmax, rmax - 20.0));
    try t.expectEqual(@as(usize, sp.hist_bins - 1), sp.histBin(rmax, rmax - 50.0));
    var prev_b: usize = 0;
    var step: usize = 0;
    while (step <= 400) : (step += 1) {
        const v = rmax - @as(f32, @floatFromInt(step)) * 0.06;
        const b = sp.histBin(rmax, v);
        try t.expect(b >= prev_b and b < sp.hist_bins);
        prev_b = b;
    }
}

test "histogram search fast-exits on greedy, top_k=1, single-admitted min_p and pure temp+min_p" {
    var logits: [2048]f32 = @splat(-10.0);
    logits[137] = 5.0;
    logits[1500] = 5.0;
    const greedy = sref.sampleRow(&logits, sp.greedyRowParams());
    try t.expectEqual(sp.cutoff_greedy, greedy.cutoff.mode);
    try t.expectEqual(@as(u32, 137), greedy.token);

    const k1 = sref.sampleRow(&logits, sp.rowParamsFrom(.{ .seed = 9, .temperature = 0.8, .top_k = 1, .top_p = 0.9 }, 5));
    try t.expectEqual(sp.cutoff_greedy, k1.cutoff.mode);
    try t.expectEqual(@as(u32, 137), k1.token);

    logits[1500] = -2.0;
    const sharp_minp = sref.sampleRow(&logits, sp.rowParamsFrom(.{ .seed = 9, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.2 }, 5));
    try t.expectEqual(sp.cutoff_greedy, sharp_minp.cutoff.mode);
    try t.expectEqual(@as(u32, 137), sharp_minp.token);

    logits[1500] = 4.5;
    const pure_tm = sref.sampleRow(&logits, sp.rowParamsFrom(.{ .seed = 9, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.1 }, 5));
    try t.expectEqual(sp.cutoff_race, pure_tm.cutoff.mode);
    try t.expectEqual(@as(u32, 0), pure_tm.cutoff.top_key);
    try t.expectEqual(@as(u32, 0xffff_ffff), pure_tm.cutoff.cut_id);
    try t.expect(pure_tm.token == 137 or pure_tm.token == 1500);
}

test "exact histogram top_k, top_p and min_p cutoffs match lanes.gpu_full across regimes" {
    const n: usize = 4096;
    const logits = try gpa.alloc(f32, n);
    defer gpa.free(logits);
    var rng = std.Random.DefaultPrng.init(0x5a5a_1337);
    const rand = rng.random();
    for (logits, 0..) |*l, i| {
        const base: f32 = -12.0 + rand.float(f32) * 8.0;
        l.* = if (i < 64) 6.0 - @as(f32, @floatFromInt(i)) * 0.15 + rand.float(f32) * 0.04 else base;
    }
    const cases = [_]lanes.Sampling{
        .{ .seed = 11, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
        .{ .seed = 12, .temperature = 0.7, .top_k = 40, .top_p = 1.0, .min_p = 0.0 },
        .{ .seed = 13, .temperature = 0.8, .top_k = 0, .top_p = 0.95, .min_p = 0.0 },
        .{ .seed = 14, .temperature = 0.6, .top_k = 20, .top_p = 0.9, .min_p = 0.05 },
        .{ .seed = 15, .temperature = 1.2, .top_k = 2000, .top_p = 0.85, .min_p = 0.02 },
    };
    for (cases) |s| {
        for ([_]u32{ 0, 7, 19, 103 }) |pos| {
            const got = sref.sampleRow(logits, sp.rowParamsFrom(s, pos));
            const want = try lanes.gpu_full.draw(gpa, logits, s, pos, null);
            try t.expectEqual(want, got.token);
        }
    }
}

test "degenerate >512 uniform tie bisection enforces exact top_k and top_p cutoffs" {
    const n: usize = 2048;
    const logits = try gpa.alloc(f32, n);
    defer gpa.free(logits);
    @memset(logits, 1.5);
    const sk: lanes.Sampling = .{ .seed = 77, .temperature = 1.0, .top_k = 700, .top_p = 1.0, .min_p = 0.0 };
    const ck = sref.sampleRow(logits, sp.rowParamsFrom(sk, 3));
    try t.expectEqual(sp.floatKey(1.5), ck.cutoff.top_key);
    try t.expectEqual(@as(u32, 699), ck.cutoff.top_id);
    try t.expect(ck.token < 700);
    try t.expectEqual(try lanes.gpu_full.draw(gpa, logits, sk, 3, null), ck.token);

    const sp_rule: lanes.Sampling = .{ .seed = 77, .temperature = 1.0, .top_k = 0, .top_p = 0.5, .min_p = 0.0 };
    const cp = sref.sampleRow(logits, sp.rowParamsFrom(sp_rule, 4));
    try t.expectEqual(sp.floatKey(1.5), cp.cutoff.cut_key);
    try t.expectEqual(@as(u32, 1023), cp.cutoff.cut_id);
    try t.expect(cp.token < 1024);
    try t.expectEqual(try lanes.gpu_full.draw(gpa, logits, sp_rule, 4, null), cp.token);
}

test "empirical distribution over 10000 draws matches exact filtered softmax" {
    var logits: [64]f32 = @splat(-30.0);
    const active = [_]f32{ 3.0, 2.4, 2.0, 1.5, 1.0, 0.2 };
    for (active, 0..) |v, i| logits[i] = v;
    const s: lanes.Sampling = .{ .seed = 2026, .temperature = 0.8, .top_k = 5, .top_p = 0.92, .min_p = 0.05 };
    var shards: [sp.max_shards]sp.ShardStat = undefined;
    const cfg0 = sp.rowParamsFrom(s, 0);
    sref.sampleMass(&logits, cfg0, shards[0..1]);
    const cutoff = sref.sampleSearch(&logits, cfg0, shards[0..1]);
    var weights: [64]f64 = @splat(0.0);
    var total_w: f64 = 0.0;
    for (0..64) |i| {
        const z = logits[i] * cfg0.inv_t;
        const k = sp.floatKey(z);
        if (z >= cutoff.eff_lo and sp.atOrBefore(k, @intCast(i), cutoff.top_key, cutoff.top_id) and sp.atOrBefore(k, @intCast(i), cutoff.cut_key, cutoff.cut_id)) {
            weights[i] = @exp(@as(f64, z - cutoff.rmax));
            total_w += weights[i];
        }
    }
    var counts: [64]u32 = @splat(0);
    const draws: usize = 10000;
    for (0..draws) |pos| {
        const tok = sref.sampleDraw(&logits, sp.rowParamsFrom(s, @intCast(pos)), shards[0..1], cutoff);
        try t.expect(weights[tok] > 0.0);
        counts[tok] += 1;
    }
    var chi2: f64 = 0.0;
    var df: usize = 0;
    for (0..64) |i| if (weights[i] > 0.0) {
        const expected = @as(f64, @floatFromInt(draws)) * (weights[i] / total_w);
        const diff = @as(f64, @floatFromInt(counts[i])) - expected;
        chi2 += (diff * diff) / expected;
        df += 1;
    };
    try t.expect(df >= 3);
    try t.expect(chi2 < 25.0);
}

test "acceptPath matches lanes.accept.acceptPath on chains, trees and stop tokens" {
    const tokens = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const sampled = [_]u32{ 20, 30, 99, 40, 60, 70, 80, 999 };
    var chain_w: sp.AcceptWindow = .{ .row_base = 0, .n_rows = 4, .n_stops = 0 };
    chain_w.parents[0] = -1;
    chain_w.parents[1] = 0;
    chain_w.parents[2] = 1;
    chain_w.parents[3] = 2;
    const cr = sp.acceptPath(&tokens, &sampled, chain_w);
    const ref_c = try lanes.accept.acceptPath(gpa, tokens[0..4], chain_w.parents[0..4], sampled[0..4]);
    defer gpa.free(ref_c);
    try t.expectEqualSlices(u32, ref_c, cr.path[0..cr.keep_len]);
    try t.expectEqual(@as(u32, 99), cr.bonus_token);
    try t.expectEqual(@as(u32, 0), cr.stop_hit);

    var tree_w: sp.AcceptWindow = .{ .row_base = 4, .n_rows = 4, .n_stops = 1 };
    tree_w.parents[0] = -1;
    tree_w.parents[1] = 0;
    tree_w.parents[2] = 0;
    tree_w.parents[3] = 2;
    tree_w.stops[0] = 80;
    const sampled_tree = [_]u32{ 0, 0, 0, 0, 70, 99, 80, 123 };
    const tr = sp.acceptPath(&tokens, &sampled_tree, tree_w);
    try t.expectEqual(@as(u32, 2), tr.keep_len);
    try t.expectEqualSlices(u32, &.{ 0, 2 }, tr.path[0..tr.keep_len]);
    try t.expectEqual(@as(u32, 80), tr.bonus_token);
    try t.expectEqual(@as(u32, 1), tr.stop_hit);
}

test "decideBatch drops write_logits for eligible sampled batches and preserves host fallbacks" {
    const det: sp.SlotFlags = .{ .sampling = null, .has_masks = false, .has_logprobs = false };
    const samp: sp.SlotFlags = .{ .sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 40, .top_p = 0.95 }, .has_masks = false, .has_logprobs = false };
    const masked: sp.SlotFlags = .{ .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = true, .has_logprobs = false };
    const lp: sp.SlotFlags = .{ .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = false, .has_logprobs = true };
    const pen: sp.SlotFlags = .{ .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = false, .has_logprobs = false, .has_penalties = true };
    const bias: sp.SlotFlags = .{ .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = false, .has_logprobs = false, .has_logit_bias = true };

    const off = sp.decideBatch(&.{samp}, false);
    try t.expect(!off.any_gpu_sample and off.any_logits);

    const pure = sp.decideBatch(&.{ det, samp }, true);
    try t.expect(pure.any_gpu_sample and pure.any_argmax and !pure.any_logits);

    for ([_]sp.SlotFlags{ masked, lp, pen, bias }) |host_slot| {
        const mixed = sp.decideBatch(&.{ samp, host_slot }, true);
        try t.expect(mixed.any_gpu_sample and mixed.any_logits);
        const only = sp.decideBatch(&.{host_slot}, true);
        try t.expect(!only.any_gpu_sample and only.any_logits);
    }
}
