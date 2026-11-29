//! Host-only env, ABI, shader inventory and bit-exact FP32/BF16 parity tests for Inkling 2 Mini small-kernel fusions.
const std = @import("std");
const p = @import("small_fuse_plan.zig");
const post_shader = @import("inkling2_exl3_metal").small_fuse_post;
const router_shader = @import("inkling2_exl3_metal").small_fuse_router;
const env = @import("sys").environment;
const t = std.testing;

const test_rows = [_]usize{ 1, 4, 8, 16, 32, 64 };

fn randBf16(rnd: std.Random) u16 {
    const v = (rnd.float(f32) * 2.0 - 1.0) * 3.5;
    return p.bf16Bits(v);
}

fn randF32(rnd: std.Random) f32 {
    return (rnd.float(f32) * 2.0 - 1.0) * 3.5;
}

test "small_fuse: env flags default off, accept 0 or 1 and reject invalid values" {
    inline for (.{ p.env_mlp_post, p.env_ar_norm, p.env_gate_norm, p.env_router }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(false, try env.value(bool, name, raw, false));
        try t.expectEqual(false, try env.value(bool, name, "0", false));
        try t.expectEqual(true, try env.value(bool, name, "1", false));
        for ([_][]const u8{ "2", "true", "yes", "-1" }) |raw| {
            try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
        }
    }
    const off: p.Flags = .{};
    try t.expect(!off.any() and !off.wantsPostLib() and !off.wantsRouterLib());
    try t.expect((p.Flags{ .mlp_post = true }).wantsPostLib());
    try t.expect(!(p.Flags{ .mlp_post = true }).wantsRouterLib());
    try t.expect((p.Flags{ .router = true }).wantsRouterLib());
    try t.expect(!(p.Flags{ .router = true }).wantsPostLib());
}

test "small_fuse: ABI struct sizes, alignments and Metal shader exports match" {
    try t.expectEqual(@as(usize, 24), @sizeOf(p.PostConvSegsArgs));
    try t.expectEqual(@as(usize, 0), @offsetOf(p.PostConvSegsArgs, "raw_base"));
    try t.expectEqual(@as(usize, 8), @offsetOf(p.PostConvSegsArgs, "width"));
    try t.expectEqual(@as(usize, 12), @offsetOf(p.PostConvSegsArgs, "n_segs"));
    try t.expectEqual(@as(usize, 16), @offsetOf(p.PostConvSegsArgs, "boundary"));
    try t.expectEqual(@as(usize, 12), @sizeOf(p.PostConvStaticArgs));
    try t.expectEqual(@as(usize, 12), @sizeOf(p.ArNormArgs));
    try t.expectEqual(@as(usize, 16), @sizeOf(p.LoopArgs));
    try t.expectEqual(@as(usize, 4), @sizeOf(p.RouteArgs));
    try t.expectEqual(@as(usize, 12), @sizeOf(p.RouteCompactArgs));
    try t.expectEqual(@as(usize, 20), @sizeOf(p.GroupCompactArgs));
    try t.expect(std.mem.indexOf(u8, post_shader, "#pragma METAL fp contract(off)") != null);
    try t.expect(std.mem.indexOf(u8, router_shader, "#pragma METAL fp contract(off)") != null);
    for (p.post_symbols) |sym| try t.expectEqual(@as(usize, 1), std.mem.count(u8, post_shader, sym));
    for (p.router_symbols) |sym| {
        const needle = try std.fmt.allocPrint(t.allocator, "kernel void {s}(", .{sym});
        defer t.allocator.free(needle);
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, router_shader, needle));
    }
}

test "small_fuse: stage_conv + mlp_partial and attention_partial bit-exact across rows 1..64" {
    var prng = std.Random.DefaultPrng.init(0x51a7_0001);
    const rnd = prng.random();
    const width: usize = 64;
    var weight: [width * 4]u16 = undefined;
    for (&weight) |*w| w.* = randBf16(rnd);
    for (test_rows) |rows| {
        for ([_]bool{ false, true }) |commit| {
            var hist_u: [3 * width]u16 = undefined;
            for (&hist_u) |*x| x.* = randBf16(rnd);
            var hist_f = hist_u;
            const raw = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(raw);
            const partial_in = try t.allocator.alloc(f32, rows * width);
            defer t.allocator.free(partial_in);
            for (raw) |*x| x.* = randBf16(rnd);
            for (partial_in) |*x| x.* = randF32(rnd);
            const staged_u = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_u);
            const staged_f = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_f);
            const conv_tmp = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(conv_tmp);
            const p_u = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(p_u);
            const p_f = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(p_f);

            p.stageConvStaticStep(&hist_u, raw, &weight, staged_u, conv_tmp, rows, width, commit);
            for (0..rows * width) |i| p_u[i] = p.bf16Bits(partial_in[i] + p.bf16ToF32(conv_tmp[i]));
            p.fusedStageConvMlpPartial(&hist_f, raw, &weight, staged_f, partial_in, p_f, 0, rows, width, commit);

            try t.expectEqualSlices(u16, &hist_u, &hist_f);
            try t.expectEqualSlices(u16, staged_u, staged_f);
            try t.expectEqualSlices(u16, p_u, p_f);
        }
        for ([_]u32{ 0, 1, 2, 3, 4 }) |boundary| {
            var hist_u: [3 * width]u16 = undefined;
            for (&hist_u) |*x| x.* = randBf16(rnd);
            var hist_f = hist_u;
            const raw = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(raw);
            const p_in = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(p_in);
            for (raw) |*x| x.* = randBf16(rnd);
            for (p_in) |*x| x.* = randBf16(rnd);
            const staged_u = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_u);
            const staged_f = try t.allocator.alloc(u16, (3 + rows) * width);
            defer t.allocator.free(staged_f);
            const conv_tmp = try t.allocator.alloc(u16, rows * width);
            defer t.allocator.free(conv_tmp);
            const blocks_u = try t.allocator.alloc(u16, rows * 4 * width);
            defer t.allocator.free(blocks_u);
            const blocks_f = try t.allocator.alloc(u16, rows * 4 * width);
            defer t.allocator.free(blocks_f);
            @memset(blocks_u, 0x1234);
            @memset(blocks_f, 0x1234);
            const part_u = try t.allocator.alloc(f32, rows * width);
            defer t.allocator.free(part_u);
            const part_f = try t.allocator.alloc(f32, rows * width);
            defer t.allocator.free(part_f);

            p.stageConvStaticStep(&hist_u, raw, &weight, staged_u, conv_tmp, rows, width, true);
            for (0..rows) |r| for (0..width) |c| {
                const idx = r * width + c;
                part_u[idx] = if (boundary != 0) p.bf16ToF32(conv_tmp[idx]) else p.bf16ToF32(p_in[idx]) + p.bf16ToF32(conv_tmp[idx]);
                if (boundary != 0) blocks_u[(r * 4 + (boundary - 1)) * width + c] = p_in[idx];
            };
            p.fusedStageConvAttnPartial(&hist_f, raw, &weight, staged_f, p_in, blocks_f, part_f, 0, rows, width, boundary, true);

            try t.expectEqualSlices(u16, &hist_u, &hist_f);
            try t.expectEqualSlices(u16, staged_u, staged_f);
            try t.expectEqualSlices(u16, blocks_u, blocks_f);
            for (part_u, part_f) |u, f| try t.expectEqual(@as(u32, @bitCast(u)), @as(u32, @bitCast(f)));
        }
    }
}

test "small_fuse: AR + RMSNorm bit-exact across rows 1..64, sources 1..5, f32 and bf16 partials" {
    var prng = std.Random.DefaultPrng.init(0x51a7_0002);
    const rnd = prng.random();
    const h = p.hidden;
    const query = try t.allocator.alloc(f32, h);
    defer t.allocator.free(query);
    const nw = try t.allocator.alloc(u16, h);
    defer t.allocator.free(nw);
    for (query) |*q| q.* = randF32(rnd);
    for (nw) |*w| w.* = randBf16(rnd);
    for (test_rows) |rows| {
        const blocks = try t.allocator.alloc(u16, rows * 4 * h);
        defer t.allocator.free(blocks);
        const partial_f32 = try t.allocator.alloc(f32, rows * h);
        defer t.allocator.free(partial_f32);
        const partial_bf16 = try t.allocator.alloc(u16, rows * h);
        defer t.allocator.free(partial_bf16);
        for (blocks) |*b| b.* = randBf16(rnd);
        for (partial_f32) |*x| x.* = randF32(rnd);
        for (partial_bf16) |*x| x.* = randBf16(rnd);
        var ar_tmp: [h]f32 = undefined;
        var out_u: [h]u16 = undefined;
        var out_f: [h]u16 = undefined;
        const sample_rows = [_]usize{ 0, rows - 1 };
        for (sample_rows) |r| {
            const sources: usize = (r % 5) + 1;
            const blk = blocks[r * 4 * h ..][0 .. 4 * h];
            p.arRowRef(blk, partial_f32[r * h ..][0..h], null, query, sources, &ar_tmp);
            p.spNormRowRef(&ar_tmp, nw, &out_u);
            p.fusedArNormRow(blk, partial_f32[r * h ..][0..h], null, query, nw, sources, &out_f);
            try t.expectEqualSlices(u16, &out_u, &out_f);

            p.arRowRef(blk, null, partial_bf16[r * h ..][0..h], query, sources, &ar_tmp);
            p.spNormRowRef(&ar_tmp, nw, &out_u);
            p.fusedArNormRow(blk, null, partial_bf16[r * h ..][0..h], query, nw, sources, &out_f);
            try t.expectEqualSlices(u16, &out_u, &out_f);
        }
    }
}

test "small_fuse: loop_blend + RMSNorm bit-exact across rows 1..64" {
    var prng = std.Random.DefaultPrng.init(0x51a7_0003);
    const rnd = prng.random();
    const h = p.hidden;
    const forget = try t.allocator.alloc(u16, h * p.rank);
    defer t.allocator.free(forget);
    const gain = try t.allocator.alloc(u16, h * p.rank);
    defer t.allocator.free(gain);
    const nw = try t.allocator.alloc(u16, h);
    defer t.allocator.free(nw);
    for (forget) |*w| w.* = randBf16(rnd);
    for (gain) |*w| w.* = randBf16(rnd);
    for (nw) |*w| w.* = randBf16(rnd);
    var blended: [h]f32 = undefined;
    var out_u: [h]u16 = undefined;
    var out_f: [h]u16 = undefined;
    for (test_rows) |rows| {
        const hv = try t.allocator.alloc(f32, rows * h);
        defer t.allocator.free(hv);
        const mv = try t.allocator.alloc(f32, rows * h);
        defer t.allocator.free(mv);
        const zeta = try t.allocator.alloc(u16, rows * p.rank);
        defer t.allocator.free(zeta);
        for (hv) |*x| x.* = randF32(rnd);
        for (mv) |*x| x.* = randF32(rnd);
        for (zeta) |*x| x.* = randBf16(rnd);
        for ([_]usize{ 0, rows - 1 }) |r| {
            p.blendRowRef(hv[r * h ..][0..h], mv[r * h ..][0..h], zeta[r * p.rank ..][0..p.rank], forget, gain, &blended);
            p.spNormRowRef(&blended, nw, &out_u);
            p.fusedBlendNormRow(hv[r * h ..][0..h], mv[r * h ..][0..h], zeta[r * p.rank ..][0..p.rank], forget, gain, nw, &out_f);
            try t.expectEqualSlices(u16, &out_u, &out_f);
        }
    }
}

test "small_fuse: router + group + compact bit-exact across rows 1..64, ties and NaN" {
    var prng = std.Random.DefaultPrng.init(0x51a7_0004);
    const rnd = prng.random();
    const h = p.hidden;
    const weight = try t.allocator.alloc(u16, p.experts * h);
    defer t.allocator.free(weight);
    var bias: [p.experts]f32 = undefined;
    for (weight) |*w| w.* = randBf16(rnd);
    for (&bias) |*b| b.* = randF32(rnd) * 0.25;
    const cap: u32 = 64;
    const gu_tiles: u32 = 1152 / 32;
    const down_tiles: u32 = 2304 / 32;

    for (test_rows) |rows| {
        const pairs = rows * p.topk;
        const ids_u = try t.allocator.alloc(u32, pairs);
        defer t.allocator.free(ids_u);
        const ids_f = try t.allocator.alloc(u32, pairs);
        defer t.allocator.free(ids_f);
        const w_u = try t.allocator.alloc(f32, pairs);
        defer t.allocator.free(w_u);
        const w_f = try t.allocator.alloc(f32, pairs);
        defer t.allocator.free(w_f);
        var x_row: [h]u16 = undefined;
        var scores: [p.experts]f32 = undefined;
        for (0..rows) |r| {
            for (&x_row) |*x| x.* = randBf16(rnd);
            p.routerScoreRow(&x_row, weight, &scores);
            p.routerPickRow(&scores, &bias, ids_u[r * p.topk ..][0..p.topk], w_u[r * p.topk ..][0..p.topk], false);
            p.routerPickRow(&scores, &bias, ids_f[r * p.topk ..][0..p.topk], w_f[r * p.topk ..][0..p.topk], true);
        }
        try t.expectEqualSlices(u32, ids_u, ids_f);
        for (w_u, w_f) |u, f| try t.expectEqual(@as(u32, @bitCast(u)), @as(u32, @bitCast(f)));

        var counts_u: [p.experts]u32 = undefined;
        var counts_f: [p.experts]u32 = undefined;
        const mem_u = try t.allocator.alloc(u32, p.experts * cap);
        defer t.allocator.free(mem_u);
        const mem_f = try t.allocator.alloc(u32, p.experts * cap);
        defer t.allocator.free(mem_f);
        @memset(mem_u, 0xdeadbeef);
        @memset(mem_f, 0xdeadbeef);
        var meta_u: [p.exl3_meta_words]u32 = @splat(0);
        var meta_f: [p.exl3_meta_words]u32 = @splat(0);

        p.groupCompactRef(ids_u, &counts_u, mem_u, &meta_u, cap, gu_tiles, down_tiles);
        if (rows == 1) {
            @memset(&counts_f, 0);
            for (0..p.topk) |j| {
                const e = ids_f[j];
                counts_f[e] = 1;
                mem_f[e * cap] = @intCast(j);
                meta_f[p.exl3_active_words + j] = e;
            }
            meta_f[0] = gu_tiles;
            meta_f[1] = p.topk;
            meta_f[2] = 1;
            meta_f[p.exl3_down_arg] = down_tiles;
            meta_f[p.exl3_down_arg + 1] = p.topk;
            meta_f[p.exl3_down_arg + 2] = 1;
        } else {
            p.groupCompactRef(ids_f, &counts_f, mem_f, &meta_f, cap, gu_tiles, down_tiles);
        }
        try t.expectEqualSlices(u32, &counts_u, &counts_f);
        try t.expectEqualSlices(u32, mem_u, mem_f);
        try t.expectEqualSlices(u32, &meta_u, &meta_f);
    }

    // Crafted ties and NaN fallback parity between bool[128] and bitmask uint[4].
    var tied_scores: [p.experts]f32 = @splat(0.5);
    var zero_bias: [p.experts]f32 = @splat(0.0);
    var ids_a: [p.topk]u32 = undefined;
    var ids_b: [p.topk]u32 = undefined;
    var wa: [p.topk]f32 = undefined;
    var wb: [p.topk]f32 = undefined;
    p.routerPickRow(&tied_scores, &zero_bias, &ids_a, &wa, false);
    p.routerPickRow(&tied_scores, &zero_bias, &ids_b, &wb, true);
    try t.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &ids_a);
    try t.expectEqualSlices(u32, &ids_a, &ids_b);

    tied_scores[17] = std.math.nan(f32);
    tied_scores[95] = 0.9;
    zero_bias[63] = 0.2;
    p.routerPickRow(&tied_scores, &zero_bias, &ids_a, &wa, false);
    p.routerPickRow(&tied_scores, &zero_bias, &ids_b, &wb, true);
    try t.expectEqualSlices(u32, &ids_a, &ids_b);
    for (wa, wb) |u, f| try t.expectEqual(@as(u32, @bitCast(u)), @as(u32, @bitCast(f)));
}
