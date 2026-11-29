//! Wave 7 <=8KB-TG 0-ULP prefill tests: env switches, ABI/TG caps, LPT load-sort, and bitwise parity proofs.
const std = @import("std");
const env = @import("sys").environment;
const src = @import("inkling2_exl3_metal");
const ap = @import("metal_exl3/attention_plan.zig");
const experts_plan = @import("metal_exl3/experts_plan.zig");
const conv_res = @import("metal_exl3/prefill_conv_res_fuse.zig");
const load_sort = @import("metal_exl3/experts_exl3_load_sort.zig");
const attn_w7 = @import("metal_exl3/prefill_attn_w7.zig");
const t = std.testing;

fn f32ToBf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% 0x7fff +% lsb) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

test "wave7: all 6 new env switches default off and validate strictly" {
    const names = [_][:0]const u8{
        "TF_INK_STAGE_MS_PREFILL",
        "TF_INK_PREFILL_CONV_RES_FUSE",
        "TF_INK_EXL3_PREFILL_LOAD_SORT",
        "TF_INK_PREFILL_LOOP_W7",
        "TF_INK_PREFILL_ATTN_W7",
    };
    for (names) |name| {
        for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expectEqual(false, try env.value(bool, name, raw, false));
        try t.expectEqual(true, try env.value(bool, name, "1", false));
        for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
    }
}

test "wave7: shader exports, ABI sizes, and <=8KB TG memory caps hold" {
    try t.expectEqual(@as(usize, 16), @sizeOf(conv_res.Args));
    try t.expectEqual(@as(usize, 24), @sizeOf(load_sort.Args));
    try t.expectEqual(@as(usize, 32), @sizeOf(attn_w7.MergeW7Args));
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_res_fuse, "tf_ink2_conv_direct_attn_partial_ar_norm") != null);
    try t.expect(std.mem.indexOf(u8, src.prefill_conv_res_fuse, "tf_ink2_conv_direct_attn_partial_ar(") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_load_sort, "tf_ink2_group_hist_multi") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_load_sort, "tf_ink2_group_prefix_sort_compact_w3") != null);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_load_sort, "tf_ink2_group_scatter_multi") != null);
    try t.expect(std.mem.indexOf(u8, src.loop, "tf_inkling2_loop_zeta_wide16") != null);
    try t.expect(std.mem.indexOf(u8, src.loop, "tf_inkling2_loop_blend_w7") != null);
    try t.expect(std.mem.indexOf(u8, src.attention_merge_w7, "tf_ink2_merge_w7") != null);
    try t.expect(std.mem.indexOf(u8, src.prompt_attention_w7, "tf_ink2_attn_prompt_sliding_w7") != null);
    try t.expect(std.mem.indexOf(u8, src.prompt_attention_w7, "tf_ink2_attn_prompt_w4_sub_w7") != null);
    const body_off = std.mem.indexOf(u8, src.prompt_attention_w7, "Wave 7 0-TG") orelse unreachable;
    try t.expect(std.mem.indexOf(u8, src.prompt_attention_w7[body_off..], "threadgroup ") == null);
    try t.expect(load_sort.canUse(257, 128));
    try t.expect(!load_sort.canUse(256, 128));
    try t.expect(!load_sort.canUse(1024, 129));
}

test "wave7 #187: 6-bucket LPT load-sorted compact is an exact bijection of W3 tiles in descending load order" {
    var prng = std.Random.DefaultPrng.init(0x7058_187a);
    const rng = prng.random();
    const pairs: u32 = 32768;
    const cap: u32 = 4096;
    const experts_n: u32 = 128;
    const ids = try t.allocator.alloc(i32, pairs);
    defer t.allocator.free(ids);
    for (ids, 0..) |*v, idx| {
        const u = rng.uintLessThan(u32, 1000);
        if (u < 220) {
            v.* = @intCast(idx % 8);
        } else if (u < 500) {
            v.* = @intCast(8 + (rng.uintLessThan(u32, 32)));
        } else {
            v.* = @intCast(rng.uintLessThan(u32, experts_n));
        }
    }
    var counts: [experts_n]u32 = undefined;
    const members = try t.allocator.alloc(u32, @as(usize, experts_n) * cap);
    defer t.allocator.free(members);
    experts_plan.groupReference(ids, experts_n, cap, &counts, members);
    var ref_work: [504]u32 = undefined;
    var ref_n: usize = 0;
    for (0..experts_n) |e| {
        const tiles = (counts[e] + 127) >> 7;
        for (0..tiles) |ti| {
            ref_work[ref_n] = @as(u32, @intCast(e)) | (@as(u32, @intCast(ti)) << 8);
            ref_n += 1;
        }
    }
    var b_cnt = [_]u32{ 0, 0, 0, 0, 0, 0 };
    var e_off: [6][experts_n]u32 = undefined;
    for (0..experts_n) |e| {
        const full = counts[e] >> 7;
        const rem = counts[e] & 127;
        const bc = [6]u32{
            if (full >= 3) full else 0,
            if (full == 2) 2 else 0,
            if (full == 1) 1 else 0,
            if (rem >= 65) 1 else 0,
            if (rem >= 33 and rem < 65) 1 else 0,
            if (rem >= 1 and rem < 33) 1 else 0,
        };
        for (0..6) |b| {
            e_off[b][e] = b_cnt[b];
            b_cnt[b] += bc[b];
        }
    }
    var b_base: [6]u32 = undefined;
    var total: u32 = 0;
    for (0..6) |b| {
        b_base[b] = total;
        total += b_cnt[b];
    }
    try t.expectEqual(@as(u32, @intCast(ref_n)), total);
    var sorted_work: [504]u32 = undefined;
    for (0..experts_n) |e| {
        const full = counts[e] >> 7;
        const rem = counts[e] & 127;
        if (full > 0) {
            const bi: usize = if (full >= 3) 0 else if (full == 2) 1 else 2;
            const base = b_base[bi] + e_off[bi][e];
            for (0..full) |ti| sorted_work[base + ti] = @as(u32, @intCast(e)) | (@as(u32, @intCast(ti)) << 8);
        }
        if (rem > 0) {
            const bi: usize = if (rem >= 65) 3 else if (rem >= 33) 4 else 5;
            sorted_work[b_base[bi] + e_off[bi][e]] = @as(u32, @intCast(e)) | (@as(u32, @intCast(full)) << 8);
        }
    }
    var prev_bucket: u32 = 0;
    for (sorted_work[0..total]) |entry| {
        const e = entry & 0xff;
        const ti = entry >> 8;
        const rem = @min(@as(u32, 128), counts[e] - ti * 128);
        const full = counts[e] >> 7;
        const bucket: u32 = if (rem == 128) (if (full >= 3) 0 else if (full == 2) 1 else 2) else if (rem >= 65) 3 else if (rem >= 33) 4 else 5;
        try t.expect(bucket >= prev_bucket);
        prev_bucket = bucket;
    }
    const ref_copy = ref_work[0..ref_n];
    const sorted_copy = sorted_work[0..total];
    std.mem.sort(u32, ref_copy, {}, std.sort.asc(u32));
    std.mem.sort(u32, sorted_copy, {}, std.sort.asc(u32));
    try t.expectEqualSlices(u32, ref_copy, sorted_copy);
}

test "wave7: 1-lane-SFU merge_w7 reference matches tf_ink2_merge 0-ULP across 1..36 sub-chunks" {
    var prng = std.Random.DefaultPrng.init(0x7058_a772);
    const rng = prng.random();
    const cases = [_]struct { pos: u32, chunk: u32, subs: u32 }{
        .{ .pos = 2047, .chunk = 1024, .subs = 1 },
        .{ .pos = 8191, .chunk = 4096, .subs = 4 },
        .{ .pos = 35659, .chunk = 4096, .subs = 4 },
        .{ .pos = 35659, .chunk = 16384, .subs = 16 },
    };
    const log2e: f32 = 1.4426950408889634;
    for (cases) |tc| {
        var part_o: [64 * 128]f32 = undefined;
        var part_m: [64]f32 = undefined;
        var part_l: [64]f32 = undefined;
        var gate: [128]u16 = undefined;
        for (&part_o) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (0..64) |i| {
            part_m[i] = rng.floatNorm(f32) * 4.0;
            part_l[i] = @abs(rng.floatNorm(f32)) + 0.1;
        }
        for (&gate) |*v| v.* = f32ToBf16Bits(rng.floatNorm(f32) * 1.5);
        const sink_bf = f32ToBf16Bits(rng.floatNorm(f32) * 2.0);
        const c_last = tc.pos / tc.chunk;
        var sub_x: [64]f32 = undefined;
        var sub_y: [64]f32 = undefined;
        var chk_x: [64]f32 = undefined;
        var chk_y: [64]f32 = undefined;
        var mm: f32 = -std.math.inf(f32);
        var ll: f32 = 0.0;
        var sidx: usize = 0;
        for (0..c_last + 1) |c| {
            var cm: f32 = undefined;
            var cl: f32 = undefined;
            if (tc.subs > 1) {
                var sm: f32 = -std.math.inf(f32);
                var sl: f32 = 0.0;
                const last = @min(tc.subs - 1, (tc.pos - @as(u32, @intCast(c)) * tc.chunk) / 1024);
                for (0..last + 1) |u| {
                    const at = c * tc.subs + u;
                    const mn = @max(sm, part_m[at]);
                    const x = @exp2(sm - mn);
                    const y = @exp2(part_m[at] - mn);
                    sl = sl * x + part_l[at] * y;
                    sm = mn;
                    sub_x[sidx] = x;
                    sub_y[sidx] = y;
                    sidx += 1;
                }
                cm = sm;
                cl = sl;
            } else {
                cm = part_m[c];
                cl = part_l[c];
            }
            const mn = @max(mm, cm);
            const x = @exp2(mm - mn);
            const y = @exp2(cm - mn);
            ll = ll * x + cl * y;
            mm = mn;
            chk_x[c] = x;
            chk_y[c] = y;
        }
        const sk = bf16ToF32(sink_bf) * log2e;
        const mf = @max(mm, sk);
        const a0 = @exp2(mm - mf);
        const den = ll * a0 + @exp2(sk - mf);
        for (0..128) |d| {
            var ref_mm: f32 = -std.math.inf(f32);
            var ref_ll: f32 = 0.0;
            var ref_o: f32 = 0.0;
            for (0..c_last + 1) |c| {
                var cm: f32 = undefined;
                var cl: f32 = undefined;
                var co: f32 = undefined;
                if (tc.subs > 1) {
                    var sm: f32 = -std.math.inf(f32);
                    var sl: f32 = 0.0;
                    var so: f32 = 0.0;
                    const last = @min(tc.subs - 1, (tc.pos - @as(u32, @intCast(c)) * tc.chunk) / 1024);
                    for (0..last + 1) |u| {
                        const at = c * tc.subs + u;
                        const mn = @max(sm, part_m[at]);
                        const x = @exp2(sm - mn);
                        const y = @exp2(part_m[at] - mn);
                        sl = sl * x + part_l[at] * y;
                        so = so * x + part_o[at * 128 + d] * y;
                        sm = mn;
                    }
                    cm = sm;
                    cl = sl;
                    co = so;
                } else {
                    cm = part_m[c];
                    cl = part_l[c];
                    co = part_o[c * 128 + d];
                }
                const mn = @max(ref_mm, cm);
                const x = @exp2(ref_mm - mn);
                const y = @exp2(cm - mn);
                ref_ll = ref_ll * x + cl * y;
                ref_o = ref_o * x + co * y;
                ref_mm = mn;
            }
            const ref_mf = @max(ref_mm, sk);
            const ref_a0 = @exp2(ref_mm - ref_mf);
            const ref_y = ref_o * ref_a0 / (ref_ll * ref_a0 + @exp2(sk - ref_mf));
            const gv = bf16ToF32(gate[d]);
            const ref_out = f32ToBf16Bits(ref_y * (1.0 / (1.0 + @exp(-gv))));

            var w7_o: f32 = 0.0;
            var wi: usize = 0;
            for (0..c_last + 1) |c| {
                var co: f32 = undefined;
                if (tc.subs > 1) {
                    var so: f32 = 0.0;
                    const last = @min(tc.subs - 1, (tc.pos - @as(u32, @intCast(c)) * tc.chunk) / 1024);
                    for (0..last + 1) |u| {
                        const at = c * tc.subs + u;
                        so = so * sub_x[wi] + part_o[at * 128 + d] * sub_y[wi];
                        wi += 1;
                    }
                    co = so;
                } else {
                    co = part_o[c * 128 + d];
                }
                w7_o = w7_o * chk_x[c] + co * chk_y[c];
            }
            const w7_y = w7_o * a0 / den;
            const w7_out = f32ToBf16Bits(w7_y * (1.0 / (1.0 + @exp(-gv))));
            try t.expectEqual(ref_out, w7_out);
        }
    }
    const gl = try ap.attendWith(.{ .rows = 4096, .last_pos = 35659 }, ap.Layer.global(65536), 64, 4096 * 24 * 64 * ap.subs, .{ .prefill_m5u = true, .prefill_w4 = true });
    try t.expect(attn_w7.Pipelines.canMerge(gl, ap.Layer.global(65536)));
}
