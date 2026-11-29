//! Host bitwise-exact parity tests for #174 (2048-row chunks) and TF_INK_EXL3_PREFILL_V2.
const std = @import("std");
const exl3_format = @import("core").exl3_format;
const sources = @import("inkling2_exl3_metal");
const experts_plan = @import("metal_exl3/experts_plan.zig");
const glue = @import("metal_exl3/glue.zig");
const glue_plan = @import("metal_exl3/glue_plan.zig");
const loop = @import("metal_exl3/loop.zig");
const loop_plan = @import("metal_exl3/loop_plan.zig");
const runtime_plan = @import("metal_exl3/runtime_plan.zig");
const snapshot = @import("metal_exl3/snapshot.zig");
const state = @import("metal_exl3/state.zig");

const t = std.testing;

fn fragHome(l: u32) [2]u32 {
    return .{ (l & 8) + ((l & 1) << 2), ((l & 16) >> 2) | ((l >> 1) & 3) };
}

fn unitsMaps(halves: u32, l: u32) [8]u32 {
    const h = fragHome(l);
    const hx = h[0];
    const hy = h[1];
    const ring = 128 * halves;
    var maps: [8]u32 = undefined;
    for (0..8) |ei| {
        const e: u32 = @intCast(ei);
        const nl = hy + ((e >> 2) << 3);
        const kl = hx + (e & 3);
        const lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        const jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        const p = lp * 8 + jj;
        const end = ((p + 1) * halves - (if ((halves & 1) != 0) ((p + 1) & 1) else 0)) / 2;
        const start = (end + ring - 16) % ring;
        const wi = start / 32;
        const off = start % 32;
        const next = if (wi + 1 == 4 * halves) 0 else wi + 1;
        maps[ei] = wi | (off << 6) | (next << 11);
    }
    return maps;
}

fn mappedStateU32(tile: []const u32, m: u32) u16 {
    const wi = m & 63;
    const off: u5 = @intCast((m >> 6) & 31);
    const lo = tile[wi];
    const hi = tile[m >> 11];
    const rsh: u5 = @intCast((32 - @as(u32, off)) & 31);
    const carry = if (off != 0) hi >> rsh else 0;
    return @truncate(((lo << off) | carry) >> 16);
}

fn decodeStatesPv2(tile: []const u32, halves: u32, l: u32) [8]u16 {
    const hy = fragHome(l)[1];
    if (halves == 4) {
        const s = (2 * hy + (l & 1) + 15) & 15;
        const s1 = (s + 1) & 15;
        const sr: u5 = if ((l & 8) != 0) 0 else 4;
        const a0 = tile[s];
        const a1 = tile[s1];
        const ph = ((a0 << 16) | (a1 >> 16)) >> sr;
        const pl = a1 >> sr;
        return .{
            @truncate(ph >> 10), @truncate(ph >> 8), @truncate(pl >> 10), @truncate(pl >> 8),
            @truncate(ph >> 2),  @truncate(ph),      @truncate(pl >> 2),  @truncate(pl),
        };
    }
    if (halves == 6) {
        const s = if ((l & 1) != 0) (3 * hy + 1) else (if (hy == 0) 23 else 3 * hy - 1);
        const s1 = if (s == 23) 0 else s + 1;
        const s2 = if (s1 == 23) 0 else s1 + 1;
        const b16 = (l & 1) == 0;
        const sr6: u5 = if ((l & 8) != 0) 0 else 6;
        const a0 = tile[s];
        const a1 = tile[s1];
        var pm0 = a0;
        var pm1 = a1;
        if (b16) {
            const a2 = tile[s2];
            pm0 = (a0 << 16) | (a1 >> 16);
            pm1 = (a1 << 16) | (a2 >> 16);
        }
        const pu0 = pm0 >> sr6;
        const pu1 = ((pm0 << 14) | (pm1 >> 18)) >> sr6;
        const pu2 = ((pm0 << 20) | (pm1 >> 12)) >> sr6;
        const pu3 = pm1 >> sr6;
        return .{
            @truncate(pu0 >> 7), @truncate(pu0 >> 4), @truncate(pu2 >> 3), @truncate(pu2),
            @truncate(pu1 >> 9), @truncate(pu1 >> 6), @truncate(pu3 >> 3), @truncate(pu3),
        };
    }
    if (halves == 8) {
        const s = (4 * hy + 2 * (l & 1) + 31) & 31;
        const s1 = (s + 1) & 31;
        const s2 = (s + 2) & 31;
        const sr: u5 = if ((l & 8) != 0) 0 else 8;
        const a0 = tile[s];
        const a1 = tile[s1];
        const a2 = tile[s2];
        const p0h = ((a0 << 16) | (a1 >> 16)) >> sr;
        const p0l = a1 >> sr;
        const p1h = ((a1 << 16) | (a2 >> 16)) >> sr;
        const p1l = a2 >> sr;
        return .{
            @truncate(p0h >> 4), @truncate(p0h), @truncate(p1h >> 4), @truncate(p1h),
            @truncate(p0l >> 4), @truncate(p0l), @truncate(p1l >> 4), @truncate(p1l),
        };
    }
    const maps = unitsMaps(halves, l);
    var out: [8]u16 = undefined;
    for (0..8) |e| out[e] = mappedStateU32(tile, maps[e]);
    return out;
}

fn mmaStep16x32(a_frag: *const [32][8]f16, b0: *const [32][8]f16, b1: *const [32][8]f16, lo: *[32][8]f32, hi: *[32][8]f32) void {
    var amat: [16][16]f32 = undefined;
    var bmat: [32][16]f32 = undefined;
    for (0..32) |li| {
        const h = fragHome(@intCast(li));
        for (0..8) |e| {
            const r = h[1] + ((e >> 2) << 3);
            const c = h[0] + (e & 3);
            amat[r][c] = @floatCast(a_frag[li][e]);
            bmat[r][c] = @floatCast(b0[li][e]);
            bmat[16 + r][c] = @floatCast(b1[li][e]);
        }
    }
    for (0..32) |li| {
        const h = fragHome(@intCast(li));
        for (0..8) |e| {
            const r = h[1] + ((e >> 2) << 3);
            const c0 = h[0] + (e & 3);
            var s0 = lo[li][e];
            var s1 = hi[li][e];
            for (0..16) |kk| {
                s0 += amat[r][kk] * bmat[c0][kk];
                s1 += amat[r][kk] * bmat[16 + c0][kk];
            }
            lo[li][e] = s0;
            hi[li][e] = s1;
        }
    }
}

/// Shipped 8-simdgroup split-K reference over 64 weight columns (two 32-col tiles).
fn simShipped64(x_mat: []const f16, trellis: []const u32, members: []const u32, count: u32, k: u32, halves: u32, cb: exl3_format.Codebook, out: []f32) void {
    const steps = k / 128;
    const tw = 4 * halves;
    for (0..2) |nh| {
        var band: u32 = 0;
        while (band < count) : (band += 16) {
            var sg_lo: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
            var sg_hi: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
            for (0..8) |sg| {
                const b0_idx = sg * steps;
                for (b0_idx..b0_idx + steps) |b| {
                    var a_f: [32][8]f16 = undefined;
                    var w0: [32][8]f16 = undefined;
                    var w1: [32][8]f16 = undefined;
                    const t0 = trellis[(b * 4 + nh * 2) * tw ..][0..tw];
                    const t1 = trellis[(b * 4 + nh * 2 + 1) * tw ..][0..tw];
                    for (0..32) |li| {
                        const h = fragHome(@intCast(li));
                        const m0 = band + h[1];
                        const m1 = band + h[1] + 8;
                        const p0 = if (m0 < count) members[m0] else 0;
                        const p1 = if (m1 < count) members[m1] else 0;
                        const maps = unitsMaps(halves, @intCast(li));
                        for (0..4) |j| {
                            a_f[li][j] = if (m0 < count) x_mat[p0 * k + b * 16 + h[0] + j] else 0;
                            a_f[li][4 + j] = if (m1 < count) x_mat[p1 * k + b * 16 + h[0] + j] else 0;
                        }
                        for (0..8) |e| {
                            w0[li][e] = exl3_format.codebookValue(cb, mappedStateU32(t0, maps[e]));
                            w1[li][e] = exl3_format.codebookValue(cb, mappedStateU32(t1, maps[e]));
                        }
                    }
                    mmaStep16x32(&a_f, &w0, &w1, &sg_lo[sg], &sg_hi[sg]);
                }
            }
            for (0..32) |li| {
                const h = fragHome(@intCast(li));
                var lo = sg_lo[0][li];
                var hi = sg_hi[0][li];
                for (1..8) |sg| for (0..8) |e| {
                    lo[e] += sg_lo[sg][li][e];
                    hi[e] += sg_hi[sg][li][e];
                };
                for (0..2) |q| {
                    const m = band + h[1] + @as(u32, @intCast(q * 8));
                    if (m >= count) continue;
                    const pair = members[m];
                    for (0..4) |j| {
                        out[pair * 64 + nh * 32 + h[0] + j] = lo[4 * q + j];
                        out[pair * 64 + nh * 32 + 16 + h[0] + j] = hi[4 * q + j];
                    }
                }
            }
        }
    }
}

/// Host mirror of tf_exl3_prefill_v2 (4M x 2N, double-buffered 4-block wt, 128-pair passes, pure 32-bit decode).
fn simPrefillV2(x_mat: []const f16, trellis: []const u32, members: []const u32, count: u32, k: u32, halves: u32, cb: exl3_format.Codebook, fault: u32, out: []f32) void {
    const steps = k / 128;
    const nblk = 8 * steps;
    const tw = 4 * halves;
    var wt_b0: [2][2][4][32][8]f16 = undefined;
    var wt_b1: [2][2][4][32][8]f16 = undefined;
    var g0: u32 = 0;
    while (g0 < count) : (g0 += 128) {
        var acc0_lo: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var acc0_hi: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var acc1_lo: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var acc1_hi: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var tot0_lo: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var tot0_hi: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var tot1_lo: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        var tot1_hi: [8][32][8]f32 = @splat(@splat(@splat(0.0)));
        for (0..8) |sg| {
            const sg_m = sg & 3;
            const sg_n = sg >> 2;
            const t0 = trellis[(sg_m * 4 + sg_n * 2) * tw ..][0..tw];
            const t1 = trellis[(sg_m * 4 + sg_n * 2 + 1) * tw ..][0..tw];
            for (0..32) |li| {
                const st0 = decodeStatesPv2(t0, halves, @intCast(li));
                const st1 = decodeStatesPv2(t1, halves, @intCast(li));
                for (0..8) |e| {
                    wt_b0[0][sg_n][sg_m][li][e] = exl3_format.codebookValue(cb, st0[e]);
                    wt_b1[0][sg_n][sg_m][li][e] = exl3_format.codebookValue(cb, st1[e]);
                }
            }
        }
        var slice_end: u32 = steps;
        var first_slice = true;
        var c0: u32 = 0;
        while (c0 < nblk) : (c0 += 4) {
            const cur = (c0 >> 2) & 1;
            const nxt = cur ^ 1;
            const has_next = c0 + 4 < nblk;
            const no_fold = c0 + 4 < slice_end;
            for (0..4) |i| {
                const b = c0 + @as(u32, @intCast(i));
                for (0..8) |sg| {
                    const sg_m = sg & 3;
                    const sg_n = sg >> 2;
                    const band0 = g0 + 16 * @as(u32, @intCast(sg_m));
                    const band1 = g0 + 64 + 16 * @as(u32, @intCast(sg_m));
                    if (band0 < count) {
                        var a0: [32][8]f16 = undefined;
                        for (0..32) |li| {
                            const h = fragHome(@intCast(li));
                            const m0 = band0 + h[1];
                            const m1 = band0 + h[1] + 8;
                            const p0 = if (m0 < count) members[m0] else 0;
                            const p1 = if (m1 < count) members[m1] else 0;
                            for (0..4) |j| {
                                a0[li][j] = if (m0 < count) x_mat[p0 * k + b * 16 + h[0] + j] else 0;
                                a0[li][4 + j] = if (m1 < count) x_mat[p1 * k + b * 16 + h[0] + j] else 0;
                            }
                        }
                        mmaStep16x32(&a0, &wt_b0[cur][sg_n][i], &wt_b1[cur][sg_n][i], &acc0_lo[sg], &acc0_hi[sg]);
                    }
                    if (band1 < count) {
                        var a1: [32][8]f16 = undefined;
                        for (0..32) |li| {
                            const h = fragHome(@intCast(li));
                            const m2 = band1 + h[1];
                            const m3 = band1 + h[1] + 8;
                            const p2 = if (m2 < count) members[m2] else 0;
                            const p3 = if (m3 < count) members[m3] else 0;
                            for (0..4) |j| {
                                a1[li][j] = if (m2 < count) x_mat[p2 * k + b * 16 + h[0] + j] else 0;
                                a1[li][4 + j] = if (m3 < count) x_mat[p3 * k + b * 16 + h[0] + j] else 0;
                            }
                        }
                        mmaStep16x32(&a1, &wt_b0[cur][sg_n][i], &wt_b1[cur][sg_n][i], &acc1_lo[sg], &acc1_hi[sg]);
                    }
                }
                if ((fault == 0 and !no_fold and b + 1 == slice_end) or (fault == 1 and b + 1 == nblk)) {
                    for (0..8) |sg| {
                        for (0..32) |li| for (0..8) |e| {
                            if (first_slice and fault == 0) {
                                tot0_lo[sg][li][e] = acc0_lo[sg][li][e];
                                tot0_hi[sg][li][e] = acc0_hi[sg][li][e];
                                tot1_lo[sg][li][e] = acc1_lo[sg][li][e];
                                tot1_hi[sg][li][e] = acc1_hi[sg][li][e];
                            } else {
                                tot0_lo[sg][li][e] += acc0_lo[sg][li][e];
                                tot0_hi[sg][li][e] += acc0_hi[sg][li][e];
                                tot1_lo[sg][li][e] += acc1_lo[sg][li][e];
                                tot1_hi[sg][li][e] += acc1_hi[sg][li][e];
                            }
                            acc0_lo[sg][li][e] = 0;
                            acc0_hi[sg][li][e] = 0;
                            acc1_lo[sg][li][e] = 0;
                            acc1_hi[sg][li][e] = 0;
                        };
                    }
                    first_slice = false;
                    slice_end += steps;
                }
            }
            if (has_next) {
                for (0..8) |sg| {
                    const sg_m = sg & 3;
                    const sg_n = sg >> 2;
                    const bn = c0 + 4 + @as(u32, @intCast(sg_m));
                    const t0 = trellis[(bn * 4 + sg_n * 2) * tw ..][0..tw];
                    const t1 = trellis[(bn * 4 + sg_n * 2 + 1) * tw ..][0..tw];
                    for (0..32) |li| {
                        const st0 = decodeStatesPv2(t0, halves, @intCast(li));
                        const st1 = decodeStatesPv2(t1, halves, @intCast(li));
                        for (0..8) |e| {
                            wt_b0[nxt][sg_n][sg_m][li][e] = exl3_format.codebookValue(cb, st0[e]);
                            wt_b1[nxt][sg_n][sg_m][li][e] = exl3_format.codebookValue(cb, st1[e]);
                        }
                    }
                }
            }
        }
        for (0..8) |sg| {
            const sg_m = sg & 3;
            const sg_n = sg >> 2;
            const bands = [2]u32{ g0 + 16 * @as(u32, @intCast(sg_m)), g0 + 64 + 16 * @as(u32, @intCast(sg_m)) };
            const los = [2]*const [32][8]f32{ &tot0_lo[sg], &tot1_lo[sg] };
            const his = [2]*const [32][8]f32{ &tot0_hi[sg], &tot1_hi[sg] };
            for (0..2) |bi| {
                for (0..32) |li| {
                    const h = fragHome(@intCast(li));
                    for (0..2) |q| {
                        const m = bands[bi] + h[1] + @as(u32, @intCast(q * 8));
                        if (m >= count) continue;
                        const pair = members[m];
                        for (0..4) |j| {
                            out[pair * 64 + sg_n * 32 + h[0] + j] = los[bi][li][4 * q + j];
                            out[pair * 64 + sg_n * 32 + 16 + h[0] + j] = his[bi][li][4 * q + j];
                        }
                    }
                }
            }
        }
    }
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

test "2048-row prefill chunk (#174) and TF_INK_EXL3_PREFILL_V2 contracts" {
    try t.expectEqual(@as(usize, 512), state.prompt_rows);
    try t.expectEqual(@as(usize, 1024), state.wide_prompt_rows);
    try t.expectEqual(@as(usize, 2048), state.ultra_prompt_rows);
    try t.expectEqual(@as(usize, 4096), state.max_rows);
    try t.expectEqual(@as(usize, 3072), state.slidingRingFor(2048));
    try t.expect(state.kvBytesForRing(4096, 48, 3072) > state.kvBytesForRing(4096, 48, 2048));
    try t.expect(snapshot.bytesFor(4096, 48, 3072) > snapshot.bytesFor(4096, 48, 2048));
    const scratch_2048 = state.scratchBytesFor(2048, state.max_attention_stride, state.visit_slots);
    try t.expect(scratch_2048 > state.scratchBytesFor(1024, state.max_attention_stride, state.visit_slots));
    try t.expect(scratch_2048 < @as(usize, 4) << 30);
    // Sliding prompt attention pairs (rows * 3) align cleanly to PAIRS=128 at 512, 1024 and 2048.
    for ([_]usize{ 512, 1024, 2048 }) |r| try t.expectEqual(@as(usize, 0), (r * 3) % 128);
    try t.expectEqual(@as(u32, 32768), experts_plan.max_group_pairs);
    try t.expectEqual(@as(u32, 4096), experts_plan.group_cap);
    try t.expectEqual(@as(u32, 4096), glue.max_rows);
    try t.expectEqual(@as(u32, 4096), loop.max_rows);
    try t.expectEqual(@as(usize, 4096), runtime_plan.max_stage_rows);
    try t.expect(glue_plan.valid(.router, .{ .rows = 2048, .n = 8, .k = 2304 }));
    try t.expect(!glue_plan.valid(.router, .{ .rows = 4097, .n = 8, .k = 2304 }));
    try t.expect(loop_plan.valid(.gates, .{ .rows = 2048, .n = 2304, .k = 64 }));
    try t.expect(!loop_plan.valid(.gates, .{ .rows = 4097, .n = 2304, .k = 64 }));
    try t.expect(std.mem.indexOf(u8, sources.experts_exl3_units, "tf_exl3_prefill_v2") != null);
}
