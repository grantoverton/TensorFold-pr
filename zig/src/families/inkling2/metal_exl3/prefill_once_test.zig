//! Host-only reference parity for #201 (TF_INK_EXL3_PREFILL_ONCE) and #230 (1024-row prefill chunks + no cuts).
const std = @import("std");
const exl3_format = @import("core").exl3_format;
const lane = @import("../../../core/lane_projection.zig");
const exl3_units = @import("experts_exl3.zig");
const experts_plan = @import("experts_plan.zig");
const forward = @import("forward.zig");
const glue = @import("glue.zig");
const glue_plan = @import("glue_plan.zig");
const loop = @import("loop.zig");
const loop_plan = @import("loop_plan.zig");
const runtime_plan = @import("runtime_plan.zig");
const snapshot = @import("snapshot.zig");
const state = @import("state.zig");
const t = std.testing;

const FragH = [8]f16;
const FragF = [8]f32;
const Half4 = [4]f16;

fn fragHome(l: u16) struct { x: u32, y: u32 } {
    return .{ .x = (l & 8) + ((l & 1) << 2), .y = ((l & 16) >> 2) | ((l >> 1) & 3) };
}

/// Exact mirror of exl3_units_maps in experts_exl3_units.metal.
fn unitsMaps(halves: u32, l: u16) [8]u32 {
    const home = fragHome(l);
    const ring = 128 * halves;
    var maps: [8]u32 = undefined;
    for (0..8) |e| {
        const eu: u32 = @intCast(e);
        const nl = home.y + ((eu >> 2) << 3);
        const kl = home.x + (eu & 3);
        const lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        const jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        const p = lp * 8 + jj;
        const end = ((p + 1) * halves - (if ((halves & 1) != 0) ((p + 1) & 1) else 0)) / 2;
        const start = (end + ring - 16) % ring;
        const wi = start / 32;
        const off = start % 32;
        const next = if (wi + 1 == 4 * halves) 0 else wi + 1;
        maps[e] = wi | (off << 6) | (next << 11);
    }
    return maps;
}

/// Exact mirror of exl3_lutv under TF_INK_UNITS_CODEBOOK (register arithmetic) vs CPU LUT.
fn lutValReg(cb: exl3_format.Codebook, s: u16) f16 {
    const su: u32 = s;
    if (cb == .mul1) {
        const x: u32 = su *% 0x83DCD12D;
        const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1EEE))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xC931))));
        return @floatCast(@mulAdd(f32, @floatFromInt(h), sc, bi));
    }
    var x: u32 = su *% (if (cb == .mcg) @as(u32, 0xCBAC1FED) else @as(u32, 89226354));
    if (cb == .inst3) x +%= 64248484;
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60;
    const lo: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(x)))));
    const hi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(x >> 16)))));
    return @floatCast(lo + hi);
}

fn mappedState(tile: []const u32, map: u32) u16 {
    const wi = map & 63;
    const off: u5 = @intCast((map >> 6) & 31);
    const next = (map >> 11) & 63;
    if (off <= 16) {
        const sh: u5 = @intCast(16 - @as(u32, off));
        return @truncate(tile[wi] >> sh);
    }
    const lo_bits: u5 = @intCast(@as(u32, off) - 16);
    const hi_shift: u5 = @intCast(32 - @as(u32, lo_bits));
    return @truncate((tile[wi] << lo_bits) | (tile[next] >> hi_shift));
}

/// Exact mirror of exl3_units_decode_tile (including constant-shift halves 4/6/8 paths).
fn decodeTile(
    cb: exl3_format.Codebook,
    use_reg: bool,
    t0: []const u32,
    t1: []const u32,
    maps: *const [8]u32,
    halves: u32,
) struct { b0: FragH, b1: FragH } {
    var b0: FragH = undefined;
    var b1: FragH = undefined;
    const pick = struct {
        fn v(codebook: exl3_format.Codebook, reg: bool, st: u16) f16 {
            return if (reg) lutValReg(codebook, st) else exl3_format.codebookValue(codebook, st);
        }
    }.v;
    if (halves == 4) {
        const s = maps[0] & 63;
        const s1 = (s + 1) & 15;
        const sl: u6 = @intCast(((maps[0] >> 6) & 31) - 18);
        const p = ((@as(u64, t0[s]) << 32) | t0[s1]) << sl;
        const q = ((@as(u64, t1[s]) << 32) | t1[s1]) << sl;
        const sh = [8]u6{ 30, 28, 14, 12, 22, 20, 6, 4 };
        for (0..8) |e| {
            b0[e] = pick(cb, use_reg, @truncate(p >> sh[e]));
            b1[e] = pick(cb, use_reg, @truncate(q >> sh[e]));
        }
        return .{ .b0 = b0, .b1 = b1 };
    }
    if (halves == 6) {
        const s = maps[0] & 63;
        const s1 = (s + 1) % 24;
        const s2 = (s + 2) % 24;
        const sl: u6 = @intCast(((maps[0] >> 6) & 31) - 3);
        const p6 = (((@as(u64, t0[s]) << 32) | t0[s1]) << sl) | ((@as(u64, t0[s2]) << sl) >> 32);
        const q6 = (((@as(u64, t1[s]) << 32) | t1[s1]) << sl) | ((@as(u64, t1[s2]) << sl) >> 32);
        const sh = [8]u6{ 45, 42, 21, 18, 33, 30, 9, 6 };
        for (0..8) |e| {
            b0[e] = pick(cb, use_reg, @truncate(p6 >> sh[e]));
            b1[e] = pick(cb, use_reg, @truncate(q6 >> sh[e]));
        }
        return .{ .b0 = b0, .b1 = b1 };
    }
    if (halves == 8) {
        const s = maps[0] & 63;
        const s1 = (s + 1) & 31;
        const s2 = (s + 2) & 31;
        const sl: u6 = @intCast(((maps[0] >> 6) & 31) - 20);
        const p0 = ((@as(u64, t0[s]) << 32) | t0[s1]) << sl;
        const p1 = ((@as(u64, t0[s1]) << 32) | t0[s2]) << sl;
        const q0 = ((@as(u64, t1[s]) << 32) | t1[s1]) << sl;
        const q1 = ((@as(u64, t1[s1]) << 32) | t1[s2]) << sl;
        const sh = [4]u6{ 28, 24, 12, 8 };
        for ([_]usize{ 0, 1, 4, 5 }, 0..) |e, j| {
            b0[e] = pick(cb, use_reg, @truncate(p0 >> sh[j]));
            b1[e] = pick(cb, use_reg, @truncate(q0 >> sh[j]));
        }
        for ([_]usize{ 2, 3, 6, 7 }, 0..) |e, j| {
            b0[e] = pick(cb, use_reg, @truncate(p1 >> sh[j]));
            b1[e] = pick(cb, use_reg, @truncate(q1 >> sh[j]));
        }
        return .{ .b0 = b0, .b1 = b1 };
    }
    for (0..8) |e| {
        b0[e] = pick(cb, use_reg, mappedState(t0, maps[e]));
        b1[e] = pick(cb, use_reg, mappedState(t1, maps[e]));
    }
    return .{ .b0 = b0, .b1 = b1 };
}

/// Simulates one 16x32x16 simdgroup MMA over the 32 lanes (fixed k-order FP32 accumulate).
fn mmaSimd(lo: *[32]FragF, hi: *[32]FragF, a: *const [32]FragH, b0: *const [32]FragH, b1: *const [32]FragH) void {
    var mat_a: [16][16]f32 = undefined;
    var mat_b: [32][16]f32 = undefined;
    for (0..32) |lane_i| {
        const h = fragHome(@intCast(lane_i));
        for (0..8) |e| {
            const r = h.y + ((e >> 2) << 3);
            const c = h.x + (e & 3);
            mat_a[r][c] = @floatCast(a[lane_i][e]);
            mat_b[r][c] = @floatCast(b0[lane_i][e]);
            mat_b[16 + r][c] = @floatCast(b1[lane_i][e]);
        }
    }
    for (0..32) |lane_i| {
        const h = fragHome(@intCast(lane_i));
        for (0..8) |e| {
            const r = h.y + ((e >> 2) << 3);
            const c = h.x + (e & 3);
            var s0 = lo[lane_i][e];
            var s1 = hi[lane_i][e];
            for (0..16) |kk| {
                s0 += mat_a[r][kk] * mat_b[c][kk];
                s1 += mat_a[r][kk] * mat_b[16 + c][kk];
            }
            lo[lane_i][e] = s0;
            hi[lane_i][e] = s1;
        }
    }
}

fn loadXh(x_mat: []const f16, k: u32, p0: u32, p1: u32, live0: bool, live1: bool, hx: u32, c: u32) FragH {
    var out: FragH = @splat(0);
    if (live0) for (0..4) |j| {
        out[j] = x_mat[@as(usize, p0) * k + hx + c + j];
    };
    if (live1) for (0..4) |j| {
        out[4 + j] = x_mat[@as(usize, p1) * k + hx + c + j];
    };
    return out;
}

/// Reference simulation of shipped exl3_units_body (32-row bands, 8-sg K-split, ink2_part_sum fold).
fn simShipped(
    x_mat: []const f16,
    trellis: []const u32,
    members: []const u32,
    count: u32,
    k: u32,
    halves: u32,
    cb: exl3_format.Codebook,
    use_reg: bool,
    sums: []f32,
) void {
    const steps = k / 128;
    const words_tile = halves * 4;
    var maps: [32][8]u32 = undefined;
    for (0..32) |l| maps[l] = unitsMaps(halves, @intCast(l));
    var band: u32 = 0;
    while (band < count) : (band += 32) {
        var part_lo0: [8][32]FragF = @splat(@splat(@splat(0)));
        var part_hi0: [8][32]FragF = @splat(@splat(@splat(0)));
        var part_lo1: [8][32]FragF = @splat(@splat(@splat(0)));
        var part_hi1: [8][32]FragF = @splat(@splat(@splat(0)));
        const has_hi = band + 16 < count;
        for (0..8) |sg| {
            var b: u32 = @intCast(sg * steps);
            while (b < (sg + 1) * steps) : (b += 1) {
                const t0 = trellis[@as(usize, b) * 2 * words_tile ..][0..words_tile];
                const t1 = trellis[(@as(usize, b) * 2 + 1) * words_tile ..][0..words_tile];
                var b0: [32]FragH = undefined;
                var b1: [32]FragH = undefined;
                var a0: [32]FragH = undefined;
                var a1: [32]FragH = undefined;
                for (0..32) |l| {
                    const dec = decodeTile(cb, use_reg, t0, t1, &maps[l], halves);
                    b0[l] = dec.b0;
                    b1[l] = dec.b1;
                    const h = fragHome(@intCast(l));
                    const m0 = band + h.y;
                    const m1 = band + h.y + 8;
                    const p0 = members[@min(m0, count - 1)];
                    const p1 = members[@min(m1, count - 1)];
                    a0[l] = loadXh(x_mat, k, p0, p1, m0 < count, m1 < count, h.x, 16 * b);
                    if (has_hi) {
                        const m2 = band + 16 + h.y;
                        const m3 = band + 16 + h.y + 8;
                        const p2 = members[@min(m2, count - 1)];
                        const p3 = members[@min(m3, count - 1)];
                        a1[l] = loadXh(x_mat, k, p2, p3, m2 < count, m3 < count, h.x, 16 * b);
                    }
                }
                mmaSimd(&part_lo0[sg], &part_hi0[sg], &a0, &b0, &b1);
                if (has_hi) mmaSimd(&part_lo1[sg], &part_hi1[sg], &a1, &b0, &b1);
            }
        }
        for (0..32) |l| {
            const h = fragHome(@intCast(l));
            for (0..8) |e| for (1..8) |o| {
                part_lo0[0][l][e] += part_lo0[o][l][e];
                part_hi0[0][l][e] += part_hi0[o][l][e];
                if (has_hi) {
                    part_lo1[0][l][e] += part_lo1[o][l][e];
                    part_hi1[0][l][e] += part_hi1[o][l][e];
                }
            };
            inline for (.{ .{ 0, part_lo0[0][l], part_hi0[0][l] }, .{ 16, part_lo1[0][l], part_hi1[0][l] } }) |half_b| {
                if (half_b[0] == 0 or has_hi) {
                    for (0..2) |q| {
                        const m = band + half_b[0] + h.y + @as(u32, @intCast(q)) * 8;
                        if (m >= count) continue;
                        const pair = members[m];
                        for (0..4) |c| {
                            sums[@as(usize, pair) * 32 + h.x + c] = half_b[1][4 * q + c];
                            sums[@as(usize, pair) * 32 + 16 + h.x + c] = half_b[2][4 * q + c];
                        }
                    }
                }
            }
        }
    }
}

/// Reference simulation of TF_INK_EXL3_PREFILL_ONCE (16-pair/sg, 16-block half4 TG cache, slice-ordered fold).
fn simDecodeOnce(
    x_mat: []const f16,
    trellis: []const u32,
    members: []const u32,
    count: u32,
    k: u32,
    halves: u32,
    cb: exl3_format.Codebook,
    use_reg: bool,
    shift_bug: u32,
    sums: []f32,
) void {
    if (count <= 32) return simShipped(x_mat, trellis, members, count, k, halves, cb, use_reg, sums);
    const steps = k / 128;
    const nblk = 8 * steps;
    const words_tile = halves * 4;
    var maps: [32][8]u32 = undefined;
    for (0..32) |l| maps[l] = unitsMaps(halves, @intCast(l));
    var wt: [16 * 4 * 32]Half4 = undefined;
    var g0: u32 = 0;
    while (g0 < count) : (g0 += 128) {
        var lo: [8][32]FragF = @splat(@splat(@splat(0)));
        var hi: [8][32]FragF = @splat(@splat(@splat(0)));
        var tlo: [8][32]FragF = @splat(@splat(@splat(0)));
        var thi: [8][32]FragF = @splat(@splat(@splat(0)));
        var slice_end: [8]u32 = @splat(steps - shift_bug);
        var c0: u32 = 0;
        while (c0 < nblk) : (c0 += 16) {
            const cn = @min(16, nblk - c0);
            for (0..8) |sg| {
                var i: u32 = @intCast(sg);
                while (i < cn) : (i += 8) {
                    const b = c0 + i;
                    const t0 = trellis[@as(usize, b) * 2 * words_tile ..][0..words_tile];
                    const t1 = trellis[(@as(usize, b) * 2 + 1) * words_tile ..][0..words_tile];
                    for (0..32) |l| {
                        const dec = decodeTile(cb, use_reg, t0, t1, &maps[l], halves);
                        const wb = @as(usize, i * 4) * 32 + l;
                        wt[wb] = dec.b0[0..4].*;
                        wt[wb + 32] = dec.b0[4..8].*;
                        wt[wb + 64] = dec.b1[0..4].*;
                        wt[wb + 96] = dec.b1[4..8].*;
                    }
                }
            }
            for (0..8) |sg| {
                const band = g0 + 16 * @as(u32, @intCast(sg));
                if (band >= count) continue;
                for (0..cn) |i| {
                    const b = c0 + @as(u32, @intCast(i));
                    var b0: [32]FragH = undefined;
                    var b1: [32]FragH = undefined;
                    var a0: [32]FragH = undefined;
                    for (0..32) |l| {
                        const wb = (i * 4) * 32 + l;
                        @memcpy(b0[l][0..4], &wt[wb]);
                        @memcpy(b0[l][4..8], &wt[wb + 32]);
                        @memcpy(b1[l][0..4], &wt[wb + 64]);
                        @memcpy(b1[l][4..8], &wt[wb + 96]);
                        const h = fragHome(@intCast(l));
                        const m0 = band + h.y;
                        const m1 = band + h.y + 8;
                        const p0 = members[@min(m0, count - 1)];
                        const p1 = members[@min(m1, count - 1)];
                        a0[l] = loadXh(x_mat, k, p0, p1, m0 < count, m1 < count, h.x, 16 * b);
                    }
                    mmaSimd(&lo[sg], &hi[sg], &a0, &b0, &b1);
                    if (b + 1 == slice_end[sg]) {
                        if (slice_end[sg] == steps - shift_bug) {
                            tlo[sg] = lo[sg];
                            thi[sg] = hi[sg];
                        } else for (0..32) |l| for (0..8) |e| {
                            tlo[sg][l][e] += lo[sg][l][e];
                            thi[sg][l][e] += hi[sg][l][e];
                        };
                        lo[sg] = @splat(@splat(0));
                        hi[sg] = @splat(@splat(0));
                        slice_end[sg] += steps;
                    }
                }
            }
        }
        for (0..8) |sg| {
            const band = g0 + 16 * @as(u32, @intCast(sg));
            if (band >= count) continue;
            for (0..32) |l| {
                const h = fragHome(@intCast(l));
                for (0..2) |q| {
                    const m = band + h.y + @as(u32, @intCast(q)) * 8;
                    if (m >= count) continue;
                    const pair = members[m];
                    for (0..4) |c| {
                        sums[@as(usize, pair) * 32 + h.x + c] = tlo[sg][l][4 * q + c];
                        sums[@as(usize, pair) * 32 + 16 + h.x + c] = thi[sg][l][4 * q + c];
                    }
                }
            }
        }
    }
}

test "decode-once EXL3 prefill matches shipped per-band K-split bitwise across formats, codebooks and counts" {
    var prng = std.Random.DefaultPrng.init(0x201_230_5a);
    const rnd = prng.random();
    const a = t.allocator;
    for ([_]exl3_format.Codebook{ .inst3, .mcg, .mul1 }) |cb| {
        for ([_]u16{ 0, 1, 7, 1337, 32768, 65535 }) |s| {
            try t.expectEqual(@as(u16, @bitCast(exl3_format.codebookValue(cb, s))), @as(u16, @bitCast(lutValReg(cb, s))));
        }
    }
    const cases = [_]struct { k: u32, halves: u32, cb: exl3_format.Codebook, reg: bool, count: u32 }{
        .{ .k = 1152, .halves = 4, .cb = .mcg, .reg = true, .count = 33 },
        .{ .k = 1152, .halves = 6, .cb = .mcg, .reg = true, .count = 64 },
        .{ .k = 2304, .halves = 6, .cb = .mcg, .reg = false, .count = 96 },
        .{ .k = 2304, .halves = 8, .cb = .inst3, .reg = true, .count = 128 },
        .{ .k = 1152, .halves = 5, .cb = .mul1, .reg = true, .count = 129 },
        .{ .k = 2304, .halves = 4, .cb = .mcg, .reg = true, .count = 256 },
        .{ .k = 1152, .halves = 6, .cb = .mcg, .reg = false, .count = 300 },
        .{ .k = 1152, .halves = 4, .cb = .mcg, .reg = true, .count = 1024 },
    };
    for (cases) |c| {
        const nblk = c.k / 16;
        const trellis = try a.alloc(u32, @as(usize, nblk) * 2 * c.halves * 4);
        defer a.free(trellis);
        for (trellis) |*w| w.* = rnd.int(u32);
        const x_mat = try a.alloc(f16, @as(usize, c.count) * c.k);
        defer a.free(x_mat);
        for (x_mat) |*v| v.* = @floatCast(rnd.floatNorm(f32) * 0.25);
        const members = try a.alloc(u32, c.count);
        defer a.free(members);
        for (members, 0..) |*m, i| m.* = @intCast(i);
        rnd.shuffle(u32, members);
        const want = try a.alloc(f32, @as(usize, c.count) * 32);
        defer a.free(want);
        const got = try a.alloc(f32, @as(usize, c.count) * 32);
        defer a.free(got);
        @memset(want, 0);
        @memset(got, 0);
        simShipped(x_mat, trellis, members, c.count, c.k, c.halves, c.cb, c.reg, want);
        simDecodeOnce(x_mat, trellis, members, c.count, c.k, c.halves, c.cb, c.reg, 0, got);
        for (want, got) |w, g| try t.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
        if (c.count == 64) {
            const bad = try a.alloc(f32, got.len);
            defer a.free(bad);
            @memset(bad, 0);
            simDecodeOnce(x_mat, trellis, members, c.count, c.k, c.halves, c.cb, c.reg, 1, bad);
            var diff: usize = 0;
            for (want, bad) |w, b| if (@as(u32, @bitCast(w)) != @as(u32, @bitCast(b))) {
                diff += 1;
            };
            try t.expect(diff > 0);
        }
    }
}

test "1024-row prefill chunk contracts, ring sizing, and TF_INK_PREFILL_NO_CUTS" {
    try t.expectEqual(@as(usize, 512), state.prompt_rows);
    try t.expectEqual(@as(usize, 1024), state.wide_prompt_rows);
    try t.expectEqual(@as(usize, 4096), state.max_rows);
    try t.expectEqual(@as(usize, 1536), state.slidingRingFor(512));
    try t.expectEqual(@as(usize, 2048), state.slidingRingFor(1024));
    try t.expectEqual(@as(usize, 3072), state.slidingRingFor(2048));
    try t.expectEqual(state.kvBytesFor(4096, 48), state.kvBytesForRing(4096, 48, 1536));
    try t.expect(state.kvBytesForRing(4096, 48, 2048) > state.kvBytesForRing(4096, 48, 1536));
    try t.expect(snapshot.bytesFor(4096, 48, 2048) > snapshot.bytesFor(4096, 48, 1536));
    try t.expect(state.scratchBytesFor(1024, 4, 48) > state.scratchBytesFor(512, 4, 48));
    try t.expectEqual(@as(u32, 32768), experts_plan.max_group_pairs);
    try t.expectEqual(@as(u32, 4096), experts_plan.group_cap);
    try t.expectEqual(@as(u32, 4096), glue.max_rows);
    try t.expectEqual(@as(u32, 4096), loop.max_rows);
    try t.expectEqual(@as(usize, 4096), runtime_plan.max_stage_rows);
    try t.expect(glue_plan.valid(.router, .{ .rows = 1024, .n = 8, .k = 2304 }));
    try t.expect(glue_plan.valid(.router, .{ .rows = 4096, .n = 8, .k = 2304 }));
    try t.expect(!glue_plan.valid(.router, .{ .rows = 4097, .n = 8, .k = 2304 }));
    try t.expect(loop_plan.valid(.gates, .{ .rows = 1024, .n = 2304, .k = 64 }));
    try t.expect(loop_plan.valid(.gates, .{ .rows = 4096, .n = 2304, .k = 64 }));
    try t.expect(!loop_plan.valid(.gates, .{ .rows = 4097, .n = 2304, .k = 64 }));

    try t.expectEqual(@as(u32, 256), exl3_units.prefill_once_below);
    const src = try exl3_units.prefillOnceSource(t.allocator, true, false, false, false, 4, false, "// body");
    defer t.allocator.free(src);
    try t.expect(std.mem.indexOf(u8, src, "#define TF_INK_EXL3_PREFILL_ONCE 1") != null);
    try t.expect(std.mem.indexOf(u8, src, "#define TF_INK_UNITS_HALVES 4u") != null);
    try t.expect(!forward.usesCutsFor(64, false));
    try t.expect(forward.usesCutsFor(512, false));
    try t.expect(forward.usesCutsFor(1024, false));
    try t.expect(!forward.usesCutsFor(512, true));
    try t.expect(!forward.usesCutsFor(1024, true));
    try t.expectEqual(@as(usize, 0), forward.decodeCut(12, 512, false));
    try t.expectEqual(@as(usize, 0), forward.decodeCut(12, 1024, false));
    try t.expectEqual(@as(usize, 12), forward.decodeCut(12, 16, false));
}
