//! Exhaustive host bitwise checks for TF_INK_UNITS_V2 lane math, 8KB reduction, and TF_INK_EXL3_SHIFT32 extract.
const std = @import("std");
const format = @import("core").exl3_format;
const src = @import("inkling2_exl3_metal");

fn fragHome(lane: u32) [2]u32 {
    return .{ (lane & 8) + ((lane & 1) << 2), ((lane & 16) >> 2) | ((lane >> 1) & 3) };
}

fn unitsMaps(halves: u32, lane: u32) [8]u32 {
    const h = fragHome(lane);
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

fn shift32H4(tile: []const u32, lane: u32, fault: u5) [8]u16 {
    const hy = fragHome(lane)[1];
    const s = (2 * hy + (lane & 1) + 15) & 15;
    const s1 = (s + 1) & 15;
    const sr: u5 = if ((lane & 8) != 0) 0 else 4;
    const a0 = tile[s];
    const a1 = tile[s1];
    const ph = ((a0 << 16) | (a1 >> 16)) >> sr;
    const pl = a1 >> sr;
    return .{
        @truncate(ph >> (10 +% fault)), @truncate(ph >> 8),
        @truncate(pl >> 10),            @truncate(pl >> 8),
        @truncate(ph >> 2),             @truncate(ph),
        @truncate(pl >> 2),             @truncate(pl),
    };
}

fn shift32H6(tile: []const u32, lane: u32, fault: u5) [8]u16 {
    const hy = fragHome(lane)[1];
    const s = if ((lane & 1) != 0) (3 * hy + 1) else (if (hy == 0) 23 else 3 * hy - 1);
    const s1 = if (s == 23) 0 else s + 1;
    const s2 = if (s1 == 23) 0 else s1 + 1;
    const b16 = (lane & 1) == 0;
    const sr6: u5 = if ((lane & 8) != 0) 0 else 6;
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
        @truncate(pu0 >> (7 +% fault)), @truncate(pu0 >> 4),
        @truncate(pu2 >> 3),            @truncate(pu2),
        @truncate(pu1 >> 9),            @truncate(pu1 >> 6),
        @truncate(pu3 >> 3),            @truncate(pu3),
    };
}

fn shift32H8(tile: []const u32, lane: u32, fault: u5) [8]u16 {
    const hy = fragHome(lane)[1];
    const s = (4 * hy + 2 * (lane & 1) + 31) & 31;
    const s1 = (s + 1) & 31;
    const s2 = (s + 2) & 31;
    const sr: u5 = if ((lane & 8) != 0) 0 else 8;
    const a0 = tile[s];
    const a1 = tile[s1];
    const a2 = tile[s2];
    const p0h = ((a0 << 16) | (a1 >> 16)) >> sr;
    const p0l = a1 >> sr;
    const p1h = ((a1 << 16) | (a2 >> 16)) >> sr;
    const p1l = a2 >> sr;
    return .{
        @truncate(p0h >> (4 +% fault)), @truncate(p0h),
        @truncate(p1h >> 4),            @truncate(p1h),
        @truncate(p0l >> 4),            @truncate(p0l),
        @truncate(p1l >> 4),            @truncate(p1l),
    };
}

test "EXL3 units V2 closed-form lane math matches exl3_units_maps on all 32 lanes for h=4, 6, 8" {
    for (0..32) |li| {
        const lane: u32 = @intCast(li);
        const hy = fragHome(lane)[1];
        const m4 = unitsMaps(4, lane)[0];
        try std.testing.expectEqual(m4 & 63, (2 * hy + (lane & 1) + 15) & 15);
        try std.testing.expectEqual(((m4 >> 6) & 31) - 18, (lane & 8) >> 1);
        const m6 = unitsMaps(6, lane)[0];
        const s6: u32 = if ((lane & 1) != 0) (3 * hy + 1) else (if (hy == 0) 23 else 3 * hy - 1);
        try std.testing.expectEqual(m6 & 63, s6);
        const sl6: u32 = (if ((lane & 1) != 0) @as(u32, 0) else 16) + (if ((lane & 8) != 0) @as(u32, 6) else 0);
        try std.testing.expectEqual(((m6 >> 6) & 31) - 3, sl6);
        const m8 = unitsMaps(8, lane)[0];
        try std.testing.expectEqual(m8 & 63, (4 * hy + 2 * (lane & 1) + 31) & 31);
        try std.testing.expectEqual(((m8 >> 6) & 31) - 20, lane & 8);
    }
}

test "EXL3 SHIFT32 32-bit funnel extract matches mapped_state_u32 bitwise over 1M states per format" {
    var prng = std.Random.DefaultPrng.init(0x51a7_32e3);
    const rnd = prng.random();
    var tile: [32]u32 = undefined;
    var fault_caught = [3]bool{ false, false, false };
    for (0..4096) |_| {
        for (&tile) |*w| w.* = rnd.int(u32);
        for (0..32) |li| {
            const lane: u32 = @intCast(li);
            const m4 = unitsMaps(4, lane);
            const g4 = shift32H4(tile[0..16], lane, 0);
            const f4 = shift32H4(tile[0..16], lane, 1);
            for (0..8) |e| try std.testing.expectEqual(mappedStateU32(tile[0..16], m4[e]), g4[e]);
            if (f4[0] != g4[0]) fault_caught[0] = true;

            const m6 = unitsMaps(6, lane);
            const g6 = shift32H6(tile[0..24], lane, 0);
            const f6 = shift32H6(tile[0..24], lane, 1);
            for (0..8) |e| try std.testing.expectEqual(mappedStateU32(tile[0..24], m6[e]), g6[e]);
            if (f6[0] != g6[0]) fault_caught[1] = true;

            const m8 = unitsMaps(8, lane);
            const g8 = shift32H8(tile[0..32], lane, 0);
            const f8 = shift32H8(tile[0..32], lane, 1);
            for (0..8) |e| try std.testing.expectEqual(mappedStateU32(tile[0..32], m8[e]), g8[e]);
            if (f8[0] != g8[0]) fault_caught[2] = true;
        }
    }
    for (fault_caught) |c| try std.testing.expect(c);
}

test "EXL3 units V2 8KB reduction matches shipped 16KB reduction bit-exact across 1 to 33 members" {
    var prng = std.Random.DefaultPrng.init(0x2048_4096);
    const rnd = prng.random();
    const n: usize = 32;
    for ([_]u32{ 1, 2, 4, 7, 8, 9, 15, 16, 17, 24, 32, 33 }) |count| {
        var partials: [33][8][n]f32 = undefined;
        for (0..count) |r| {
            for (0..8) |sg| {
                for (0..n) |c| partials[r][sg][c] = (rnd.float(f32) - 0.5) * 4.0;
            }
        }
        var ref_out: [33][n]f32 = @splat(@splat(0));
        var v2_out: [33][n]f32 = @splat(@splat(0));

        // Shipped 32-row band, part[4096], o = 0..7 FP32 add order.
        var band: u32 = 0;
        while (band < count) : (band += 32) {
            for (0..2) |half_idx| {
                const base = band + @as(u32, @intCast(half_idx)) * 16;
                if (base >= count) continue;
                var part: [4096]f32 = @splat(0);
                for (0..8) |sg| {
                    for (0..32) |li| {
                        const h = fragHome(@intCast(li));
                        for (0..8) |e| {
                            const r = base + h[1] + @as(u32, @intCast((e >> 2) * 8));
                            const c0 = h[0] + @as(u32, @intCast(e & 3));
                            if (r < count) {
                                part[(sg * 16 + e) * 32 + li] = partials[r][sg][c0];
                                part[(sg * 16 + 8 + e) * 32 + li] = partials[r][sg][16 + c0];
                            }
                        }
                    }
                }
                for (0..8) |sg| {
                    const e0 = 2 * sg;
                    const side = e0 >> 3;
                    const el = e0 & 7;
                    const q = el >> 2;
                    const c = el & 3;
                    for (0..32) |li| {
                        const h = fragHome(@intCast(li));
                        const r = base + h[1] + @as(u32, @intCast(q * 8));
                        if (r >= count) continue;
                        var v0 = part[e0 * 32 + li];
                        var v1 = part[(e0 + 1) * 32 + li];
                        for (1..8) |o| {
                            v0 += part[(o * 16 + e0) * 32 + li];
                            v1 += part[(o * 16 + e0 + 1) * 32 + li];
                        }
                        ref_out[r][16 * side + h[0] + c] = v0;
                        ref_out[r][16 * side + h[0] + c + 1] = v1;
                    }
                }
            }
        }

        // V2 16-row band, part[2048] (two 8-row halves), dead-lane skip, 8-sg parallel o = 0..7 FP32 add order.
        band = 0;
        while (band < count) : (band += 16) {
            for (0..2) |q| {
                if (band + @as(u32, @intCast(q * 8)) >= count) continue;
                var part: [2048]f32 = @splat(std.math.nan(f32));
                for (0..8) |sg| {
                    for (0..32) |li| {
                        const h = fragHome(@intCast(li));
                        const r = band + h[1] + @as(u32, @intCast(q * 8));
                        if (r < count) {
                            for (0..4) |e| {
                                part[(sg * 8 + e) * 32 + li] = partials[r][sg][h[0] + e];
                                part[(sg * 8 + 4 + e) * 32 + li] = partials[r][sg][16 + h[0] + e];
                            }
                        }
                    }
                }
                for (0..8) |sg| {
                    for (0..32) |li| {
                        const h = fragHome(@intCast(li));
                        const r = band + h[1] + @as(u32, @intCast(q * 8));
                        if (r >= count) continue;
                        var v = part[sg * 32 + li];
                        for (1..8) |o| v += part[(o * 8 + sg) * 32 + li];
                        v2_out[r][16 * (sg >> 2) + h[0] + (sg & 3)] = v;
                    }
                }
            }
        }

        for (0..count) |r| {
            for (0..n) |c| {
                try std.testing.expectEqual(@as(u32, @bitCast(ref_out[r][c])), @as(u32, @bitCast(v2_out[r][c])));
            }
        }
    }
}

test "EXL3 units source embeds tf_exl3_units_v2 and preserves all existing fast decode needles" {
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, "void tf_exl3_units_v2") != null);
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, "TF_INK_EXL3_SHIFT32") != null);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src.experts_exl3_units, "const uint halves = TF_INK_UNITS_HALVES;"));
    // Spot-check mcg codebook bit-exactness on f16 add against scalar reference.
    for (0..65536) |si| {
        const s: u16 = @intCast(si);
        const x: u32 = ((@as(u32, s) *% format.McgMul) & format.Mask) ^ format.Flip;
        const lo: f16 = @bitCast(@as(u16, @truncate(x)));
        const hi: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
        const got: f16 = lo + hi;
        const ref = format.codebookValue(.mcg, s);
        try std.testing.expectEqual(@as(u16, @bitCast(ref)), @as(u16, @bitCast(got)));
    }
}
