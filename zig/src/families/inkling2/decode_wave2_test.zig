//! Host 0-ULP bitwise parity tests for Decode Wave 2 (ATTN_GQA3_DIRECT, DF2_Q4_8KB, Q8_FUSE_8KB, EPI_ZERO).
const std = @import("std");
const env = @import("sys").environment;
const mtl_src = @import("inkling2_exl3_metal");
const ap = @import("metal_exl3/attention_plan.zig");
const df2p = @import("dflash2_fuse_plan.zig");

const log2e: f32 = 1.4426950408889634;
const head_dim: usize = 128;
const extent: usize = 1024;

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7fff +% lsb) >> 16);
}

fn f32FromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn prngF32(rng: *std.Random.DefaultPrng, scale: f32) f32 {
    const r = rng.random().float(f32) * 2.0 - 1.0;
    return f32FromBf16(bf16FromF32(r * scale));
}

fn refChunk(
    q: []const u16,
    kc: []const u16,
    vc: []const u16,
    tab: []const u16,
    pos: u32,
    ring: u32,
    prow: usize,
    kvh: usize,
    lo: u32,
    chunk: u32,
    c: u32,
    scale: f32,
    out_o: *[head_dim]f32,
    out_m: *f32,
    out_l: *f32,
) void {
    const from = @max(lo, c * chunk);
    const to = @min(pos + 1, (c + 1) * chunk);
    @memset(out_o, 0.0);
    var top: f32 = -std.math.inf(f32);
    var total: f32 = 0.0;
    var phys = from % ring;
    var kp = from;
    while (kp < to) : (kp += 1) {
        const kv_off = (kvh * ring + phys) * head_dim;
        var dot_s: f32 = 0.0;
        for (0..head_dim) |d| dot_s += f32FromBf16(q[prow * head_dim + d]) * f32FromBf16(kc[kv_off + d]);
        const dist = pos - kp;
        const bias: f32 = if (dist < extent) f32FromBf16(tab[prow * extent + dist]) else 0.0;
        const score = (dot_s * scale + bias) * log2e;
        const next = @max(top, score);
        const a0 = @exp2(top - next);
        const b0 = @exp2(score - next);
        const p = f32FromBf16(bf16FromF32(b0));
        total = total * a0 + p;
        for (0..head_dim) |d| out_o[d] = out_o[d] * a0 + p * f32FromBf16(vc[kv_off + d]);
        top = next;
        phys += 1;
        if (phys == ring) phys = 0;
    }
    out_m.* = top;
    out_l.* = total;
}

fn refMergeDirect(
    part_o: []const [head_dim]f32,
    part_m: []const f32,
    part_l: []const f32,
    sink_bf: u16,
    gate_row: []const u16,
    out_bf: *[head_dim]u16,
) void {
    for (0..head_dim) |d| {
        var mm: f32 = -std.math.inf(f32);
        var ll: f32 = 0.0;
        var oo: f32 = 0.0;
        for (0..part_o.len) |ci| {
            const cm = part_m[ci];
            const cl = part_l[ci];
            const co = part_o[ci][d];
            const mn = @max(mm, cm);
            const x = @exp2(mm - mn);
            const y = @exp2(cm - mn);
            ll = ll * x + cl * y;
            oo = oo * x + co * y;
            mm = mn;
        }
        const sk = f32FromBf16(sink_bf) * log2e;
        const mf = @max(mm, sk);
        const a0 = @exp2(mm - mf);
        const yv = oo * a0 / (ll * a0 + @exp2(sk - mf));
        const gv = f32FromBf16(gate_row[d]);
        out_bf[d] = bf16FromF32(yv * (1.0 / (1.0 + @exp(-gv))));
    }
}

test "decode wave2: Lever 1 TF_INK_ATTN_GQA3_DIRECT planner and 0-ULP wave-folded parity" {
    try std.testing.expectEqual(ap.DirectMode.none, ap.directMode(0, 1, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.none, ap.directMode(4, 0, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.none, ap.directMode(4, 1, 16, 8));
    try std.testing.expectEqual(ap.DirectMode.direct1, ap.directMode(1, 1, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.direct4, ap.directMode(1, 2, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.direct4, ap.directMode(3, 8, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.none, ap.directMode(3, 9, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.direct4, ap.directMode(4, 9, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.direct4, ap.directMode(8, 33, 24, 8));
    try std.testing.expectEqual(ap.DirectMode.none, ap.directMode(8, 34, 24, 8));

    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x54_01_d1ce);
    const ring: u32 = 1088;
    const heads: usize = 3;
    const q = try alloc.alloc(u16, heads * head_dim);
    defer alloc.free(q);
    const kc = try alloc.alloc(u16, ring * head_dim);
    defer alloc.free(kc);
    const vc = try alloc.alloc(u16, ring * head_dim);
    defer alloc.free(vc);
    const tab = try alloc.alloc(u16, heads * extent);
    defer alloc.free(tab);
    const gate = try alloc.alloc(u16, heads * head_dim);
    defer alloc.free(gate);
    var sink: [heads]u16 = undefined;
    for (q) |*v| v.* = bf16FromF32(prngF32(&rng, 0.5));
    for (kc) |*v| v.* = bf16FromF32(prngF32(&rng, 0.5));
    for (vc) |*v| v.* = bf16FromF32(prngF32(&rng, 0.5));
    for (tab) |*v| v.* = bf16FromF32(prngF32(&rng, 0.25));
    for (gate) |*v| v.* = bf16FromF32(prngF32(&rng, 2.0));
    for (&sink) |*v| v.* = bf16FromF32(prngF32(&rng, 1.5));

    const Case = struct { pos: u32, window: u32, chunk: u32 };
    const cases = [_]Case{
        .{ .pos = 0, .window = 1024, .chunk = 32 },
        .{ .pos = 31, .window = 1024, .chunk = 32 },
        .{ .pos = 32, .window = 1024, .chunk = 32 },
        .{ .pos = 127, .window = 1024, .chunk = 32 },
        .{ .pos = 128, .window = 1024, .chunk = 32 },
        .{ .pos = 500, .window = 0, .chunk = 32 },
        .{ .pos = 1055, .window = 1024, .chunk = 32 },
    };
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    for (cases) |cs| {
        const lo: u32 = if (cs.window > 0 and cs.pos + 1 > cs.window) cs.pos + 1 - cs.window else 0;
        const first: u32 = if (cs.window > 0) lo / cs.chunk else 0;
        const n_chunks: usize = cs.pos / cs.chunk - first + 1;
        for (0..heads) |g| {
            const po = try alloc.alloc([head_dim]f32, n_chunks);
            defer alloc.free(po);
            const pm = try alloc.alloc(f32, n_chunks);
            defer alloc.free(pm);
            const pl = try alloc.alloc(f32, n_chunks);
            defer alloc.free(pl);
            for (0..n_chunks) |ci| refChunk(q, kc, vc, tab, cs.pos, ring, g, 0, lo, cs.chunk, first + @as(u32, @intCast(ci)), scale, &po[ci], &pm[ci], &pl[ci]);
            var ref_out: [head_dim]u16 = undefined;
            refMergeDirect(po, pm, pl, sink[g], gate[g * head_dim ..][0..head_dim], &ref_out);

            // Simulate direct1 (n_chunks==1) and direct4 (4-SG wave-folded left-to-right).
            var dir_out: [head_dim]u16 = undefined;
            if (n_chunks == 1) {
                var c_o: [head_dim]f32 = undefined;
                var c_m: f32 = 0;
                var c_l: f32 = 0;
                refChunk(q, kc, vc, tab, cs.pos, ring, g, 0, lo, cs.chunk, first, scale, &c_o, &c_m, &c_l);
                const mn = @max(-std.math.inf(f32), c_m);
                const x = @exp2(-std.math.inf(f32) - mn);
                const y0 = @exp2(c_m - mn);
                const ll = 0.0 * x + c_l * y0;
                const sk = f32FromBf16(sink[g]) * log2e;
                const mf = @max(mn, sk);
                const a0 = @exp2(mn - mf);
                const denom = ll * a0 + @exp2(sk - mf);
                for (0..head_dim) |d| {
                    const oo = 0.0 * x + c_o[d] * y0;
                    const yi = oo * a0 / denom;
                    const gv = f32FromBf16(gate[g * head_dim + d]);
                    dir_out[d] = bf16FromF32(yi * (1.0 / (1.0 + @exp(-gv))));
                }
            } else {
                var mm: [head_dim]f32 = @splat(-std.math.inf(f32));
                var ll: [head_dim]f32 = @splat(0.0);
                var oo: [head_dim]f32 = @splat(0.0);
                var wave: usize = 0;
                while (wave < n_chunks) : (wave += 4) {
                    const take = @min(4, n_chunks - wave);
                    var tg_o: [4][head_dim]f32 = undefined;
                    var tg_m: [4]f32 = undefined;
                    var tg_l: [4]f32 = undefined;
                    for (0..take) |sg| refChunk(q, kc, vc, tab, cs.pos, ring, g, 0, lo, cs.chunk, first + @as(u32, @intCast(wave + sg)), scale, &tg_o[sg], &tg_m[sg], &tg_l[sg]);
                    for (0..take) |s| {
                        for (0..head_dim) |d| {
                            const mn = @max(mm[d], tg_m[s]);
                            const x = @exp2(mm[d] - mn);
                            const y = @exp2(tg_m[s] - mn);
                            ll[d] = ll[d] * x + tg_l[s] * y;
                            oo[d] = oo[d] * x + tg_o[s][d] * y;
                            mm[d] = mn;
                        }
                    }
                }
                const sk = f32FromBf16(sink[g]) * log2e;
                for (0..head_dim) |d| {
                    const mf = @max(mm[d], sk);
                    const a0 = @exp2(mm[d] - mf);
                    const yv = oo[d] * a0 / (ll[d] * a0 + @exp2(sk - mf));
                    const gv = f32FromBf16(gate[g * head_dim + d]);
                    dir_out[d] = bf16FromF32(yv * (1.0 / (1.0 + @exp(-gv))));
                }
            }
            try std.testing.expectEqualSlices(u16, &ref_out, &dir_out);
        }
    }
}

test "decode wave2: Lever 2 TF_INK_DF2_Q4_8KB plan and 2-half SK=8 reduction bit-exact parity" {
    const l16_off = df2p.planLinearWith(2304, 8, 8, false).?;
    try std.testing.expectEqual(df2p.Q4LinearKind.sk8_r16, l16_off.kind);
    const l64_off = df2p.planLinearWith(2304, 8, 64, false).?;
    try std.testing.expectEqual(df2p.Q4LinearKind.sk8_r32, l64_off.kind);
    try std.testing.expectEqual(@as(u32, 2), l64_off.grid_y);

    const l16_on = df2p.planLinearWith(2304, 8, 8, true).?;
    try std.testing.expectEqual(df2p.Q4LinearKind.sk8_8kb_r16, l16_on.kind);
    try std.testing.expectEqual(@as(u32, 1), l16_on.grid_y);
    const l32_on = df2p.planLinearWith(2304, 8, 32, true).?;
    try std.testing.expectEqual(df2p.Q4LinearKind.sk8_8kb_r32, l32_on.kind);
    try std.testing.expectEqual(@as(u32, 1), l32_on.grid_y);
    const l64_on = df2p.planLinearWith(2304, 8, 64, true).?;
    try std.testing.expectEqual(df2p.Q4LinearKind.sk8_8kb_r64, l64_on.kind);
    try std.testing.expectEqual(@as(u32, 1), l64_on.grid_y);
    try std.testing.expectEqual(df2p.Q4LinearKind.sk4_r64, df2p.planLinearWith(6912, 4, 64, true).?.kind);

    // Verify 2-half 8KB reduction indexing and exact s2=0..7 FP32 add order matches 16KB SK=8 reduction.
    var rng = std.Random.DefaultPrng.init(0x54_02_8b);
    var c_sg: [8][32][16]f32 = undefined;
    for (0..8) |ks| for (0..32) |lane| for (0..16) |i| {
        c_sg[ks][lane][i] = (rng.random().float(f32) * 2.0 - 1.0) * 3.0;
    };
    var y_ref: [16 * 32]u16 = @splat(0);
    var y_8kb: [16 * 32]u16 = @splat(0);
    var part16: [8 * 16 * 32]f32 = undefined;
    for (0..8) |ks| for (0..32) |lane| for (0..16) |i| {
        part16[(ks * 16 + i) * 32 + lane] = c_sg[ks][lane][i];
    };
    for (0..8) |ks| for (0..32) |lane| {
        const nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
        const mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
        const base_i = 2 * ks;
        const out_m = mb + 8 * ((base_i >> 2) & 1);
        const out_n = nb + 16 * (base_i >> 3) + (base_i & 3);
        var v0 = part16[base_i * 32 + lane];
        var v1 = part16[(base_i + 1) * 32 + lane];
        for (1..8) |s2| {
            const off = (s2 * 16 + base_i) * 32 + lane;
            v0 += part16[off];
            v1 += part16[off + 32];
        }
        y_ref[out_m * 32 + out_n] = bf16FromF32(v0);
        y_ref[out_m * 32 + out_n + 1] = bf16FromF32(v1);
    };
    var part8: [8 * 8 * 32]f32 = undefined;
    for (0..2) |half_idx| {
        const hi_off = half_idx * 8;
        for (0..8) |ks| for (0..32) |lane| for (0..8) |i| {
            part8[(ks * 8 + i) * 32 + lane] = c_sg[ks][lane][hi_off + i];
        };
        for (0..4) |ks| for (0..32) |lane| {
            const nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
            const mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
            const loc_i = 2 * ks;
            const base_i = hi_off + loc_i;
            const out_m = mb + 8 * ((base_i >> 2) & 1);
            const out_n = nb + 16 * (base_i >> 3) + (base_i & 3);
            var v0 = part8[loc_i * 32 + lane];
            var v1 = part8[(loc_i + 1) * 32 + lane];
            for (1..8) |s2| {
                const off = (s2 * 8 + loc_i) * 32 + lane;
                v0 += part8[off];
                v1 += part8[off + 32];
            }
            y_8kb[out_m * 32 + out_n] = bf16FromF32(v0);
            y_8kb[out_m * 32 + out_n + 1] = bf16FromF32(v1);
        };
    }
    try std.testing.expectEqualSlices(u16, &y_ref, &y_8kb);
}

test "decode wave2: Lever 4 TF_INK_EXL3_EPI_ZERO combine order and shader/env contracts" {
    // Ascending-expert combine order is bit-identical between 8-SG TG combine and 1-SG zero-TG combine.
    var rng = std.Random.DefaultPrng.init(0x54_04_e0);
    const ids = [_]u32{ 91, 12, 127, 4, 64, 33, 88, 7 };
    var gammas: [8]f32 = undefined;
    var vals: [8][128]u16 = undefined;
    for (0..8) |s| {
        gammas[s] = rng.random().float(f32) * 0.3 + 0.05;
        for (0..128) |d| vals[s][d] = bf16FromF32(prngF32(&rng, 2.0));
    }
    var order: [8]usize = undefined;
    var used: u8 = 0;
    for (0..8) |rank| {
        var best_e: u32 = 128;
        var best_s: usize = 0;
        for (0..8) |s| {
            if (((used >> @intCast(s)) & 1) == 0 and ids[s] < best_e) {
                best_e = ids[s];
                best_s = s;
            }
        }
        order[rank] = best_s;
        used |= @as(u8, 1) << @intCast(best_s);
    }
    var ref_comb: [128]u16 = undefined;
    var zero_comb: [128]u16 = undefined;
    var tg_prod: [8][128]f32 = undefined;
    for (0..8) |r| for (0..128) |d| {
        tg_prod[r][d] = f32FromBf16(vals[order[r]][d]) * gammas[order[r]];
    };
    for (0..128) |d| {
        var acc_ref: f32 = 0.0;
        for (0..8) |r| acc_ref += tg_prod[r][d];
        ref_comb[d] = bf16FromF32(acc_ref);
    }
    for (0..32) |lane| {
        var acc: [4]f32 = .{ 0, 0, 0, 0 };
        for (0..8) |r| {
            const slot = order[r];
            for (0..4) |j| acc[j] += f32FromBf16(vals[slot][lane + 32 * j]) * gammas[slot];
        }
        for (0..4) |j| zero_comb[lane + 32 * j] = bf16FromF32(acc[j]);
    }
    try std.testing.expectEqualSlices(u16, &ref_comb, &zero_comb);

    // Shader symbol presence and registered default-OFF env switches.
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.attention_gqa3_direct, "tf_ink2_attn_scalar_gqa_direct1") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.attention_gqa3_direct, "tf_ink2_attn_scalar_gqa_batched_direct1") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.attention_gqa3_direct, "tf_ink2_attn_scalar_gqa_direct") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.attention_gqa3_direct, "tf_ink2_attn_scalar_gqa_batched_direct") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.dflash2_q4_wide, "tf_df2_q4_sk8_8kb_r16") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.dflash2_q4_wide, "tf_df2_q4_sk8_8kb_r32") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.dflash2_q4_wide, "tf_df2_q4_sk8_8kb_r64") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.experts_exl3_units, "tf_exl3_units_swiglu_rot_zero") != null);
    try std.testing.expect(std.mem.indexOf(u8, mtl_src.experts_exl3_units, "tf_exl3_units_combine_zero") != null);

    inline for (.{ "TF_INK_ATTN_GQA3_DIRECT", "TF_INK_DF2_Q4_8KB", "TF_INK_EXL3_EPI_ZERO" }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try std.testing.expectEqual(false, try env.value(bool, name, raw, false));
        try std.testing.expectEqual(true, try env.value(bool, name, "1", false));
        try std.testing.expectEqual(false, try env.value(bool, name, "0", false));
        try std.testing.expectError(error.InvalidEnvironment, env.value(bool, name, "2", false));
    }
}
