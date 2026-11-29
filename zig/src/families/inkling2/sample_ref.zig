//! Host reference twin of the 3-kernel Inkling 2 Mini on-GPU histogram sampler.
const std = @import("std");
const sp = @import("sample_plan.zig");

const Cand = struct { k: u32, id: u32 };

fn candBetter(_: void, a: Cand, b: Cand) bool {
    return a.k > b.k or (a.k == b.k and a.id < b.id);
}

fn scaledAt(logits: []const f32, idx: usize, cfg: sp.RowParams) f32 {
    return if ((cfg.flags & sp.row_greedy) != 0) logits[idx] else logits[idx] * cfg.inv_t;
}

/// Host reference of Pass 1 (tf_ink2_sample_mass).
pub fn sampleMass(logits: []const f32, cfg: sp.RowParams, out: []sp.ShardStat) void {
    const n_shards = sp.shardCount(logits.len);
    std.debug.assert(out.len >= n_shards);
    if ((cfg.flags & sp.row_active) == 0) return;
    const greedy = (cfg.flags & sp.row_greedy) != 0;
    for (0..n_shards) |sh| {
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        var bv: f32 = -std.math.inf(f32);
        var bid: u32 = 0xffff_ffff;
        for (v0..v1) |v| {
            const z = scaledAt(logits, v, cfg);
            const ok = greedy or std.math.isFinite(z);
            if (ok and sp.betterVal(z, @intCast(v), bv, bid)) {
                bv = z;
                bid = @intCast(v);
            }
        }
        var sum_exp: f32 = 0.0;
        var fin: u32 = 0;
        var adm: u32 = 0;
        if (!greedy and std.math.isFinite(bv)) {
            const min_floor = bv + cfg.min_log;
            for (v0..v1) |v| {
                const z = scaledAt(logits, v, cfg);
                if (std.math.isFinite(z)) {
                    sum_exp += @exp(z - bv);
                    fin += 1;
                    if (z >= min_floor) adm += 1;
                }
            }
        }
        out[sh] = .{ .rmax = bv, .sum_exp = sum_exp, .admitted = (fin << 16) | (adm & 0xffff), .argmax = bid };
    }
}

fn bisectTopK(logits: []const f32, shards: []const sp.ShardStat, cfg: sp.RowParams, rmax: f32, bin_idx: usize, need: u32) struct { key: u32, id: u32, mass: f32 } {
    const bin_lo: f32 = if (bin_idx + 1 < sp.hist_bins) rmax - @as(f32, @floatFromInt(bin_idx + 1)) * sp.hist_w - 1e-4 else -std.math.inf(f32);
    var key: u32 = 0;
    var bit: u6 = 32;
    while (bit > 0) {
        bit -= 1;
        const cand = key | (@as(u32, 1) << @intCast(bit));
        var c: u32 = 0;
        for (shards, 0..) |st, sh| {
            if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
            const v0 = sh * sp.shard_elems;
            const v1 = @min(v0 + sp.shard_elems, logits.len);
            for (v0..v1) |v| {
                const z = logits[v] * cfg.inv_t;
                if (std.math.isFinite(z) and sp.histBin(rmax, z) == bin_idx and sp.floatKey(z) >= cand) c += 1;
            }
        }
        if (c >= need) key = cand;
    }
    var gt: u32 = 0;
    for (shards, 0..) |st, sh| {
        if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (std.math.isFinite(z) and sp.histBin(rmax, z) == bin_idx and sp.floatKey(z) > key) gt += 1;
        }
    }
    const rem: u32 = if (need > gt) need - gt else 1;
    var id: u32 = 0;
    bit = 18;
    while (bit > 0) {
        bit -= 1;
        const cand = id | (@as(u32, 1) << @intCast(bit));
        if (cand >= logits.len) continue;
        var c: u32 = 0;
        for (shards, 0..) |st, sh| {
            if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
            const v0 = sh * sp.shard_elems;
            const v1 = @min(v0 + sp.shard_elems, @as(usize, cand));
            if (v0 >= v1) continue;
            for (v0..v1) |v| {
                const z = logits[v] * cfg.inv_t;
                if (std.math.isFinite(z) and sp.histBin(rmax, z) == bin_idx and sp.floatKey(z) == key) c += 1;
            }
        }
        if (c < rem) id = cand;
    }
    var mass: f32 = 0.0;
    for (shards, 0..) |st, sh| {
        if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (std.math.isFinite(z) and sp.histBin(rmax, z) == bin_idx and sp.atOrBefore(sp.floatKey(z), @intCast(v), key, id)) mass += @exp(z - rmax);
        }
    }
    return .{ .key = key, .id = id, .mass = mass };
}

fn bisectTopP(logits: []const f32, shards: []const sp.ShardStat, cfg: sp.RowParams, rmax: f32, bin_idx: usize, top_key: u32, top_id: u32, above_p: f32, target: f32) struct { found: bool, key: u32, id: u32, mass: f32 } {
    const bin_lo: f32 = if (bin_idx + 1 < sp.hist_bins) rmax - @as(f32, @floatFromInt(bin_idx + 1)) * sp.hist_w - 1e-4 else -std.math.inf(f32);
    var tot: f32 = 0.0;
    for (shards, 0..) |st, sh| {
        if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (std.math.isFinite(z) and sp.histBin(rmax, z) == bin_idx and sp.atOrBefore(sp.floatKey(z), @intCast(v), top_key, top_id)) tot += @exp(z - rmax);
        }
    }
    if (above_p + tot < target) return .{ .found = false, .key = 0, .id = 0xffff_ffff, .mass = tot };
    var key: u32 = 0;
    var bit: u6 = 32;
    while (bit > 0) {
        bit -= 1;
        const cand = key | (@as(u32, 1) << @intCast(bit));
        var m: f32 = 0.0;
        for (shards, 0..) |st, sh| {
            if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
            const v0 = sh * sp.shard_elems;
            const v1 = @min(v0 + sp.shard_elems, logits.len);
            for (v0..v1) |v| {
                const z = logits[v] * cfg.inv_t;
                if (!std.math.isFinite(z) or sp.histBin(rmax, z) != bin_idx) continue;
                const k = sp.floatKey(z);
                if (k >= cand and sp.atOrBefore(k, @intCast(v), top_key, top_id)) m += @exp(z - rmax);
            }
        }
        if (above_p + m >= target) key = cand;
    }
    var m_gt: f32 = 0.0;
    for (shards, 0..) |st, sh| {
        if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (!std.math.isFinite(z) or sp.histBin(rmax, z) != bin_idx) continue;
            const k = sp.floatKey(z);
            if (k > key and sp.atOrBefore(k, @intCast(v), top_key, top_id)) m_gt += @exp(z - rmax);
        }
    }
    const base_gt = above_p + m_gt;
    var id: u32 = 0;
    bit = 18;
    while (bit > 0) {
        bit -= 1;
        const cand = id | (@as(u32, 1) << @intCast(bit));
        if (cand >= logits.len) continue;
        var m_eq: f32 = 0.0;
        for (shards, 0..) |st, sh| {
            if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
            const v0 = sh * sp.shard_elems;
            const v1 = @min(v0 + sp.shard_elems, @as(usize, cand));
            if (v0 >= v1) continue;
            for (v0..v1) |v| {
                const z = logits[v] * cfg.inv_t;
                if (!std.math.isFinite(z) or sp.histBin(rmax, z) != bin_idx) continue;
                const k = sp.floatKey(z);
                if (k == key and sp.atOrBefore(k, @intCast(v), top_key, top_id)) m_eq += @exp(z - rmax);
            }
        }
        if (base_gt + m_eq < target) id = cand;
    }
    return .{ .found = true, .key = key, .id = id, .mass = tot };
}

fn gatherBin(logits: []const f32, shards: []const sp.ShardStat, cfg: sp.RowParams, rmax: f32, bin_idx: usize, top_key: u32, top_id: u32, buf: *[sp.refine_cap]Cand) usize {
    const bin_lo: f32 = if (bin_idx + 1 < sp.hist_bins) rmax - @as(f32, @floatFromInt(bin_idx + 1)) * sp.hist_w - 1e-4 else -std.math.inf(f32);
    var n: usize = 0;
    for (shards, 0..) |st, sh| {
        if (!std.math.isFinite(st.rmax) or st.rmax < bin_lo) continue;
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (!std.math.isFinite(z) or sp.histBin(rmax, z) != bin_idx) continue;
            const k = sp.floatKey(z);
            if (!sp.atOrBefore(k, @intCast(v), top_key, top_id)) continue;
            if (n < sp.refine_cap) {
                buf[n] = .{ .k = k, .id = @intCast(v) };
                n += 1;
            }
        }
    }
    std.mem.sort(Cand, buf[0..n], {}, candBetter);
    return n;
}

/// Host reference of Pass 2 (tf_ink2_sample_search).
pub fn sampleSearch(logits: []const f32, cfg: sp.RowParams, shards: []const sp.ShardStat) sp.Cutoff {
    if ((cfg.flags & sp.row_active) == 0) return .{ .rmax = 0, .eff_lo = 0, .top_key = 0, .top_id = 0xffff_ffff, .cut_key = 0, .cut_id = 0xffff_ffff, .mode = sp.cutoff_inactive, .greedy_id = 0 };
    var rmax: f32 = -std.math.inf(f32);
    var argmax: u32 = 0xffff_ffff;
    for (shards) |st| if (sp.betterVal(st.rmax, st.argmax, rmax, argmax)) {
        rmax = st.rmax;
        argmax = st.argmax;
    };
    const gid: u32 = if (argmax < logits.len) argmax else 0;
    if (!std.math.isFinite(rmax)) return .{ .rmax = 0, .eff_lo = 0, .top_key = 0, .top_id = 0xffff_ffff, .cut_key = 0, .cut_id = 0xffff_ffff, .mode = sp.cutoff_greedy, .greedy_id = gid };
    const min_floor = rmax + cfg.min_log;
    var total_exp: f32 = 0.0;
    var adm_bound: u32 = 0;
    for (shards) |st| {
        if (!std.math.isFinite(st.rmax)) continue;
        total_exp += st.sum_exp * @exp(st.rmax - rmax);
        if (std.math.isFinite(cfg.min_log) and st.rmax >= min_floor) adm_bound += if (st.rmax == rmax) (st.admitted & 0xffff) else 2;
    }
    if ((cfg.flags & sp.row_greedy) != 0 or cfg.top_k == 1 or (std.math.isFinite(cfg.min_log) and adm_bound <= 1)) {
        return .{ .rmax = rmax, .eff_lo = rmax, .top_key = 0, .top_id = 0xffff_ffff, .cut_key = 0, .cut_id = 0xffff_ffff, .mode = sp.cutoff_greedy, .greedy_id = gid };
    }
    const lo = @max(min_floor, rmax - sp.never_span);
    const has_topk = cfg.top_k > 1 and cfg.top_k < logits.len;
    const has_topp = cfg.top_p > 0.0 and cfg.top_p < 1.0;
    if (!has_topk and !has_topp) {
        return .{ .rmax = rmax, .eff_lo = lo, .top_key = 0, .top_id = 0xffff_ffff, .cut_key = 0, .cut_id = 0xffff_ffff, .mode = sp.cutoff_race, .greedy_id = gid };
    }
    var bin_cnt: [sp.hist_bins]u32 = @splat(0);
    var bin_delta: [sp.hist_bins]u32 = @splat(0);
    var tail_mass: f32 = 0.0;
    for (shards, 0..) |st, sh| {
        if (!std.math.isFinite(st.rmax)) continue;
        if (st.rmax <= rmax - sp.hist_span) {
            bin_cnt[sp.hist_bins - 1] += st.admitted >> 16;
            tail_mass += st.sum_exp * @exp(st.rmax - rmax);
            continue;
        }
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (!std.math.isFinite(z)) continue;
            const b = sp.histBin(rmax, z);
            if (b == sp.hist_bins - 1) {
                bin_cnt[b] += 1;
                tail_mass += @exp(z - rmax);
            } else {
                const d = @max(@as(f32, 0.0), rmax - z);
                const f = @max(@as(f32, 0.0), d - @as(f32, @floatFromInt(b)) * sp.hist_w);
                const q: u32 = @intFromFloat(@round((1.0 - @exp(-f)) * sp.delta_scale));
                bin_cnt[b] += 1;
                bin_delta[b] += q;
            }
        }
    }
    var pref_cnt: [sp.hist_bins]u32 = undefined;
    var pref_mass: [sp.hist_bins]f32 = undefined;
    var rc: u32 = 0;
    var rm: f32 = 0.0;
    for (0..sp.hist_bins) |b| {
        rc += bin_cnt[b];
        const bm: f32 = if (b == sp.hist_bins - 1) tail_mass else if (bin_cnt[b] > 0) @exp(-@as(f32, @floatFromInt(b)) * sp.hist_w) * @max(@as(f32, 0.0), @as(f32, @floatFromInt(bin_cnt[b])) - @as(f32, @floatFromInt(bin_delta[b])) * sp.delta_inv) else 0.0;
        rm += bm;
        pref_cnt[b] = rc;
        pref_mass[b] = rm;
    }
    var top_key: u32 = 0;
    var top_id: u32 = 0xffff_ffff;
    var bk: usize = sp.hist_bins - 1;
    var need_k: u32 = 0;
    var bk_sorted = false;
    var norm_k: f32 = total_exp;
    var cands: [sp.refine_cap]Cand = undefined;
    var cands_n: usize = 0;
    if (has_topk) {
        for (0..sp.hist_bins) |b| {
            const prev_c = if (b == 0) 0 else pref_cnt[b - 1];
            if (prev_c < cfg.top_k and cfg.top_k <= pref_cnt[b]) {
                bk = b;
                break;
            }
        }
        const above_c = if (bk == 0) 0 else pref_cnt[bk - 1];
        const above_m: f32 = if (bk == 0) 0.0 else pref_mass[bk - 1];
        need_k = if (cfg.top_k > above_c) cfg.top_k - above_c else 1;
        if (bin_cnt[bk] <= sp.refine_cap) {
            cands_n = gatherBin(logits, shards, cfg, rmax, bk, 0, 0xffff_ffff, &cands);
            bk_sorted = true;
            const pick = @min(@as(usize, need_k - 1), if (cands_n > 0) cands_n - 1 else 0);
            top_key = cands[pick].k;
            top_id = cands[pick].id;
            var in_m: f32 = 0.0;
            for (cands[0..@min(@as(usize, need_k), cands_n)]) |c| in_m += @exp(sp.keyToFloat(c.k) - rmax);
            norm_k = above_m + in_m;
        } else {
            const res = bisectTopK(logits, shards, cfg, rmax, bk, need_k);
            top_key = res.key;
            top_id = res.id;
            norm_k = above_m + res.mass;
        }
    }
    var cut_key: u32 = 0;
    var cut_id: u32 = 0xffff_ffff;
    if (has_topp) {
        const target = cfg.top_p * norm_k;
        const max_bin = if (has_topk) bk else sp.hist_bins - 1;
        var bp: usize = max_bin;
        for (0..max_bin + 1) |b| if (pref_mass[b] >= target) {
            bp = b;
            break;
        };
        var above_p: f32 = if (bp == 0) 0.0 else pref_mass[bp - 1];
        var found = false;
        var cur_b = bp;
        while (cur_b <= max_bin and !found) : (cur_b += 1) {
            if (bin_cnt[cur_b] == 0) continue;
            if (bin_cnt[cur_b] <= sp.refine_cap) {
                var cnt: usize = bin_cnt[cur_b];
                if (!(bk_sorted and cur_b == bk)) {
                    cnt = gatherBin(logits, shards, cfg, rmax, cur_b, top_key, top_id, &cands);
                    bk_sorted = false;
                } else cnt = @min(@as(usize, need_k), cands_n);
                var cum: f32 = 0.0;
                for (cands[0..cnt]) |c| {
                    cum += @exp(sp.keyToFloat(c.k) - rmax);
                    if (above_p + cum >= target) {
                        cut_key = c.k;
                        cut_id = c.id;
                        found = true;
                        break;
                    }
                }
                if (!found) above_p += cum;
            } else {
                const res = bisectTopP(logits, shards, cfg, rmax, cur_b, top_key, top_id, above_p, target);
                if (res.found) {
                    cut_key = res.key;
                    cut_id = res.id;
                    found = true;
                } else above_p += res.mass;
            }
        }
        if (!found and has_topk) {
            cut_key = top_key;
            cut_id = top_id;
        }
    }
    const top_val: f32 = if (top_key == 0 and top_id == 0xffff_ffff) -std.math.inf(f32) else sp.keyToFloat(top_key);
    const cut_val: f32 = if (cut_key == 0 and cut_id == 0xffff_ffff) -std.math.inf(f32) else sp.keyToFloat(cut_key);
    return .{ .rmax = rmax, .eff_lo = @max(lo, @max(top_val, cut_val)), .top_key = top_key, .top_id = top_id, .cut_key = cut_key, .cut_id = cut_id, .mode = sp.cutoff_race, .greedy_id = gid };
}

/// Host reference of Pass 3 (tf_ink2_sample_draw).
pub fn sampleDraw(logits: []const f32, cfg: sp.RowParams, shards: []const sp.ShardStat, c: sp.Cutoff) u32 {
    if (c.mode == sp.cutoff_greedy) return c.greedy_id;
    const seed: u64 = (@as(u64, cfg.seed_hi) << 32) | @as(u64, cfg.seed_lo);
    const kb = sp.keyBase(seed, cfg.pos);
    var bs: f32 = -std.math.inf(f32);
    var bk: u32 = 0;
    var bi: u32 = 0xffff_ffff;
    for (shards, 0..) |st, sh| {
        if (!(st.rmax >= c.eff_lo)) continue;
        const v0 = sh * sp.shard_elems;
        const v1 = @min(v0 + sp.shard_elems, logits.len);
        for (v0..v1) |v| {
            const z = logits[v] * cfg.inv_t;
            if (!(z >= c.eff_lo)) continue;
            const k = sp.floatKey(z);
            const id: u32 = @intCast(v);
            if (!sp.atOrBefore(k, id, c.top_key, c.top_id)) continue;
            if (!sp.atOrBefore(k, id, c.cut_key, c.cut_id)) continue;
            const u = sp.raceUniform(kb, id);
            const score = z - @log(-@log(u));
            if (sp.beats(score, k, id, bs, bk, bi)) {
                bs = score;
                bk = k;
                bi = id;
            }
        }
    }
    return if (bi < logits.len) bi else c.greedy_id;
}

/// Full 3-pass host twin returning both the cutoff and drawn token ID.
pub fn sampleRow(logits: []const f32, cfg: sp.RowParams) struct { cutoff: sp.Cutoff, token: u32 } {
    var shards: [sp.max_shards]sp.ShardStat = undefined;
    const n = sp.shardCount(logits.len);
    sampleMass(logits, cfg, shards[0..n]);
    const c = sampleSearch(logits, cfg, shards[0..n]);
    return .{ .cutoff = c, .token = sampleDraw(logits, cfg, shards[0..n], c) };
}
