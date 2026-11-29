//! Host ABI, eligibility rules and pure primitives for Inkling 2 Mini on-GPU histogram sampling.
const std = @import("std");
const lanes = @import("lanes");

pub const env_name = "TF_INK_GPU_SAMPLE";
pub const max_rows: usize = 64;
pub const max_window_rows: usize = 16;
pub const max_stops: usize = 8;
pub const max_vocab: usize = 200058;
pub const shard_elems: usize = 1024;
pub const max_shards: usize = 256;
pub const hist_bins: usize = 512;
pub const hist_span: f32 = 20.0;
pub const hist_w: f32 = hist_span / @as(f32, hist_bins);
pub const hist_inv_w: f32 = @as(f32, hist_bins) / hist_span;
pub const never_span: f32 = 24.0;
pub const delta_scale: f32 = 65536.0;
pub const delta_inv: f32 = 1.0 / delta_scale;
pub const refine_cap: usize = 512;

pub const row_active: u32 = 1 << 0;
pub const row_greedy: u32 = 1 << 1;

pub const cutoff_inactive: u32 = 0;
pub const cutoff_greedy: u32 = 1;
pub const cutoff_race: u32 = 2;

const below_one: f32 = @bitCast(@as(u32, 0x3f7f_ffff));

pub const RowParams = extern struct {
    inv_t: f32,
    top_p: f32,
    min_log: f32,
    top_k: u32,
    seed_lo: u32,
    seed_hi: u32,
    pos: u32,
    flags: u32,
};

pub const ShardStat = extern struct {
    rmax: f32,
    sum_exp: f32,
    admitted: u32,
    argmax: u32,
};

pub const Cutoff = extern struct {
    rmax: f32,
    eff_lo: f32,
    top_key: u32,
    top_id: u32,
    cut_key: u32,
    cut_id: u32,
    mode: u32,
    greedy_id: u32,
};

pub const SampleArgs = extern struct {
    rows: u32,
    vocab: u32,
    stride: u32,
    shards: u32,
    max_shards: u32,
};

pub const AcceptWindow = extern struct {
    row_base: u32,
    n_rows: u32,
    n_stops: u32,
    pad: u32 = 0,
    parents: [max_window_rows]i32 = @splat(-1),
    stops: [max_stops]u32 = @splat(0),
};

pub const AcceptResult = extern struct {
    keep_len: u32 = 0,
    bonus_token: u32 = 0,
    stop_hit: u32 = 0,
    pad: u32 = 0,
    path: [max_window_rows]u32 = @splat(0),
};

pub const AcceptArgs = extern struct { n_windows: u32 };

comptime {
    if (@sizeOf(RowParams) != 32) @compileError("RowParams ABI drift");
    if (@sizeOf(ShardStat) != 16) @compileError("ShardStat ABI drift");
    if (@sizeOf(Cutoff) != 32) @compileError("Cutoff ABI drift");
    if (@sizeOf(SampleArgs) != 20) @compileError("SampleArgs ABI drift");
    if (@sizeOf(AcceptWindow) != 112) @compileError("AcceptWindow ABI drift");
    if (@sizeOf(AcceptResult) != 80) @compileError("AcceptResult ABI drift");
    if (max_rows * @sizeOf(RowParams) > 4096) @compileError("RowParams batch exceeds Metal setBytes cap");
}

pub fn shardCount(vocab: usize) u32 {
    std.debug.assert(vocab > 0 and vocab <= max_vocab);
    return @intCast((vocab + shard_elems - 1) / shard_elems);
}

/// True when a sampled stream can run on the GPU sampler without host logits.
pub fn canGpuSample(
    enabled: bool,
    sampling: ?lanes.Sampling,
    has_masks: bool,
    has_logprobs: bool,
    has_penalties: bool,
    has_logit_bias: bool,
) bool {
    if (!enabled or has_masks or has_logprobs or has_penalties or has_logit_bias) return false;
    const s = sampling orelse return false;
    if (!std.math.isFinite(s.temperature) or s.temperature <= 0.0) return false;
    if (!std.math.isFinite(s.top_p) or s.top_p < 0.0) return false;
    if (!std.math.isFinite(s.min_p) or s.min_p < 0.0 or s.min_p > 1.0) return false;
    return true;
}

pub const SlotFlags = struct { sampling: ?lanes.Sampling, has_masks: bool, has_logprobs: bool, has_penalties: bool = false, has_logit_bias: bool = false };
pub const BatchDecision = struct { any_logits: bool, any_argmax: bool, any_gpu_sample: bool };

/// Classify a verify batch into host-logits, greedy-argmax and on-GPU-sample requirements.
pub fn decideBatch(slots: []const SlotFlags, gpu_sample_enabled: bool) BatchDecision {
    var out: BatchDecision = .{ .any_logits = false, .any_argmax = false, .any_gpu_sample = false };
    for (slots) |slot| {
        const is_sampled = if (slot.sampling) |s| s.temperature > 0.0 else false;
        const can_argmax = !is_sampled and !slot.has_masks;
        const can_sample = canGpuSample(gpu_sample_enabled, slot.sampling, slot.has_masks, slot.has_logprobs, slot.has_penalties, slot.has_logit_bias);
        if (can_argmax) out.any_argmax = true;
        if (can_sample) out.any_gpu_sample = true;
        if ((!can_argmax and !can_sample) or slot.has_logprobs) out.any_logits = true;
    }
    return out;
}

/// Pack a sampled row into the GPU sampler constant layout via lanes.gpu_rule.
pub fn rowParamsFrom(s: lanes.Sampling, position: u32) RowParams {
    const r = lanes.gpu_rule.rule(s);
    const halves = r.seedHalves();
    return .{
        .inv_t = r.inv_t,
        .top_p = r.top_p,
        .min_log = r.min_log,
        .top_k = r.top_k,
        .seed_lo = halves[0],
        .seed_hi = halves[1],
        .pos = position,
        .flags = row_active,
    };
}

pub fn greedyRowParams() RowParams {
    return .{
        .inv_t = 1.0,
        .top_p = 1.0,
        .min_log = -std.math.inf(f32),
        .top_k = 1,
        .seed_lo = 0,
        .seed_hi = 0,
        .pos = 0,
        .flags = row_active | row_greedy,
    };
}

pub fn inactiveRowParams() RowParams {
    return .{
        .inv_t = 1.0,
        .top_p = 1.0,
        .min_log = -std.math.inf(f32),
        .top_k = 0,
        .seed_lo = 0,
        .seed_hi = 0,
        .pos = 0,
        .flags = 0,
    };
}

pub fn softcap30(x: f32) f32 {
    return 30.0 * @as(f32, @floatCast(std.math.tanh(@as(f64, x) / 30.0)));
}

pub fn floatKey(v: f32) u32 {
    const b: u32 = @bitCast(v);
    return if (b & 0x8000_0000 != 0) ~b else b | 0x8000_0000;
}

pub fn keyToFloat(k: u32) f32 {
    const b: u32 = if (k & 0x8000_0000 != 0) (k & 0x7fff_ffff) else ~k;
    return @bitCast(b);
}

pub fn splitmix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xbf58_476d_1ce4_e5b9;
    x ^= x >> 27;
    x *%= 0x94d0_49bb_1331_11eb;
    return x ^ (x >> 31);
}

pub fn keyBase(seed: u64, pos: u32) u64 {
    return splitmix64(splitmix64(seed +% 0x9e37_79b9_7f4a_7c15) ^ (@as(u64, pos) *% 0xd1b5_4a32_d192_ed03));
}

pub fn raceUniform(kb: u64, id: u32) f32 {
    const x = splitmix64(kb ^ @as(u64, id));
    const top: u32 = @intCast(x >> 40);
    const u: f32 = (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
    return @min(u, below_one);
}

pub fn histBin(rmax: f32, v: f32) usize {
    const d = rmax - v;
    if (d <= 0.0) return 0;
    if (d >= hist_span) return hist_bins - 1;
    const b: usize = @intFromFloat(d * hist_inv_w);
    return @min(b, hist_bins - 2);
}

pub fn atOrBefore(k: u32, id: u32, mk: u32, mi: u32) bool {
    return k > mk or (k == mk and id <= mi);
}

pub fn betterVal(a: f32, ia: u32, b: f32, ib: u32) bool {
    if (ia == 0xffff_ffff) return false;
    if (ib == 0xffff_ffff) return true;
    if (std.math.isNan(b)) return false;
    if (std.math.isNan(a)) return true;
    return a > b or (a == b and ia < ib);
}

pub fn beats(s: f32, k: u32, id: u32, bs: f32, bk: u32, bi: u32) bool {
    return s > bs or (s == bs and (k > bk or (k == bk and id < bi)));
}

/// Host reference of Pass 4 (tf_ink2_sample_accept) for chains and trees with optional stop tokens.
pub fn acceptPath(tokens: []const u32, sampled_ids: []const u32, w: AcceptWindow) AcceptResult {
    var r: AcceptResult = .{ .keep_len = 1 };
    const n = @min(@as(usize, w.n_rows), max_window_rows);
    const ns = @min(@as(usize, w.n_stops), max_stops);
    if (n == 0) {
        r.keep_len = 0;
        return r;
    }
    var at: usize = 0;
    while (true) {
        const want = sampled_ids[@as(usize, w.row_base) + at];
        var stopped = false;
        for (0..ns) |s| if (want == w.stops[s]) {
            stopped = true;
        };
        if (stopped) {
            r.bonus_token = want;
            r.stop_hit = 1;
            break;
        }
        var next: ?usize = null;
        for (at + 1..n) |row| {
            if (w.parents[row] == @as(i32, @intCast(at)) and tokens[@as(usize, w.row_base) + row] == want) {
                next = row;
                break;
            }
        }
        const nxt = next orelse {
            r.bonus_token = want;
            break;
        };
        if (r.keep_len >= n) {
            r.bonus_token = want;
            break;
        }
        r.path[r.keep_len] = @intCast(nxt);
        r.keep_len += 1;
        at = nxt;
    }
    return r;
}
