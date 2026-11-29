#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

// Inkling 2 Mini on-GPU exact 3-kernel histogram sampler and path accept.
constant constexpr uint INK_SAMPLE_SHARD = 1024u;
constant constexpr uint INK_SAMPLE_MAX_SHARDS = 256u;
constant constexpr uint INK_SAMPLE_BINS = 512u;
constant constexpr uint INK_SAMPLE_TG = 512u;
constant constexpr uint INK_SAMPLE_NSG = 16u;
constant constexpr float INK_SAMPLE_SPAN = 20.0f;
constant constexpr float INK_SAMPLE_W = 20.0f / 512.0f;
constant constexpr float INK_SAMPLE_INV_W = 512.0f / 20.0f;
constant constexpr float INK_SAMPLE_NEVER = 24.0f;
constant constexpr float INK_SAMPLE_DELTA_SCALE = 65536.0f;
constant constexpr float INK_SAMPLE_DELTA_INV = 1.0f / 65536.0f;
constant constexpr uint INK_ROW_ACTIVE = 1u << 0u;
constant constexpr uint INK_ROW_GREEDY = 1u << 1u;
constant constexpr uint INK_CUTOFF_INACTIVE = 0u;
constant constexpr uint INK_CUTOFF_GREEDY = 1u;
constant constexpr uint INK_CUTOFF_RACE = 2u;
constant constexpr uint INK_ACCEPT_MAX_ROWS = 16u;
constant constexpr uint INK_ACCEPT_MAX_STOPS = 8u;

struct InkSampleRow {
  float inv_t;
  float top_p;
  float min_log;
  uint top_k;
  uint seed_lo;
  uint seed_hi;
  uint pos;
  uint flags;
};

struct InkShardStat {
  float rmax;
  float sum_exp;
  uint admitted;
  uint argmax;
};

struct InkSampleCutoff {
  float rmax;
  float eff_lo;
  uint top_key;
  uint top_id;
  uint cut_key;
  uint cut_id;
  uint mode;
  uint greedy_id;
};

struct InkSampleArgs {
  uint rows;
  uint vocab;
  uint stride;
  uint shards;
  uint max_shards;
};

struct InkAcceptWindow {
  uint row_base;
  uint n_rows;
  uint n_stops;
  uint pad;
  int parents[INK_ACCEPT_MAX_ROWS];
  uint stops[INK_ACCEPT_MAX_STOPS];
};

struct InkAcceptResult {
  uint keep_len;
  uint bonus_token;
  uint stop_hit;
  uint pad;
  uint path[INK_ACCEPT_MAX_ROWS];
};

struct InkAcceptArgs {
  uint n_windows;
};

inline float ink_sample_cap(float x) {
  return 30.0f * precise::tanh(precise::divide(x, 30.0f));
}

inline bool ink_sample_better(float a, uint ia, float b, uint ib) {
  if (ia == 0xffffffffu) return false;
  if (ib == 0xffffffffu) return true;
  if (isnan(b)) return false;
  if (isnan(a)) return true;
  return a > b || (a == b && ia < ib);
}

inline uint ink_float_key(float v) {
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float ink_key_to_float(uint k) {
  const uint b = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
  return as_type<float>(b);
}

inline ulong ink_splitmix64(ulong x) {
  x ^= x >> 30u;
  x *= 0xbf58476d1ce4e5b9UL;
  x ^= x >> 27u;
  x *= 0x94d049bb133111ebUL;
  return x ^ (x >> 31u);
}

inline ulong ink_key_base(ulong seed, uint pos) {
  const ulong a = ink_splitmix64(seed + 0x9e3779b97f4a7c15UL);
  return ink_splitmix64(a ^ (ulong(pos) * 0xd1b54a32d192ed03UL));
}

inline float ink_race_uniform(ulong kb, uint id) {
  const ulong x = ink_splitmix64(kb ^ ulong(id));
  const float u = (float(uint(x >> 40u)) + 0.5f) * (1.0f / 16777216.0f);
  return min(u, as_type<float>(0x3f7fffffu));
}

inline uint ink_hist_bin(float rmax, float v) {
  const float d = rmax - v;
  if (d <= 0.0f) return 0u;
  if (d >= INK_SAMPLE_SPAN) return INK_SAMPLE_BINS - 1u;
  return min(uint(d * INK_SAMPLE_INV_W), INK_SAMPLE_BINS - 2u);
}

inline bool ink_at_or_before(uint k, uint i, uint mk, uint mi) {
  return k > mk || (k == mk && i <= mi);
}

inline bool ink_beats(float s, uint k, uint i, float bs, uint bk, uint bi) {
  return s > bs || (s == bs && (k > bk || (k == bk && i < bi)));
}

template <typename T, bool CAP>
inline float ink_read_logit(const device T* row_ptr, uint v) {
  const float raw = float(row_ptr[v]);
  return CAP ? ink_sample_cap(raw) : raw;
}

template <typename T, bool CAP>
inline float ink_read_scaled(const device T* row_ptr, uint v, float inv_t, bool greedy) {
  const float l = ink_read_logit<T, CAP>(row_ptr, v);
  return greedy ? l : (l * inv_t);
}

struct InkMassScratch {
  float sg_max[8];
  uint sg_id[8];
  float sg_sum[8];
  uint sg_fin[8];
  uint sg_adm[8];
  float sh_rmax;
};

// Pass 1: sharded reduction over [rows, V] emitting (rmax, sum_exp, admitted, argmax) per shard.
template <typename T, bool CAP>
inline void ink2_sample_mass_impl(
    const device T* logits, constant InkSampleRow* rows_cfg,
    device InkShardStat* shards, constant InkSampleArgs& a,
    uint2 tg, uint t, uint sg, uint lane, threadgroup InkMassScratch& sm) {
  const uint row = tg.y;
  const uint sh = tg.x;
  if (row >= a.rows || sh >= a.shards) return;
  const InkSampleRow cfg = rows_cfg[row];
  if ((cfg.flags & INK_ROW_ACTIVE) == 0u) return;
  const bool greedy = (cfg.flags & INK_ROW_GREEDY) != 0u;
  const device T* src = logits + size_t(row) * a.stride;
  const uint v0 = sh * INK_SAMPLE_SHARD + t * 4u;
  float zv[4];
  bool ok[4];
  float bv = -INFINITY;
  uint bid = 0xffffffffu;
  for (uint j = 0u; j < 4u; ++j) {
    const uint v = v0 + j;
    if (v < a.vocab) {
      const float z = ink_read_scaled<T, CAP>(src, v, cfg.inv_t, greedy);
      zv[j] = z;
      ok[j] = greedy ? true : isfinite(z);
      if (ok[j] && ink_sample_better(z, v, bv, bid)) {
        bv = z;
        bid = v;
      }
    } else {
      zv[j] = -INFINITY;
      ok[j] = false;
    }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oid = simd_shuffle_xor(bid, d);
    if (ink_sample_better(ov, oid, bv, bid)) {
      bv = ov;
      bid = oid;
    }
  }
  if (lane == 0u) {
    sm.sg_max[sg] = bv;
    sm.sg_id[sg] = bid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fv = (lane < 8u) ? sm.sg_max[lane] : -INFINITY;
    uint fid = (lane < 8u) ? sm.sg_id[lane] : 0xffffffffu;
    for (ushort d = 4u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(fv, d);
      const uint oid = simd_shuffle_xor(fid, d);
      if (ink_sample_better(ov, oid, fv, fid)) {
        fv = ov;
        fid = oid;
      }
    }
    if (lane == 0u) {
      sm.sh_rmax = fv;
      sm.sg_id[0] = fid;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rmax = sm.sh_rmax;
  const uint argmax = sm.sg_id[0];
  float local_sum = 0.0f;
  uint local_fin = 0u;
  uint local_adm = 0u;
  if (!greedy && isfinite(rmax)) {
    const float min_floor = rmax + cfg.min_log;
    for (uint j = 0u; j < 4u; ++j) {
      if (ok[j]) {
        local_sum += precise::exp(zv[j] - rmax);
        local_fin += 1u;
        if (zv[j] >= min_floor) local_adm += 1u;
      }
    }
  }
  local_sum = simd_sum(local_sum);
  local_fin = simd_sum(local_fin);
  local_adm = simd_sum(local_adm);
  if (lane == 0u) {
    sm.sg_sum[sg] = local_sum;
    sm.sg_fin[sg] = local_fin;
    sm.sg_adm[sg] = local_adm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float fs = simd_sum((lane < 8u) ? sm.sg_sum[lane] : 0.0f);
    const uint ff = simd_sum((lane < 8u) ? sm.sg_fin[lane] : 0u);
    const uint fa = simd_sum((lane < 8u) ? sm.sg_adm[lane] : 0u);
    if (lane == 0u) {
      shards[size_t(row) * a.max_shards + sh] = { rmax, fs, (ff << 16u) | (fa & 0xffffu), argmax };
    }
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_sample_mass(
    const device float* logits [[buffer(0)]], constant InkSampleRow* rows_cfg [[buffer(1)]],
    device InkShardStat* shards [[buffer(2)]], constant InkSampleArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup InkMassScratch sm;
  ink2_sample_mass_impl<float, false>(logits, rows_cfg, shards, a, tg, t, sg, lane, sm);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_sample_mass_bf16(
    const device bfloat* logits [[buffer(0)]], constant InkSampleRow* rows_cfg [[buffer(1)]],
    device InkShardStat* shards [[buffer(2)]], constant InkSampleArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup InkMassScratch sm;
  ink2_sample_mass_impl<bfloat, true>(logits, rows_cfg, shards, a, tg, t, sg, lane, sm);
}

struct InkDrawScratch {
  float sg_score[INK_SAMPLE_NSG];
  uint sg_key[INK_SAMPLE_NSG];
  uint sg_id[INK_SAMPLE_NSG];
};

// Pass 3: keyed SplitMix64 Gumbel-Max draw over shards admitted by cutoff, writing [rows] u32 IDs.
template <typename T, bool CAP>
inline void ink2_sample_draw_impl(
    const device T* logits, constant InkSampleRow* rows_cfg,
    const device InkShardStat* shards, const device InkSampleCutoff* cutoffs,
    device uint* out_ids, constant InkSampleArgs& a,
    uint row, uint t, uint sg, uint lane, threadgroup InkDrawScratch& sd) {
  if (row >= a.rows) return;
  const InkSampleCutoff c = cutoffs[row];
  if (c.mode == INK_CUTOFF_INACTIVE) return;
  if (c.mode == INK_CUTOFF_GREEDY) {
    if (t == 0u) out_ids[row] = c.greedy_id;
    return;
  }
  const InkSampleRow cfg = rows_cfg[row];
  const device T* src = logits + size_t(row) * a.stride;
  const device InkShardStat* row_shards = shards + size_t(row) * a.max_shards;
  const ulong kb = ink_key_base((ulong(cfg.seed_hi) << 32u) | ulong(cfg.seed_lo), cfg.pos);
  float bs = -INFINITY;
  uint bk = 0u;
  uint bi = 0xffffffffu;
  for (uint sh = 0u; sh < a.shards; ++sh) {
    if (!(row_shards[sh].rmax >= c.eff_lo)) continue;
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= a.vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, cfg.inv_t, false);
      if (!(z >= c.eff_lo)) continue;
      const uint k = ink_float_key(z);
      if (!ink_at_or_before(k, v, c.top_key, c.top_id)) continue;
      if (!ink_at_or_before(k, v, c.cut_key, c.cut_id)) continue;
      const float u = ink_race_uniform(kb, v);
      const float score = z - precise::log(-precise::log(u));
      if (ink_beats(score, k, v, bs, bk, bi)) {
        bs = score;
        bk = k;
        bi = v;
      }
    }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float os = simd_shuffle_xor(bs, d);
    const uint ok = simd_shuffle_xor(bk, d);
    const uint oi = simd_shuffle_xor(bi, d);
    if (ink_beats(os, ok, oi, bs, bk, bi)) {
      bs = os;
      bk = ok;
      bi = oi;
    }
  }
  if (lane == 0u) {
    sd.sg_score[sg] = bs;
    sd.sg_key[sg] = bk;
    sd.sg_id[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fs = (lane < INK_SAMPLE_NSG) ? sd.sg_score[lane] : -INFINITY;
    uint fk = (lane < INK_SAMPLE_NSG) ? sd.sg_key[lane] : 0u;
    uint fi = (lane < INK_SAMPLE_NSG) ? sd.sg_id[lane] : 0xffffffffu;
    for (ushort d = 8u; d > 0u; d >>= 1u) {
      const float os = simd_shuffle_xor(fs, d);
      const uint ok = simd_shuffle_xor(fk, d);
      const uint oi = simd_shuffle_xor(fi, d);
      if (ink_beats(os, ok, oi, fs, fk, fi)) {
        fs = os;
        fk = ok;
        fi = oi;
      }
    }
    if (lane == 0u) out_ids[row] = (fi < a.vocab) ? fi : c.greedy_id;
  }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tf_ink2_sample_draw(
    const device float* logits [[buffer(0)]], constant InkSampleRow* rows_cfg [[buffer(1)]],
    const device InkShardStat* shards [[buffer(2)]], const device InkSampleCutoff* cutoffs [[buffer(3)]],
    device uint* out_ids [[buffer(4)]], constant InkSampleArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup InkDrawScratch sd;
  ink2_sample_draw_impl<float, false>(logits, rows_cfg, shards, cutoffs, out_ids, a, row, t, sg, lane, sd);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tf_ink2_sample_draw_bf16(
    const device bfloat* logits [[buffer(0)]], constant InkSampleRow* rows_cfg [[buffer(1)]],
    const device InkShardStat* shards [[buffer(2)]], const device InkSampleCutoff* cutoffs [[buffer(3)]],
    device uint* out_ids [[buffer(4)]], constant InkSampleArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup InkDrawScratch sd;
  ink2_sample_draw_impl<bfloat, true>(logits, rows_cfg, shards, cutoffs, out_ids, a, row, t, sg, lane, sd);
}

// Pass 4: on-GPU path accept walking candidate parent links against sampled IDs and stops.
kernel void tf_ink2_sample_accept(
    const device uint* tokens [[buffer(0)]], const device uint* sampled_ids [[buffer(1)]],
    constant InkAcceptWindow* windows [[buffer(2)]], device InkAcceptResult* results [[buffer(3)]],
    constant InkAcceptArgs& a [[buffer(4)]], uint wi [[thread_position_in_grid]]) {
  if (wi >= a.n_windows) return;
  const InkAcceptWindow w = windows[wi];
  InkAcceptResult r;
  r.keep_len = 1u;
  r.bonus_token = 0u;
  r.stop_hit = 0u;
  r.pad = 0u;
  for (uint i = 0u; i < INK_ACCEPT_MAX_ROWS; ++i) r.path[i] = 0u;
  const uint n = min(w.n_rows, INK_ACCEPT_MAX_ROWS);
  const uint ns = min(w.n_stops, INK_ACCEPT_MAX_STOPS);
  if (n == 0u) {
    r.keep_len = 0u;
    results[wi] = r;
    return;
  }
  uint at = 0u;
  while (true) {
    const uint want = sampled_ids[w.row_base + at];
    bool stopped = false;
    for (uint s = 0u; s < ns; ++s) {
      if (want == w.stops[s]) stopped = true;
    }
    if (stopped) {
      r.bonus_token = want;
      r.stop_hit = 1u;
      break;
    }
    uint next = 0xffffffffu;
    for (uint row = at + 1u; row < n; ++row) {
      if (w.parents[row] == int(at) && tokens[w.row_base + row] == want) {
        next = row;
        break;
      }
    }
    if (next == 0xffffffffu || r.keep_len >= n) {
      r.bonus_token = want;
      break;
    }
    r.path[r.keep_len] = next;
    r.keep_len += 1u;
    at = next;
  }
  results[wi] = r;
}
