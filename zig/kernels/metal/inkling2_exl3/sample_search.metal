// Pass 2: shard merge, fast-exits, 512-bin threadgroup histogram and exact boundary refinement.

inline bool ink_cand_better(uint ka, uint ia, uint kb, uint ib) {
  return ka > kb || (ka == kb && ia < ib);
}

inline uint ink_tg_sum_u32(uint v, uint sg, uint lane, threadgroup uint* scratch) {
  const uint s = simd_sum(v);
  if (lane == 0u) scratch[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint tot = simd_sum((lane < INK_SAMPLE_NSG) ? scratch[lane] : 0u);
    if (lane == 0u) scratch[0] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return scratch[0];
}

inline float ink_tg_sum_f32(float v, uint sg, uint lane, threadgroup float* scratch) {
  const float s = simd_sum(v);
  if (lane == 0u) scratch[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < INK_SAMPLE_NSG) ? scratch[lane] : 0.0f);
    if (lane == 0u) scratch[0] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return scratch[0];
}

inline uint ink_tg_prefix_u32(
    uint v, uint sg, uint lane, threadgroup uint* sg_tot, threadgroup uint* sg_off) {
  const uint p = simd_prefix_inclusive_sum(v);
  if (lane == 31u) sg_tot[sg] = p;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint x = (lane < INK_SAMPLE_NSG) ? sg_tot[lane] : 0u;
    const uint ex = simd_prefix_exclusive_sum(x);
    if (lane < INK_SAMPLE_NSG) sg_off[lane] = ex;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return p + sg_off[sg];
}

inline float ink_tg_prefix_f32(
    float v, uint sg, uint lane, threadgroup float* sg_tot, threadgroup float* sg_off) {
  const float p = simd_prefix_inclusive_sum(v);
  if (lane == 31u) sg_tot[sg] = p;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float x = (lane < INK_SAMPLE_NSG) ? sg_tot[lane] : 0.0f;
    const float ex = simd_prefix_exclusive_sum(x);
    if (lane < INK_SAMPLE_NSG) sg_off[lane] = ex;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return p + sg_off[sg];
}

inline void ink_bitonic_sort_512(threadgroup uint* ck, threadgroup uint* ci, uint t) {
  for (uint k = 2u; k <= INK_SAMPLE_TG; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      const uint ixj = t ^ j;
      if (ixj > t) {
        const bool asc = ((t & k) == 0u);
        const uint kt = ck[t], it = ci[t];
        const uint ko = ck[ixj], io = ci[ixj];
        const bool do_swap = asc ? ink_cand_better(ko, io, kt, it) : ink_cand_better(kt, it, ko, io);
        if (do_swap) {
          ck[t] = ko;
          ci[t] = io;
          ck[ixj] = kt;
          ci[ixj] = it;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <typename T, bool CAP>
inline uint ink_gather_bin(
    const device T* src, const threadgroup float* sh_rmax, uint shards, uint vocab,
    float inv_t, float rmax, uint bin_idx, uint top_key, uint top_id,
    threadgroup uint* ck, threadgroup uint* ci, threadgroup atomic_uint* fill_ptr, uint t) {
  if (t == 0u) atomic_store_explicit(fill_ptr, 0u, memory_order_relaxed);
  ck[t] = 0u;
  ci[t] = 0xffffffffu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float bin_lo = (bin_idx + 1u < INK_SAMPLE_BINS)
      ? (rmax - float(bin_idx + 1u) * INK_SAMPLE_W - 1e-4f)
      : -INFINITY;
  for (uint sh = 0u; sh < shards; ++sh) {
    const float sm = sh_rmax[sh];
    if (!isfinite(sm) || sm < bin_lo) continue;
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
      if (!isfinite(z) || ink_hist_bin(rmax, z) != bin_idx) continue;
      const uint k = ink_float_key(z);
      if (!ink_at_or_before(k, v, top_key, top_id)) continue;
      const uint dst = atomic_fetch_add_explicit(fill_ptr, 1u, memory_order_relaxed);
      if (dst < INK_SAMPLE_TG) {
        ck[dst] = k;
        ci[dst] = v;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return min(atomic_load_explicit(fill_ptr, memory_order_relaxed), INK_SAMPLE_TG);
}

template <typename T, bool CAP>
inline void ink_bisect_bin_topk(
    const device T* src, const threadgroup float* sh_rmax, uint shards, uint vocab,
    float inv_t, float rmax, uint bin_idx, uint need,
    uint t, uint sg, uint lane, threadgroup uint* sg_u, threadgroup float* sg_f,
    thread uint& out_key, thread uint& out_id, thread float& out_mass) {
  const float bin_lo = (bin_idx + 1u < INK_SAMPLE_BINS)
      ? (rmax - float(bin_idx + 1u) * INK_SAMPLE_W - 1e-4f)
      : -INFINITY;
  uint key = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint cand = key | (1u << uint(bit));
    uint c = 0u;
    for (uint sh = 0u; sh < shards; ++sh) {
      const float sm = sh_rmax[sh];
      if (!isfinite(sm) || sm < bin_lo) continue;
      const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
      for (uint j = 0u; j < 2u; ++j) {
        const uint v = base + j;
        if (v >= vocab) continue;
        const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
        if (isfinite(z) && ink_hist_bin(rmax, z) == bin_idx && ink_float_key(z) >= cand) c += 1u;
      }
    }
    if (ink_tg_sum_u32(c, sg, lane, sg_u) >= need) key = cand;
  }
  uint gt = 0u;
  for (uint sh = 0u; sh < shards; ++sh) {
    const float sm = sh_rmax[sh];
    if (!isfinite(sm) || sm < bin_lo) continue;
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
      if (isfinite(z) && ink_hist_bin(rmax, z) == bin_idx && ink_float_key(z) > key) gt += 1u;
    }
  }
  const uint rem = (need > ink_tg_sum_u32(gt, sg, lane, sg_u)) ? (need - sg_u[0]) : 1u;
  uint id = 0u;
  for (int bit = 17; bit >= 0; --bit) {
    const uint cand = id | (1u << uint(bit));
    if (cand >= vocab) continue;
    uint c = 0u;
    for (uint sh = 0u; sh < shards; ++sh) {
      const float sm = sh_rmax[sh];
      if (!isfinite(sm) || sm < bin_lo) continue;
      const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
      for (uint j = 0u; j < 2u; ++j) {
        const uint v = base + j;
        if (v >= vocab || v >= cand) continue;
        const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
        if (isfinite(z) && ink_hist_bin(rmax, z) == bin_idx && ink_float_key(z) == key) c += 1u;
      }
    }
    if (ink_tg_sum_u32(c, sg, lane, sg_u) < rem) id = cand;
  }
  float m = 0.0f;
  for (uint sh = 0u; sh < shards; ++sh) {
    const float sm = sh_rmax[sh];
    if (!isfinite(sm) || sm < bin_lo) continue;
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
      if (!isfinite(z) || ink_hist_bin(rmax, z) != bin_idx) continue;
      if (ink_at_or_before(ink_float_key(z), v, key, id)) m += precise::exp(z - rmax);
    }
  }
  out_key = key;
  out_id = id;
  out_mass = ink_tg_sum_f32(m, sg, lane, sg_f);
}

template <typename T, bool CAP>
inline bool ink_bisect_bin_topp(
    const device T* src, const threadgroup float* sh_rmax, uint shards, uint vocab,
    float inv_t, float rmax, uint bin_idx, uint top_key, uint top_id,
    float above_p, float target, uint t, uint sg, uint lane, threadgroup float* sg_f,
    thread uint& out_key, thread uint& out_id, thread float& out_bin_mass) {
  const float bin_lo = (bin_idx + 1u < INK_SAMPLE_BINS)
      ? (rmax - float(bin_idx + 1u) * INK_SAMPLE_W - 1e-4f)
      : -INFINITY;
  float tot = 0.0f;
  for (uint sh = 0u; sh < shards; ++sh) {
    const float sm = sh_rmax[sh];
    if (!isfinite(sm) || sm < bin_lo) continue;
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
      if (!isfinite(z) || ink_hist_bin(rmax, z) != bin_idx) continue;
      if (ink_at_or_before(ink_float_key(z), v, top_key, top_id)) tot += precise::exp(z - rmax);
    }
  }
  out_bin_mass = ink_tg_sum_f32(tot, sg, lane, sg_f);
  if (above_p + out_bin_mass < target) return false;
  uint key = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint cand = key | (1u << uint(bit));
    float m = 0.0f;
    for (uint sh = 0u; sh < shards; ++sh) {
      const float sm = sh_rmax[sh];
      if (!isfinite(sm) || sm < bin_lo) continue;
      const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
      for (uint j = 0u; j < 2u; ++j) {
        const uint v = base + j;
        if (v >= vocab) continue;
        const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
        if (!isfinite(z) || ink_hist_bin(rmax, z) != bin_idx) continue;
        const uint k = ink_float_key(z);
        if (k >= cand && ink_at_or_before(k, v, top_key, top_id)) m += precise::exp(z - rmax);
      }
    }
    if (above_p + ink_tg_sum_f32(m, sg, lane, sg_f) >= target) key = cand;
  }
  float m_gt = 0.0f;
  for (uint sh = 0u; sh < shards; ++sh) {
    const float sm = sh_rmax[sh];
    if (!isfinite(sm) || sm < bin_lo) continue;
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
      if (!isfinite(z) || ink_hist_bin(rmax, z) != bin_idx) continue;
      const uint k = ink_float_key(z);
      if (k > key && ink_at_or_before(k, v, top_key, top_id)) m_gt += precise::exp(z - rmax);
    }
  }
  const float base_gt = above_p + ink_tg_sum_f32(m_gt, sg, lane, sg_f);
  uint id = 0u;
  for (int bit = 17; bit >= 0; --bit) {
    const uint cand = id | (1u << uint(bit));
    if (cand >= vocab) continue;
    float m_eq = 0.0f;
    for (uint sh = 0u; sh < shards; ++sh) {
      const float sm = sh_rmax[sh];
      if (!isfinite(sm) || sm < bin_lo) continue;
      const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
      for (uint j = 0u; j < 2u; ++j) {
        const uint v = base + j;
        if (v >= vocab || v >= cand) continue;
        const float z = ink_read_scaled<T, CAP>(src, v, inv_t, false);
        if (!isfinite(z) || ink_hist_bin(rmax, z) != bin_idx) continue;
        const uint k = ink_float_key(z);
        if (k == key && ink_at_or_before(k, v, top_key, top_id)) m_eq += precise::exp(z - rmax);
      }
    }
    if (base_gt + ink_tg_sum_f32(m_eq, sg, lane, sg_f) < target) id = cand;
  }
  out_key = key;
  out_id = id;
  return true;
}

struct InkSearchScratch {
  float sh_rmax[INK_SAMPLE_MAX_SHARDS];
  float sh_sum[INK_SAMPLE_MAX_SHARDS];
  uint sh_adm[INK_SAMPLE_MAX_SHARDS];
  atomic_uint hist_cnt[INK_SAMPLE_BINS];
  atomic_uint hist_delta[INK_SAMPLE_BINS];
  uint bin_cnt[INK_SAMPLE_BINS];
  uint pref_cnt[INK_SAMPLE_BINS];
  float pref_mass[INK_SAMPLE_BINS];
  uint cand_key[INK_SAMPLE_TG];
  uint cand_id[INK_SAMPLE_TG];
  float sg_f[INK_SAMPLE_NSG];
  float sg_f2[INK_SAMPLE_NSG];
  uint sg_u[INK_SAMPLE_NSG];
  uint sg_u2[INK_SAMPLE_NSG];
  atomic_uint shared_idx;
  float g_rmax;
  uint g_argmax;
};

template <typename T, bool CAP>
inline void ink2_sample_search_impl(
    const device T* logits, constant InkSampleRow* rows_cfg,
    const device InkShardStat* shards, device InkSampleCutoff* cutoffs,
    constant InkSampleArgs& a, uint row, uint t, uint sg, uint lane,
    threadgroup InkSearchScratch& sc) {
  if (row >= a.rows) return;
  const InkSampleRow cfg = rows_cfg[row];
  if ((cfg.flags & INK_ROW_ACTIVE) == 0u) {
    if (t == 0u) cutoffs[row] = { 0.0f, 0.0f, 0u, 0xffffffffu, 0u, 0xffffffffu, INK_CUTOFF_INACTIVE, 0u };
    return;
  }
  const device InkShardStat* row_shards = shards + size_t(row) * a.max_shards;
  float bv = -INFINITY;
  uint bid = 0xffffffffu;
  float my_sum = 0.0f;
  uint my_adm = 0u;
  if (t < a.shards) {
    const InkShardStat st = row_shards[t];
    bv = st.rmax;
    bid = st.argmax;
    my_sum = st.sum_exp;
    my_adm = st.admitted;
    sc.sh_rmax[t] = bv;
    sc.sh_sum[t] = my_sum;
    sc.sh_adm[t] = my_adm;
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(bv, d);
    const uint oid = simd_shuffle_xor(bid, d);
    if (ink_sample_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sc.sg_f[sg] = bv; sc.sg_u[sg] = bid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float fv = (lane < INK_SAMPLE_NSG) ? sc.sg_f[lane] : -INFINITY;
    uint fid = (lane < INK_SAMPLE_NSG) ? sc.sg_u[lane] : 0xffffffffu;
    for (ushort d = 8u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(fv, d);
      const uint oid = simd_shuffle_xor(fid, d);
      if (ink_sample_better(ov, oid, fv, fid)) { fv = ov; fid = oid; }
    }
    if (lane == 0u) { sc.g_rmax = fv; sc.g_argmax = (fid < a.vocab) ? fid : 0u; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rmax = sc.g_rmax;
  const uint argmax = sc.g_argmax;
  if (!isfinite(rmax)) {
    if (t == 0u) cutoffs[row] = { 0.0f, 0.0f, 0u, 0xffffffffu, 0u, 0xffffffffu, INK_CUTOFF_GREEDY, argmax };
    return;
  }
  const float min_floor = rmax + cfg.min_log;
  const float scaled_exp = (t < a.shards && isfinite(sc.sh_rmax[t])) ? (my_sum * precise::exp(sc.sh_rmax[t] - rmax)) : 0.0f;
  const float total_exp = ink_tg_sum_f32(scaled_exp, sg, lane, sc.sg_f);
  uint adm_bound = 0u;
  if (t < a.shards && isfinite(cfg.min_log) && isfinite(sc.sh_rmax[t]) && sc.sh_rmax[t] >= min_floor) {
    adm_bound = (sc.sh_rmax[t] == rmax) ? (my_adm & 0xffffu) : 2u;
  }
  const uint total_adm = isfinite(cfg.min_log) ? ink_tg_sum_u32(adm_bound, sg, lane, sc.sg_u) : 2u;
  const bool is_greedy = ((cfg.flags & INK_ROW_GREEDY) != 0u) || (cfg.top_k == 1u) || (total_adm <= 1u);
  if (is_greedy) {
    if (t == 0u) cutoffs[row] = { rmax, rmax, 0u, 0xffffffffu, 0u, 0xffffffffu, INK_CUTOFF_GREEDY, argmax };
    return;
  }
  const float lo = max(min_floor, rmax - INK_SAMPLE_NEVER);
  const bool has_topk = (cfg.top_k > 1u && cfg.top_k < a.vocab);
  const bool has_topp = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
  if (!has_topk && !has_topp) {
    if (t == 0u) cutoffs[row] = { rmax, lo, 0u, 0xffffffffu, 0u, 0xffffffffu, INK_CUTOFF_RACE, argmax };
    return;
  }
  atomic_store_explicit(&sc.hist_cnt[t], 0u, memory_order_relaxed);
  atomic_store_explicit(&sc.hist_delta[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device T* src = logits + size_t(row) * a.stride;
  uint tail_cnt = 0u;
  float tail_mass = 0.0f;
  for (uint sh = 0u; sh < a.shards; ++sh) {
    const float sm = sc.sh_rmax[sh];
    if (!isfinite(sm)) continue;
    if (sm <= rmax - INK_SAMPLE_SPAN) {
      if (t == 0u) {
        tail_cnt += (sc.sh_adm[sh] >> 16u);
        tail_mass += sc.sh_sum[sh] * precise::exp(sm - rmax);
      }
      continue;
    }
    const uint base = sh * INK_SAMPLE_SHARD + t * 2u;
    for (uint j = 0u; j < 2u; ++j) {
      const uint v = base + j;
      if (v >= a.vocab) continue;
      const float z = ink_read_scaled<T, CAP>(src, v, cfg.inv_t, false);
      if (!isfinite(z)) continue;
      const uint b = ink_hist_bin(rmax, z);
      if (b == INK_SAMPLE_BINS - 1u) {
        tail_cnt += 1u;
        tail_mass += precise::exp(z - rmax);
      } else {
        const float d = max(0.0f, rmax - z);
        const float f = max(0.0f, d - float(b) * INK_SAMPLE_W);
        const uint q = uint(rint((1.0f - precise::exp(-f)) * INK_SAMPLE_DELTA_SCALE));
        atomic_fetch_add_explicit(&sc.hist_cnt[b], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sc.hist_delta[b], q, memory_order_relaxed);
      }
    }
  }
  const uint tot_tail_cnt = ink_tg_sum_u32(tail_cnt, sg, lane, sc.sg_u);
  const float tot_tail_mass = ink_tg_sum_f32(tail_mass, sg, lane, sc.sg_f);
  uint bc = 0u;
  float bm = 0.0f;
  if (t == INK_SAMPLE_BINS - 1u) {
    bc = tot_tail_cnt;
    bm = tot_tail_mass;
  } else {
    bc = atomic_load_explicit(&sc.hist_cnt[t], memory_order_relaxed);
    const uint dq = atomic_load_explicit(&sc.hist_delta[t], memory_order_relaxed);
    bm = (bc > 0u) ? (precise::exp(-float(t) * INK_SAMPLE_W) * max(0.0f, float(bc) - float(dq) * INK_SAMPLE_DELTA_INV)) : 0.0f;
  }
  sc.bin_cnt[t] = bc;
  sc.pref_cnt[t] = ink_tg_prefix_u32(bc, sg, lane, sc.sg_u, sc.sg_u2);
  sc.pref_mass[t] = ink_tg_prefix_f32(bm, sg, lane, sc.sg_f, sc.sg_f2);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint top_key = 0u;
  uint top_id = 0xffffffffu;
  uint bk = INK_SAMPLE_BINS - 1u;
  uint need_k = 0u;
  bool bk_sorted = false;
  float norm_k = total_exp;
  if (has_topk) {
    if (t == 0u) atomic_store_explicit(&sc.shared_idx, INK_SAMPLE_BINS - 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prev_c = (t == 0u) ? 0u : sc.pref_cnt[t - 1u];
    if (prev_c < cfg.top_k && cfg.top_k <= sc.pref_cnt[t]) {
      atomic_fetch_min_explicit(&sc.shared_idx, t, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bk = atomic_load_explicit(&sc.shared_idx, memory_order_relaxed);
    const uint above_c = (bk == 0u) ? 0u : sc.pref_cnt[bk - 1u];
    const float above_m = (bk == 0u) ? 0.0f : sc.pref_mass[bk - 1u];
    need_k = (cfg.top_k > above_c) ? (cfg.top_k - above_c) : 1u;
    if (sc.bin_cnt[bk] <= INK_SAMPLE_TG) {
      const uint cnt = ink_gather_bin<T, CAP>(
          src, sc.sh_rmax, a.shards, a.vocab, cfg.inv_t, rmax, bk, 0u, 0xffffffffu, sc.cand_key, sc.cand_id, &sc.shared_idx, t);
      ink_bitonic_sort_512(sc.cand_key, sc.cand_id, t);
      bk_sorted = true;
      const uint pick = min(need_k - 1u, (cnt > 0u) ? (cnt - 1u) : 0u);
      top_key = sc.cand_key[pick];
      top_id = sc.cand_id[pick];
      const float w = (t < min(need_k, cnt)) ? precise::exp(ink_key_to_float(sc.cand_key[t]) - rmax) : 0.0f;
      norm_k = above_m + ink_tg_sum_f32(w, sg, lane, sc.sg_f);
    } else {
      float in_m = 0.0f;
      ink_bisect_bin_topk<T, CAP>(
          src, sc.sh_rmax, a.shards, a.vocab, cfg.inv_t, rmax, bk, need_k, t, sg, lane, sc.sg_u, sc.sg_f, top_key, top_id, in_m);
      norm_k = above_m + in_m;
    }
  }
  uint cut_key = 0u;
  uint cut_id = 0xffffffffu;
  if (has_topp) {
    const float target = cfg.top_p * norm_k;
    const uint max_bin = has_topk ? bk : (INK_SAMPLE_BINS - 1u);
    if (t == 0u) atomic_store_explicit(&sc.shared_idx, max_bin, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t <= max_bin && sc.pref_mass[t] >= target) {
      atomic_fetch_min_explicit(&sc.shared_idx, t, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bp = atomic_load_explicit(&sc.shared_idx, memory_order_relaxed);
    float above_p = (bp == 0u) ? 0.0f : sc.pref_mass[bp - 1u];
    bool found = false;
    for (uint cur_b = bp; cur_b <= max_bin && !found; ++cur_b) {
      if (sc.bin_cnt[cur_b] == 0u) continue;
      if (sc.bin_cnt[cur_b] <= INK_SAMPLE_TG) {
        uint cnt = sc.bin_cnt[cur_b];
        if (!(bk_sorted && cur_b == bk)) {
          cnt = ink_gather_bin<T, CAP>(
              src, sc.sh_rmax, a.shards, a.vocab, cfg.inv_t, rmax, cur_b, top_key, top_id, sc.cand_key, sc.cand_id, &sc.shared_idx, t);
          ink_bitonic_sort_512(sc.cand_key, sc.cand_id, t);
          bk_sorted = false;
        } else {
          cnt = min(need_k, cnt);
        }
        const float w = (t < cnt) ? precise::exp(ink_key_to_float(sc.cand_key[t]) - rmax) : 0.0f;
        const float cum = ink_tg_prefix_f32(w, sg, lane, sc.sg_f, sc.sg_f2);
        if (t == INK_SAMPLE_TG - 1u) sc.sg_f[0] = cum;
        if (t == 0u) atomic_store_explicit(&sc.shared_idx, 0xffffffffu, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < cnt && above_p + cum >= target) {
          atomic_fetch_min_explicit(&sc.shared_idx, t, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pick = atomic_load_explicit(&sc.shared_idx, memory_order_relaxed);
        if (pick < cnt) {
          cut_key = sc.cand_key[pick];
          cut_id = sc.cand_id[pick];
          found = true;
        } else {
          above_p += sc.sg_f[0];
        }
      } else {
        float bin_m = 0.0f;
        if (ink_bisect_bin_topp<T, CAP>(
                src, sc.sh_rmax, a.shards, a.vocab, cfg.inv_t, rmax, cur_b, top_key, top_id,
                above_p, target, t, sg, lane, sc.sg_f, cut_key, cut_id, bin_m)) {
          found = true;
        } else {
          above_p += bin_m;
        }
      }
    }
    if (!found && has_topk) {
      cut_key = top_key;
      cut_id = top_id;
    }
  }
  if (t == 0u) {
    const float top_val = (top_key == 0u && top_id == 0xffffffffu) ? -INFINITY : ink_key_to_float(top_key);
    const float cut_val = (cut_key == 0u && cut_id == 0xffffffffu) ? -INFINITY : ink_key_to_float(cut_key);
    const float eff_lo = max(lo, max(top_val, cut_val));
    cutoffs[row] = { rmax, eff_lo, top_key, top_id, cut_key, cut_id, INK_CUTOFF_RACE, argmax };
  }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tf_ink2_sample_search(
    const device float* logits [[buffer(0)]], constant InkSampleRow* rows_cfg [[buffer(1)]],
    const device InkShardStat* shards [[buffer(2)]], device InkSampleCutoff* cutoffs [[buffer(3)]],
    constant InkSampleArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup InkSearchScratch sc;
  ink2_sample_search_impl<float, false>(logits, rows_cfg, shards, cutoffs, a, row, t, sg, lane, sc);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tf_ink2_sample_search_bf16(
    const device bfloat* logits [[buffer(0)]], constant InkSampleRow* rows_cfg [[buffer(1)]],
    const device InkShardStat* shards [[buffer(2)]], device InkSampleCutoff* cutoffs [[buffer(3)]],
    constant InkSampleArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup InkSearchScratch sc;
  ink2_sample_search_impl<bfloat, true>(logits, rows_cfg, shards, cutoffs, a, row, t, sg, lane, sc);
}
