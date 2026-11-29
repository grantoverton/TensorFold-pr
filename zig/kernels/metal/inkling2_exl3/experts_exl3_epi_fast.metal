// Fast decode/verify EXL3 epilogues and group+compact (TF_INK_EXL3_EPI_FAST).
#if TF_INK_EXL3_EPI_FAST

struct Exl3GroupCompactArgs {
  uint pairs, cap, experts, gu_tiles, down_tiles, pad;
};

// Down rotate_in in registers under contract(fast), bit-identical to exl3_projection.metal::tf_exl3_rotate_in.
#pragma METAL fp contract(fast)
inline void exl3_epi_fast_rot_in(thread const ushort (&act_bf)[4], const device ushort* scales,
                                 uint signs, device half* rotated, ulong row_off, uint base, uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(act_bf[j]) << 16) * tf_exl3_scale(scales, k, signs);
  }
  tf_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j)
    rotated[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

// 4-SG zero-TG zero-barrier fused SwiGLU + down rotate_in: each SG owns one (pair, 128-col tile) in registers.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_units_swiglu_rot_fast(
    device const float* sums_g [[buffer(0)]], device const float* sums_u [[buffer(1)]],
    const device TfExl3Expert* desc_g [[buffer(2)]], const device TfExl3Expert* desc_u [[buffer(3)]],
    const device TfExl3Expert* desc_d [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device half* down_x [[buffer(6)]], constant Exl3EpiSwigluArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pair = tg.y * 4u + sg;
  if (pair >= a.pairs) return;
  const uint base = tg.x * 128u;
  const uint expert = ids[pair];
  const device TfExl3Expert* dg = desc_g + expert;
  const device TfExl3Expert* du = desc_u + expert;
  const device TfExl3Expert* dd = desc_d + expert;
  const ulong row_off = ulong(pair) * a.inter;
  float vg[4], vu[4];
  for (uint j = 0u; j < 4u; ++j) vg[j] = sums_g[row_off + base + lane + 32u * j];
  tf_exl3_hadamard(vg, lane);
  for (uint j = 0u; j < 4u; ++j) vu[j] = sums_u[row_off + base + lane + 32u * j];
  tf_exl3_hadamard(vu, lane);
  ushort act_bf[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    const float rg = float(bfloat(exl3_epi_term(vg[j], dg->sv, n, dg->sv_signs, dg->bias, dg->has_bias)));
    const float ru = float(bfloat(exl3_epi_term(vu[j], du->sv, n, du->sv_signs, du->bias, du->has_bias)));
    act_bf[j] = as_type<ushort>(bfloat(exl3_epi_swiglu(rg, ru, a.gate_cap, a.up_cap)));
  }
  exl3_epi_fast_rot_in(act_bf, dd->su, dd->su_signs, down_x, row_off, base, lane);
}

// 4-SG 100%-active rotate_out + combine in ascending-expert order: 2 ranks/SG then all 128 threads reduce.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_units_combine_fast(
    device const float* sums [[buffer(0)]], const device TfExl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Exl3EpiCombineArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? exl3_epi_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  threadgroup float prod[8][128];
  for (uint r = sg; r < a.topk && r < 8u; r += 4u) {
    const uint slot = (order >> (4u * r)) & 0xfu;
    if (slot == 0xfu) break;
    const ulong pair = routes + slot;
    const device TfExl3Expert* d = desc + ids[pair];
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
    tf_exl3_hadamard(v, lane);
    const float w = gammas[pair];
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      const float o = exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
      prod[r][lane + 32u * j] = float(bfloat(o)) * w;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = sg * 32u + lane;
  float acc = 0.0f;
  for (uint rank = 0u; rank < a.topk && rank < 8u; ++rank) {
    const uint slot = (order >> (4u * rank)) & 0xfu;
    if (slot == 0xfu) break;
    acc += prod[rank][c];
  }
  out[ulong(row) * a.hidden + base + c] = bfloat(acc);
}

// Single-launch fused tf_ink2_group + tf_exl3_units_compact for pairs <= 512 (rows <= 64) with broadcast TG reads.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_group_compact_fast(
    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    constant Exl3GroupCompactArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_ids[512];
  threadgroup uint tg_nz[128];
  for (uint p = t; p < a.pairs; p += 128u) tg_ids[p] = ids[p];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < a.experts) {
    uint n = 0u;
    for (uint p = 0u; p < a.pairs; ++p) {
      if (tg_ids[p] == t) {
        if (n < a.cap) members[size_t(t) * a.cap + n] = p;
        ++n;
      }
    }
    const uint cnt = min(n, a.cap);
    counts[t] = cnt;
    tg_nz[t] = uint(cnt != 0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 32u) {
    const uint chunk = (a.experts + 31u) / 32u;
    const uint e0 = t * chunk;
    const uint e1 = min(e0 + chunk, a.experts);
    uint nh = 0u;
    for (uint e = e0; e < e1; ++e) nh += tg_nz[e];
    const uint base = simd_prefix_exclusive_sum(nh);
    const uint nactive = simd_sum(nh);
    if (t == 0u) {
      meta[0] = a.gu_tiles;
      meta[1] = nactive;
      meta[2] = 1u;
      meta[EXL3_DOWN_ARG] = a.down_tiles;
      meta[EXL3_DOWN_ARG + 1u] = nactive;
      meta[EXL3_DOWN_ARG + 2u] = 1u;
      meta[EXL3_GU2_ARG] = a.gu_tiles;
      meta[EXL3_GU2_ARG + 1u] = nactive;
      meta[EXL3_GU2_ARG + 2u] = 2u;
    }
    uint pos = base;
    for (uint e = e0; e < e1; ++e) {
      if (tg_nz[e] != 0u) {
        meta[EXL3_ACTIVE_WORDS + pos] = e;
        ++pos;
      }
    }
  }
}

#endif
