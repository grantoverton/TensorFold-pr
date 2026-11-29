// Bitwise-exact single-pass wide router and fused group+compact kernels for Inkling 2 Mini.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant uint SF_H = 2304u;
constant uint SF_EXPERTS = 128u;
constant uint SF_EXL3_ACTIVE = 4u;
constant uint SF_EXL3_DOWN_ARG = 136u;
constant uint SF_EXL3_GU2_ARG = 140u;

inline float sf_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline uint sf_order_key(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

struct SfRouteArgs { uint rows; };
struct SfRouteCompactArgs { uint cap, gu_tiles, down_tiles; };
struct SfGroupCompactArgs { uint pairs, cap, experts, gu_tiles, down_tiles; };

template <uint SGS>
inline void sf_router_score(const device bfloat* v, const device bfloat* weight,
                            threadgroup float* scores, uint sg, uint lane) {
  const uint passes = SF_EXPERTS / (SGS * 4u);
  for (uint p = 0u; p < passes; ++p) {
    const uint base = sg + p * (SGS * 4u);
    const uint e0 = base, e1 = base + SGS, e2 = base + 2u * SGS, e3 = base + 3u * SGS;
    const device bfloat* w0 = weight + size_t(e0) * SF_H;
    const device bfloat* w1 = weight + size_t(e1) * SF_H;
    const device bfloat* w2 = weight + size_t(e2) * SF_H;
    const device bfloat* w3 = weight + size_t(e3) * SF_H;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint i = 8u * lane; i < SF_H; i += 256u) {
      const float4 v0 = float4(*(const device bfloat4*)(v + i));
      const float4 v1 = float4(*(const device bfloat4*)(v + i + 4u));
      acc0 += dot(float4(*(const device bfloat4*)(w0 + i)), v0) + dot(float4(*(const device bfloat4*)(w0 + i + 4u)), v1);
      acc1 += dot(float4(*(const device bfloat4*)(w1 + i)), v0) + dot(float4(*(const device bfloat4*)(w1 + i + 4u)), v1);
      acc2 += dot(float4(*(const device bfloat4*)(w2 + i)), v0) + dot(float4(*(const device bfloat4*)(w2 + i + 4u)), v1);
      acc3 += dot(float4(*(const device bfloat4*)(w3 + i)), v0) + dot(float4(*(const device bfloat4*)(w3 + i + 4u)), v1);
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
    if (lane == 0u) {
      scores[e0] = sf_sigmoid(s0);
      scores[e1] = sf_sigmoid(s1);
      scores[e2] = sf_sigmoid(s2);
      scores[e3] = sf_sigmoid(s3);
    }
  }
}

inline void sf_router_pick(threadgroup const float* scores, const device float* bias,
                           device uint* ids, device float* weights, uint row, uint lane,
                           threadgroup uint* tg_picked) {
  float sc[4], key[4];
  bool lane_nan = false;
  for (uint k = 0u; k < 4u; ++k) {
    const uint e = lane + 32u * k;
    sc[k] = scores[e];
    key[k] = sc[k] + bias[e];
    lane_nan = lane_nan || isnan(key[k]);
  }
  uint picked[8];
  float chosen[8];
  if (!simd_any(lane_nan)) {
    uint okey[4];
    for (uint k = 0u; k < 4u; ++k) okey[k] = sf_order_key(key[k]);
    uint taken = 0u;
    for (uint r = 0u; r < 8u; ++r) {
      uint best = 0u, at = 0xFFFFFFFFu;
      for (uint k = 0u; k < 4u; ++k) {
        if (((taken >> k) & 1u) == 0u && okey[k] > best) {
          best = okey[k];
          at = lane + 32u * k;
        }
      }
      const uint top = simd_max(best);
      const uint winner = simd_min(best == top ? at : 0xFFFFFFFFu);
      float s = 0.0f;
      if ((winner & 31u) == lane) {
        const uint k = winner >> 5u;
        taken |= 1u << k;
        s = sc[k];
      }
      picked[r] = winner;
      chosen[r] = simd_shuffle(s, ushort(winner & 31u));
    }
  } else if (lane == 0u) {
    uint used[4] = { 0u, 0u, 0u, 0u };
    for (uint j = 0u; j < 8u; ++j) {
      uint best = SF_EXPERTS;
      for (uint e = 0u; e < SF_EXPERTS; ++e) if (((used[e >> 5u] >> (e & 31u)) & 1u) == 0u) {
        const float ke = scores[e] + bias[e];
        const float kb = best == SF_EXPERTS ? 0.0f : scores[best] + bias[best];
        if (best == SF_EXPERTS || ke > kb) best = e;
      }
      used[best >> 5u] |= 1u << (best & 31u);
      picked[j] = best;
      chosen[j] = scores[best];
    }
  }
  if (lane == 0u) {
    for (uint j = 1u; j < 8u; ++j) {
      const uint id = picked[j];
      const float score = chosen[j];
      uint k = j;
      while (k > 0u && picked[k - 1u] > id) {
        picked[k] = picked[k - 1u];
        chosen[k] = chosen[k - 1u];
        --k;
      }
      picked[k] = id;
      chosen[k] = score;
    }
    float den = 1e-20f;
    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    for (uint j = 0u; j < 8u; ++j) {
      ids[row * 8u + j] = picked[j];
      weights[row * 8u + j] = precise::divide(chosen[j], den) * 8.0f;
      if (tg_picked != nullptr) tg_picked[j] = picked[j];
    }
  }
}

template <uint SGS>
inline void sf_router_fused_t(
    const device bfloat* x, const device bfloat* weight, const device float* bias,
    device uint* ids, device float* weights, constant SfRouteArgs& a,
    uint row, uint sg, uint lane, threadgroup float* scores) {
  if (row >= a.rows) return;
  sf_router_score<SGS>(x + size_t(row) * SF_H, weight, scores, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) sf_router_pick(scores, bias, ids, weights, row, lane, nullptr);
}

template <uint SGS>
inline void sf_router_group_compact_1_t(
    const device bfloat* x, const device bfloat* weight, const device float* bias,
    device uint* ids, device float* weights, device uint* counts,
    device uint* members, device uint* meta, constant SfRouteCompactArgs& a,
    uint t, uint sg, uint lane, threadgroup float* scores, threadgroup uint* tg_picked) {
  sf_router_score<SGS>(x, weight, scores, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) sf_router_pick(scores, bias, ids, weights, 0u, lane, tg_picked);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < SF_EXPERTS) {
    uint hit = 0u;
    for (uint j = 0u; j < 8u; ++j) {
      if (tg_picked[j] == t) {
        hit = 1u;
        if (a.cap > 0u) {
          members[size_t(t) * a.cap] = j;
          meta[SF_EXL3_ACTIVE + j] = t;
        }
      }
    }
    counts[t] = min(hit, a.cap);
  }
  if (t == 0u) {
    const uint nactive = (a.cap > 0u) ? 8u : 0u;
    meta[0] = a.gu_tiles;
    meta[1] = nactive;
    meta[2] = 1u;
    meta[SF_EXL3_DOWN_ARG] = a.down_tiles;
    meta[SF_EXL3_DOWN_ARG + 1u] = nactive;
    meta[SF_EXL3_DOWN_ARG + 2u] = 1u;
    meta[SF_EXL3_GU2_ARG] = a.gu_tiles;
    meta[SF_EXL3_GU2_ARG + 1u] = nactive;
    meta[SF_EXL3_GU2_ARG + 2u] = 2u;
  }
}

// Single-pass 32-simdgroup wide router: 1 pass over x, 0 intermediate score DRAM writes, bit-exact.
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_router_fused(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], constant SfRouteArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scores[SF_EXPERTS];
  sf_router_fused_t<32u>(x, weight, bias, ids, weights, a, row, sg, lane, scores);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tf_ink2_router_fused_512(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], constant SfRouteArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scores[SF_EXPERTS];
  sf_router_fused_t<16u>(x, weight, bias, ids, weights, a, row, sg, lane, scores);
}

// Single-row fused router + expert group + EXL3 compact: eliminates group, compact and two barriers.
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_router_group_compact_1(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], device uint* counts [[buffer(5)]],
    device uint* members [[buffer(6)]], device uint* meta [[buffer(7)]],
    constant SfRouteCompactArgs& a [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scores[SF_EXPERTS];
  threadgroup uint tg_picked[8];
  sf_router_group_compact_1_t<32u>(x, weight, bias, ids, weights, counts, members, meta, a, t, sg, lane, scores, tg_picked);
}

[[max_total_threads_per_threadgroup(512)]]
kernel void tf_ink2_router_group_compact_1_512(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], device uint* counts [[buffer(5)]],
    device uint* members [[buffer(6)]], device uint* meta [[buffer(7)]],
    constant SfRouteCompactArgs& a [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float scores[SF_EXPERTS];
  threadgroup uint tg_picked[8];
  sf_router_group_compact_1_t<16u>(x, weight, bias, ids, weights, counts, members, meta, a, t, sg, lane, scores, tg_picked);
}

// Fused tf_ink2_group + tf_exl3_units_compact for pairs <= 512 (rows <= 64): one 128-thread TG.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_group_compact(
    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    constant SfGroupCompactArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_ids[512];
  threadgroup uint tg_nz[SF_EXPERTS];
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
      meta[SF_EXL3_DOWN_ARG] = a.down_tiles;
      meta[SF_EXL3_DOWN_ARG + 1u] = nactive;
      meta[SF_EXL3_DOWN_ARG + 2u] = 1u;
      meta[SF_EXL3_GU2_ARG] = a.gu_tiles;
      meta[SF_EXL3_GU2_ARG + 1u] = nactive;
      meta[SF_EXL3_GU2_ARG + 2u] = 2u;
    }
    uint pos = base;
    for (uint e = e0; e < e1; ++e) {
      if (tg_nz[e] != 0u) {
        meta[SF_EXL3_ACTIVE + pos] = e;
        ++pos;
      }
    }
  }
}
