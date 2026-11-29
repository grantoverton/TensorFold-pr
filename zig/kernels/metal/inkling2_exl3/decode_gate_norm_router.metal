//! Fused decode AR/RMSNorm + 128-expert top-8 router (+ hoisted EXL3 gate/up rotations), 5.12 KB TG, 0-ULP.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint GNR_H = 2304u;
constant constexpr uint GNR_EXPERTS = 128u;
constant constexpr float GNR_EPS = 1e-6f;
constant constexpr float GNR_AR_SCALE = 0x1.555556p-6f;

struct InkFuseArRouterArgs {
  uint sources, rows, has_rot, signs;
};
struct InkFuseNormRouterArgs {
  uint rows, has_rot, signs, pad;
};

inline float gnr_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline uint gnr_order_key(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

#pragma METAL fp contract(fast)
inline float gnr_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void gnr_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

inline void gnr_rot_in_tg(const threadgroup bfloat* tg_x, const device ushort* su, uint signs,
                          device half* dst, uint base, uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = float(tg_x[k]) * gnr_exl3_scale(su, k, signs);
  }
  gnr_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) dst[base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

inline void gnr_pick_top8_tg(const threadgroup float* scores, const device float* bias,
                             device uint* ids, device float* weights, uint row, uint lane) {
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
    for (uint k = 0u; k < 4u; ++k) okey[k] = gnr_order_key(key[k]);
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
      uint best = GNR_EXPERTS;
      for (uint e = 0u; e < GNR_EXPERTS; ++e) {
        if (((used[e >> 5u] >> (e & 31u)) & 1u) == 0u) {
          const float ke = scores[e] + bias[e];
          const float kb = best == GNR_EXPERTS ? 0.0f : scores[best] + bias[best];
          if (best == GNR_EXPERTS || ke > kb) best = e;
        }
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
    }
  }
}

inline void gnr_route_and_rot(const threadgroup bfloat* tg_x, threadgroup float* tg_buf,
                              const device bfloat* r_weight, const device float* r_bias,
                              const device ushort* su_g, const device ushort* su_u,
                              device uint* ids, device float* r_weights,
                              device half* rot_g, device half* rot_u,
                              uint has_rot, uint signs, uint row, uint sg, uint lane) {
  if (has_rot != 0u) {
    if (sg < 18u) gnr_rot_in_tg(tg_x, su_g, signs, rot_g + size_t(row) * GNR_H, sg * 128u, lane);
    if (sg >= 14u) gnr_rot_in_tg(tg_x, su_u, signs, rot_u + size_t(row) * GNR_H, (sg - 14u) * 128u, lane);
  }
  const uint e0 = sg, e1 = sg + 32u, e2 = sg + 64u, e3 = sg + 96u;
  const device bfloat* w0 = r_weight + size_t(e0) * GNR_H;
  const device bfloat* w1 = r_weight + size_t(e1) * GNR_H;
  const device bfloat* w2 = r_weight + size_t(e2) * GNR_H;
  const device bfloat* w3 = r_weight + size_t(e3) * GNR_H;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint i = 8u * lane; i < GNR_H; i += 256u) {
    const float4 v0 = float4(*(const threadgroup bfloat4*)(tg_x + i));
    const float4 v1 = float4(*(const threadgroup bfloat4*)(tg_x + i + 4u));
    acc0 += dot(float4(*(const device bfloat4*)(w0 + i)), v0) + dot(float4(*(const device bfloat4*)(w0 + i + 4u)), v1);
    acc1 += dot(float4(*(const device bfloat4*)(w1 + i)), v0) + dot(float4(*(const device bfloat4*)(w1 + i + 4u)), v1);
    acc2 += dot(float4(*(const device bfloat4*)(w2 + i)), v0) + dot(float4(*(const device bfloat4*)(w2 + i + 4u)), v1);
    acc3 += dot(float4(*(const device bfloat4*)(w3 + i)), v0) + dot(float4(*(const device bfloat4*)(w3 + i + 4u)), v1);
  }
  const float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
  if (lane == 0u) {
    tg_buf[e0] = gnr_sigmoid(s0);
    tg_buf[e1] = gnr_sigmoid(s1);
    tg_buf[e2] = gnr_sigmoid(s2);
    tg_buf[e3] = gnr_sigmoid(s3);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) gnr_pick_top8_tg(tg_buf, r_bias, ids, r_weights, row, lane);
}

// Ungated decode AR -> RMSNorm -> 128-expert top-8 router (+ optional hoisted EXL3 gate/up rotations).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_ar_norm_router_rot(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* query [[buffer(2)]], const device bfloat* norm_w [[buffer(3)]],
    const device bfloat* r_weight [[buffer(4)]], const device float* r_bias [[buffer(5)]],
    const device ushort* su_g [[buffer(6)]], const device ushort* su_u [[buffer(7)]],
    device bfloat* mlp_normed [[buffer(8)]], device uint* ids [[buffer(9)]],
    device float* r_weights [[buffer(10)]], device half* rot_g [[buffer(11)]],
    device half* rot_u [[buffer(12)]], constant InkFuseArRouterArgs& a [[buffer(13)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  alignas(8) threadgroup bfloat tg_x[GNR_H];
  threadgroup float tg_buf[GNR_EXPERTS];
  threadgroup float* red = tg_buf;
  threadgroup float* means = tg_buf + 40u;
  threadgroup float* w_ar = tg_buf + 45u;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * GNR_H;
  const device float* partial = all_partial + size_t(row) * GNR_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  if (t < 256u) {
    for (uint s = 0u; s + 1u < a.sources; ++s) {
      float ss = 0.0f;
      for (uint k = 0u; k < 9u; ++k) {
        const bfloat bv = blocks[size_t(s) * GNR_H + t + k * 256u];
        blk_regs[s][k] = bv;
        const float v = float(bv);
        ss += v * v;
      }
      const float r = simd_sum(ss);
      if (lane == 0u) red[s * 8u + sg] = r;
    }
    float ss_p = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = partial[t + k * 256u];
      partial_regs[k] = v;
      ss_p += v * v;
    }
    const float r_p = simd_sum(ss_p);
    if (lane == 0u) red[(a.sources - 1u) * 8u + sg] = r_p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < a.sources; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
      means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + GNR_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float dot_acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      const float qv = query[d];
      for (uint s = 0u; s + 1u < a.sources; ++s) dot_acc[s] += qv * (float(blk_regs[s][k]) * means[s]);
      dot_acc[a.sources - 1u] += qv * (partial_regs[k] * means[a.sources - 1u]);
    }
    for (uint s = 0u; s < a.sources; ++s) {
      const float r = simd_sum(dot_acc[s]);
      if (lane == 0u) red[s * 8u + sg] = r;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot_s = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot_s += red[s * 8u + j];
      w_ar[s] = dot_s * GNR_AR_SCALE;
      peak = max(peak, w_ar[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) {
      w_ar[s] = precise::exp(w_ar[s] - peak);
      den += w_ar[s];
    }
    for (uint s = 0u; s < a.sources; ++s) w_ar[s] = precise::divide(w_ar[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      float acc = 0.0f;
      for (uint s = 0u; s + 1u < a.sources; ++s) acc += w_ar[s] * (float(blk_regs[s][k]) * means[s]);
      acc += w_ar[a.sources - 1u] * (partial_regs[k] * means[a.sources - 1u]);
      partial_regs[k] = acc;
      ss = fma(acc, acc, ss);
    }
    const float r = simd_sum(ss);
    if (lane == 0u) red[sg] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += red[s];
    const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + GNR_EPS);
    device bfloat* out_row = mlp_normed + size_t(row) * GNR_H;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      const bfloat nv = bfloat(float(norm_w[d]) * (partial_regs[k] * inv));
      tg_x[d] = nv;
      if (a.has_rot == 0u) out_row[d] = nv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gnr_route_and_rot(tg_x, tg_buf, r_weight, r_bias, su_g, su_u, ids, r_weights, rot_g, rot_u,
                    a.has_rot, a.signs, row, sg, lane);
}

// Gated decode sp_norm -> 128-expert top-8 router (+ optional hoisted EXL3 gate/up rotations).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_ink2_norm_router_rot(
    const device float* x_in [[buffer(0)]], const device bfloat* norm_w [[buffer(1)]],
    const device bfloat* r_weight [[buffer(2)]], const device float* r_bias [[buffer(3)]],
    const device ushort* su_g [[buffer(4)]], const device ushort* su_u [[buffer(5)]],
    device bfloat* mlp_normed [[buffer(6)]], device uint* ids [[buffer(7)]],
    device float* r_weights [[buffer(8)]], device half* rot_g [[buffer(9)]],
    device half* rot_u [[buffer(10)]], constant InkFuseNormRouterArgs& a [[buffer(11)]],
    uint t [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  alignas(8) threadgroup bfloat tg_x[GNR_H];
  threadgroup float tg_buf[GNR_EXPERTS];
  float val[9];
  if (t < 256u) {
    const device float* xr = x_in + size_t(row) * GNR_H;
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = xr[t + k * 256u];
      val[k] = v;
      ss = fma(v, v, ss);
    }
    const float r = simd_sum(ss);
    if (lane == 0u) tg_buf[sg] = r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += tg_buf[s];
    const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + GNR_EPS);
    device bfloat* out_row = mlp_normed + size_t(row) * GNR_H;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      const bfloat nv = bfloat(float(norm_w[d]) * (val[k] * inv));
      tg_x[d] = nv;
      if (a.has_rot == 0u) out_row[d] = nv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gnr_route_and_rot(tg_x, tg_buf, r_weight, r_bias, su_g, su_u, ids, r_weights, rot_g, rot_u,
                    a.has_rot, a.signs, row, sg, lane);
}
