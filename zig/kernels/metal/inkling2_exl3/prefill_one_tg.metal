//! Wave 6 ONE_TG prefill kernels (<=200 B TG, 0-ULP): register-cached AR, 3-way F32 norm, and 16-row router scorer.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint ONE_H = 2304u;
constant float ONE_EPS = 1e-6f;
constant float ONE_AR_SCALE = 0x1.555556p-6f;

struct InkOneArArgs { uint sources, queries, rows; };
struct InkOneNormArgs { uint rows, roles; };
struct InkOneRouteArgs { uint rows; };

inline float one_sigmoid(float x) {
  const float e = precise::exp(-fabs(x));
  return x < 0.0f ? precise::divide(e, 1.0f + e) : precise::divide(1.0f, 1.0f + e);
}

inline float one_norm_inv(float ss, uint t, uint lane, threadgroup float* part) {
  const float red = simd_sum(ss);
  if (lane == 0u) part[t / 32u] = red;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  return precise::rsqrt(precise::divide(total, 2304.0f) + ONE_EPS);
}

// Single-pass register-staged AR: 1 DRAM read of blocks and partial per (query, row), 0-ULP match to tf_inkling2_ar.
template <typename P>
inline void one_ar_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float* queries, device float* all_out,
    constant InkOneArArgs& a, uint t, uint2 tg, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  const uint q = tg.x, row = tg.y;
  if (q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * ONE_H;
  const device P* partial = all_partial + size_t(row) * ONE_H;
  device float* out = all_out + (size_t(q) * a.rows + row) * ONE_H;
  bfloat blk_regs[4][9];
  float partial_regs[9];
  for (uint s = 0u; s + 1u < a.sources; ++s) {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const bfloat bv = blocks[size_t(s) * ONE_H + t + k * 256u];
      blk_regs[s][k] = bv;
      const float v = float(bv);
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  {
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float v = float(partial[t + k * 256u]);
      partial_regs[k] = v;
      ss += v * v;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[(a.sources - 1u) * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < a.sources; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
      means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + ONE_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* query = queries + size_t(q) * ONE_H;
  float dot_acc[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float qv = query[d];
    for (uint s = 0u; s + 1u < a.sources; ++s) dot_acc[s] += qv * (float(blk_regs[s][k]) * means[s]);
    dot_acc[a.sources - 1u] += qv * (partial_regs[k] * means[a.sources - 1u]);
  }
  for (uint s = 0u; s < a.sources; ++s) {
    const float reduced = simd_sum(dot_acc[s]);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += red[s * 8u + j];
      weights[s] = dot * ONE_AR_SCALE;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) {
      weights[s] = precise::exp(weights[s] - peak);
      den += weights[s];
    }
    for (uint s = 0u; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    float acc = 0.0f;
    for (uint s = 0u; s + 1u < a.sources; ++s) acc += weights[s] * (float(blk_regs[s][k]) * means[s]);
    acc += weights[a.sources - 1u] * (partial_regs[k] * means[a.sources - 1u]);
    out[d] = acc;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkOneArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[40], means[5], weights[5];
  one_ar_t<float>(all_blocks, all_partial, queries, all_out, a, t, tg, lane, red, means, weights);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_bf16_reg(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkOneArArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[40], means[5], weights[5];
  one_ar_t<bfloat>(all_blocks, all_partial, queries, all_out, a, t, tg, lane, red, means, weights);
}

// Single-pass register-staged FP32->BF16 RMSNorm over 1 or 3 roles in one launch (32 B TG, 0-ULP match to sp_norm).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_norm_f32_reg(
    const device float* in0 [[buffer(0)]], const device float* in1 [[buffer(1)]],
    const device float* in2 [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]],
    device bfloat* out2 [[buffer(8)]], constant InkOneNormArgs& a [[buffer(9)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint role = tg.x, row = tg.y;
  if (role >= a.roles || row >= a.rows) return;
  const device float* x_row = ((role == 0u) ? in0 : ((role == 1u) ? in1 : in2)) + size_t(row) * ONE_H;
  const device bfloat* nw = (role == 0u) ? nw0 : ((role == 1u) ? nw1 : nw2);
  device bfloat* out_row = ((role == 0u) ? out0 : ((role == 1u) ? out1 : out2)) + size_t(row) * ONE_H;
  float vals[9];
  float ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const float v = x_row[t + k * 256u];
    vals[k] = v;
    ss = fma(v, v, ss);
  }
  threadgroup float red[8];
  const float inv = one_norm_inv(ss, t, lane, red);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    out_row[d] = bfloat(float(nw[d]) * (vals[k] * inv));
  }
}

// 16-row-per-TG router scorer (0 B TG, 16x fewer router weight loads, 0-ULP match to tf_inkling2_router_scores).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_router_scores_wide16(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    device float* scores [[buffer(2)]], constant InkOneRouteArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 16u;
  if (row0 >= a.rows) return;
  const uint nr = min(16u, a.rows - row0);
  const uint e = sg + 8u * tg.x;
  const device bfloat* w = weight + size_t(e) * ONE_H;
  const device bfloat* xb = x + size_t(row0) * ONE_H;
  float acc[16];
  for (uint r = 0u; r < 16u; ++r) acc[r] = 0.0f;
  if (nr == 16u) {
    for (uint i = 8u * lane; i < ONE_H; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      for (uint r = 0u; r < 16u; ++r) {
        const device bfloat* vr = xb + size_t(r) * ONE_H + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        acc[r] += dot(w0, v0) + dot(w1, v1);
      }
    }
  } else {
    for (uint i = 8u * lane; i < ONE_H; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat* vr = xb + size_t(r) * ONE_H + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        acc[r] += dot(w0, v0) + dot(w1, v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u) scores[size_t(row0 + r) * 128u + e] = one_sigmoid(s);
  }
}
