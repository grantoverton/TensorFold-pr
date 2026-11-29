#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

// TF_INK_WIDE_AR: tf_inkling2_ar's serial per-source work spread over threadgroups.
constant float INKW_EPS = 1e-6f;
constant float INKW_AR_SCALE = 0x1.555556p-6f; // binary32(1 / 48)

template <typename P>
inline float inkw_value(const device bfloat* blocks, const device P* partial,
                        uint source, uint sources, uint d) {
  return source + 1 == sources ? float(partial[d]) : float(blocks[size_t(source) * 2304 + d]);
}

struct InkWideARArgs { uint sources, queries, rows; };

// Threadgroup (s, q, row).
template <typename P>
inline void inkw_ar_src_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float* queries, device float2* cells,
    constant InkWideARArgs& a, uint t, uint3 tg, uint lane,
    threadgroup float* red, threadgroup float* mean) {
  const uint s = tg.x, q = tg.y, row = tg.z;
  if (s >= a.sources || q >= a.queries || row >= a.rows || a.sources > 5) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4 * 2304;
  const device P* partial = all_partial + size_t(row) * 2304;
  {
    float ss = 0.0f;
    for (uint d = t; d < 2304; d += 256) {
      const float x = inkw_value(blocks, partial, s, a.sources, d);
      ss += x * x;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0) red[t / 32] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float ss = 0.0f;
    for (uint j = 0; j < 8; ++j) ss += red[j];
    mean[0] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKW_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    float dot = 0.0f;
    for (uint d = t; d < 2304; d += 256) {
      const float z = inkw_value(blocks, partial, s, a.sources, d) * mean[0];
      dot += queries[size_t(q) * 2304 + d] * z;
    }
    const float reduced = simd_sum(dot);
    if (lane == 0) red[8 + t / 32] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float dot = 0.0f;
    for (uint j = 0; j < 8; ++j) dot += red[8 + j];
    cells[(size_t(q) * a.rows + row) * 5 + s] = float2(mean[0], dot * INKW_AR_SCALE);
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_wide_src(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float2* cells [[buffer(3)]],
    constant InkWideARArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[16], mean[1];
  inkw_ar_src_t<float>(all_blocks, all_partial, queries, cells, a, t, tg, lane, red, mean);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_ar_wide_src_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], device float2* cells [[buffer(3)]],
    constant InkWideARArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[16], mean[1];
  inkw_ar_src_t<bfloat>(all_blocks, all_partial, queries, cells, a, t, tg, lane, red, mean);
}

// Thread (d, q, row): the shipped softmax over the sources' logits, then out[q * rows + row][d].
template <typename P>
inline void inkw_ar_mix_t(
    const device bfloat* all_blocks, const device P* all_partial,
    const device float2* cells, device float* all_out,
    constant InkWideARArgs& a, uint3 at) {
  const uint d = at.x, q = at.y, row = at.z;
  if (d >= 2304 || q >= a.queries || row >= a.rows || a.sources == 0 || a.sources > 5) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4 * 2304;
  const device P* partial = all_partial + size_t(row) * 2304;
  const device float2* cell = cells + (size_t(q) * a.rows + row) * 5;
  float means[5], weights[5];
  float peak = -INFINITY;
  for (uint s = 0; s < a.sources; ++s) {
    means[s] = cell[s].x;
    weights[s] = cell[s].y;
    peak = max(peak, weights[s]);
  }
  float den = 0.0f;
  for (uint s = 0; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
  for (uint s = 0; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  float acc = 0.0f;
  for (uint s = 0; s < a.sources; ++s)
    acc += weights[s] * (inkw_value(blocks, partial, s, a.sources, d) * means[s]);
  all_out[(size_t(q) * a.rows + row) * 2304 + d] = acc;
}

kernel void tf_inkling2_ar_wide_mix(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkWideARArgs& a [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
  inkw_ar_mix_t<float>(all_blocks, all_partial, cells, all_out, a, at);
}

kernel void tf_inkling2_ar_wide_mix_bf16(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], device float* all_out [[buffer(3)]],
    constant InkWideARArgs& a [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
  inkw_ar_mix_t<bfloat>(all_blocks, all_partial, cells, all_out, a, at);
}
