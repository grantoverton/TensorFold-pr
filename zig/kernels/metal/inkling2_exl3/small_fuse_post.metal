// Bitwise-exact post-conv+partial, AR+RMSNorm and gate-blend+RMSNorm fusions for Inkling 2 Mini.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant float SF_EPS = 1e-6f;
constant float SF_AR_SCALE = 0x1.555556p-6f;
constant uint SF_H = 2304u;
constant uint SF_RANK = 64u;

template <typename P>
inline float sf_value(const device bfloat* blocks, const device P* partial, uint source, uint sources, uint d) {
  return source + 1u == sources ? float(partial[d]) : float(blocks[size_t(source) * SF_H + d]);
}

// Matches sp_norm_row (spark25/glue.metal) on 256 threads over width 2304.
inline void sf_norm_finish(const thread float* val, float sum, const device bfloat* nw,
                           device bfloat* out, uint t, uint lane, threadgroup float* part) {
  sum = simd_sum(sum);
  if (lane == 0u) part[t / 32u] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  const float inv = precise::rsqrt(precise::divide(total, 2304.0f) + SF_EPS);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    out[d] = bfloat(float(nw[d]) * (val[k] * inv));
  }
}

struct SfConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};
struct SfPostConvSegsArgs { ulong raw_base; uint width, n_segs, boundary, pad; };
struct SfPostConvStaticArgs { uint rows, channels, boundary; };

// Fused stage_conv_static + mlp_partial: eliminates s.mlp_conv traffic and one barrier per visit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_mlp_partial(
    const device SfConvSeg* segs [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* partial [[buffer(2)]], device bfloat* p_out [[buffer(3)]],
    constant SfPostConvSegsArgs& a [[buffer(4)]], uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.width || tid.y >= a.n_segs) return;
  const uint c = tid.x;
  const device SfConvSeg& seg = segs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t base_elem = size_t((seg.raw0 - a.raw_base) >> 1u);
  bfloat t0 = hist[c];
  bfloat t1 = hist[w + c];
  bfloat t2 = hist[2u * w + c];
  staged[c] = t0;
  staged[w + c] = t1;
  staged[2u * w + c] = t2;
  const float w0 = float(weight[c * 4u + 0u]);
  const float w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]);
  const float w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat t3 = raw[size_t(r) * w + c];
    staged[size_t(3u + r) * w + c] = t3;
    float sum = float(t3);
    sum += w0 * float(t0);
    sum += w1 * float(t1);
    sum += w2 * float(t2);
    sum += w3 * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t idx = base_elem + size_t(r) * w + c;
    p_out[idx] = bfloat(partial[idx] + float(conv_bf));
    t0 = t1;
    t1 = t2;
    t2 = t3;
  }
  if (seg.commit != 0u) {
    hist[c] = t0;
    hist[w + c] = t1;
    hist[2u * w + c] = t2;
  }
}

// Fused stage_conv_static + attention_partial: eliminates s.attn_conv traffic and one barrier per visit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_attn_partial(
    const device SfConvSeg* segs [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device bfloat* p_in [[buffer(2)]], device bfloat* blocks [[buffer(3)]],
    device float* partial [[buffer(4)]], constant SfPostConvSegsArgs& a [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.width || tid.y >= a.n_segs) return;
  const uint c = tid.x;
  const device SfConvSeg& seg = segs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t row0 = size_t((seg.raw0 - a.raw_base) >> 1u) / w;
  bfloat t0 = hist[c];
  bfloat t1 = hist[w + c];
  bfloat t2 = hist[2u * w + c];
  staged[c] = t0;
  staged[w + c] = t1;
  staged[2u * w + c] = t2;
  const float w0 = float(weight[c * 4u + 0u]);
  const float w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]);
  const float w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat t3 = raw[size_t(r) * w + c];
    staged[size_t(3u + r) * w + c] = t3;
    float sum = float(t3);
    sum += w0 * float(t0);
    sum += w1 * float(t1);
    sum += w2 * float(t2);
    sum += w3 * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t gr = row0 + size_t(r);
    const size_t idx = gr * w + c;
    const bfloat pv = p_in[idx];
    partial[idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
    if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
    t0 = t1;
    t1 = t2;
    t2 = t3;
  }
  if (seg.commit != 0u) {
    hist[c] = t0;
    hist[w + c] = t1;
    hist[2u * w + c] = t2;
  }
}

// Fused conv_static + mlp_partial for unsegmented single-stream chunks with rows > window_rows.
kernel void tf_ink2_conv_static_mlp_partial(
    const device bfloat* taps [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* partial [[buffer(2)]], device bfloat* p_out [[buffer(3)]],
    constant SfPostConvStaticArgs& a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.channels || r >= a.rows) return;
  float sum = float(taps[size_t(r + 3u) * a.channels + c]);
  for (uint tap = 0u; tap < 4u; ++tap)
    sum += float(weight[c * 4u + tap]) * float(taps[size_t(r + tap) * a.channels + c]);
  const bfloat conv_bf = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
  const size_t idx = size_t(r) * a.channels + c;
  p_out[idx] = bfloat(partial[idx] + float(conv_bf));
}

// Fused conv_static + attention_partial for unsegmented single-stream chunks with rows > window_rows.
kernel void tf_ink2_conv_static_attn_partial(
    const device bfloat* taps [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device bfloat* p_in [[buffer(2)]], device bfloat* blocks [[buffer(3)]],
    device float* partial [[buffer(4)]], constant SfPostConvStaticArgs& a [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.channels || r >= a.rows) return;
  float sum = float(taps[size_t(r + 3u) * a.channels + c]);
  for (uint tap = 0u; tap < 4u; ++tap)
    sum += float(weight[c * 4u + tap]) * float(taps[size_t(r + tap) * a.channels + c]);
  const bfloat conv_bf = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
  const size_t idx = size_t(r) * a.channels + c;
  const bfloat pv = p_in[idx];
  partial[idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
  if (a.boundary != 0u) blocks[(size_t(r) * 4u + size_t(a.boundary - 1u)) * a.channels + c] = pv;
}

struct SfArNormArgs { uint sources, queries, rows; };

template <typename P>
inline void sf_ar_norm_t(
    const device bfloat* all_blocks, const device P* all_partial, const device float* queries,
    const device bfloat* nw0, const device bfloat* nw1, const device bfloat* nw2,
    device bfloat* out0, device bfloat* out1, device bfloat* out2,
    constant SfArNormArgs& a, uint t, uint2 tg, uint lane,
    threadgroup float* red, threadgroup float* means, threadgroup float* weights) {
  const uint q = tg.x, row = tg.y;
  if (q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * SF_H;
  const device P* partial = all_partial + size_t(row) * SF_H;
  for (uint s = 0u; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint d = t; d < SF_H; d += 256u) {
      const float x = sf_value(blocks, partial, s, a.sources, d);
      ss += x * x;
    }
    const float reduced = simd_sum(ss);
    if (lane == 0u) red[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) for (uint s = 0u; s < a.sources; ++s) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += red[s * 8u + j];
    means[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + SF_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* dots = red + 40u;
  for (uint s = 0u; s < a.sources; ++s) {
    float dot = 0.0f;
    for (uint d = t; d < SF_H; d += 256u) {
      const float z = sf_value(blocks, partial, s, a.sources, d) * means[s];
      dot += queries[size_t(q) * SF_H + d] * z;
    }
    const float reduced = simd_sum(dot);
    if (lane == 0u) dots[s * 8u + t / 32u] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float peak = -INFINITY;
    for (uint s = 0u; s < a.sources; ++s) {
      float dot = 0.0f;
      for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
      weights[s] = dot * SF_AR_SCALE;
      peak = max(peak, weights[s]);
    }
    float den = 0.0f;
    for (uint s = 0u; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
    for (uint s = 0u; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val[9];
  float sum = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    float acc = 0.0f;
    for (uint s = 0u; s < a.sources; ++s)
      acc += weights[s] * (sf_value(blocks, partial, s, a.sources, d) * means[s]);
    val[k] = acc;
    sum = fma(acc, acc, sum);
  }
  const device bfloat* nw = (q == 0u) ? nw0 : ((q == 1u) ? nw1 : nw2);
  device bfloat* out = ((q == 0u) ? out0 : ((q == 1u) ? out1 : out2)) + size_t(row) * SF_H;
  sf_norm_finish(val, sum, nw, out, t, lane, red);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_ar_norm(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]], device bfloat* out2 [[buffer(8)]],
    constant SfArNormArgs& a [[buffer(9)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[2 * 5 * 8], means[5], weights[5];
  sf_ar_norm_t<float>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, tg, lane, red, means, weights);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_ar_bf16_norm(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float* queries [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]], device bfloat* out2 [[buffer(8)]],
    constant SfArNormArgs& a [[buffer(9)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[2 * 5 * 8], means[5], weights[5];
  sf_ar_norm_t<bfloat>(all_blocks, all_partial, queries, nw0, nw1, nw2, out0, out1, out2, a, t, tg, lane, red, means, weights);
}

template <typename P>
inline void sf_ar_wide_mix_norm_t(
    const device bfloat* all_blocks, const device P* all_partial, const device float2* cells,
    const device bfloat* nw0, const device bfloat* nw1, const device bfloat* nw2,
    device bfloat* out0, device bfloat* out1, device bfloat* out2,
    constant SfArNormArgs& a, uint t, uint2 tg, uint lane, threadgroup float* part) {
  const uint q = tg.x, row = tg.y;
  if (q >= a.queries || row >= a.rows || a.sources == 0u || a.sources > 5u) return;
  const device bfloat* blocks = all_blocks + size_t(row) * 4u * SF_H;
  const device P* partial = all_partial + size_t(row) * SF_H;
  const device float2* cell = cells + (size_t(q) * a.rows + row) * 5u;
  float means[5], weights[5];
  float peak = -INFINITY;
  for (uint s = 0u; s < a.sources; ++s) {
    means[s] = cell[s].x;
    weights[s] = cell[s].y;
    peak = max(peak, weights[s]);
  }
  float den = 0.0f;
  for (uint s = 0u; s < a.sources; ++s) { weights[s] = precise::exp(weights[s] - peak); den += weights[s]; }
  for (uint s = 0u; s < a.sources; ++s) weights[s] = precise::divide(weights[s], den);
  float val[9];
  float sum = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    float acc = 0.0f;
    for (uint s = 0u; s < a.sources; ++s)
      acc += weights[s] * (sf_value(blocks, partial, s, a.sources, d) * means[s]);
    val[k] = acc;
    sum = fma(acc, acc, sum);
  }
  const device bfloat* nw = (q == 0u) ? nw0 : ((q == 1u) ? nw1 : nw2);
  device bfloat* out = ((q == 0u) ? out0 : ((q == 1u) ? out1 : out2)) + size_t(row) * SF_H;
  sf_norm_finish(val, sum, nw, out, t, lane, part);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_ar_wide_mix_norm(
    const device bfloat* all_blocks [[buffer(0)]], const device float* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]], device bfloat* out2 [[buffer(8)]],
    constant SfArNormArgs& a [[buffer(9)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  sf_ar_wide_mix_norm_t<float>(all_blocks, all_partial, cells, nw0, nw1, nw2, out0, out1, out2, a, t, tg, lane, part);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_ar_wide_mix_bf16_norm(
    const device bfloat* all_blocks [[buffer(0)]], const device bfloat* all_partial [[buffer(1)]],
    const device float2* cells [[buffer(2)]], const device bfloat* nw0 [[buffer(3)]],
    const device bfloat* nw1 [[buffer(4)]], const device bfloat* nw2 [[buffer(5)]],
    device bfloat* out0 [[buffer(6)]], device bfloat* out1 [[buffer(7)]], device bfloat* out2 [[buffer(8)]],
    constant SfArNormArgs& a [[buffer(9)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  sf_ar_wide_mix_norm_t<bfloat>(all_blocks, all_partial, cells, nw0, nw1, nw2, out0, out1, out2, a, t, tg, lane, part);
}

struct SfLoopArgs { uint rows, stride, roles, scratch_stride; };

inline float sf_blend_step(float fdot, float gdot, float hv, float mv) {
  const float f = precise::tanh(fdot);
  const float g = precise::tanh(gdot);
  const float keep = 1.0f - f;
  const float left = keep * hv;
  const float right = g * mv;
  return left + right;
}

// Fused loop_blend + RMSNorm across up to 3 roles: eliminates gated FP32 DRAM traffic and 1-3 norm launches.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_loop_blend_norm(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]],
    const device bfloat* forget1 [[buffer(8)]], const device bfloat* forget2 [[buffer(9)]],
    const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], const device bfloat* nw0 [[buffer(13)]],
    const device bfloat* nw1 [[buffer(14)]], const device bfloat* nw2 [[buffer(15)]],
    device bfloat* out0 [[buffer(16)]], device bfloat* out1 [[buffer(17)]],
    device bfloat* out2 [[buffer(18)]], constant SfLoopArgs& a [[buffer(19)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, role = tg.y;
  if (row >= a.rows || role >= a.roles) return;
  threadgroup float z_tg[SF_RANK], part[8];
  const device bfloat* z_row = zeta + size_t(role) * a.scratch_stride + size_t(row) * SF_RANK;
  if (t < SF_RANK) z_tg[t] = float(z_row[t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* h = ((role == 0u) ? h0 : ((role == 1u) ? h1 : h2)) + size_t(row) * SF_H;
  const device float* m = ((role == 0u) ? m0 : ((role == 1u) ? m1 : m2)) + size_t(row) * a.stride;
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  const device bfloat* nw = (role == 0u) ? nw0 : ((role == 1u) ? nw1 : nw2);
  device bfloat* out = ((role == 0u) ? out0 : ((role == 1u) ? out1 : out2)) + size_t(row) * SF_H;
  float val[9];
  float sum = 0.0f;
  for (uint k0 = 0u; k0 < 9u; k0 += 3u) {
    const uint d0 = t + k0 * 256u;
    const uint d1 = d0 + 256u;
    const uint d2 = d0 + 512u;
    const device bfloat* fp0 = forget + size_t(d0) * SF_RANK;
    const device bfloat* fp1 = forget + size_t(d1) * SF_RANK;
    const device bfloat* fp2 = forget + size_t(d2) * SF_RANK;
    const device bfloat* gp0 = gain + size_t(d0) * SF_RANK;
    const device bfloat* gp1 = gain + size_t(d1) * SF_RANK;
    const device bfloat* gp2 = gain + size_t(d2) * SF_RANK;
    float fd0 = 0.0f, gd0 = 0.0f, fd1 = 0.0f, gd1 = 0.0f, fd2 = 0.0f, gd2 = 0.0f;
    for (uint r = 0u; r < SF_RANK; r += 4u) {
      const float z0 = z_tg[r + 0u], z1 = z_tg[r + 1u], z2 = z_tg[r + 2u], z3 = z_tg[r + 3u];
      const float4 f0 = float4(*(const device bfloat4*)(fp0 + r));
      const float4 g0 = float4(*(const device bfloat4*)(gp0 + r));
      const float4 f1 = float4(*(const device bfloat4*)(fp1 + r));
      const float4 g1 = float4(*(const device bfloat4*)(gp1 + r));
      const float4 f2 = float4(*(const device bfloat4*)(fp2 + r));
      const float4 g2 = float4(*(const device bfloat4*)(gp2 + r));
      fd0 += f0.x * z0; fd0 += f0.y * z1; fd0 += f0.z * z2; fd0 += f0.w * z3;
      gd0 += g0.x * z0; gd0 += g0.y * z1; gd0 += g0.z * z2; gd0 += g0.w * z3;
      fd1 += f1.x * z0; fd1 += f1.y * z1; fd1 += f1.z * z2; fd1 += f1.w * z3;
      gd1 += g1.x * z0; gd1 += g1.y * z1; gd1 += g1.z * z2; gd1 += g1.w * z3;
      fd2 += f2.x * z0; fd2 += f2.y * z1; fd2 += f2.z * z2; fd2 += f2.w * z3;
      gd2 += g2.x * z0; gd2 += g2.y * z1; gd2 += g2.z * z2; gd2 += g2.w * z3;
    }
    const float v0 = sf_blend_step(fd0, gd0, h[d0], m[d0]);
    const float v1 = sf_blend_step(fd1, gd1, h[d1], m[d1]);
    const float v2 = sf_blend_step(fd2, gd2, h[d2], m[d2]);
    val[k0 + 0u] = v0;
    val[k0 + 1u] = v1;
    val[k0 + 2u] = v2;
    sum = fma(v0, v0, sum);
    sum = fma(v1, v1, sum);
    sum = fma(v2, v2, sum);
  }
  sf_norm_finish(val, sum, nw, out, t, lane, part);
}
