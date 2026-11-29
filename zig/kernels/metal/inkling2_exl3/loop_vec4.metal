//! Vectorized 0-ULP loop-gate norm (register-buffered h/m) and bfloat4 blend with 256 B TG zeta.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant float INKL_EPS = 1e-6f;
constant uint INKL_H = 2304u;
constant uint INKL_RANK = 64u;

struct InkLoopArgs { uint rows, stride, roles, scratch_stride; };

// Register-buffers h and m so each row reads them once instead of twice; 0-ULP match to tf_inkling2_loop_gates.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_gates_vec4(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    device bfloat* normalized [[buffer(6)]], constant InkLoopArgs& a [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, role = tg.z;
  if (row >= a.rows || role >= a.roles) return;
  const device float* h = ((role == 0u) ? h0 : ((role == 1u) ? h1 : h2)) + size_t(row) * INKL_H;
  const device float* m = ((role == 0u) ? m0 : ((role == 1u) ? m1 : m2)) + size_t(row) * a.stride;
  float hv[9], mv[9];
  float h_ss = 0.0f, m_ss = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float hx = h[d];
    const float mx = m[d];
    hv[k] = hx;
    mv[k] = mx;
    h_ss += hx * hx;
    m_ss += mx * mx;
  }
  threadgroup float sums[2 * 8], inverse[2];
  const float h_red = simd_sum(h_ss);
  const float m_red = simd_sum(m_ss);
  if (lane == 0u) {
    sums[t / 32u] = h_red;
    sums[8u + t / 32u] = m_red;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    for (uint s = 0u; s < 2u; ++s) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += sums[s * 8u + j];
      inverse[s] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKL_EPS);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* y = normalized + size_t(role) * a.scratch_stride + size_t(row) * (2u * INKL_H);
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    y[d] = bfloat(hv[k] * inverse[0]);
    y[INKL_H + d] = bfloat(mv[k] * inverse[1]);
  }
}

// Stages zeta in 256 B TG and loads forget/gain as bfloat4 in strict ascending rank order; 0-ULP match.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_blend_vec4(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]],
    const device bfloat* forget1 [[buffer(8)]], const device bfloat* forget2 [[buffer(9)]],
    const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], device float* out0 [[buffer(13)]],
    device float* out1 [[buffer(14)]], device float* out2 [[buffer(15)]],
    constant InkLoopArgs& a [[buffer(16)]], uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x, role = tg.y;
  if (row >= a.rows || role >= a.roles) return;
  threadgroup float4 tg_z4[INKL_RANK / 4u];
  if (t < INKL_RANK / 4u) {
    const device bfloat4* z4 = (const device bfloat4*)(zeta + size_t(role) * a.scratch_stride + size_t(row) * INKL_RANK);
    tg_z4[t] = float4(z4[t]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* h = ((role == 0u) ? h0 : ((role == 1u) ? h1 : h2)) + size_t(row) * INKL_H;
  const device float* m = ((role == 0u) ? m0 : ((role == 1u) ? m1 : m2)) + size_t(row) * a.stride;
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = ((role == 0u) ? out0 : ((role == 1u) ? out1 : out2)) + size_t(row) * INKL_H;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const device bfloat4* fw = (const device bfloat4*)(forget + size_t(d) * INKL_RANK);
    const device bfloat4* gw = (const device bfloat4*)(gain + size_t(d) * INKL_RANK);
    float fdot = 0.0f, gdot = 0.0f;
    for (uint j = 0u; j < INKL_RANK / 4u; ++j) {
      const float4 fv = float4(fw[j]);
      const float4 gv = float4(gw[j]);
      const float4 zv = tg_z4[j];
      fdot += fv.x * zv.x;
      fdot += fv.y * zv.y;
      fdot += fv.z * zv.z;
      fdot += fv.w * zv.w;
      gdot += gv.x * zv.x;
      gdot += gv.y * zv.y;
      gdot += gv.z * zv.z;
      gdot += gv.w * zv.w;
    }
    const float f = precise::tanh(fdot);
    const float g = precise::tanh(gdot);
    const float keep = 1.0f - f;
    const float left = keep * h[d];
    const float right = g * m[d];
    out[d] = left + right;
  }
}
