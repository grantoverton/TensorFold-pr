//! Wide prefill loop controller kernels (TF_INK_PREFILL_LOOP_GEMM): 0 B TG zeta + 6 KB TG coalesced blend, bit-exact.

// 1 TG computes all 64 ranks (8 ranks/SG) x 2 rows: 8x less normalized DRAM traffic, 0 B TG, exact simd_sum order.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_zeta_wide(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down0 [[buffer(1)]],
    const device bfloat* down1 [[buffer(2)]], const device bfloat* down2 [[buffer(3)]],
    device bfloat* zeta [[buffer(4)]], constant InkLoopArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tg.y * 2u, role = tg.z;
  if (row0 >= a.rows || role >= a.roles) return;
  const bool has1 = (row0 + 1u) < a.rows;
  const uint r0 = sg * 8u;
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  const device bfloat* x0 = normalized + size_t(role) * a.scratch_stride + size_t(row0) * (2u * INKLING_LOOP_H);
  const device bfloat* x1 = has1 ? (x0 + 2u * INKLING_LOOP_H) : x0;
  zeta += size_t(role) * a.scratch_stride;
  float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
    const float4 a0 = float4(*(const device bfloat4*)(x0 + i));
    const float4 a1 = float4(*(const device bfloat4*)(x0 + i + 4u));
    const float4 b0 = has1 ? float4(*(const device bfloat4*)(x1 + i)) : float4(0.0f);
    const float4 b1 = has1 ? float4(*(const device bfloat4*)(x1 + i + 4u)) : float4(0.0f);
    for (uint k = 0u; k < 8u; ++k) {
      const device bfloat* w = down + size_t(r0 + k) * (2u * INKLING_LOOP_H) + i;
      const float4 w0 = float4(*(const device bfloat4*)w);
      const float4 w1 = float4(*(const device bfloat4*)(w + 4u));
      acc0[k] += dot(w0, a0) + dot(w1, a1);
      if (has1) acc1[k] += dot(w0, b0) + dot(w1, b1);
    }
  }
  for (uint k = 0u; k < 8u; ++k) {
    const float s0 = simd_sum(acc0[k]);
    if (lane == 0u) zeta[row0 * INKLING_LOOP_RANK + r0 + k] = bfloat(s0);
    if (has1) {
      const float s1 = simd_sum(acc1[k]);
      if (lane == 0u) zeta[(row0 + 1u) * INKLING_LOOP_RANK + r0 + k] = bfloat(s1);
    }
  }
}

// 16x16 tiled blend with 6 KB TG coalesced staging of zeta, forget and gain: exact r=0..63 FP32 order and 4-step blend.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_loop_blend_wide(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]],
    const device bfloat* forget1 [[buffer(8)]], const device bfloat* forget2 [[buffer(9)]],
    const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], device float* out0 [[buffer(13)]],
    device float* out1 [[buffer(14)]], device float* out2 [[buffer(15)]],
    constant InkLoopArgs& a [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint d0 = tg.x * 16u, row0 = tg.y * 16u, role = tg.z;
  if (d0 >= INKLING_LOOP_H || row0 >= a.rows || role >= a.roles) return;
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
  zeta += size_t(role) * a.scratch_stride;
  threadgroup bfloat sz[16][INKLING_LOOP_RANK];
  threadgroup bfloat sf[16][INKLING_LOOP_RANK];
  threadgroup bfloat sg_w[16][INKLING_LOOP_RANK];
  const uint lr = t >> 3;
  const uint lc = (t & 7u) * 8u;
  const uint g_row = row0 + lr;
  const uint g_d = d0 + lr;
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  *(threadgroup bfloat4*)(&sz[lr][lc]) = g_row < a.rows ? *(const device bfloat4*)(zeta + size_t(g_row) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sz[lr][lc + 4u]) = g_row < a.rows ? *(const device bfloat4*)(zeta + size_t(g_row) * INKLING_LOOP_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sf[lr][lc]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(forget + size_t(g_d) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sf[lr][lc + 4u]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(forget + size_t(g_d) * INKLING_LOOP_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sg_w[lr][lc]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(gain + size_t(g_d) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sg_w[lr][lc + 4u]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(gain + size_t(g_d) * INKLING_LOOP_RANK + lc + 4u) : z4;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dl = t & 15u;
  const uint d = d0 + dl;
  if (d >= INKLING_LOOP_H) return;
  const uint rl_base = (t >> 4) * 2u;
  for (uint rr = 0u; rr < 2u; ++rr) {
    const uint rl = rl_base + rr;
    const uint row = row0 + rl;
    if (row >= a.rows) continue;
    float fdot = 0.0f, gdot = 0.0f;
    for (uint r = 0u; r < INKLING_LOOP_RANK; ++r) {
      const float z = float(sz[rl][r]);
      fdot += float(sf[dl][r]) * z;
      gdot += float(sg_w[dl][r]) * z;
    }
    const float f = precise::tanh(fdot);
    const float g = precise::tanh(gdot);
    const float keep = 1.0f - f;
    const float left = keep * h[size_t(row) * INKLING_LOOP_H + d];
    const float right = g * m[size_t(row) * a.stride + d];
    out[size_t(row) * INKLING_LOOP_H + d] = left + right;
  }
}
