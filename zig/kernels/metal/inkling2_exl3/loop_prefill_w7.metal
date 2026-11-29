//! Wave 7 loop controller kernels (TF_INK_PREFILL_LOOP_W7): 16-row 0-TG zeta + bank-conflict-free 6.4KB blend (0-ULP).

// 16 rows x 16 ranks per TG (2 ranks/SG, 0 B TG, 8x less down weight traffic, exact simd_sum order).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_zeta_wide16(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down0 [[buffer(1)]],
    const device bfloat* down1 [[buffer(2)]], const device bfloat* down2 [[buffer(3)]],
    device bfloat* zeta [[buffer(4)]], constant InkLoopArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = tg.x * 16u + sg * 2u;
  const uint row0 = tg.y * 16u, role = tg.z;
  if (r0 >= INKLING_LOOP_RANK || row0 >= a.rows || role >= a.roles) return;
  const uint nr = min(16u, a.rows - row0);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  const device bfloat* xb = normalized + size_t(role) * a.scratch_stride + size_t(row0) * (2u * INKLING_LOOP_H);
  const device bfloat* wa = down + size_t(r0) * (2u * INKLING_LOOP_H);
  const device bfloat* wb = wa + (2u * INKLING_LOOP_H);
  zeta += size_t(role) * a.scratch_stride;
  float acc0[16], acc1[16];
  for (uint r = 0u; r < 16u; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  if (nr == 16u) {
    for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
      const float4 wa0 = float4(*(const device bfloat4*)(wa + i));
      const float4 wa1 = float4(*(const device bfloat4*)(wa + i + 4u));
      const float4 wb0 = float4(*(const device bfloat4*)(wb + i));
      const float4 wb1 = float4(*(const device bfloat4*)(wb + i + 4u));
      for (uint r = 0u; r < 16u; ++r) {
        const device bfloat* xr = xb + size_t(r) * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*(const device bfloat4*)xr);
        const float4 v1 = float4(*(const device bfloat4*)(xr + 4u));
        acc0[r] += dot(wa0, v0) + dot(wa1, v1);
        acc1[r] += dot(wb0, v0) + dot(wb1, v1);
      }
    }
  } else {
    for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
      const float4 wa0 = float4(*(const device bfloat4*)(wa + i));
      const float4 wa1 = float4(*(const device bfloat4*)(wa + i + 4u));
      const float4 wb0 = float4(*(const device bfloat4*)(wb + i));
      const float4 wb1 = float4(*(const device bfloat4*)(wb + i + 4u));
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat* xr = xb + size_t(r) * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*(const device bfloat4*)xr);
        const float4 v1 = float4(*(const device bfloat4*)(xr + 4u));
        acc0[r] += dot(wa0, v0) + dot(wa1, v1);
        acc1[r] += dot(wb0, v0) + dot(wb1, v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = simd_sum(acc1[r]);
    if (lane == 0u) {
      zeta[(row0 + r) * INKLING_LOOP_RANK + r0] = bfloat(s0);
      zeta[(row0 + r) * INKLING_LOOP_RANK + r0 + 1u] = bfloat(s1);
    }
  }
}

// Bank-conflict-free 16x16 tiled blend (6.375 KB TG, stride 68, bfloat4 TG loads, 2-row weight reuse, 0-ULP).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_loop_blend_w7(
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
  threadgroup bfloat sz[16][68];
  threadgroup bfloat sf[16][68];
  threadgroup bfloat sg_w[16][68];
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
  const uint rl0 = (t >> 4) * 2u;
  const uint r_a = row0 + rl0;
  const uint r_b = r_a + 1u;
  if (r_a >= a.rows) return;
  const bool has_b = r_b < a.rows;
  float fdot0 = 0.0f, gdot0 = 0.0f, fdot1 = 0.0f, gdot1 = 0.0f;
  for (uint r = 0u; r < INKLING_LOOP_RANK; r += 4u) {
    const float4 fv = float4(*(threadgroup bfloat4*)(&sf[dl][r]));
    const float4 gv = float4(*(threadgroup bfloat4*)(&sg_w[dl][r]));
    const float4 za = float4(*(threadgroup bfloat4*)(&sz[rl0][r]));
    fdot0 += fv.x * za.x; fdot0 += fv.y * za.y; fdot0 += fv.z * za.z; fdot0 += fv.w * za.w;
    gdot0 += gv.x * za.x; gdot0 += gv.y * za.y; gdot0 += gv.z * za.z; gdot0 += gv.w * za.w;
    if (has_b) {
      const float4 zb = float4(*(threadgroup bfloat4*)(&sz[rl0 + 1u][r]));
      fdot1 += fv.x * zb.x; fdot1 += fv.y * zb.y; fdot1 += fv.z * zb.z; fdot1 += fv.w * zb.w;
      gdot1 += gv.x * zb.x; gdot1 += gv.y * zb.y; gdot1 += gv.z * zb.z; gdot1 += gv.w * zb.w;
    }
  }
  {
    const float f = precise::tanh(fdot0);
    const float g = precise::tanh(gdot0);
    const float keep = 1.0f - f;
    out[size_t(r_a) * INKLING_LOOP_H + d] = keep * h[size_t(r_a) * INKLING_LOOP_H + d] + g * m[size_t(r_a) * a.stride + d];
  }
  if (has_b) {
    const float f = precise::tanh(fdot1);
    const float g = precise::tanh(gdot1);
    const float keep = 1.0f - f;
    out[size_t(r_b) * INKLING_LOOP_H + d] = keep * h[size_t(r_b) * INKLING_LOOP_H + d] + g * m[size_t(r_b) * a.stride + d];
  }
}
