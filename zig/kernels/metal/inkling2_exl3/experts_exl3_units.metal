// EXL3 trellis experts on the tensor units, after nax.h, units.metal and exl3_projection.metal.

#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Exl3UnitsArgs { uint k, n, cap, experts; };
inline uint exl3_x_row(uint pair, uint x_div) {
  return (x_div <= 1u) ? pair : ((x_div == 8u) ? (pair >> 3) : (pair / x_div));
}
struct Exl3CompactArgs { uint experts, gu_tiles, down_tiles; };

// units_meta u32 layout shared with experts_exl3.zig: gu args at 0, active[] at 4, down args at 136.
#define EXL3_ACTIVE_WORDS 4u
#define EXL3_DOWN_ARG 136u
#define EXL3_GU2_ARG 140u

// (lo | hi) += a (b0 | b1)^T with half operands — EXL3's rotated x and fp16 LUT weights are both half.
inline void exl3_units_mma(thread tfp::frag<float>& lo, thread tfp::frag<float>& hi,
                           thread const tfp::frag<half>& a,
                           thread const tfp::frag<half>& b0, thread const tfp::frag<half>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

// Columns c .. c + 3 of two half rows of the rotated X plane (zeros for a dead member) as a left fragment's eight
inline tfp::frag<half> exl3_units_xh(device const half* x0, device const half* x1, bool live0, bool live1, uint c) {
  const half4 z = half4(half(0.0));
  return tfp::frag<half>(live0 ? *(device const half4*)(x0 + c) : z,
                         live1 ? *(device const half4*)(x1 + c) : z);
}

// The lane's eight (k-local, n-local) positions inside one 16x16 trellis tile as mapped_state_u32 window maps
inline void exl3_units_maps(uint halves, ushort lane, thread uint* maps) {
  const short2 home = tfp::frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint ring = 128u * halves;
  TF_UNROLL
  for (uint e = 0u; e < 8u; ++e) {
    const uint nl = hy + ((e >> 2) << 3);
    const uint kl = hx + (e & 3u);
    const uint lp = 4u * (nl & 7u) + ((kl & 7u) >> 1);
    const uint jj = 4u * (nl >> 3) + 2u * (kl >> 3) + (kl & 1u);
    const uint p = lp * 8u + jj;
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start / 32u, off = start % 32u;
    const uint next = wi + 1u == 4u * halves ? 0u : wi + 1u;
    maps[e] = wi | (off << 6) | (next << 11);
  }
}

#ifdef TF_INK_UNITS_CODEBOOK
// tf_exl3_value's arithmetic for the one codebook every expert shares: no LUT gather.
inline half exl3_lutv(device const half* lut, uint cb, uint s) {
  (void)lut; (void)cb;
#if TF_INK_UNITS_CODEBOOK == 2u
  const uint x = s * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
#else
  uint x = s * (TF_INK_UNITS_CODEBOOK == 1u ? 0xCBAC1FEDu : 89226354u);
  if (TF_INK_UNITS_CODEBOOK == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
#endif
}
#else
inline half exl3_lutv(device const half* lut, uint cb, uint s) { return lut[cb + s]; }
#endif

// One k-step's right operand: the lane's 16 weights from two adjacent n-tiles through the fp16 LUT.
inline void exl3_units_decode(uint cb, device const half* lut,
                              device const uint* t0, device const uint* t1,
                              thread const uint* maps,
                              thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  TF_UNROLL
  for (uint e = 0u; e < 8u; ++e) {
    w[e]    = exl3_lutv(lut, cb, uint(tf_exl3_mapped_state_u32(t0, maps[e])));
    w[8u + e] = exl3_lutv(lut, cb, uint(tf_exl3_mapped_state_u32(t1, maps[e])));
  }
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}

// halves == 4 fast path: every lane's eight windows span exactly three consecutive tile words {s, s+1, s+2} (mod 16).
inline void exl3_units_decode4(uint cb, device const half* lut,
                               device const uint* t0, device const uint* t1,
                               thread const uint* maps,
                               thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  const uint s = maps[0] & 63u;
  const uint s1 = (s + 1u) & 15u, s2 = (s + 2u) & 15u;
  const ulong p0 = (ulong(t0[s]) << 32) | ulong(t0[s1]);
  const ulong p1 = (ulong(t0[s1]) << 32) | ulong(t0[s2]);
  const ulong q0 = (ulong(t1[s]) << 32) | ulong(t1[s1]);
  const ulong q1 = (ulong(t1[s1]) << 32) | ulong(t1[s2]);
  TF_UNROLL
  for (uint e = 0u; e < 8u; ++e) {
    const uint m = maps[e];
    const uint sh = 48u - ((m >> 6) & 31u);
    const bool sel = (m & 63u) != s;
    w[e]      = exl3_lutv(lut, cb, uint(ushort((sel ? p1 : p0) >> sh)));
    w[8u + e] = exl3_lutv(lut, cb, uint(ushort((sel ? q1 : q0) >> sh)));
  }
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}

#if TF_INK_K2_FAST
// halves == 4 fast decode (compiled only with -DTF_INK_K2_FAST).
inline void exl3_units_decode4_fast(uint cb, device const half* lut,
                                    device const uint* t0, device const uint* t1,
                                    thread const uint* maps,
                                    thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  const uint m0 = maps[0];
  const uint s = m0 & 63u, s1 = (s + 1u) & 15u;
  const uint sl = ((m0 >> 6) & 31u) - 18u;
#if TF_INK_EXL3_SHIFT32
  const uint a0 = t0[s], a1 = t0[s1], c0 = t1[s], c1 = t1[s1];
  const uint sr = 4u - sl;
  const uint ph = ((a0 << 16u) | (a1 >> 16u)) >> sr, pl = a1 >> sr;
  const uint qh = ((c0 << 16u) | (c1 >> 16u)) >> sr, ql = c1 >> sr;
  w[0] = exl3_lutv(lut, cb, uint(ushort(ph >> 10u)));
  w[8] = exl3_lutv(lut, cb, uint(ushort(qh >> 10u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(ph >> 8u)));
  w[9] = exl3_lutv(lut, cb, uint(ushort(qh >> 8u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(pl >> 10u)));
  w[10] = exl3_lutv(lut, cb, uint(ushort(ql >> 10u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(pl >> 8u)));
  w[11] = exl3_lutv(lut, cb, uint(ushort(ql >> 8u)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(ph >> 2u)));
  w[12] = exl3_lutv(lut, cb, uint(ushort(qh >> 2u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(ph)));
  w[13] = exl3_lutv(lut, cb, uint(ushort(qh)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(pl >> 2u)));
  w[14] = exl3_lutv(lut, cb, uint(ushort(ql >> 2u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(pl)));
  w[15] = exl3_lutv(lut, cb, uint(ushort(ql)));
#else
  const ulong p = ((ulong(t0[s]) << 32) | ulong(t0[s1])) << sl;
  const ulong q = ((ulong(t1[s]) << 32) | ulong(t1[s1])) << sl;
  w[0] = exl3_lutv(lut, cb, uint(ushort(p >> 30u)));
  w[8] = exl3_lutv(lut, cb, uint(ushort(q >> 30u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(p >> 28u)));
  w[9] = exl3_lutv(lut, cb, uint(ushort(q >> 28u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(p >> 14u)));
  w[10] = exl3_lutv(lut, cb, uint(ushort(q >> 14u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(p >> 12u)));
  w[11] = exl3_lutv(lut, cb, uint(ushort(q >> 12u)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(p >> 22u)));
  w[12] = exl3_lutv(lut, cb, uint(ushort(q >> 22u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(p >> 20u)));
  w[13] = exl3_lutv(lut, cb, uint(ushort(q >> 20u)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(p >> 6u)));
  w[14] = exl3_lutv(lut, cb, uint(ushort(q >> 6u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(p >> 4u)));
  w[15] = exl3_lutv(lut, cb, uint(ushort(q >> 4u)));
#endif
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}
#endif

#if TF_INK_K3_FAST
// halves == 6 fast path (compiled only with -DTF_INK_K3_FAST).
inline void exl3_units_decode6(uint cb, device const half* lut,
                               device const uint* t0, device const uint* t1,
                               thread const uint* maps,
                               thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  const uint s = maps[0] & 63u;
  const uint s1 = (s + 1u) % 24u, s2 = (s + 2u) % 24u, s3 = (s + 3u) % 24u;
  const ulong p0 = (ulong(t0[s]) << 32) | ulong(t0[s1]);
  const ulong p1 = (ulong(t0[s1]) << 32) | ulong(t0[s2]);
  const ulong p2 = (ulong(t0[s2]) << 32) | ulong(t0[s3]);
  const ulong q0 = (ulong(t1[s]) << 32) | ulong(t1[s1]);
  const ulong q1 = (ulong(t1[s1]) << 32) | ulong(t1[s2]);
  const ulong q2 = (ulong(t1[s2]) << 32) | ulong(t1[s3]);
  TF_UNROLL
  for (uint e = 0u; e < 8u; ++e) {
    const uint m = maps[e];
    const uint sh = 48u - ((m >> 6) & 31u);
    const uint wd = (m & 63u) + ((m & 63u) < s ? 24u : 0u) - s;
    const ulong pp = wd == 0u ? p0 : wd == 1u ? p1 : p2;
    const ulong qq = wd == 0u ? q0 : wd == 1u ? q1 : q2;
    w[e]      = exl3_lutv(lut, cb, uint(ushort(pp >> sh)));
    w[8u + e] = exl3_lutv(lut, cb, uint(ushort(qq >> sh)));
  }
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}
#endif

#if TF_INK_K6_FAST
// halves == 6 constant-shift decode (compiled only with -DTF_INK_K6_FAST, which the Store passes to the halves-6
inline void exl3_units_decode6_fast(uint cb, device const half* lut,
                                    device const uint* t0, device const uint* t1,
                                    thread const uint* maps,
                                    thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  const uint m0 = maps[0];
  const uint s = m0 & 63u, s1 = (s + 1u) % 24u, s2 = (s + 2u) % 24u;
  const uint sl = ((m0 >> 6) & 31u) - 3u;
#if TF_INK_EXL3_SHIFT32
  const uint a0 = t0[s], a1 = t0[s1], c0 = t1[s], c1 = t1[s1];
  uint pm0 = a0, pm1 = a1, qm0 = c0, qm1 = c1;
  if (sl >= 16u) {
    const uint a2 = t0[s2], c2 = t1[s2];
    pm0 = (a0 << 16u) | (a1 >> 16u); pm1 = (a1 << 16u) | (a2 >> 16u);
    qm0 = (c0 << 16u) | (c1 >> 16u); qm1 = (c1 << 16u) | (c2 >> 16u);
  }
  const uint sr6 = (sl & 7u) ? 0u : 6u;
  const uint pu0 = pm0 >> sr6, qu0 = qm0 >> sr6;
  const uint pu1 = ((pm0 << 14u) | (pm1 >> 18u)) >> sr6, qu1 = ((qm0 << 14u) | (qm1 >> 18u)) >> sr6;
  const uint pu2 = ((pm0 << 20u) | (pm1 >> 12u)) >> sr6, qu2 = ((qm0 << 20u) | (qm1 >> 12u)) >> sr6;
  const uint pu3 = pm1 >> sr6, qu3 = qm1 >> sr6;
  w[0] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 7u)));
  w[8] = exl3_lutv(lut, cb, uint(ushort(qu0 >> 7u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 4u)));
  w[9] = exl3_lutv(lut, cb, uint(ushort(qu0 >> 4u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(pu2 >> 3u)));
  w[10] = exl3_lutv(lut, cb, uint(ushort(qu2 >> 3u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(pu2)));
  w[11] = exl3_lutv(lut, cb, uint(ushort(qu2)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 9u)));
  w[12] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 9u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 6u)));
  w[13] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 6u)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(pu3 >> 3u)));
  w[14] = exl3_lutv(lut, cb, uint(ushort(qu3 >> 3u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(pu3)));
  w[15] = exl3_lutv(lut, cb, uint(ushort(qu3)));
#else
  const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
  const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
  const ulong p6 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
  const ulong q6 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
  w[0] = exl3_lutv(lut, cb, uint(ushort(p6 >> 45u)));
  w[8] = exl3_lutv(lut, cb, uint(ushort(q6 >> 45u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(p6 >> 42u)));
  w[9] = exl3_lutv(lut, cb, uint(ushort(q6 >> 42u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(p6 >> 21u)));
  w[10] = exl3_lutv(lut, cb, uint(ushort(q6 >> 21u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(p6 >> 18u)));
  w[11] = exl3_lutv(lut, cb, uint(ushort(q6 >> 18u)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(p6 >> 33u)));
  w[12] = exl3_lutv(lut, cb, uint(ushort(q6 >> 33u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(p6 >> 30u)));
  w[13] = exl3_lutv(lut, cb, uint(ushort(q6 >> 30u)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(p6 >> 9u)));
  w[14] = exl3_lutv(lut, cb, uint(ushort(q6 >> 9u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(p6 >> 6u)));
  w[15] = exl3_lutv(lut, cb, uint(ushort(q6 >> 6u)));
#endif
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}
#endif

#if TF_INK_K4_FAST
// halves == 8 fast decode (compiled only with -DTF_INK_K4_FAST, which the Store passes to the halves-8 per-format
inline void exl3_units_decode8_fast(uint cb, device const half* lut,
                                    device const uint* t0, device const uint* t1,
                                    thread const uint* maps,
                                    thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  const uint m0 = maps[0];
  const uint s = m0 & 63u, s1 = (s + 1u) & 31u, s2 = (s + 2u) & 31u;
  const uint sl = ((m0 >> 6) & 31u) - 20u;
  const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
  const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
#if TF_INK_EXL3_SHIFT32
  const uint sr = 8u - sl;
  const uint p0h = ((a0 << 16u) | (a1 >> 16u)) >> sr, p0l = a1 >> sr;
  const uint p1h = ((a1 << 16u) | (a2 >> 16u)) >> sr, p1l = a2 >> sr;
  const uint q0h = ((c0 << 16u) | (c1 >> 16u)) >> sr, q0l = c1 >> sr;
  const uint q1h = ((c1 << 16u) | (c2 >> 16u)) >> sr, q1l = c2 >> sr;
  w[0] = exl3_lutv(lut, cb, uint(ushort(p0h >> 4u)));
  w[8] = exl3_lutv(lut, cb, uint(ushort(q0h >> 4u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(p0h)));
  w[9] = exl3_lutv(lut, cb, uint(ushort(q0h)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(p1h >> 4u)));
  w[10] = exl3_lutv(lut, cb, uint(ushort(q1h >> 4u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(p1h)));
  w[11] = exl3_lutv(lut, cb, uint(ushort(q1h)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(p0l >> 4u)));
  w[12] = exl3_lutv(lut, cb, uint(ushort(q0l >> 4u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(p0l)));
  w[13] = exl3_lutv(lut, cb, uint(ushort(q0l)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(p1l >> 4u)));
  w[14] = exl3_lutv(lut, cb, uint(ushort(q1l >> 4u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(p1l)));
  w[15] = exl3_lutv(lut, cb, uint(ushort(q1l)));
#else
  const ulong p0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
  const ulong p1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
  const ulong q0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
  const ulong q1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
  w[0] = exl3_lutv(lut, cb, uint(ushort(p0 >> 28u)));
  w[8] = exl3_lutv(lut, cb, uint(ushort(q0 >> 28u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(p0 >> 24u)));
  w[9] = exl3_lutv(lut, cb, uint(ushort(q0 >> 24u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(p1 >> 28u)));
  w[10] = exl3_lutv(lut, cb, uint(ushort(q1 >> 28u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(p1 >> 24u)));
  w[11] = exl3_lutv(lut, cb, uint(ushort(q1 >> 24u)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(p0 >> 12u)));
  w[12] = exl3_lutv(lut, cb, uint(ushort(q0 >> 12u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(p0 >> 8u)));
  w[13] = exl3_lutv(lut, cb, uint(ushort(q0 >> 8u)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(p1 >> 12u)));
  w[14] = exl3_lutv(lut, cb, uint(ushort(q1 >> 12u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(p1 >> 8u)));
  w[15] = exl3_lutv(lut, cb, uint(ushort(q1 >> 8u)));
#endif
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}
#endif

#if TF_INK_UNITS_PREFETCH
// TF_INK_UNITS_PREFETCH: the K2/K4/K6 fast decodes' LUT halves on already-funnelled windows (same shifts).
inline void exl3_pf_lut4(uint cb, device const half* lut, ulong f4, ulong g4,
                         thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  w[0] = lut[cb + ushort(f4 >> 30u)];
  w[8] = lut[cb + ushort(g4 >> 30u)];
  w[1] = lut[cb + ushort(f4 >> 28u)];
  w[9] = lut[cb + ushort(g4 >> 28u)];
  w[2] = lut[cb + ushort(f4 >> 14u)];
  w[10] = lut[cb + ushort(g4 >> 14u)];
  w[3] = lut[cb + ushort(f4 >> 12u)];
  w[11] = lut[cb + ushort(g4 >> 12u)];
  w[4] = lut[cb + ushort(f4 >> 22u)];
  w[12] = lut[cb + ushort(g4 >> 22u)];
  w[5] = lut[cb + ushort(f4 >> 20u)];
  w[13] = lut[cb + ushort(g4 >> 20u)];
  w[6] = lut[cb + ushort(f4 >> 6u)];
  w[14] = lut[cb + ushort(g4 >> 6u)];
  w[7] = lut[cb + ushort(f4 >> 4u)];
  w[15] = lut[cb + ushort(g4 >> 4u)];
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}

inline void exl3_pf_lut6(uint cb, device const half* lut, ulong f6, ulong g6,
                         thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  w[0] = lut[cb + ushort(f6 >> 45u)];
  w[8] = lut[cb + ushort(g6 >> 45u)];
  w[1] = lut[cb + ushort(f6 >> 42u)];
  w[9] = lut[cb + ushort(g6 >> 42u)];
  w[2] = lut[cb + ushort(f6 >> 21u)];
  w[10] = lut[cb + ushort(g6 >> 21u)];
  w[3] = lut[cb + ushort(f6 >> 18u)];
  w[11] = lut[cb + ushort(g6 >> 18u)];
  w[4] = lut[cb + ushort(f6 >> 33u)];
  w[12] = lut[cb + ushort(g6 >> 33u)];
  w[5] = lut[cb + ushort(f6 >> 30u)];
  w[13] = lut[cb + ushort(g6 >> 30u)];
  w[6] = lut[cb + ushort(f6 >> 9u)];
  w[14] = lut[cb + ushort(g6 >> 9u)];
  w[7] = lut[cb + ushort(f6 >> 6u)];
  w[15] = lut[cb + ushort(g6 >> 6u)];
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}

inline void exl3_pf_lut8(uint cb, device const half* lut, ulong f8a, ulong f8b, ulong g8a, ulong g8b,
                         thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  half w[16];
  w[0] = lut[cb + ushort(f8a >> 28u)];
  w[8] = lut[cb + ushort(g8a >> 28u)];
  w[1] = lut[cb + ushort(f8a >> 24u)];
  w[9] = lut[cb + ushort(g8a >> 24u)];
  w[2] = lut[cb + ushort(f8b >> 28u)];
  w[10] = lut[cb + ushort(g8b >> 28u)];
  w[3] = lut[cb + ushort(f8b >> 24u)];
  w[11] = lut[cb + ushort(g8b >> 24u)];
  w[4] = lut[cb + ushort(f8a >> 12u)];
  w[12] = lut[cb + ushort(g8a >> 12u)];
  w[5] = lut[cb + ushort(f8a >> 8u)];
  w[13] = lut[cb + ushort(g8a >> 8u)];
  w[6] = lut[cb + ushort(f8b >> 12u)];
  w[14] = lut[cb + ushort(g8b >> 12u)];
  w[7] = lut[cb + ushort(f8b >> 8u)];
  w[15] = lut[cb + ushort(g8b >> 8u)];
  b0 = tfp::frag<half>(half4(w[0], w[1], w[2], w[3]), half4(w[4], w[5], w[6], w[7]));
  b1 = tfp::frag<half>(half4(w[8], w[9], w[10], w[11]), half4(w[12], w[13], w[14], w[15]));
}
#endif

#if TF_INK_EXL3_PREFILL_ONCE
// Decode two adjacent 16x16 trellis tiles into (b0, b1) through the active fast-decode path and codebook.
inline void exl3_units_decode_tile(uint cb, device const half* lut,
                                   device const uint* t0, device const uint* t1,
                                   thread const uint* maps, uint halves,
                                   thread tfp::frag<half>& b0, thread tfp::frag<half>& b1) {
  const bool fast4 = halves == 4u;
#if TF_INK_K2_FAST
  if (fast4) { exl3_units_decode4_fast(cb, lut, t0, t1, maps, b0, b1); return; }
#endif
#if TF_INK_K6_FAST
  if (halves == 6u) { exl3_units_decode6_fast(cb, lut, t0, t1, maps, b0, b1); return; }
#endif
#if TF_INK_K3_FAST
  if (halves == 6u) { exl3_units_decode6(cb, lut, t0, t1, maps, b0, b1); return; }
#endif
#if TF_INK_K4_FAST
  if (halves == 8u) { exl3_units_decode8_fast(cb, lut, t0, t1, maps, b0, b1); return; }
#endif
  if (fast4) exl3_units_decode4(cb, lut, t0, t1, maps, b0, b1);
  else exl3_units_decode(cb, lut, t0, t1, maps, b0, b1);
}
#endif

// Sum the 8 simdgroup partials in order and write up to 16 pairs' fp32 sums for the 32 weight columns in `w0 ..
