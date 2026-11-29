// Lean 16-row-band EXL3 units kernel (TF_INK_UNITS_V2): 8KB reduction, hoisted trellis/lane math, direct MMA acc.
#if TF_INK_UNITS_V2

#if defined(TF_INK_K2_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 4u)
#define EXL3_V2_STATIC_FAST 4
#elif defined(TF_INK_K6_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 6u)
#define EXL3_V2_STATIC_FAST 6
#elif defined(TF_INK_K4_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 8u)
#define EXL3_V2_STATIC_FAST 8
#endif

// Reduces eight rows (lo[0..3], hi[0..3]) in part[2048] with exact o = 0..7 FP32 add order; no trailing barrier.
inline void exl3_v2_reduce8(threadgroup float* part, uint pair, bool live, uint w0, uint hx,
                            uint sg, uint lane, device float* sums, uint n) {
#if TF_INK_PAR_REDUCE
  if (live) {
    float v = part[sg * 32u + lane];
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[ulong(pair) * n + w0 + 16u * (sg >> 2) + hx + (sg & 3u)] = v;
  }
#else
  if (sg == 0u && live) {
    for (uint side = 0u; side < 2u; ++side) {
      device float* dst = sums + ulong(pair) * n + w0 + 16u * side + hx;
      for (uint c = 0u; c < 4u; ++c) {
        const uint e = side * 4u + c;
        float v = part[e * 32u + lane];
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + e) * 32u + lane];
        dst[c] = v;
      }
    }
  }
#endif
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_units_v2(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint expert = active[tg.y];
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (count == 0u || w0 >= a.n) return;
  const uint K = a.k;
  device const TfExl3Expert* d = descriptors + expert;
  const uint steps = K / 128u;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook * 65536u;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const ulong mbase = ulong(expert) * a.cap;
  device const uchar* base0 = d->trellis + ulong(sg * steps) * ks + ulong(tn0) * ns;
  device const uchar* base1 = base0 + ns;
#if defined(EXL3_V2_STATIC_FAST) && (EXL3_V2_STATIC_FAST == 4)
  const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
  const uint s1 = (s + 1u) & 15u;
#if TF_INK_EXL3_SHIFT32
  const uint sr = (lane & 8u) ? 0u : 4u;
#else
  const uint sl = (lane & 8u) >> 1;
#endif
#elif defined(EXL3_V2_STATIC_FAST) && (EXL3_V2_STATIC_FAST == 6)
  const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s1 = s == 23u ? 0u : s + 1u;
  const uint s2 = s1 == 23u ? 0u : s1 + 1u;
#if TF_INK_EXL3_SHIFT32
  const bool b16 = (lane & 1u) == 0u;
  const uint sr6 = (lane & 8u) ? 0u : 6u;
#else
  const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
#endif
#elif defined(EXL3_V2_STATIC_FAST) && (EXL3_V2_STATIC_FAST == 8)
  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
#if TF_INK_EXL3_SHIFT32
  const uint sr = (lane & 8u) ? 0u : 8u;
#else
  const uint sl = lane & 8u;
#endif
#else
#ifdef TF_INK_UNITS_HALVES
  const uint h_v2 = TF_INK_UNITS_HALVES;
#else
  const uint h_v2 = d->halves;
#endif
  uint maps[8];
  exl3_units_maps(h_v2, ushort(lane), &maps[0]);
#endif
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  for (uint band = 0u; band < count; band += 16u) {
    const uint m0 = band + hy, m1 = band + hy + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const uint p0 = live0 ? members[mbase + m0] : 0u;
    const uint p1 = live1 ? members[mbase + m1] : 0u;
    device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx + 16u * sg * steps;
    device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + hx + 16u * sg * steps;
    device const uchar* r0 = base0;
    device const uchar* r1 = base1;
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                              metal::remove_addrspace_t<decltype(right)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    for (uint step = 0u; step < steps; ++step) {
      const half4 z = half4(half(0.0));
      const half4 lx0 = live0 ? *(device const half4*)x0 : z;
      const half4 lx1 = live1 ? *(device const half4*)x1 : z;
      x0 += 16u;
      x1 += 16u;
      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks;
      r1 += ks;
#if defined(EXL3_V2_STATIC_FAST) && (EXL3_V2_STATIC_FAST == 4)
      const uint a0 = t0[s], a1 = t0[s1];
      const uint c0 = t1[s], c1 = t1[s1];
#if TF_INK_EXL3_SHIFT32
      const uint ph = ((a0 << 16u) | (a1 >> 16u)) >> sr, pl = a1 >> sr;
      const uint qh = ((c0 << 16u) | (c1 >> 16u)) >> sr, ql = c1 >> sr;
      right[0] = exl3_lutv(lut, cb, uint(ushort(ph >> 10u))); right[8]  = exl3_lutv(lut, cb, uint(ushort(qh >> 10u)));
      right[1] = exl3_lutv(lut, cb, uint(ushort(ph >> 8u)));  right[9]  = exl3_lutv(lut, cb, uint(ushort(qh >> 8u)));
      right[2] = exl3_lutv(lut, cb, uint(ushort(pl >> 10u))); right[10] = exl3_lutv(lut, cb, uint(ushort(ql >> 10u)));
      right[3] = exl3_lutv(lut, cb, uint(ushort(pl >> 8u)));  right[11] = exl3_lutv(lut, cb, uint(ushort(ql >> 8u)));
      right[4] = exl3_lutv(lut, cb, uint(ushort(ph >> 2u)));  right[12] = exl3_lutv(lut, cb, uint(ushort(qh >> 2u)));
      right[5] = exl3_lutv(lut, cb, uint(ushort(ph)));        right[13] = exl3_lutv(lut, cb, uint(ushort(qh)));
      right[6] = exl3_lutv(lut, cb, uint(ushort(pl >> 2u)));  right[14] = exl3_lutv(lut, cb, uint(ushort(ql >> 2u)));
      right[7] = exl3_lutv(lut, cb, uint(ushort(pl)));        right[15] = exl3_lutv(lut, cb, uint(ushort(ql)));
#else
      const ulong p = ((ulong(a0) << 32) | ulong(a1)) << sl;
      const ulong q = ((ulong(c0) << 32) | ulong(c1)) << sl;
      right[0] = exl3_lutv(lut, cb, uint(ushort(p >> 30u))); right[8]  = exl3_lutv(lut, cb, uint(ushort(q >> 30u)));
      right[1] = exl3_lutv(lut, cb, uint(ushort(p >> 28u))); right[9]  = exl3_lutv(lut, cb, uint(ushort(q >> 28u)));
      right[2] = exl3_lutv(lut, cb, uint(ushort(p >> 14u))); right[10] = exl3_lutv(lut, cb, uint(ushort(q >> 14u)));
      right[3] = exl3_lutv(lut, cb, uint(ushort(p >> 12u))); right[11] = exl3_lutv(lut, cb, uint(ushort(q >> 12u)));
      right[4] = exl3_lutv(lut, cb, uint(ushort(p >> 22u))); right[12] = exl3_lutv(lut, cb, uint(ushort(q >> 22u)));
      right[5] = exl3_lutv(lut, cb, uint(ushort(p >> 20u))); right[13] = exl3_lutv(lut, cb, uint(ushort(q >> 20u)));
      right[6] = exl3_lutv(lut, cb, uint(ushort(p >> 6u)));  right[14] = exl3_lutv(lut, cb, uint(ushort(q >> 6u)));
      right[7] = exl3_lutv(lut, cb, uint(ushort(p >> 4u)));  right[15] = exl3_lutv(lut, cb, uint(ushort(q >> 4u)));
#endif
#elif defined(EXL3_V2_STATIC_FAST) && (EXL3_V2_STATIC_FAST == 6)
      const uint a0 = t0[s], a1 = t0[s1];
      const uint c0 = t1[s], c1 = t1[s1];
#if TF_INK_EXL3_SHIFT32
      uint pm0 = a0, pm1 = a1, qm0 = c0, qm1 = c1;
      if (b16) {
        const uint a2 = t0[s2], c2 = t1[s2];
        pm0 = (a0 << 16u) | (a1 >> 16u); pm1 = (a1 << 16u) | (a2 >> 16u);
        qm0 = (c0 << 16u) | (c1 >> 16u); qm1 = (c1 << 16u) | (c2 >> 16u);
      }
      const uint pu0 = pm0 >> sr6, qu0 = qm0 >> sr6;
      const uint pu1 = ((pm0 << 14u) | (pm1 >> 18u)) >> sr6, qu1 = ((qm0 << 14u) | (qm1 >> 18u)) >> sr6;
      const uint pu2 = ((pm0 << 20u) | (pm1 >> 12u)) >> sr6, qu2 = ((qm0 << 20u) | (qm1 >> 12u)) >> sr6;
      const uint pu3 = pm1 >> sr6, qu3 = qm1 >> sr6;
      right[0] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 7u))); right[8]  = exl3_lutv(lut, cb, uint(ushort(qu0 >> 7u)));
      right[1] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 4u))); right[9]  = exl3_lutv(lut, cb, uint(ushort(qu0 >> 4u)));
      right[2] = exl3_lutv(lut, cb, uint(ushort(pu2 >> 3u))); right[10] = exl3_lutv(lut, cb, uint(ushort(qu2 >> 3u)));
      right[3] = exl3_lutv(lut, cb, uint(ushort(pu2)));       right[11] = exl3_lutv(lut, cb, uint(ushort(qu2)));
      right[4] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 9u))); right[12] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 9u)));
      right[5] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 6u))); right[13] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 6u)));
      right[6] = exl3_lutv(lut, cb, uint(ushort(pu3 >> 3u))); right[14] = exl3_lutv(lut, cb, uint(ushort(qu3 >> 3u)));
      right[7] = exl3_lutv(lut, cb, uint(ushort(pu3)));       right[15] = exl3_lutv(lut, cb, uint(ushort(qu3)));
#else
      const uint a2 = t0[s2], c2 = t1[s2];
      const ulong p6 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
      const ulong q6 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
      right[0] = exl3_lutv(lut, cb, uint(ushort(p6 >> 45u))); right[8]  = exl3_lutv(lut, cb, uint(ushort(q6 >> 45u)));
      right[1] = exl3_lutv(lut, cb, uint(ushort(p6 >> 42u))); right[9]  = exl3_lutv(lut, cb, uint(ushort(q6 >> 42u)));
      right[2] = exl3_lutv(lut, cb, uint(ushort(p6 >> 21u))); right[10] = exl3_lutv(lut, cb, uint(ushort(q6 >> 21u)));
      right[3] = exl3_lutv(lut, cb, uint(ushort(p6 >> 18u))); right[11] = exl3_lutv(lut, cb, uint(ushort(q6 >> 18u)));
      right[4] = exl3_lutv(lut, cb, uint(ushort(p6 >> 33u))); right[12] = exl3_lutv(lut, cb, uint(ushort(q6 >> 33u)));
      right[5] = exl3_lutv(lut, cb, uint(ushort(p6 >> 30u))); right[13] = exl3_lutv(lut, cb, uint(ushort(q6 >> 30u)));
      right[6] = exl3_lutv(lut, cb, uint(ushort(p6 >> 9u)));  right[14] = exl3_lutv(lut, cb, uint(ushort(q6 >> 9u)));
      right[7] = exl3_lutv(lut, cb, uint(ushort(p6 >> 6u)));  right[15] = exl3_lutv(lut, cb, uint(ushort(q6 >> 6u)));
#endif
#elif defined(EXL3_V2_STATIC_FAST) && (EXL3_V2_STATIC_FAST == 8)
      const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
      const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
#if TF_INK_EXL3_SHIFT32
      const uint p0h = ((a0 << 16u) | (a1 >> 16u)) >> sr, p0l = a1 >> sr;
      const uint p1h = ((a1 << 16u) | (a2 >> 16u)) >> sr, p1l = a2 >> sr;
      const uint q0h = ((c0 << 16u) | (c1 >> 16u)) >> sr, q0l = c1 >> sr;
      const uint q1h = ((c1 << 16u) | (c2 >> 16u)) >> sr, q1l = c2 >> sr;
      right[0] = exl3_lutv(lut, cb, uint(ushort(p0h >> 4u))); right[8]  = exl3_lutv(lut, cb, uint(ushort(q0h >> 4u)));
      right[1] = exl3_lutv(lut, cb, uint(ushort(p0h)));       right[9]  = exl3_lutv(lut, cb, uint(ushort(q0h)));
      right[2] = exl3_lutv(lut, cb, uint(ushort(p1h >> 4u))); right[10] = exl3_lutv(lut, cb, uint(ushort(q1h >> 4u)));
      right[3] = exl3_lutv(lut, cb, uint(ushort(p1h)));       right[11] = exl3_lutv(lut, cb, uint(ushort(q1h)));
      right[4] = exl3_lutv(lut, cb, uint(ushort(p0l >> 4u))); right[12] = exl3_lutv(lut, cb, uint(ushort(q0l >> 4u)));
      right[5] = exl3_lutv(lut, cb, uint(ushort(p0l)));       right[13] = exl3_lutv(lut, cb, uint(ushort(q0l)));
      right[6] = exl3_lutv(lut, cb, uint(ushort(p1l >> 4u))); right[14] = exl3_lutv(lut, cb, uint(ushort(q1l >> 4u)));
      right[7] = exl3_lutv(lut, cb, uint(ushort(p1l)));       right[15] = exl3_lutv(lut, cb, uint(ushort(q1l)));
#else
      const ulong p0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
      const ulong p1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
      const ulong q0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
      const ulong q1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
      right[0] = exl3_lutv(lut, cb, uint(ushort(p0 >> 28u))); right[8]  = exl3_lutv(lut, cb, uint(ushort(q0 >> 28u)));
      right[1] = exl3_lutv(lut, cb, uint(ushort(p0 >> 24u))); right[9]  = exl3_lutv(lut, cb, uint(ushort(q0 >> 24u)));
      right[2] = exl3_lutv(lut, cb, uint(ushort(p1 >> 28u))); right[10] = exl3_lutv(lut, cb, uint(ushort(q1 >> 28u)));
      right[3] = exl3_lutv(lut, cb, uint(ushort(p1 >> 24u))); right[11] = exl3_lutv(lut, cb, uint(ushort(q1 >> 24u)));
      right[4] = exl3_lutv(lut, cb, uint(ushort(p0 >> 12u))); right[12] = exl3_lutv(lut, cb, uint(ushort(q0 >> 12u)));
      right[5] = exl3_lutv(lut, cb, uint(ushort(p0 >> 8u)));  right[13] = exl3_lutv(lut, cb, uint(ushort(q0 >> 8u)));
      right[6] = exl3_lutv(lut, cb, uint(ushort(p1 >> 12u))); right[14] = exl3_lutv(lut, cb, uint(ushort(q1 >> 12u)));
      right[7] = exl3_lutv(lut, cb, uint(ushort(p1 >> 8u)));  right[15] = exl3_lutv(lut, cb, uint(ushort(q1 >> 8u)));
#endif
#else
      tfp::frag<half> b0, b1;
#if TF_INK_K2_FAST
      if (h_v2 == 4u) exl3_units_decode4_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K6_FAST
      if (h_v2 == 6u) exl3_units_decode6_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K3_FAST
      if (h_v2 == 6u) exl3_units_decode6(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K4_FAST
      if (h_v2 == 8u) exl3_units_decode8_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
      if (h_v2 == 4u) exl3_units_decode4(cb, lut, t0, t1, &maps[0], b0, b1);
      else exl3_units_decode(cb, lut, t0, t1, &maps[0], b0, b1);
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        right[e] = b0[e];
        right[8 + e] = b1[e];
      }
#endif
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc);
    }
    if (live0) {
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[(sg * 8u + uint(e)) * 32u + lane] = acc[e];
        part[(sg * 8u + 4u + uint(e)) * 32u + lane] = acc[8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_v2_reduce8(part, p0, live0, w0, hx, sg, lane, sums, a.n);
    if (band + 8u < count) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[(sg * 8u + uint(e)) * 32u + lane] = acc[4 + e];
          part[(sg * 8u + 4u + uint(e)) * 32u + lane] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      exl3_v2_reduce8(part, p1, live1, w0, hx, sg, lane, sums, a.n);
    }
    if (band + 16u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#undef EXL3_V2_STATIC_FAST
#endif
