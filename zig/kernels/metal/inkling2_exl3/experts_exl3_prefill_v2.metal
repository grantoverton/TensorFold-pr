// Software-pipelined 64-column double-buffered decode-once EXL3 prefill kernel (TF_INK_EXL3_PREFILL_V2).
#if TF_INK_EXL3_PREFILL_V2

#if defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 4u)
#define EXL3_PV2_FAST 4
#elif defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 6u)
#define EXL3_PV2_FAST 6
#elif defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 8u)
#define EXL3_PV2_FAST 8
#endif

struct Exl3Pv2Raw {
  uint a0, a1, a2, c0, c1, c2;
};

inline void exl3_pv2_store_wt(threadgroup half4* wt, uint wb, thread const half (&w)[16]) {
  wt[wb] = half4(w[0], w[1], w[2], w[3]);
  wt[wb + 32u] = half4(w[4], w[5], w[6], w[7]);
  wt[wb + 64u] = half4(w[8], w[9], w[10], w[11]);
  wt[wb + 96u] = half4(w[12], w[13], w[14], w[15]);
}

// Pure-32-bit funnel decode for halves=4 on already-loaded words (bit-identical to tf_exl3_mapped_state_u32).
inline void exl3_pv2_decode4(uint cb, device const half* lut, Exl3Pv2Raw r, uint sr,
                             threadgroup half4* wt, uint wb) {
  half w[16];
  const uint ph = ((r.a0 << 16u) | (r.a1 >> 16u)) >> sr, pl = r.a1 >> sr;
  const uint qh = ((r.c0 << 16u) | (r.c1 >> 16u)) >> sr, ql = r.c1 >> sr;
  w[0] = exl3_lutv(lut, cb, uint(ushort(ph >> 10u))); w[8] = exl3_lutv(lut, cb, uint(ushort(qh >> 10u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(ph >> 8u)));  w[9] = exl3_lutv(lut, cb, uint(ushort(qh >> 8u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(pl >> 10u))); w[10] = exl3_lutv(lut, cb, uint(ushort(ql >> 10u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(pl >> 8u)));  w[11] = exl3_lutv(lut, cb, uint(ushort(ql >> 8u)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(ph >> 2u)));  w[12] = exl3_lutv(lut, cb, uint(ushort(qh >> 2u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(ph)));        w[13] = exl3_lutv(lut, cb, uint(ushort(qh)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(pl >> 2u)));  w[14] = exl3_lutv(lut, cb, uint(ushort(ql >> 2u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(pl)));        w[15] = exl3_lutv(lut, cb, uint(ushort(ql)));
  exl3_pv2_store_wt(wt, wb, w);
}

// Pure-32-bit funnel decode for halves=6 on already-loaded words (bit-identical to tf_exl3_mapped_state_u32).
inline void exl3_pv2_decode6(uint cb, device const half* lut, Exl3Pv2Raw r, bool b16, uint sr6,
                             threadgroup half4* wt, uint wb) {
  half w[16];
  uint pm0 = r.a0, pm1 = r.a1, qm0 = r.c0, qm1 = r.c1;
  if (b16) {
    pm0 = (r.a0 << 16u) | (r.a1 >> 16u); pm1 = (r.a1 << 16u) | (r.a2 >> 16u);
    qm0 = (r.c0 << 16u) | (r.c1 >> 16u); qm1 = (r.c1 << 16u) | (r.c2 >> 16u);
  }
  const uint pu0 = pm0 >> sr6, qu0 = qm0 >> sr6;
  const uint pu1 = ((pm0 << 14u) | (pm1 >> 18u)) >> sr6, qu1 = ((qm0 << 14u) | (qm1 >> 18u)) >> sr6;
  const uint pu2 = ((pm0 << 20u) | (pm1 >> 12u)) >> sr6, qu2 = ((qm0 << 20u) | (qm1 >> 12u)) >> sr6;
  const uint pu3 = pm1 >> sr6, qu3 = qm1 >> sr6;
  w[0] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 7u))); w[8] = exl3_lutv(lut, cb, uint(ushort(qu0 >> 7u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(pu0 >> 4u))); w[9] = exl3_lutv(lut, cb, uint(ushort(qu0 >> 4u)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(pu2 >> 3u))); w[10] = exl3_lutv(lut, cb, uint(ushort(qu2 >> 3u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(pu2)));       w[11] = exl3_lutv(lut, cb, uint(ushort(qu2)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 9u))); w[12] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 9u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(pu1 >> 6u))); w[13] = exl3_lutv(lut, cb, uint(ushort(qu1 >> 6u)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(pu3 >> 3u))); w[14] = exl3_lutv(lut, cb, uint(ushort(qu3 >> 3u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(pu3)));       w[15] = exl3_lutv(lut, cb, uint(ushort(qu3)));
  exl3_pv2_store_wt(wt, wb, w);
}

// Pure-32-bit funnel decode for halves=8 on already-loaded words (bit-identical to tf_exl3_mapped_state_u32).
inline void exl3_pv2_decode8(uint cb, device const half* lut, Exl3Pv2Raw r, uint sr,
                             threadgroup half4* wt, uint wb) {
  half w[16];
  const uint p0h = ((r.a0 << 16u) | (r.a1 >> 16u)) >> sr, p0l = r.a1 >> sr;
  const uint p1h = ((r.a1 << 16u) | (r.a2 >> 16u)) >> sr, p1l = r.a2 >> sr;
  const uint q0h = ((r.c0 << 16u) | (r.c1 >> 16u)) >> sr, q0l = r.c1 >> sr;
  const uint q1h = ((r.c1 << 16u) | (r.c2 >> 16u)) >> sr, q1l = r.c2 >> sr;
  w[0] = exl3_lutv(lut, cb, uint(ushort(p0h >> 4u))); w[8] = exl3_lutv(lut, cb, uint(ushort(q0h >> 4u)));
  w[1] = exl3_lutv(lut, cb, uint(ushort(p0h)));       w[9] = exl3_lutv(lut, cb, uint(ushort(q0h)));
  w[2] = exl3_lutv(lut, cb, uint(ushort(p1h >> 4u))); w[10] = exl3_lutv(lut, cb, uint(ushort(q1h >> 4u)));
  w[3] = exl3_lutv(lut, cb, uint(ushort(p1h)));       w[11] = exl3_lutv(lut, cb, uint(ushort(q1h)));
  w[4] = exl3_lutv(lut, cb, uint(ushort(p0l >> 4u))); w[12] = exl3_lutv(lut, cb, uint(ushort(q0l >> 4u)));
  w[5] = exl3_lutv(lut, cb, uint(ushort(p0l)));       w[13] = exl3_lutv(lut, cb, uint(ushort(q0l)));
  w[6] = exl3_lutv(lut, cb, uint(ushort(p1l >> 4u))); w[14] = exl3_lutv(lut, cb, uint(ushort(q1l >> 4u)));
  w[7] = exl3_lutv(lut, cb, uint(ushort(p1l)));       w[15] = exl3_lutv(lut, cb, uint(ushort(q1l)));
  exl3_pv2_store_wt(wt, wb, w);
}

// 4M x 2N simdgroup layout over 64 weight columns and up to 128 pairs per decode pass, exact 8-slice fold.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_prefill_v2(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup half4 wt[2048];
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint expert = active[tg.y];
  if (expert >= experts_n) return;
  const uint w0 = 64u * tg.x;
  const uint count = counts[expert];
  if (count == 0u || w0 >= a.n) return;
  const uint K = a.k;
  const uint steps = K / 128u;
  const uint nblk = 8u * steps;
  const uint sg_m = sg & 3u, sg_n = sg >> 2;
  const uint w_half = w0 + 32u * sg_n;
  const uint tn_half = w_half / 16u;
  device const TfExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const ulong step4 = 4ul * ks;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook * 65536u;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const ulong mbase = ulong(expert) * a.cap;
  device const uchar* base0 = d->trellis + ulong(sg_m) * ks + ulong(tn_half) * ns;
  device const uchar* base1 = base0 + ns;
#if defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 4)
  const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
  const uint s1 = (s + 1u) & 15u;
  const uint sr = (lane & 8u) ? 0u : 4u;
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 6)
  const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s1 = s == 23u ? 0u : s + 1u;
  const uint s2 = s1 == 23u ? 0u : s1 + 1u;
  const bool b16 = (lane & 1u) == 0u;
  const uint sr6 = (lane & 8u) ? 0u : 6u;
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 8)
  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sr = (lane & 8u) ? 0u : 8u;
#else
#ifdef TF_INK_UNITS_HALVES
  const uint h_pv2 = TF_INK_UNITS_HALVES;
#else
  const uint h_pv2 = d->halves;
#endif
  const uint s4 = (2u * hy + (lane & 1u) + 15u) & 15u, s4_1 = (s4 + 1u) & 15u;
  const uint sr4 = (lane & 8u) ? 0u : 4u;
  const uint s6 = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s6_1 = s6 == 23u ? 0u : s6 + 1u, s6_2 = s6_1 == 23u ? 0u : s6_1 + 1u;
  const bool b16 = (lane & 1u) == 0u;
  const uint sr6 = (lane & 8u) ? 0u : 6u;
  const uint s8 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s8_1 = (s8 + 1u) & 31u, s8_2 = (s8 + 2u) & 31u;
  const uint sr8 = (lane & 8u) ? 0u : 8u;
  uint maps[8];
  if (h_pv2 != 4u && h_pv2 != 6u && h_pv2 != 8u) exl3_units_maps(h_pv2, ushort(lane), &maps[0]);
#endif
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  const half4 z = half4(half(0.0));
  const uint wt_dec_base = ((sg_n * 4u + sg_m) * 4u) * 32u + lane;
  const uint wt_rd_base = (sg_n * 4u * 4u) * 32u + lane;
  for (uint g0 = 0u; g0 < count; g0 += 128u) {
    const uint band0 = g0 + 16u * sg_m;
    const uint band1 = g0 + 64u + 16u * sg_m;
    const bool mine0 = band0 < count;
    const bool mine1 = band1 < count;
    const uint m0 = band0 + hy, m1 = band0 + hy + 8u;
    const uint m2 = band1 + hy, m3 = band1 + hy + 8u;
    const bool live0 = m0 < count, live1 = m1 < count;
    const bool live2 = m2 < count, live3 = m3 < count;
    const uint p0 = live0 ? members[mbase + m0] : 0u;
    const uint p1 = live1 ? members[mbase + m1] : 0u;
    const uint p2 = live2 ? members[mbase + m2] : 0u;
    const uint p3 = live3 ? members[mbase + m3] : 0u;
    device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx;
    device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + hx;
    device const half* x2 = X + ulong(exl3_x_row(p2, x_div)) * K + hx;
    device const half* x3 = X + ulong(exl3_x_row(p3, x_div)) * K + hx;
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                               metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                               metal::remove_addrspace_t<decltype(right)>, float>();
    float tot0[16], tot1[16];
    TF_UNROLL
    for (short e = 0; e < 16; ++e) {
      acc0[e] = 0.0f;
      acc1[e] = 0.0f;
      tot0[e] = 0.0f;
      tot1[e] = 0.0f;
    }
    device const uchar* r0 = base0;
    device const uchar* r1 = base1;
    {
      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
      r0 += step4;
      r1 += step4;
#if defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 4)
      const Exl3Pv2Raw raw0 = { t0[s], t0[s1], 0u, t1[s], t1[s1], 0u };
      exl3_pv2_decode4(cb, lut, raw0, sr, wt, wt_dec_base);
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 6)
      const Exl3Pv2Raw raw0 = { t0[s], t0[s1], b16 ? t0[s2] : 0u, t1[s], t1[s1], b16 ? t1[s2] : 0u };
      exl3_pv2_decode6(cb, lut, raw0, b16, sr6, wt, wt_dec_base);
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 8)
      const Exl3Pv2Raw raw0 = { t0[s], t0[s1], t0[s2], t1[s], t1[s1], t1[s2] };
      exl3_pv2_decode8(cb, lut, raw0, sr, wt, wt_dec_base);
#else
      if (h_pv2 == 4u) {
        const Exl3Pv2Raw raw0 = { t0[s4], t0[s4_1], 0u, t1[s4], t1[s4_1], 0u };
        exl3_pv2_decode4(cb, lut, raw0, sr4, wt, wt_dec_base);
      } else if (h_pv2 == 6u) {
        const Exl3Pv2Raw raw0 = { t0[s6], t0[s6_1], b16 ? t0[s6_2] : 0u, t1[s6], t1[s6_1], b16 ? t1[s6_2] : 0u };
        exl3_pv2_decode6(cb, lut, raw0, b16, sr6, wt, wt_dec_base);
      } else if (h_pv2 == 8u) {
        const Exl3Pv2Raw raw0 = { t0[s8], t0[s8_1], t0[s8_2], t1[s8], t1[s8_1], t1[s8_2] };
        exl3_pv2_decode8(cb, lut, raw0, sr8, wt, wt_dec_base);
      } else {
        tfp::frag<half> fb0, fb1;
        exl3_units_decode(cb, lut, t0, t1, &maps[0], fb0, fb1);
        wt[wt_dec_base] = half4(fb0[0], fb0[1], fb0[2], fb0[3]);
        wt[wt_dec_base + 32u] = half4(fb0[4], fb0[5], fb0[6], fb0[7]);
        wt[wt_dec_base + 64u] = half4(fb1[0], fb1[1], fb1[2], fb1[3]);
        wt[wt_dec_base + 96u] = half4(fb1[4], fb1[5], fb1[6], fb1[7]);
      }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slice_end = steps;
    bool first_slice = true;
    for (uint c0 = 0u; c0 < nblk; c0 += 4u) {
      const uint cur = (c0 >> 2) & 1u;
      const uint nxt = cur ^ 1u;
      const bool has_next = (c0 + 4u) < nblk;
      Exl3Pv2Raw raw_next = { 0u, 0u, 0u, 0u, 0u, 0u };
      device const uint* t0_next = nullptr;
      device const uint* t1_next = nullptr;
      if (has_next) {
        t0_next = reinterpret_cast<const device uint*>(r0);
        t1_next = reinterpret_cast<const device uint*>(r1);
        r0 += step4;
        r1 += step4;
#if defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 4)
        raw_next.a0 = t0_next[s]; raw_next.a1 = t0_next[s1];
        raw_next.c0 = t1_next[s]; raw_next.c1 = t1_next[s1];
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 6)
        raw_next.a0 = t0_next[s]; raw_next.a1 = t0_next[s1];
        raw_next.c0 = t1_next[s]; raw_next.c1 = t1_next[s1];
        if (b16) { raw_next.a2 = t0_next[s2]; raw_next.c2 = t1_next[s2]; }
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 8)
        raw_next.a0 = t0_next[s]; raw_next.a1 = t0_next[s1]; raw_next.a2 = t0_next[s2];
        raw_next.c0 = t1_next[s]; raw_next.c1 = t1_next[s1]; raw_next.c2 = t1_next[s2];
#else
        if (h_pv2 == 4u) {
          raw_next.a0 = t0_next[s4]; raw_next.a1 = t0_next[s4_1];
          raw_next.c0 = t1_next[s4]; raw_next.c1 = t1_next[s4_1];
        } else if (h_pv2 == 6u) {
          raw_next.a0 = t0_next[s6]; raw_next.a1 = t0_next[s6_1];
          raw_next.c0 = t1_next[s6]; raw_next.c1 = t1_next[s6_1];
          if (b16) { raw_next.a2 = t0_next[s6_2]; raw_next.c2 = t1_next[s6_2]; }
        } else if (h_pv2 == 8u) {
          raw_next.a0 = t0_next[s8]; raw_next.a1 = t0_next[s8_1]; raw_next.a2 = t0_next[s8_2];
          raw_next.c0 = t1_next[s8]; raw_next.c1 = t1_next[s8_1]; raw_next.c2 = t1_next[s8_2];
        }
#endif
      }
      if (mine0) {
        const uint buf_base = cur * 1024u + wt_rd_base;
        const bool no_fold = (c0 + 4u) < slice_end;
        TF_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint wb = buf_base + i * 128u;
          const half4 v0 = wt[wb], v1 = wt[wb + 32u], v2 = wt[wb + 64u], v3 = wt[wb + 96u];
          right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
          right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
          right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
          right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
          const half4 lx0 = live0 ? *(device const half4*)x0 : z;
          const half4 lx1 = live1 ? *(device const half4*)x1 : z;
          x0 += 16u;
          x1 += 16u;
          left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
          left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
          op.run(left, right, acc0);
          if (mine1) {
            const half4 lx2 = live2 ? *(device const half4*)x2 : z;
            const half4 lx3 = live3 ? *(device const half4*)x3 : z;
            x2 += 16u;
            x3 += 16u;
            left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
            left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
            op.run(left, right, acc1);
          }
          if (!no_fold && (c0 + i + 1u == slice_end)) {
            if (first_slice) {
              TF_UNROLL
              for (short e = 0; e < 16; ++e) { tot0[e] = acc0[e]; acc0[e] = 0.0f; }
              if (mine1) {
                TF_UNROLL
                for (short e = 0; e < 16; ++e) { tot1[e] = acc1[e]; acc1[e] = 0.0f; }
              }
              first_slice = false;
            } else {
              TF_UNROLL
              for (short e = 0; e < 16; ++e) { tot0[e] += acc0[e]; acc0[e] = 0.0f; }
              if (mine1) {
                TF_UNROLL
                for (short e = 0; e < 16; ++e) { tot1[e] += acc1[e]; acc1[e] = 0.0f; }
              }
            }
            slice_end += steps;
          }
        }
      }
      if (has_next) {
        const uint wb_nxt = nxt * 1024u + wt_dec_base;
#if defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 4)
        exl3_pv2_decode4(cb, lut, raw_next, sr, wt, wb_nxt);
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 6)
        exl3_pv2_decode6(cb, lut, raw_next, b16, sr6, wt, wb_nxt);
#elif defined(EXL3_PV2_FAST) && (EXL3_PV2_FAST == 8)
        exl3_pv2_decode8(cb, lut, raw_next, sr, wt, wb_nxt);
#else
        if (h_pv2 == 4u) exl3_pv2_decode4(cb, lut, raw_next, sr4, wt, wb_nxt);
        else if (h_pv2 == 6u) exl3_pv2_decode6(cb, lut, raw_next, b16, sr6, wt, wb_nxt);
        else if (h_pv2 == 8u) exl3_pv2_decode8(cb, lut, raw_next, sr8, wt, wb_nxt);
        else {
          tfp::frag<half> fb0, fb1;
          exl3_units_decode(cb, lut, t0_next, t1_next, &maps[0], fb0, fb1);
          wt[wb_nxt] = half4(fb0[0], fb0[1], fb0[2], fb0[3]);
          wt[wb_nxt + 32u] = half4(fb0[4], fb0[5], fb0[6], fb0[7]);
          wt[wb_nxt + 64u] = half4(fb1[0], fb1[1], fb1[2], fb1[3]);
          wt[wb_nxt + 96u] = half4(fb1[4], fb1[5], fb1[6], fb1[7]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (live0) {
      device float* d0 = sums + ulong(p0) * a.n + w_half + hx;
      *(device float4*)d0 = float4(tot0[0], tot0[1], tot0[2], tot0[3]);
      *(device float4*)(d0 + 16u) = float4(tot0[8], tot0[9], tot0[10], tot0[11]);
    }
    if (live1) {
      device float* d1 = sums + ulong(p1) * a.n + w_half + hx;
      *(device float4*)d1 = float4(tot0[4], tot0[5], tot0[6], tot0[7]);
      *(device float4*)(d1 + 16u) = float4(tot0[12], tot0[13], tot0[14], tot0[15]);
    }
    if (live2) {
      device float* d2 = sums + ulong(p2) * a.n + w_half + hx;
      *(device float4*)d2 = float4(tot1[0], tot1[1], tot1[2], tot1[3]);
      *(device float4*)(d2 + 16u) = float4(tot1[8], tot1[9], tot1[10], tot1[11]);
    }
    if (live3) {
      device float* d3 = sums + ulong(p3) * a.n + w_half + hx;
      *(device float4*)d3 = float4(tot1[4], tot1[5], tot1[6], tot1[7]);
      *(device float4*)(d3 + 16u) = float4(tot1[12], tot1[13], tot1[14], tot1[15]);
    }
    if (g0 + 128u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#undef EXL3_PV2_FAST
#endif
