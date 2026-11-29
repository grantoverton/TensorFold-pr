// Fused native 128x128 OCP E4M3FN Block-FP8 NAX proj6 & wo_conv_partial (0-ULP exact, after fp8_matmul_nax.metal).

struct InkFp8Proj6Args {
  uint rows, k, kb, nq;
  uint nk, nv, nr, ng;
  uint ns, rb_q, rb_k, rb_v;
  uint rb_r, rb_g, dt_q, dt_k;
  uint dt_v, dt_r, dt_g, pad;
};

struct InkFp8ConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct InkFp8TreeSeg {
  uint row0, rows, base_pos, pad;
  uint depths[16];
  uint4 conv_taps[16];
  uchar anc_row[16][16];
};

struct InkFp8WoConvArgs {
  ulong raw_base;
  uint rows, n, k, kb;
  uint row_block, scale_dtype, n_segs, boundary;
  uint is_tree, pad;
};

inline void ink_fp8_bf16_w_frag(thread tfp::frag<bfloat>& f, const device bfloat* Wc, uint k,
                                uint r_off, uint k_off, short2 home, uint n_rem) {
  const uint r0 = r_off + uint(home.y);
  const uint r1 = r0 + 8u;
  const uint c = k_off + uint(home.x);
  const bfloat4 v0 = (r0 < n_rem) ? *reinterpret_cast<const device bfloat4*>(Wc + ulong(r0) * k + c) : bfloat4(bfloat(0.0f));
  const bfloat4 v1 = (r1 < n_rem) ? *reinterpret_cast<const device bfloat4*>(Wc + ulong(r1) * k + c) : bfloat4(bfloat(0.0f));
  f = tfp::frag<bfloat>(v0, v1);
}

// Parallel K-split 0-ULP BF16 sink matching dense_units.metal (8 K-chunks summed in strict order 0..7).
template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_sink_exact_ks(const device bfloat* Xr, const device bfloat* Wc, device bfloat* Yr,
                                  uint rows_rem, uint n_rem, uint k, uint ldy, uint ksg, uint lane,
                                  short2 home, threadgroup float* tg_part) {
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  constexpr uint SLOT_FLOATS = uint(2 * E_CNT) * 32u;
  const uint steps = k / 128u;
  if (steps == 0u) return;
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  for (uint bb = 0u; bb < BANDS; ++bb) {
    const bool band_live = (rows_rem > 0u) && (BANDS == 1u || bb < n_bands);
    const bool full_band = !ROWS8 && (16u * (bb + 1u) <= rows_rem);
    tfp::frag<float> acc_lo = tfp::frag<float>(0.0f);
    tfp::frag<float> acc_hi = tfp::frag<float>(0.0f);
    for (uint o0 = 0u; o0 < 8u; o0 += NSG) {
      const uint o = o0 + ksg;
      tfp::frag<float> plo = tfp::frag<float>(0.0f);
      tfp::frag<float> phi = tfp::frag<float>(0.0f);
      if (o < 8u && band_live) {
        for (uint b = o * steps; b < (o + 1u) * steps; ++b) {
          const uint k_off = 16u * b;
          tfp::frag<bfloat> b0, b1, fa;
          ink_fp8_bf16_w_frag(b0, Wc, k, 0u, k_off, home, n_rem);
          ink_fp8_bf16_w_frag(b1, Wc, k, 16u, k_off, home, n_rem);
          ink_fp8_x_frag<ROWS8>(fa, Xr, k, bb * 16u, k_off, home, rows_rem, full_band);
          ink2_mma(plo, phi, fa, b0, b1);
        }
        if (ksg > 0u) {
          threadgroup float* dst = tg_part + (ksg - 1u) * SLOT_FLOATS;
          TF_UNROLL
          for (short e = 0; e < E_CNT; ++e) {
            dst[uint(e) * 32u + lane] = plo[e];
            dst[uint(E_CNT + e) * 32u + lane] = phi[e];
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ksg == 0u && band_live) {
        if (o0 == 0u) {
          acc_lo = plo;
          acc_hi = phi;
        } else {
          acc_lo += plo;
          acc_hi += phi;
        }
        for (uint s = 1u; s < NSG && o0 + s < 8u; ++s) {
          const threadgroup float* sp = tg_part + (s - 1u) * SLOT_FLOATS;
          TF_UNROLL
          for (short e = 0; e < E_CNT; ++e) {
            acc_lo[e] += sp[uint(e) * 32u + lane];
            acc_hi[e] += sp[uint(E_CNT + e) * 32u + lane];
          }
        }
      }
      if (o0 + NSG < 8u || bb + 1u < BANDS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (ksg == 0u && band_live) {
      if (ROWS8) {
        const uint rr = uint(home.y);
        if (rr < rows_rem) {
          TF_UNROLL
          for (short e = 0; e < 4; ++e) {
            const uint c0 = uint(home.x) + uint(e);
            const uint c1 = c0 + 16u;
            if (c0 < n_rem) Yr[ulong(rr) * ldy + c0] = bfloat(acc_lo[e]);
            if (c1 < n_rem) Yr[ulong(rr) * ldy + c1] = bfloat(acc_hi[e]);
          }
        }
      } else {
        ink_fp8_store_one_band16(acc_lo, acc_hi, Yr, ldy, bb, rows_rem, n_rem, home);
      }
    }
  }
}

// Per-band 0-B-TG 0-ULP BF16 sink for 4-SG coop prefill pf64.
inline void ink_fp8_sink_exact_band(const device bfloat* Xr, const device bfloat* Wc, device bfloat* Yr,
                                    uint rows_rem, uint n_rem, uint k, uint ldy, uint bb, short2 home) {
  const uint steps = k / 128u;
  if (steps == 0u || bb * 16u >= rows_rem || n_rem == 0u) return;
  const bool full_band = (16u * (bb + 1u) <= rows_rem);
  tfp::frag<float> acc_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc_hi = tfp::frag<float>(0.0f);
  for (uint o = 0u; o < 8u; ++o) {
    tfp::frag<float> plo = tfp::frag<float>(0.0f);
    tfp::frag<float> phi = tfp::frag<float>(0.0f);
    for (uint b = o * steps; b < (o + 1u) * steps; ++b) {
      const uint k_off = 16u * b;
      tfp::frag<bfloat> b0, b1, fa;
      ink_fp8_bf16_w_frag(b0, Wc, k, 0u, k_off, home, n_rem);
      ink_fp8_bf16_w_frag(b1, Wc, k, 16u, k_off, home, n_rem);
      ink_fp8_x_frag<false>(fa, Xr, k, bb * 16u, k_off, home, rows_rem, full_band);
      ink2_mma(plo, phi, fa, b0, b1);
    }
    if (o == 0u) {
      acc_lo = plo;
      acc_hi = phi;
    } else {
      acc_lo += plo;
      acc_hi += phi;
    }
  }
  ink_fp8_store_one_band16(acc_lo, acc_hi, Yr, ldy, bb, rows_rem, n_rem, home);
}

template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_proj6_ks(
    const device bfloat* xq, const device bfloat* xk, const device bfloat* xv,
    const device uchar* wq, const device uchar* wk, const device uchar* wv,
    const device uchar* wr, const device uchar* wg, const device bfloat* ws,
    const device uchar* sq, const device uchar* sk, const device uchar* sv,
    const device uchar* sr, const device uchar* sg_s,
    device bfloat* yq, device bfloat* yk, device bfloat* yv,
    device bfloat* yr, device bfloat* yg, device bfloat* ys,
    constant InkFp8Proj6Args& a, uint2 tg, uint sg, uint lane, threadgroup float* tg_part) {
  constexpr uint TG_ROWS = ROWS8 ? 8u : (16u * BANDS);
  const uint row0 = tg.y * TG_ROWS;
  if (row0 >= a.rows) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS);
  const uint tq = (a.nq + 31u) / 32u;
  const uint tk = (a.nk + 31u) / 32u;
  const uint tv = (a.nv + 31u) / 32u;
  const uint tr = (a.nr + 31u) / 32u;
  const uint tg_n = (a.ng + 31u) / 32u;
  const uint ts = (a.ns + 31u) / 32u;
  uint tx = tg.x;
  const short2 home = tfp::frag_home(ushort(lane));

  const device bfloat* px;
  const device uchar* pw;
  const device uchar* ps;
  device bfloat* py;
  uint pn, prb, pdt;
  if (tx < tq) {
    px = xq; pw = wq; ps = sq; py = yq; pn = a.nq; prb = a.rb_q; pdt = a.dt_q;
  } else if ((tx -= tq) < tk) {
    px = xk; pw = wk; ps = sk; py = yk; pn = a.nk; prb = a.rb_k; pdt = a.dt_k;
  } else if ((tx -= tk) < tv) {
    px = xv; pw = wv; ps = sv; py = yv; pn = a.nv; prb = a.rb_v; pdt = a.dt_v;
  } else if ((tx -= tv) < tr) {
    px = xq; pw = wr; ps = sr; py = yr; pn = a.nr; prb = a.rb_r; pdt = a.dt_r;
  } else if ((tx -= tr) < tg_n) {
    px = xq; pw = wg; ps = sg_s; py = yg; pn = a.ng; prb = a.rb_g; pdt = a.dt_g;
  } else if ((tx -= tg_n) < ts) {
    const uint o_sg = tx * 32u;
    if (o_sg < a.ns) {
      ink_fp8_sink_exact_ks<BANDS, NSG, ROWS8>(
          xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
          rows_rem, min(a.ns - o_sg, 32u), a.k, a.ns, sg, lane, home, tg_part);
    }
    return;
  } else {
    return;
  }

  const uint o_sg = tx * 32u;
  if (o_sg >= pn) return;
  const uint n_rem = min(pn - o_sg, 32u);
  tfp::frag<float> tot_lo[BANDS];
  tfp::frag<float> tot_hi[BANDS];
  ink_fp8_nax_accum_ks<BANDS, NSG, ROWS8>(
      px + ulong(row0) * a.k, pw, ps, rows_rem, pn, a.k, a.kb, prb, pdt, a.k, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  if (sg == 0u) {
    ink_fp8_store_bands<BANDS, ROWS8>(tot_lo, tot_hi, py + ulong(row0) * pn + o_sg, pn, rows_rem, n_rem, home);
  }
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_proj6_nax_r8(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 256];
  ink_fp8_proj6_ks<1u, 6u, true>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_proj6_nax_r16(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_proj6_ks<1u, 6u, false>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_proj6_nax_r32(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_proj6_ks<2u, 6u, false>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_proj6_nax_r64(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_proj6_ks<4u, 6u, false>(xq, xk, xv, wq, wk, wv, wr, wg, ws, sq, sk, sv, sr, sg_s, yq, yk, yv, yr, yg, ys, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_proj6_nax_pf64(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]], const device bfloat* xv [[buffer(2)]],
    const device uchar* wq [[buffer(3)]], const device uchar* wk [[buffer(4)]], const device uchar* wv [[buffer(5)]],
    const device uchar* wr [[buffer(6)]], const device uchar* wg [[buffer(7)]], const device bfloat* ws [[buffer(8)]],
    const device uchar* sq [[buffer(9)]], const device uchar* sk [[buffer(10)]], const device uchar* sv [[buffer(11)]],
    const device uchar* sr [[buffer(12)]], const device uchar* sg_s [[buffer(13)]],
    device bfloat* yq [[buffer(14)]], device bfloat* yk [[buffer(15)]], device bfloat* yv [[buffer(16)]],
    device bfloat* yr [[buffer(17)]], device bfloat* yg [[buffer(18)]], device bfloat* ys [[buffer(19)]],
    constant InkFp8Proj6Args& a [[buffer(20)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 tg_w[32 * 34];
  const uint row0 = tg.y * 64u;
  if (row0 >= a.rows) return;
  const uint rows_rem = min(a.rows - row0, 64u);
  const uint tq = (a.nq + 31u) / 32u;
  const uint tk = (a.nk + 31u) / 32u;
  const uint tv = (a.nv + 31u) / 32u;
  const uint tr = (a.nr + 31u) / 32u;
  const uint tg_n = (a.ng + 31u) / 32u;
  const uint ts = (a.ns + 31u) / 32u;
  uint tx = tg.x;
  const short2 home = tfp::frag_home(ushort(lane));

  const device bfloat* px;
  const device uchar* pw;
  const device uchar* ps;
  device bfloat* py;
  uint pn, prb, pdt;
  if (tx < tq) {
    px = xq; pw = wq; ps = sq; py = yq; pn = a.nq; prb = a.rb_q; pdt = a.dt_q;
  } else if ((tx -= tq) < tk) {
    px = xk; pw = wk; ps = sk; py = yk; pn = a.nk; prb = a.rb_k; pdt = a.dt_k;
  } else if ((tx -= tk) < tv) {
    px = xv; pw = wv; ps = sv; py = yv; pn = a.nv; prb = a.rb_v; pdt = a.dt_v;
  } else if ((tx -= tv) < tr) {
    px = xq; pw = wr; ps = sr; py = yr; pn = a.nr; prb = a.rb_r; pdt = a.dt_r;
  } else if ((tx -= tr) < tg_n) {
    px = xq; pw = wg; ps = sg_s; py = yg; pn = a.ng; prb = a.rb_g; pdt = a.dt_g;
  } else if ((tx -= tg_n) < ts) {
    const uint o_sg = tx * 32u;
    if (o_sg < a.ns) {
      ink_fp8_sink_exact_band(
          xq + ulong(row0) * a.k, ws + ulong(o_sg) * a.k, ys + ulong(row0) * a.ns + o_sg,
          rows_rem, min(a.ns - o_sg, 32u), a.k, a.ns, sg, home);
    }
    return;
  } else {
    return;
  }

  const uint o_sg = tx * 32u;
  if (o_sg >= pn) return;
  const uint n_rem = min(pn - o_sg, 32u);
  tfp::frag<float> tot_lo, tot_hi;
  ink_fp8_nax_accum_coop<4u>(
      px + ulong(row0) * a.k, pw, ps, rows_rem, pn, a.k, a.kb, prb, pdt, a.k, o_sg, sg, lane, home, tg_w, tot_lo, tot_hi);
  if (sg * 16u < rows_rem) {
    ink_fp8_store_one_band16(tot_lo, tot_hi, py + ulong(row0) * pn + o_sg, pn, sg, rows_rem, n_rem, home);
  }
}

// Fused FP8 wo + post-attention static conv (linear + tree) + attention_partial (0-ULP exact).
template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_wo_conv_partial(
    const device bfloat* X, const device uchar* W, const device uchar* S,
    const device InkFp8ConvSeg* segs, const device InkFp8TreeSeg* tsegs,
    const device bfloat* conv_w, const device bfloat* p_in,
    device bfloat* blocks, device float* partial,
    constant InkFp8WoConvArgs& a, uint tg_x, uint sg, uint lane, threadgroup float* tg_part) {
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  const uint o_sg = tg_x * 32u;
  if (o_sg >= a.n) return;
  const uint n_bands = (BANDS == 1u) ? 1u : (a.rows + 15u) / 16u;
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> tot_lo[BANDS];
  tfp::frag<float> tot_hi[BANDS];
  ink_fp8_nax_accum_ks<BANDS, NSG, ROWS8>(X, W, S, a.rows, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.k, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* raw_tg = reinterpret_cast<threadgroup bfloat*>(tg_part);
  if (sg == 0u) {
    TF_UNROLL
    for (uint bb = 0u; bb < BANDS; ++bb) {
      if (BANDS == 1u || bb < n_bands) {
        TF_UNROLL
        for (short e = 0; e < E_CNT; ++e) {
          const uint gr = bb * 16u + uint(home.y) + (ROWS8 ? 0u : uint((e >> 2) * 8));
          if (gr < a.rows) {
            const uint col_lo = uint(home.x) + uint(e & 3);
            raw_tg[gr * 32u + col_lo] = bfloat(tot_lo[bb][e]);
            raw_tg[gr * 32u + col_lo + 16u] = bfloat(tot_hi[bb][e]);
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c = o_sg + lane;
  if (c >= a.n) return;
  const size_t w = a.n;
  const float4 ww = float4(*(const device bfloat4*)(conv_w + c * 4u));
  const float norm = precise::sqrt(5.0f);

  for (uint si = sg; si < a.n_segs; si += NSG) {
    const device InkFp8ConvSeg& seg = segs[si];
    device bfloat* hist = (device bfloat*)seg.hist0;
    device bfloat* staged = (device bfloat*)seg.staged0;
    const size_t seg_row0 = size_t((seg.raw0 - a.raw_base) >> 1u) / w;
    const bfloat h0 = hist[c], h1 = hist[w + c], h2 = hist[2u * w + c];
    staged[c] = h0;
    staged[w + c] = h1;
    staged[2u * w + c] = h2;
    if (a.is_tree != 0u) {
      const device InkFp8TreeSeg& tseg = tsegs[si];
      bfloat buf[19];
      buf[0] = h0;
      buf[1] = h1;
      buf[2] = h2;
      for (uint r = 0u; r < seg.rows; ++r) {
        const bfloat rv = raw_tg[(seg_row0 + r) * 32u + lane];
        buf[3u + r] = rv;
        staged[size_t(3u + r) * w + c] = rv;
        const uint4 idx = tseg.conv_taps[r];
        const bfloat t3 = buf[idx.w];
        float sum = float(t3);
        sum += ww.x * float(buf[idx.x]);
        sum += ww.y * float(buf[idx.y]);
        sum += ww.z * float(buf[idx.z]);
        sum += ww.w * float(t3);
        const bfloat conv_bf = bfloat(precise::divide(sum, norm));
        const size_t gr = seg_row0 + size_t(r);
        const size_t out_idx = gr * w + c;
        const bfloat pv = p_in[out_idx];
        partial[out_idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
        if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
      }
      if (seg.commit != 0u) {
        hist[c] = buf[seg.rows];
        hist[w + c] = buf[seg.rows + 1u];
        hist[2u * w + c] = buf[seg.rows + 2u];
      }
    } else {
      bfloat t0 = h0, t1 = h1, t2 = h2;
      for (uint r = 0u; r < seg.rows; ++r) {
        const bfloat t3 = raw_tg[(seg_row0 + r) * 32u + lane];
        staged[size_t(3u + r) * w + c] = t3;
        float sum = float(t3);
        sum += ww.x * float(t0);
        sum += ww.y * float(t1);
        sum += ww.z * float(t2);
        sum += ww.w * float(t3);
        const bfloat conv_bf = bfloat(precise::divide(sum, norm));
        const size_t gr = seg_row0 + size_t(r);
        const size_t out_idx = gr * w + c;
        const bfloat pv = p_in[out_idx];
        partial[out_idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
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
  }
}

[[kernel, max_total_threads_per_threadgroup(384)]] void tf_ink2_fp8_wo_conv_partial_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[11 * 256];
  ink_fp8_wo_conv_partial<1u, 12u, true>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_wo_conv_partial_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[7 * 512];
  ink_fp8_wo_conv_partial<1u, 8u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_wo_conv_partial_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[7 * 512];
  ink_fp8_wo_conv_partial<2u, 8u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_fp8_wo_conv_partial_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]], const device uchar* S [[buffer(2)]],
    const device InkFp8ConvSeg* segs [[buffer(3)]], const device InkFp8TreeSeg* tsegs [[buffer(4)]],
    const device bfloat* conv_w [[buffer(5)]], const device bfloat* p_in [[buffer(6)]],
    device bfloat* blocks [[buffer(7)]], device float* partial [[buffer(8)]],
    constant InkFp8WoConvArgs& a [[buffer(9)]], uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[7 * 512];
  ink_fp8_wo_conv_partial<4u, 8u, false>(X, W, S, segs, tsegs, conv_w, p_in, blocks, partial, a, tg_x, sg, lane, tg_part);
}
