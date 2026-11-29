// Exact native 128x128 OCP E4M3FN Block-FP8 dense & unembed kernels (Metal 4 NAX, 0-ULP row-invariant).
#pragma METAL fp contract(off)

struct InkFp8MatmulArgs {
  uint rows, n, k, kb;
  uint row_block, scale_dtype, x_stride, y_stride;
};

struct InkFp8LogitsArgs {
  uint rows, vocab, k, kb;
  uint row_block, scale_dtype, part_stride, flags;
  float softcap;
  uint pad;
};

// Exact 256-entry OCP E4M3FN -> BF16 bit LUT (512 B): bit-identical across all 256 bytes (incl. -0, subnormals, NaN).
constant ushort k_ink_fp8_e4m3_bf16[256] = {
  0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u, 0x3C80u, 0x3C90u, 0x3CA0u, 0x3CB0u, 0x3CC0u, 0x3CD0u, 0x3CE0u, 0x3CF0u,
  0x3D00u, 0x3D10u, 0x3D20u, 0x3D30u, 0x3D40u, 0x3D50u, 0x3D60u, 0x3D70u, 0x3D80u, 0x3D90u, 0x3DA0u, 0x3DB0u, 0x3DC0u, 0x3DD0u, 0x3DE0u, 0x3DF0u,
  0x3E00u, 0x3E10u, 0x3E20u, 0x3E30u, 0x3E40u, 0x3E50u, 0x3E60u, 0x3E70u, 0x3E80u, 0x3E90u, 0x3EA0u, 0x3EB0u, 0x3EC0u, 0x3ED0u, 0x3EE0u, 0x3EF0u,
  0x3F00u, 0x3F10u, 0x3F20u, 0x3F30u, 0x3F40u, 0x3F50u, 0x3F60u, 0x3F70u, 0x3F80u, 0x3F90u, 0x3FA0u, 0x3FB0u, 0x3FC0u, 0x3FD0u, 0x3FE0u, 0x3FF0u,
  0x4000u, 0x4010u, 0x4020u, 0x4030u, 0x4040u, 0x4050u, 0x4060u, 0x4070u, 0x4080u, 0x4090u, 0x40A0u, 0x40B0u, 0x40C0u, 0x40D0u, 0x40E0u, 0x40F0u,
  0x4100u, 0x4110u, 0x4120u, 0x4130u, 0x4140u, 0x4150u, 0x4160u, 0x4170u, 0x4180u, 0x4190u, 0x41A0u, 0x41B0u, 0x41C0u, 0x41D0u, 0x41E0u, 0x41F0u,
  0x4200u, 0x4210u, 0x4220u, 0x4230u, 0x4240u, 0x4250u, 0x4260u, 0x4270u, 0x4280u, 0x4290u, 0x42A0u, 0x42B0u, 0x42C0u, 0x42D0u, 0x42E0u, 0x42F0u,
  0x4300u, 0x4310u, 0x4320u, 0x4330u, 0x4340u, 0x4350u, 0x4360u, 0x4370u, 0x4380u, 0x4390u, 0x43A0u, 0x43B0u, 0x43C0u, 0x43D0u, 0x43E0u, 0x7FC0u,
  0x8000u, 0xBB00u, 0xBB80u, 0xBBC0u, 0xBC00u, 0xBC20u, 0xBC40u, 0xBC60u, 0xBC80u, 0xBC90u, 0xBCA0u, 0xBCB0u, 0xBCC0u, 0xBCD0u, 0xBCE0u, 0xBCF0u,
  0xBD00u, 0xBD10u, 0xBD20u, 0xBD30u, 0xBD40u, 0xBD50u, 0xBD60u, 0xBD70u, 0xBD80u, 0xBD90u, 0xBDA0u, 0xBDB0u, 0xBDC0u, 0xBDD0u, 0xBDE0u, 0xBDF0u,
  0xBE00u, 0xBE10u, 0xBE20u, 0xBE30u, 0xBE40u, 0xBE50u, 0xBE60u, 0xBE70u, 0xBE80u, 0xBE90u, 0xBEA0u, 0xBEB0u, 0xBEC0u, 0xBED0u, 0xBEE0u, 0xBEF0u,
  0xBF00u, 0xBF10u, 0xBF20u, 0xBF30u, 0xBF40u, 0xBF50u, 0xBF60u, 0xBF70u, 0xBF80u, 0xBF90u, 0xBFA0u, 0xBFB0u, 0xBFC0u, 0xBFD0u, 0xBFE0u, 0xBFF0u,
  0xC000u, 0xC010u, 0xC020u, 0xC030u, 0xC040u, 0xC050u, 0xC060u, 0xC070u, 0xC080u, 0xC090u, 0xC0A0u, 0xC0B0u, 0xC0C0u, 0xC0D0u, 0xC0E0u, 0xC0F0u,
  0xC100u, 0xC110u, 0xC120u, 0xC130u, 0xC140u, 0xC150u, 0xC160u, 0xC170u, 0xC180u, 0xC190u, 0xC1A0u, 0xC1B0u, 0xC1C0u, 0xC1D0u, 0xC1E0u, 0xC1F0u,
  0xC200u, 0xC210u, 0xC220u, 0xC230u, 0xC240u, 0xC250u, 0xC260u, 0xC270u, 0xC280u, 0xC290u, 0xC2A0u, 0xC2B0u, 0xC2C0u, 0xC2D0u, 0xC2E0u, 0xC2F0u,
  0xC300u, 0xC310u, 0xC320u, 0xC330u, 0xC340u, 0xC350u, 0xC360u, 0xC370u, 0xC380u, 0xC390u, 0xC3A0u, 0xC3B0u, 0xC3C0u, 0xC3D0u, 0xC3E0u, 0x7FC0u,
};

inline bfloat4 ink_fp8_unpack4(uint q) {
  return as_type<bfloat4>(ushort4(
      k_ink_fp8_e4m3_bf16[q & 0xFFu],
      k_ink_fp8_e4m3_bf16[(q >> 8u) & 0xFFu],
      k_ink_fp8_e4m3_bf16[(q >> 16u) & 0xFFu],
      k_ink_fp8_e4m3_bf16[q >> 24u]));
}

inline float ink_fp8_scale(const device uchar* s, uint scale_dtype, ulong idx) {
  if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];
  if (scale_dtype == 1u) return float(reinterpret_cast<const device bfloat*>(s)[idx]);
  return float(reinterpret_cast<const device half*>(s)[idx]);
}

inline float ink_fp8_cap(float x, float c) {
  return c * precise::tanh(precise::divide(x, c));
}

inline bool ink_fp8_argmax_better(float a, uint ia, float b, uint ib) {
  if (ia == 0xffffffffu) return false;
  if (ib == 0xffffffffu) return true;
  const bool na = isnan(a), nb = isnan(b);
  if (na || nb) {
    if (na && ia == 0u) return !(nb && ib == 0u);
    if (nb && ib == 0u) return false;
    if (na != nb) return !na;
    return ia < ib;
  }
  return a > b || (a == b && ia < ib);
}

template <bool ROWS8>
inline void ink_fp8_x_frag(thread tfp::frag<bfloat>& fa, const device bfloat* Xr, uint x_stride,
                           uint r_off, uint k_off, short2 home, uint rows_rem, bool full_band) {
  const uint r0 = r_off + uint(home.y);
  const uint c = k_off + uint(home.x);
  if (ROWS8) {
    const bfloat4 v0 = (r0 < rows_rem) ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c) : bfloat4(bfloat(0.0f));
    fa = tfp::frag<bfloat>(v0, bfloat4(bfloat(0.0f)));
    return;
  }
  const uint r1 = r0 + 8u;
  if (full_band) {
    fa = tfp::frag<bfloat>(
        *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c),
        *reinterpret_cast<const device bfloat4*>(Xr + ulong(r1) * x_stride + c));
  } else {
    const bfloat4 v0 = (r0 < rows_rem) ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r0) * x_stride + c) : bfloat4(bfloat(0.0f));
    const bfloat4 v1 = (r1 < rows_rem) ? *reinterpret_cast<const device bfloat4*>(Xr + ulong(r1) * x_stride + c) : bfloat4(bfloat(0.0f));
    fa = tfp::frag<bfloat>(v0, v1);
  }
}

template <short E_CNT>
inline void ink_fp8_fold_cb(thread tfp::frag<float>& tot_lo, thread tfp::frag<float>& tot_hi,
                            thread const tfp::frag<float>& plo, thread const tfp::frag<float>& phi,
                            const device uchar* S, uint scale_dtype, uint row_block, ulong rb128,
                            uint kb, uint cb, uint o_sg, uint hx, uint n, bool block128) {
  if (block128) {
    const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb);
    TF_UNROLL
    for (short e = 0; e < E_CNT; ++e) {
      tot_lo[e] = fma(sc, plo[e], tot_lo[e]);
      tot_hi[e] = fma(sc, phi[e], tot_hi[e]);
    }
  } else {
    float s_lo[4], s_hi[4];
    TF_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint col_lo = o_sg + hx + j;
      const uint col_hi = col_lo + 16u;
      s_lo[j] = (col_lo < n) ? ink_fp8_scale(S, scale_dtype, ulong(col_lo / row_block) * kb + cb) : 0.0f;
      s_hi[j] = (col_hi < n) ? ink_fp8_scale(S, scale_dtype, ulong(col_hi / row_block) * kb + cb) : 0.0f;
    }
    TF_UNROLL
    for (short e = 0; e < E_CNT; ++e) {
      const uint j = uint(e & 3);
      tot_lo[e] = fma(s_lo[j], plo[e], tot_lo[e]);
      tot_hi[e] = fma(s_hi[j], phi[e], tot_hi[e]);
    }
  }
}

template <uint BANDS, bool ROWS8>
inline void ink_fp8_block_mma(const device bfloat* Xr, uint x_stride, uint rows_rem, uint n_bands,
                              const device uint* w0, const device uint* w1, const device uint* w2, const device uint* w3,
                              bool full_n, bool v0, bool v1, bool v2, bool v3, uint cb, short2 home,
                              thread tfp::frag<float>* part_lo, thread tfp::frag<float>* part_hi) {
  const uint k_base = cb * 128u;
  const uint off_cb = cb * 32u;
  if (full_n) {
    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint off4 = off_cb + kk * 4u;
      const uint q0 = w0[off4], q1 = w1[off4], q2 = w2[off4], q3 = w3[off4];
      const tfp::frag<bfloat> b0(ink_fp8_unpack4(q0), ink_fp8_unpack4(q1));
      const tfp::frag<bfloat> b1(ink_fp8_unpack4(q2), ink_fp8_unpack4(q3));
      TF_UNROLL
      for (uint bb = 0u; bb < BANDS; ++bb) {
        if (BANDS == 1u || bb < n_bands) {
          tfp::frag<bfloat> fa;
          ink_fp8_x_frag<ROWS8>(fa, Xr, x_stride, bb * 16u, k_base + kk * 16u, home, rows_rem, !ROWS8 && (16u * (bb + 1u) <= rows_rem));
          ink2_mma(part_lo[bb], part_hi[bb], fa, b0, b1);
        }
      }
    }
  } else {
    for (uint kk = 0u; kk < 8u; ++kk) {
      const uint off4 = off_cb + kk * 4u;
      const tfp::frag<bfloat> b0(
          v0 ? ink_fp8_unpack4(w0[off4]) : bfloat4(bfloat(0.0f)),
          v1 ? ink_fp8_unpack4(w1[off4]) : bfloat4(bfloat(0.0f)));
      const tfp::frag<bfloat> b1(
          v2 ? ink_fp8_unpack4(w2[off4]) : bfloat4(bfloat(0.0f)),
          v3 ? ink_fp8_unpack4(w3[off4]) : bfloat4(bfloat(0.0f)));
      TF_UNROLL
      for (uint bb = 0u; bb < BANDS; ++bb) {
        if (BANDS == 1u || bb < n_bands) {
          tfp::frag<bfloat> fa;
          ink_fp8_x_frag<ROWS8>(fa, Xr, x_stride, bb * 16u, k_base + kk * 16u, home, rows_rem, !ROWS8 && (16u * (bb + 1u) <= rows_rem));
          ink2_mma(part_lo[bb], part_hi[bb], fa, b0, b1);
        }
      }
    }
  }
}


inline void ink_fp8_store_one_band16(thread const tfp::frag<float>& tot_lo, thread const tfp::frag<float>& tot_hi,
                                     device bfloat* Yr, uint y_stride, uint bb, uint rows_rem, uint n_rem, short2 home) {
  const int r_off = int(bb * 16u);
  if (n_rem == 32u && 16u * (bb + 1u) <= rows_rem) {
    tfp::frag_put(tot_lo, Yr, int(y_stride), r_off, 0, home);
    tfp::frag_put(tot_hi, Yr, int(y_stride), r_off, 16, home);
  } else {
    tfp::frag_put_in(tot_lo, Yr, int(y_stride), r_off, 0, home, int(rows_rem), int(n_rem));
    tfp::frag_put_in(tot_hi, Yr, int(y_stride), r_off, 16, home, int(rows_rem), int(n_rem));
  }
}

template <uint BANDS, bool ROWS8>
inline void ink_fp8_store_bands(thread const tfp::frag<float>* tot_lo, thread const tfp::frag<float>* tot_hi,
                                device bfloat* Yr, uint y_stride, uint rows_rem, uint n_rem, short2 home) {
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  const bool full_n = (n_rem == 32u);
  if (ROWS8) {
    const uint rr = uint(home.y);
    if (rr >= rows_rem) return;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      const uint c0 = uint(home.x) + uint(e);
      const uint c1 = c0 + 16u;
      if (full_n || c0 < n_rem) Yr[ulong(rr) * y_stride + c0] = bfloat(tot_lo[0][e]);
      if (full_n || c1 < n_rem) Yr[ulong(rr) * y_stride + c1] = bfloat(tot_hi[0][e]);
    }
    return;
  }
  TF_UNROLL
  for (uint bb = 0u; bb < BANDS; ++bb) {
    if (BANDS == 1u || bb < n_bands) {
      ink_fp8_store_one_band16(tot_lo[bb], tot_hi[bb], Yr, y_stride, bb, rows_rem, n_rem, home);
    }
  }
}

// 1-SG 0-B-TG 0-barrier exact NAX accumulator for logits (BANDS=1/2, 32/64 FP32 acc regs).
template <uint BANDS>
inline void ink_fp8_nax_accum(const device bfloat* Xr, const device uchar* W, const device uchar* S,
                              uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
                              uint x_stride, uint o_sg, short2 home,
                              thread tfp::frag<float>* tot_lo, thread tfp::frag<float>* tot_hi) {
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  const uint hy = uint(home.y);
  const uint hx = uint(home.x);
  const bool full_n = (o_sg + 32u <= n);
  const bool v0 = full_n || (o_sg + hy < n);
  const bool v1 = full_n || (o_sg + hy + 8u < n);
  const bool v2 = full_n || (o_sg + hy + 16u < n);
  const bool v3 = full_n || (o_sg + hy + 24u < n);
  const device uint* w0 = v0 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy) * k + hx) : nullptr;
  const device uint* w1 = v1 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 8u) * k + hx) : nullptr;
  const device uint* w2 = v2 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 16u) * k + hx) : nullptr;
  const device uint* w3 = v3 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 24u) * k + hx) : nullptr;
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);

  TF_UNROLL
  for (uint bb = 0u; bb < BANDS; ++bb) {
    tot_lo[bb] = tfp::frag<float>(0.0f);
    tot_hi[bb] = tfp::frag<float>(0.0f);
  }
  if (rows_rem == 0u) return;

  for (uint cb = 0u; cb < kb; ++cb) {
    tfp::frag<float> part_lo[BANDS];
    tfp::frag<float> part_hi[BANDS];
    TF_UNROLL
    for (uint bb = 0u; bb < BANDS; ++bb) {
      part_lo[bb] = tfp::frag<float>(0.0f);
      part_hi[bb] = tfp::frag<float>(0.0f);
    }
    ink_fp8_block_mma<BANDS, false>(Xr, x_stride, rows_rem, n_bands, w0, w1, w2, w3, full_n, v0, v1, v2, v3, cb, home, part_lo, part_hi);
    TF_UNROLL
    for (uint bb = 0u; bb < BANDS; ++bb) {
      if (BANDS == 1u || bb < n_bands) {
        ink_fp8_fold_cb<8>(tot_lo[bb], tot_hi[bb], part_lo[bb], part_hi[bb], S, scale_dtype, row_block, rb128, kb, cb, o_sg, hx, n, block128);
      }
    }
  }
}

// Cooperative 128B-coalesced 1x-LUT-decode accumulator for pf64 (4 SGs share tg_w[32*34], 32 FP32 acc regs).
template <uint NBANDS>
inline void ink_fp8_nax_accum_coop(const device bfloat* Xr, const device uchar* W, const device uchar* S,
                                   uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
                                   uint x_stride, uint o_sg, uint sg, uint lane, short2 home,
                                   threadgroup bfloat4* tg_w,
                                   thread tfp::frag<float>& tot_lo, thread tfp::frag<float>& tot_hi) {
  const uint hy = uint(home.y);
  const uint hx = uint(home.x);
  const uint qx = hx >> 2;
  const bool full_n = (o_sg + 32u <= n);
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);
  const bool sg_live = (sg * 16u < rows_rem);
  const bool full_band = (16u * (sg + 1u) <= rows_rem);
  tot_lo = tfp::frag<float>(0.0f);
  tot_hi = tfp::frag<float>(0.0f);

  for (uint cb = 0u; cb < kb; ++cb) {
    const uint k_base = cb * 128u;
    const uint k_lane = k_base + lane * 4u;
    if (full_n) {
      TF_UNROLL
      for (uint r = sg; r < 32u; r += NBANDS) {
        const uint q = *reinterpret_cast<const device uint*>(W + ulong(o_sg + r) * k + k_lane);
        tg_w[r * 34u + lane] = ink_fp8_unpack4(q);
      }
    } else {
      TF_UNROLL
      for (uint r = sg; r < 32u; r += NBANDS) {
        const uint col = o_sg + r;
        tg_w[r * 34u + lane] = (col < n)
            ? ink_fp8_unpack4(*reinterpret_cast<const device uint*>(W + ulong(col) * k + k_lane))
            : bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_live) {
      tfp::frag<float> plo = tfp::frag<float>(0.0f);
      tfp::frag<float> phi = tfp::frag<float>(0.0f);
      for (uint kk = 0u; kk < 8u; ++kk) {
        const uint qk = kk * 4u + qx;
        const tfp::frag<bfloat> b0(tg_w[hy * 34u + qk], tg_w[(hy + 8u) * 34u + qk]);
        const tfp::frag<bfloat> b1(tg_w[(hy + 16u) * 34u + qk], tg_w[(hy + 24u) * 34u + qk]);
        tfp::frag<bfloat> fa;
        ink_fp8_x_frag<false>(fa, Xr, x_stride, sg * 16u, k_base + kk * 16u, home, rows_rem, full_band);
        ink2_mma(plo, phi, fa, b0, b1);
      }
      ink_fp8_fold_cb<8>(tot_lo, tot_hi, plo, phi, S, scale_dtype, row_block, rb128, kb, cb, o_sg, hx, n, block128);
    }
    if (cb + 1u < kb) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Multi-SG exact wave K-split accumulator: 1x LUT decode across BANDS, strict ascending cb fold on sg==0 (0-ULP exact).
template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_nax_accum_ks(const device bfloat* Xr, const device uchar* W, const device uchar* S,
                                 uint rows_rem, uint n, uint k, uint kb, uint row_block, uint scale_dtype,
                                 uint x_stride, uint o_sg, uint ksg, uint lane, short2 home,
                                 threadgroup float* tg_part,
                                 thread tfp::frag<float>* tot_lo, thread tfp::frag<float>* tot_hi) {
  constexpr short E_CNT = ROWS8 ? 4 : 8;
  constexpr uint SLOT_FLOATS = uint(2 * E_CNT) * 32u;
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem == 0u ? 0u : (rows_rem + 15u) / 16u);
  const uint hy = uint(home.y);
  const uint hx = uint(home.x);
  const bool full_n = (o_sg + 32u <= n);
  const bool v0 = full_n || (o_sg + hy < n);
  const bool v1 = full_n || (o_sg + hy + 8u < n);
  const bool v2 = full_n || (o_sg + hy + 16u < n);
  const bool v3 = full_n || (o_sg + hy + 24u < n);
  const device uint* w0 = v0 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy) * k + hx) : nullptr;
  const device uint* w1 = v1 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 8u) * k + hx) : nullptr;
  const device uint* w2 = v2 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 16u) * k + hx) : nullptr;
  const device uint* w3 = v3 ? reinterpret_cast<const device uint*>(W + ulong(o_sg + hy + 24u) * k + hx) : nullptr;
  const bool block128 = (row_block == 128u);
  const ulong rb128 = ulong(o_sg >> 7);

  TF_UNROLL
  for (uint bb = 0u; bb < BANDS; ++bb) {
    tot_lo[bb] = tfp::frag<float>(0.0f);
    tot_hi[bb] = tfp::frag<float>(0.0f);
  }

  for (uint cb0 = 0u; cb0 < kb; cb0 += NSG) {
    const uint cb = cb0 + ksg;
    tfp::frag<float> part_lo[BANDS];
    tfp::frag<float> part_hi[BANDS];
    TF_UNROLL
    for (uint bb = 0u; bb < BANDS; ++bb) {
      part_lo[bb] = tfp::frag<float>(0.0f);
      part_hi[bb] = tfp::frag<float>(0.0f);
    }
    if (cb < kb && rows_rem > 0u) {
      ink_fp8_block_mma<BANDS, ROWS8>(Xr, x_stride, rows_rem, n_bands, w0, w1, w2, w3, full_n, v0, v1, v2, v3, cb, home, part_lo, part_hi);
    }
    TF_UNROLL
    for (uint bb = 0u; bb < BANDS; ++bb) {
      if (ksg > 0u && cb < kb && (BANDS == 1u || bb < n_bands)) {
        threadgroup float* dst = tg_part + (ksg - 1u) * SLOT_FLOATS;
        TF_UNROLL
        for (short e = 0; e < E_CNT; ++e) {
          dst[uint(e) * 32u + lane] = part_lo[bb][e];
          dst[uint(E_CNT + e) * 32u + lane] = part_hi[bb][e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ksg == 0u && rows_rem > 0u && (BANDS == 1u || bb < n_bands)) {
        ink_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], part_lo[bb], part_hi[bb], S, scale_dtype, row_block, rb128, kb, cb0, o_sg, hx, n, block128);
        for (uint s = 1u; s < NSG; ++s) {
          const uint cbs = cb0 + s;
          if (cbs >= kb) break;
          const threadgroup float* src_p = tg_part + (s - 1u) * SLOT_FLOATS;
          tfp::frag<float> plo = tfp::frag<float>(0.0f);
          tfp::frag<float> phi = tfp::frag<float>(0.0f);
          TF_UNROLL
          for (short e = 0; e < E_CNT; ++e) {
            plo[e] = src_p[uint(e) * 32u + lane];
            phi[e] = src_p[uint(E_CNT + e) * 32u + lane];
          }
          ink_fp8_fold_cb<E_CNT>(tot_lo[bb], tot_hi[bb], plo, phi, S, scale_dtype, row_block, rb128, kb, cbs, o_sg, hx, n, block128);
        }
      }
      if (bb + 1u < BANDS || cb0 + NSG < kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template <uint BANDS, uint NSG, bool ROWS8>
inline void ink_fp8_nax_gemm_ks(const device bfloat* X, const device uchar* W, const device uchar* S,
                                device bfloat* Y, constant InkFp8MatmulArgs& a, uint2 tg, uint sg, uint lane,
                                threadgroup float* tg_part) {
  constexpr uint TG_ROWS = ROWS8 ? 8u : (16u * BANDS);
  const uint row0 = tg.y * TG_ROWS;
  const uint o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const uint rows_rem = min(a.rows - row0, TG_ROWS);
  const uint n_rem = min(a.n - o_sg, 32u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo[BANDS];
  tfp::frag<float> tot_hi[BANDS];
  ink_fp8_nax_accum_ks<BANDS, NSG, ROWS8>(X + ulong(row0) * a.x_stride, W, S, rows_rem, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, o_sg, sg, lane, home, tg_part, tot_lo, tot_hi);
  if (sg == 0u) {
    ink_fp8_store_bands<BANDS, ROWS8>(tot_lo, tot_hi, Y + ulong(row0) * a.y_stride + o_sg, a.y_stride, rows_rem, n_rem, home);
  }
}

template <uint BANDS, uint BG_COUNT>
inline void ink_fp8_nax_logits(const device bfloat* X, const device uchar* W, const device uchar* S,
                               device float* logits_out, device float* part_vals, device uint* part_ids,
                               device bfloat* raw_out, constant InkFp8LogitsArgs& a, uint2 tg, uint sg, uint lane) {
  constexpr uint BG_ROWS = 16u * BANDS;
  const uint row0 = tg.y * (BG_ROWS * BG_COUNT) + sg * BG_ROWS;
  const uint o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.vocab) return;
  const uint rows_rem = min(a.rows - row0, BG_ROWS);
  const uint n_rem = min(a.vocab - o_sg, 32u);
  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem + 15u) / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo[BANDS];
  tfp::frag<float> tot_hi[BANDS];
  ink_fp8_nax_accum<BANDS>(X + ulong(row0) * a.k, W, S, rows_rem, a.vocab, a.k, a.kb, a.row_block, a.scale_dtype, a.k, o_sg, home, tot_lo, tot_hi);

  if ((a.flags & 4u) != 0u) {
    ink_fp8_store_bands<BANDS, false>(tot_lo, tot_hi, raw_out + ulong(row0) * a.vocab + o_sg, a.vocab, rows_rem, n_rem, home);
    return;
  }

  TF_UNROLL
  for (uint bb = 0u; bb < BANDS; ++bb) {
    if (BANDS == 1u || bb < n_bands) {
      for (uint q = 0u; q < 2u; ++q) {
        const uint local_r = bb * 16u + uint(home.y) + q * 8u;
        const uint row = row0 + local_r;
        float bv = 0.0f;
        uint bid = 0xffffffffu;
        if (row < a.rows) {
          TF_UNROLL
          for (uint j = 0u; j < 4u; ++j) {
            const short e = short(q * 4u + j);
            const uint col_lo = o_sg + uint(home.x) + j;
            if (col_lo < a.vocab) {
              const float v = ink_fp8_cap(float(bfloat(tot_lo[bb][e])), a.softcap);
              if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col_lo] = v;
              if ((a.flags & 2u) != 0u && ink_fp8_argmax_better(v, col_lo, bv, bid)) { bv = v; bid = col_lo; }
            }
            const uint col_hi = col_lo + 16u;
            if (col_hi < a.vocab) {
              const float v = ink_fp8_cap(float(bfloat(tot_hi[bb][e])), a.softcap);
              if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col_hi] = v;
              if ((a.flags & 2u) != 0u && ink_fp8_argmax_better(v, col_hi, bv, bid)) { bv = v; bid = col_hi; }
            }
          }
        }
        if ((a.flags & 2u) != 0u) {
          for (ushort d = 1u; d <= 8u; d <<= 3u) {
            const float ov = simd_shuffle_xor(bv, d);
            const uint oid = simd_shuffle_xor(bid, d);
            if (ink_fp8_argmax_better(ov, oid, bv, bid)) { bv = ov; bid = oid; }
          }
          if ((lane & 9u) == 0u && row < a.rows) {
            const ulong idx = ulong(row) * a.part_stride + tg.x;
            part_vals[idx] = bv;
            part_ids[idx] = bid;
          }
        }
      }
    }
  }
}

// Standalone FP8 GEMM: 1x-LUT-decode wave K-split for r8/r16/r32/r64; cooperative 32-reg coop<4> for prefill pf64.
[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_gemm_nax_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 256];
  ink_fp8_nax_gemm_ks<1u, 6u, true>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_gemm_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_nax_gemm_ks<1u, 6u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_gemm_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_nax_gemm_ks<2u, 6u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_fp8_gemm_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_part[5 * 512];
  ink_fp8_nax_gemm_ks<4u, 6u, false>(X, W, S, Y, a, tg, sg, lane, tg_part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_gemm_nax_pf64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 tg_w[32 * 34];
  const uint row0 = tg.y * 64u;
  const uint o_sg = tg.x * 32u;
  if (row0 >= a.rows || o_sg >= a.n) return;
  const uint rows_rem = min(a.rows - row0, 64u);
  const uint n_rem = min(a.n - o_sg, 32u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> tot_lo, tot_hi;
  ink_fp8_nax_accum_coop<4u>(X + ulong(row0) * a.x_stride, W, S, rows_rem, a.n, a.k, a.kb, a.row_block, a.scale_dtype, a.x_stride, o_sg, sg, lane, home, tg_w, tot_lo, tot_hi);
  if (sg * 16u < rows_rem) {
    ink_fp8_store_one_band16(tot_lo, tot_hi, Y + ulong(row0) * a.y_stride + o_sg, a.y_stride, sg, rows_rem, n_rem, home);
  }
}

// 0-B-TG 0-barrier logits: r16 (1 SG, BANDS=1), r32 (1 SG, BANDS=2), r64 (2 SGs x BANDS=2 -> L1-shared W, 64 acc regs).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_logits_nax_r16(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax_logits<1u, 1u>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, 0u, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_fp8_logits_nax_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax_logits<2u, 1u>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, 0u, lane);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_fp8_logits_nax_r64(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink_fp8_nax_logits<2u, 2u>(X, W, S, logits_out, part_vals, part_ids, raw_out, a, tg, sg, lane);
}
