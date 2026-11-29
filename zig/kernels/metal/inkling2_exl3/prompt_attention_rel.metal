//! Wave 6 zero-TG on-the-fly relative-bias M5U/W4 prompt attention (0-ULP match to rel_table + far-key fast path).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128, REL = 16, EXTENT = 1024, KEYS = 64, PAIRS = 64;
constant constexpr float LOG2E = 1.4426950408889634f;
struct InkPromptSeg { int row0, n, p0, pad; long off; };
struct InkPromptArgs { uint heads, kv_heads, ring, window, chunk, c0, chunks; float scale; };

inline size_t ink_rel_rh(const thread InkPromptSeg& s, uint heads, uint group, uint kvh, uint pair) {
  return (size_t(s.row0) + pair / group) * heads + kvh * group + pair % group;
}

inline void ink_rel_fold(thread float& mm, thread float& ll, float m, float l, thread float& a, thread float& b) {
  const float mn = max(mm, m);
  a = precise::exp2(mm - mn);
  b = precise::exp2(m - mn);
  ll = ll * a + l * b;
  mm = mn;
}

inline void ink_rel_rows_max(thread const tfp::frag<float>* s, thread float (&r)[2]) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint h = 0; h < 2; ++h) {
      const uint b = 4u * h;
      float v = max(max(s[f][b], s[f][b + 1]), max(s[f][b + 2], s[f][b + 3]));
      v = max(v, simd_shuffle_xor(v, ushort(1)));
      v = max(v, simd_shuffle_xor(v, ushort(8)));
      r[h] = max(r[h], v);
    }
  }
}

inline void ink_rel_rows_sum_p(thread const tfp::frag<bfloat>* p, thread float (&r)[2]) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint h = 0; h < 2; ++h) {
      const uint b = 4u * h;
      float v = (float(p[f][b]) + float(p[f][b + 1])) + (float(p[f][b + 2]) + float(p[f][b + 3]));
      v += simd_shuffle_xor(v, ushort(1));
      v += simd_shuffle_xor(v, ushort(8));
      r[h] += v;
    }
  }
}

inline void ink_rel_softmax_rescale(
    thread const tfp::frag<float>* score, thread float (&top)[2], thread float (&mass)[2],
    thread tfp::frag<float>* acc, thread tfp::frag<bfloat>* p) {
  float peak[2] = {top[0], top[1]};
  ink_rel_rows_max(score, peak);
  float keep[2], mu_h[2];
  TF_UNROLL
  for (uint h = 0; h < 2; ++h) {
    const float mu = peak[h] == -INFINITY ? 0.0f : peak[h];
    mu_h[h] = mu;
    keep[h] = precise::exp2(top[h] - mu);
    top[h] = peak[h];
    mass[h] *= keep[h];
  }
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint e = 0; e < 8; ++e) p[f][e] = bfloat(precise::exp2(score[f][e] - mu_h[e >> 2]));
  }
  ink_rel_rows_sum_p(p, mass);
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    TF_UNROLL
    for (uint e = 0; e < 8; ++e) acc[d][e] *= keep[e >> 2];
  }
}

inline tfp::frag<bfloat> ink_rel_load_fast(const device bfloat* tile, uint key_off, uint col_off, uint hx, uint hy) {
  const device bfloat* q = tile + size_t(key_off + hy) * D + (col_off + hx);
  return tfp::frag<bfloat>(*(const device bfloat4*)q, *(const device bfloat4*)(q + 8u * D));
}

inline tfp::frag<bfloat> ink_rel_load_safe(const device bfloat* base, uint kt, uint tile_end, uint ring,
    uint key_off, uint col_off, uint hx, uint hy) {
  const bfloat4 z = bfloat4(bfloat(0.0f));
  const uint kp0 = kt + key_off + hy, kp1 = kp0 + 8u, col = col_off + hx;
  const bfloat4 v0 = kp0 < tile_end ? *(const device bfloat4*)(base + size_t(kp0 % ring) * D + col) : z;
  const bfloat4 v1 = kp1 < tile_end ? *(const device bfloat4*)(base + size_t(kp1 % ring) * D + col) : z;
  return tfp::frag<bfloat>(v0, v1);
}

inline void ink_rel_qk_fast(thread const tfp::frag<bfloat>* qf, const device bfloat* k_tile,
                            uint hx, uint hy, thread tfp::frag<float>* score) {
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const tfp::frag<bfloat> kb0 = ink_rel_load_fast(k_tile, 0u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb1 = ink_rel_load_fast(k_tile, 16u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[0], score[1], qf[d], kb0, kb1);
    const tfp::frag<bfloat> kb2 = ink_rel_load_fast(k_tile, 32u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb3 = ink_rel_load_fast(k_tile, 48u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[2], score[3], qf[d], kb2, kb3);
  }
}

inline void ink_rel_qk_safe(thread const tfp::frag<bfloat>* qf, const device bfloat* k_head, uint kt,
                            uint tile_end, uint ring, uint hx, uint hy, thread tfp::frag<float>* score) {
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const tfp::frag<bfloat> kb0 = ink_rel_load_safe(k_head, kt, tile_end, ring, 0u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb1 = ink_rel_load_safe(k_head, kt, tile_end, ring, 16u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[0], score[1], qf[d], kb0, kb1);
    const tfp::frag<bfloat> kb2 = ink_rel_load_safe(k_head, kt, tile_end, ring, 32u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb3 = ink_rel_load_safe(k_head, kt, tile_end, ring, 48u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[2], score[3], qf[d], kb2, kb3);
  }
}

inline void ink_rel_pv_fast(thread const tfp::frag<bfloat>* p, const device bfloat* v_tile,
                            uint hx, uint hy, thread tfp::frag<float>* acc) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint d = 0; d < 8; d += 2) {
      const tfp::frag<bfloat> v0 = ink_rel_load_fast(v_tile, 16u * f, 16u * d, hx, hy);
      const tfp::frag<bfloat> v1 = ink_rel_load_fast(v_tile, 16u * f, 16u * d + 16u, hx, hy);
      tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
    }
  }
}

inline void ink_rel_pv_safe(thread const tfp::frag<bfloat>* p, const device bfloat* v_head, uint kt,
                            uint tile_end, uint ring, uint hx, uint hy, thread tfp::frag<float>* acc) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint d = 0; d < 8; d += 2) {
      const tfp::frag<bfloat> v0 = ink_rel_load_safe(v_head, kt, tile_end, ring, 16u * f, 16u * d, hx, hy);
      const tfp::frag<bfloat> v1 = ink_rel_load_safe(v_head, kt, tile_end, ring, 16u * f, 16u * d + 16u, hx, hy);
      tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
    }
  }
}

// Load a query row's 16 normalized relative features once across all 4 key sub-tiles (dead during QK and PV).
inline void ink_rel_load_r(const device bfloat* rel_prep, size_t prow, thread float (&r)[REL]) {
  const device bfloat4* rp = (const device bfloat4*)(rel_prep + prow * REL);
  const bfloat4 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
  r[0] = float(v0.x); r[1] = float(v0.y); r[2] = float(v0.z); r[3] = float(v0.w);
  r[4] = float(v1.x); r[5] = float(v1.y); r[6] = float(v1.z); r[7] = float(v1.w);
  r[8] = float(v2.x); r[9] = float(v2.y); r[10] = float(v2.z); r[11] = float(v2.w);
  r[12] = float(v3.x); r[13] = float(v3.y); r[14] = float(v3.z); r[15] = float(v3.w);
}

// Exact j=0..15 non-contracted FP32 dot rounded to bf16, bit-identical to tf_ink2_rel_table.
inline float ink_rel_dot16_scalar(const thread float (&r)[REL], const device bfloat* proj, uint dist) {
  float acc = 0.0f;
  TF_UNROLL
  for (uint j = 0u; j < REL; ++j) acc += r[j] * float(proj[size_t(j) * EXTENT + dist]);
  return float(bfloat(acc));
}

// Vectorized L1-hot proj[16, 1024] dot for 16 in-extent distances [base_d - 16*f - 3 .. base_d - 16*f].
inline void ink_rel_add_bias_fast(
    const thread float (&r)[REL], const device bfloat* proj, uint base_d,
    float scale, uint h, thread tfp::frag<float>* score) {
  const uint d0 = base_d, d1 = base_d - 16u, d2 = base_d - 32u, d3 = base_d - 48u;
  float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);
  TF_UNROLL
  for (uint j = 0u; j < REL; ++j) {
    const float rj = r[j];
    const device bfloat* pj = proj + size_t(j) * EXTENT;
    const packed_ushort4 p0 = *(const device packed_ushort4*)(pj + (d0 - 3u));
    const packed_ushort4 p1 = *(const device packed_ushort4*)(pj + (d1 - 3u));
    const packed_ushort4 p2 = *(const device packed_ushort4*)(pj + (d2 - 3u));
    const packed_ushort4 p3 = *(const device packed_ushort4*)(pj + (d3 - 3u));
    b0.x += rj * float(as_type<bfloat>(p0[3])); b0.y += rj * float(as_type<bfloat>(p0[2]));
    b0.z += rj * float(as_type<bfloat>(p0[1])); b0.w += rj * float(as_type<bfloat>(p0[0]));
    b1.x += rj * float(as_type<bfloat>(p1[3])); b1.y += rj * float(as_type<bfloat>(p1[2]));
    b1.z += rj * float(as_type<bfloat>(p1[1])); b1.w += rj * float(as_type<bfloat>(p1[0]));
    b2.x += rj * float(as_type<bfloat>(p2[3])); b2.y += rj * float(as_type<bfloat>(p2[2]));
    b2.z += rj * float(as_type<bfloat>(p2[1])); b2.w += rj * float(as_type<bfloat>(p2[0]));
    b3.x += rj * float(as_type<bfloat>(p3[3])); b3.y += rj * float(as_type<bfloat>(p3[2]));
    b3.z += rj * float(as_type<bfloat>(p3[1])); b3.w += rj * float(as_type<bfloat>(p3[0]));
  }
  const uint e = 4u * h;
  score[0][e + 0] = (score[0][e + 0] * scale + float(bfloat(b0.x))) * LOG2E;
  score[0][e + 1] = (score[0][e + 1] * scale + float(bfloat(b0.y))) * LOG2E;
  score[0][e + 2] = (score[0][e + 2] * scale + float(bfloat(b0.z))) * LOG2E;
  score[0][e + 3] = (score[0][e + 3] * scale + float(bfloat(b0.w))) * LOG2E;
  score[1][e + 0] = (score[1][e + 0] * scale + float(bfloat(b1.x))) * LOG2E;
  score[1][e + 1] = (score[1][e + 1] * scale + float(bfloat(b1.y))) * LOG2E;
  score[1][e + 2] = (score[1][e + 2] * scale + float(bfloat(b1.z))) * LOG2E;
  score[1][e + 3] = (score[1][e + 3] * scale + float(bfloat(b1.w))) * LOG2E;
  score[2][e + 0] = (score[2][e + 0] * scale + float(bfloat(b2.x))) * LOG2E;
  score[2][e + 1] = (score[2][e + 1] * scale + float(bfloat(b2.y))) * LOG2E;
  score[2][e + 2] = (score[2][e + 2] * scale + float(bfloat(b2.z))) * LOG2E;
  score[2][e + 3] = (score[2][e + 3] * scale + float(bfloat(b2.w))) * LOG2E;
  score[3][e + 0] = (score[3][e + 0] * scale + float(bfloat(b3.x))) * LOG2E;
  score[3][e + 1] = (score[3][e + 1] * scale + float(bfloat(b3.y))) * LOG2E;
  score[3][e + 2] = (score[3][e + 2] * scale + float(bfloat(b3.z))) * LOG2E;
  score[3][e + 3] = (score[3][e + 3] * scale + float(bfloat(b3.w))) * LOG2E;
}

inline void ink_rel_apply_row(
    const device bfloat* rel_prep, const device bfloat* rel_proj, size_t prow,
    bool r_ok, uint window, uint pos, uint lo, uint hi, uint kt, uint hx,
    float scale, uint h, thread tfp::frag<float>* score) {
  const uint base_e = 4u * h;
  if (r_ok && kt >= lo && kt + (KEYS - 1u) <= hi) {
    if (!window && pos >= kt + (KEYS - 1u) + EXTENT) {
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        TF_UNROLL
        for (uint c4 = 0; c4 < 4; ++c4) score[f][base_e + c4] = (score[f][base_e + c4] * scale + 0.0f) * LOG2E;
      }
    } else if (pos < kt + EXTENT) {
      float r[REL];
      ink_rel_load_r(rel_prep, prow, r);
      ink_rel_add_bias_fast(r, rel_proj, pos - kt - hx, scale, h, score);
    } else {
      float r[REL];
      ink_rel_load_r(rel_prep, prow, r);
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        const uint kp0 = kt + 16u * f + hx;
        TF_UNROLL
        for (uint c4 = 0; c4 < 4; ++c4) {
          const uint dist = pos - (kp0 + c4);
          const float bias = dist < EXTENT ? ink_rel_dot16_scalar(r, rel_proj, dist) : 0.0f;
          score[f][base_e + c4] = (score[f][base_e + c4] * scale + bias) * LOG2E;
        }
      }
    }
    return;
  }
  const uint max_kp = min(kt + (KEYS - 1u), hi);
  const bool need_rel = r_ok && (pos >= lo) && (kt <= hi) && (pos < max_kp + EXTENT);
  float r[REL];
  if (need_rel) ink_rel_load_r(rel_prep, prow, r);
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    const uint kp0 = kt + 16u * f + hx;
    TF_UNROLL
    for (uint c4 = 0; c4 < 4; ++c4) {
      const uint kp = kp0 + c4;
      const bool live = r_ok && kp >= lo && kp <= hi;
      const uint dist = live ? pos - kp : 0u;
      const float bias = (need_rel && live && dist < EXTENT) ? ink_rel_dot16_scalar(r, rel_proj, dist) : 0.0f;
      score[f][base_e + c4] = live ? (score[f][base_e + c4] * scale + bias) * LOG2E : -INFINITY;
    }
  }
}

template <bool FINISH, bool MULTI_SUB>
inline void ink2_attn_prompt_m5u_rel_impl(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* rel_prep, const device bfloat* rel_proj, const device InkPromptSeg* segs,
    device float* part_o, device float2* part_ml, const device bfloat* sink, const device bfloat* gate,
    device bfloat* att_out, constant InkPromptArgs& a, uint3 tg, uint sg, uint lane) {
  const InkPromptSeg s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group, m0 = tg.x * PAIRS;
  const uint m = m0 + 16u * sg;
  if (m >= total) return;
  const uint kvh = tg.y, c = a.c0 + tg.z;
  const uint ref_lo_pos = uint(s.p0) + (m0 & ~127u) / group;
  const uint b_lo = a.window ? (ref_lo_pos + 1u > a.window ? ref_lo_pos + 1u - a.window : 0u) : c * a.chunk;
  const uint sg_lo_pos = uint(s.p0) + m / group;
  const uint sg_lo = a.window && sg_lo_pos + 1u > a.window ? sg_lo_pos + 1u - a.window : 0u;
  const uint sg_hi = uint(s.p0) + min(m + 15u, total - 1u) / group;
  if (b_lo > sg_hi) return;
  const uint k_hi = a.window ? sg_hi : min(b_lo + a.chunk - 1u, sg_hi);
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint row_h[2] = { m + hy, m + hy + 8u };
  const bool row_live[2] = { row_h[0] < total, row_h[1] < total };
  const uint pair_a = min(row_h[0], total - 1u), pair_b = min(row_h[1], total - 1u);
  const size_t prow_h[2] = { ink_rel_rh(s, a.heads, group, kvh, pair_a),
                             ink_rel_rh(s, a.heads, group, kvh, pair_b) };
  const uint pos_h[2] = { uint(s.p0) + pair_a / group, uint(s.p0) + pair_b / group };
  const uint win_lo_h[2] = {
    a.window && pos_h[0] + 1u > a.window ? pos_h[0] + 1u - a.window : 0u,
    a.window && pos_h[1] + 1u > a.window ? pos_h[1] + 1u - a.window : 0u,
  };
  tfp::frag<bfloat> qf[8];
  const device bfloat* qb0 = q + prow_h[0] * D;
  const device bfloat* qb1 = q + prow_h[1] * D;
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const uint col = 16u * d + hx;
    const bfloat4 q0 = row_live[0] ? *(const device bfloat4*)(qb0 + col) : z4;
    const bfloat4 q1 = row_live[1] ? *(const device bfloat4*)(qb1 + col) : z4;
    qf[d] = tfp::frag<bfloat>(q0, q1);
  }
  const size_t hb = s.off + size_t(kvh) * a.ring * D;
  const device bfloat* k_head = kc + hb;
  const device bfloat* v_head = vc + hb;
  tfp::frag<float> acc[8];
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
  tfp::frag<float> out_buf[MULTI_SUB ? 8 : 1];
  if (MULTI_SUB) {
    TF_UNROLL
    for (uint d = 0; d < 8; ++d) out_buf[d] = tfp::frag<float>(0);
  }
  float upper[2] = {-INFINITY, -INFINITY}, whole[2] = {0.0f, 0.0f};
  const uint tile_end_all = k_hi + 1u;
  const bool sg_full = (m + 15u < total);
  for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
    if (a.window && kt + KEYS <= sg_lo) continue;
    if (MULTI_SUB && !a.window && (kt - b_lo) % 1024u == 0u) {
      TF_UNROLL
      for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
      top[0] = top[1] = -INFINITY;
      mass[0] = mass[1] = 0.0f;
    }
    const uint tile_end = min(kt + KEYS, tile_end_all);
    const uint phys0 = a.window ? (kt % a.ring) : kt;
    const bool fast_tile = (kt + KEYS <= tile_end) && (!a.window || phys0 + KEYS <= a.ring);
    const device bfloat* k_tile = k_head + size_t(phys0) * D;
    const device bfloat* v_tile = v_head + size_t(phys0) * D;
    tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
    if (fast_tile) {
      ink_rel_qk_fast(qf, k_tile, hx, hy, score);
    } else {
      ink_rel_qk_safe(qf, k_head, kt, tile_end, a.ring, hx, hy, score);
    }
    const uint sub_lo = MULTI_SUB ? (b_lo + ((kt - b_lo) / 1024u) * 1024u) : b_lo;
    const uint sub_hi = sub_lo + 1023u;
    const bool far_tile = (!a.window) && sg_full && fast_tile && (kt >= sub_lo) &&
        (kt + (KEYS - 1u) <= min(sg_lo_pos, sub_hi)) && (sg_lo_pos >= kt + (KEYS - 1u) + EXTENT);
    if (far_tile) {
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) score[f][e] = (score[f][e] * a.scale + 0.0f) * LOG2E;
      }
    } else {
      TF_UNROLL
      for (uint h = 0; h < 2; ++h) {
        const uint pos = pos_h[h], lo = a.window ? win_lo_h[h] : sub_lo, hi = a.window ? pos : min(pos, sub_hi);
        ink_rel_apply_row(rel_prep, rel_proj, prow_h[h], row_live[h], a.window, pos, lo, hi, kt, hx, a.scale, h, score);
      }
    }
    tfp::frag<bfloat> p[4];
    ink_rel_softmax_rescale(score, top, mass, acc, p);
    if (fast_tile) {
      ink_rel_pv_fast(p, v_tile, hx, hy, acc);
    } else {
      ink_rel_pv_safe(p, v_head, kt, tile_end, a.ring, hx, hy, acc);
    }
    if (MULTI_SUB) {
      const bool fold_now = (!a.window && (kt - b_lo) % 1024u == 960u) || kt + KEYS > k_hi;
      if (fold_now) {
        for (uint h = 0; h < 2; ++h) {
          if (top[h] == -INFINITY) {
            if (isnan(mass[h])) {
              upper[h] = whole[h] = NAN;
              for (uint d = 0; d < 8; ++d) for (uint e = 4u * h; e < 4u * h + 4u; ++e) out_buf[d][e] = NAN;
            }
            continue;
          }
          float x, y;
          ink_rel_fold(upper[h], whole[h], top[h], mass[h], x, y);
          for (uint d = 0; d < 8; ++d) for (uint e = 4u * h; e < 4u * h + 4u; ++e) out_buf[d][e] = out_buf[d][e] * x + acc[d][e] * y;
        }
      }
    }
  }
  if (!MULTI_SUB) {
    for (uint h = 0; h < 2; ++h) {
      if (top[h] == -INFINITY) {
        if (isnan(mass[h])) {
          top[h] = mass[h] = NAN;
          for (uint d = 0; d < 8; ++d) for (uint e = 4u * h; e < 4u * h + 4u; ++e) acc[d][e] = NAN;
        }
      } else if (!isfinite(top[h])) {
        top[h] = mass[h] = NAN;
        for (uint d = 0; d < 8; ++d) for (uint e = 4u * h; e < 4u * h + 4u; ++e) acc[d][e] = NAN;
      } else {
        mass[h] = 0.0f + mass[h];
        for (uint d = 0; d < 8; ++d) for (uint e = 4u * h; e < 4u * h + 4u; ++e) acc[d][e] = 0.0f + acc[d][e];
      }
    }
  }
  if (FINISH) {
    (void)part_o; (void)part_ml;
    if (a.window == 0u) return;
    for (uint h = 0; h < 2; ++h) {
      if (!row_live[h] || b_lo > pos_h[h]) continue;
      const size_t prow = prow_h[h];
      const float sk = float(sink[prow]) * LOG2E;
      const float mf = max(top[h], sk), a0 = precise::exp2(top[h] - mf);
      const float den = mass[h] * a0 + precise::exp2(sk - mf);
      const size_t base_col = prow * D + hx;
      const uint b = 4u * h;
      TF_UNROLL
      for (uint d = 0; d < 8; ++d) {
        const size_t at = base_col + 16u * d;
        const float4 gv = float4(*(const device bfloat4*)(gate + at));
        const bfloat4 res = bfloat4(
            bfloat((acc[d][b] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.x)))),
            bfloat((acc[d][b + 1] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.y)))),
            bfloat((acc[d][b + 2] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.z)))),
            bfloat((acc[d][b + 3] * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.w)))));
        *(device bfloat4*)(att_out + at) = res;
      }
    }
    return;
  }
  (void)sink; (void)gate; (void)att_out;
  for (uint h = 0; h < 2; ++h) {
    if (!row_live[h] || b_lo > pos_h[h]) continue;
    const size_t slot = prow_h[h] * a.chunks + c - a.c0;
    const uint b = 4u * h;
    if (MULTI_SUB) {
      TF_UNROLL
      for (uint d = 0; d < 8; ++d) {
        *(device float4*)(part_o + slot * D + 16u * d + hx) =
            float4(out_buf[d][b], out_buf[d][b + 1], out_buf[d][b + 2], out_buf[d][b + 3]);
      }
      if (hx == 0u) part_ml[slot] = float2(upper[h], whole[h]);
    } else {
      TF_UNROLL
      for (uint d = 0; d < 8; ++d) {
        *(device float4*)(part_o + slot * D + 16u * d + hx) =
            float4(acc[d][b], acc[d][b + 1], acc[d][b + 2], acc[d][b + 3]);
      }
      if (hx == 0u) part_ml[slot] = float2(top[h], mass[h]);
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_m5u_rel(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkPromptArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ink2_attn_prompt_m5u_rel_impl<false, true>(q, kc, vc, rel_prep, rel_proj, segs, part_o, part_ml, nullptr, nullptr, nullptr, a, tg, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_m5u_single_rel(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkPromptArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  ink2_attn_prompt_m5u_rel_impl<false, false>(q, kc, vc, rel_prep, rel_proj, segs, part_o, part_ml, nullptr, nullptr, nullptr, a, tg, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_sliding_m5u_rel(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    const device bfloat* sink [[buffer(6)]], const device bfloat* gate [[buffer(7)]],
    device bfloat* att_out [[buffer(8)]], constant InkPromptArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  ink2_attn_prompt_m5u_rel_impl<true, false>(q, kc, vc, rel_prep, rel_proj, segs, nullptr, nullptr, sink, gate, att_out, a, tg, sg, lane);
}

// Global-only 1,024-key sub-chunk parallel M5U attention with on-the-fly relative bias and branchless far-key loop.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_w4_sub_rel(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSeg* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkPromptArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const InkPromptSeg s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group, m0 = tg.x * PAIRS;
  const uint m = m0 + 16u * sg;
  if (m >= total) return;
  const uint kvh = tg.y, c = a.c0 + tg.z;
  const uint b_lo = c * a.chunk;
  const uint sg_lo_pos = uint(s.p0) + m / group;
  const uint sg_hi = uint(s.p0) + min(m + 15u, total - 1u) / group;
  if (b_lo > sg_hi) return;
  const uint k_hi = min(b_lo + a.chunk - 1u, sg_hi);
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint row_h[2] = { m + hy, m + hy + 8u };
  const bool row_live[2] = { row_h[0] < total, row_h[1] < total };
  const uint pair_a = min(row_h[0], total - 1u), pair_b = min(row_h[1], total - 1u);
  const size_t prow_h[2] = { ink_rel_rh(s, a.heads, group, kvh, pair_a),
                             ink_rel_rh(s, a.heads, group, kvh, pair_b) };
  const uint pos_h[2] = { uint(s.p0) + pair_a / group, uint(s.p0) + pair_b / group };
  tfp::frag<bfloat> qf[8];
  const device bfloat* qb0 = q + prow_h[0] * D;
  const device bfloat* qb1 = q + prow_h[1] * D;
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const uint col = 16u * d + hx;
    const bfloat4 q0 = row_live[0] ? *(const device bfloat4*)(qb0 + col) : z4;
    const bfloat4 q1 = row_live[1] ? *(const device bfloat4*)(qb1 + col) : z4;
    qf[d] = tfp::frag<bfloat>(q0, q1);
  }
  const size_t hb = s.off + size_t(kvh) * a.ring * D;
  const device bfloat* k_head = kc + hb;
  const device bfloat* v_head = vc + hb;
  tfp::frag<float> acc[8];
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
  const uint tile_end_all = k_hi + 1u;
  const bool far_global_fast = (m + 15u < total) && (k_hi == b_lo + a.chunk - 1u) &&
      (a.chunk % KEYS == 0u) && (sg_lo_pos >= k_hi + EXTENT);
  if (far_global_fast) {
    for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
      const device bfloat* k_tile = k_head + size_t(kt) * D;
      const device bfloat* v_tile = v_head + size_t(kt) * D;
      tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
      ink_rel_qk_fast(qf, k_tile, hx, hy, score);
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) score[f][e] = (score[f][e] * a.scale + 0.0f) * LOG2E;
      }
      tfp::frag<bfloat> p[4];
      ink_rel_softmax_rescale(score, top, mass, acc, p);
      ink_rel_pv_fast(p, v_tile, hx, hy, acc);
    }
  } else {
    const uint sub_hi = b_lo + 1023u;
    for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
      const uint tile_end = min(kt + KEYS, tile_end_all);
      const bool fast_tile = (kt + KEYS <= tile_end);
      const device bfloat* k_tile = k_head + size_t(kt) * D;
      const device bfloat* v_tile = v_head + size_t(kt) * D;
      tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
      if (fast_tile) {
        ink_rel_qk_fast(qf, k_tile, hx, hy, score);
      } else {
        ink_rel_qk_safe(qf, k_head, kt, tile_end, a.ring, hx, hy, score);
      }
      TF_UNROLL
      for (uint h = 0; h < 2; ++h) {
        const uint pos = pos_h[h], hi = min(pos, sub_hi);
        ink_rel_apply_row(rel_prep, rel_proj, prow_h[h], row_live[h], 0u, pos, b_lo, hi, kt, hx, a.scale, h, score);
      }
      tfp::frag<bfloat> p[4];
      ink_rel_softmax_rescale(score, top, mass, acc, p);
      if (fast_tile) {
        ink_rel_pv_fast(p, v_tile, hx, hy, acc);
      } else {
        ink_rel_pv_safe(p, v_head, kt, tile_end, a.ring, hx, hy, acc);
      }
    }
  }
  for (uint h = 0; h < 2; ++h) {
    if (!row_live[h] || b_lo > pos_h[h]) continue;
    const size_t slot = prow_h[h] * a.chunks + c - a.c0;
    const uint b = 4u * h;
    TF_UNROLL
    for (uint d = 0; d < 8; ++d) {
      *(device float4*)(part_o + slot * D + 16u * d + hx) =
          float4(acc[d][b], acc[d][b + 1], acc[d][b + 2], acc[d][b + 3]);
    }
    if (hx == 0u) part_ml[slot] = float2(top[h], mass[h]);
  }
}
