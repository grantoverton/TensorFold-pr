//! Wave 4b M5U prompt attention: global-only sub-chunk parallel (>=4K keys) and SWA KV-skip sliding kernel.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128, EXTENT = 1024, KEYS = 64, PAIRS = 64;
constant constexpr float LOG2E = 1.4426950408889634f;
struct InkPromptSeg { int row0, n, p0, pad; long off; };
struct InkPromptArgs { uint heads, kv_heads, ring, window, chunk, c0, chunks; float scale; };
struct InkSwaPromptArgs {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
  uint persist_lo, swa_stride, pad0, pad1;
};

inline size_t ink_w4_rh(const thread InkPromptSeg& s, uint heads, uint group, uint kvh, uint pair) {
  return (size_t(s.row0) + pair / group) * heads + kvh * group + pair % group;
}

inline void ink_w4_rows_max(thread const tfp::frag<float>* s, thread float (&r)[2]) {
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

inline void ink_w4_rows_sum_p(thread const tfp::frag<bfloat>* p, thread float (&r)[2]) {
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

inline tfp::frag<bfloat> ink_w4_load_fast(const device bfloat* tile, uint key_off, uint col_off, uint hx, uint hy) {
  const device bfloat* q = tile + size_t(key_off + hy) * D + (col_off + hx);
  return tfp::frag<bfloat>(*(const device bfloat4*)q, *(const device bfloat4*)(q + 8u * D));
}

inline tfp::frag<bfloat> ink_w4_load_safe(const device bfloat* base, uint kt, uint tile_end, uint ring,
    uint key_off, uint col_off, uint hx, uint hy) {
  const bfloat4 z = bfloat4(bfloat(0.0f));
  const uint kp0 = kt + key_off + hy, kp1 = kp0 + 8u, col = col_off + hx;
  const bfloat4 v0 = kp0 < tile_end ? *(const device bfloat4*)(base + size_t(kp0 % ring) * D + col) : z;
  const bfloat4 v1 = kp1 < tile_end ? *(const device bfloat4*)(base + size_t(kp1 % ring) * D + col) : z;
  return tfp::frag<bfloat>(v0, v1);
}

inline tfp::frag<bfloat> ink_w4_load_swa_safe(const device bfloat* base, const device bfloat* swa_base,
    uint kt, uint tile_end, uint ring, uint p0, uint persist_lo,
    uint key_off, uint col_off, uint hx, uint hy) {
  const bfloat4 z = bfloat4(bfloat(0.0f));
  const uint kp0 = kt + key_off + hy, kp1 = kp0 + 8u, col = col_off + hx;
  bfloat4 v0 = z, v1 = z;
  if (kp0 < tile_end) {
    const bool s0 = (kp0 >= p0) && (kp0 < persist_lo);
    const device bfloat* ptr0 = s0 ? (swa_base + size_t(kp0 - p0) * D + col)
                                   : (base + size_t(kp0 % ring) * D + col);
    v0 = *(const device bfloat4*)ptr0;
  }
  if (kp1 < tile_end) {
    const bool s1 = (kp1 >= p0) && (kp1 < persist_lo);
    const device bfloat* ptr1 = s1 ? (swa_base + size_t(kp1 - p0) * D + col)
                                   : (base + size_t(kp1 % ring) * D + col);
    v1 = *(const device bfloat4*)ptr1;
  }
  return tfp::frag<bfloat>(v0, v1);
}

// Vectorized 2-byte-aligned load of 4 consecutive relative-bias bfloats at [d0-3 .. d0] (bit-exact to scalar loads).
inline bfloat4 ink_w4_load_tab4(const device bfloat* tab_row, uint d0) {
  const packed_ushort4 raw = *(const device packed_ushort4*)(tab_row + (d0 - 3u));
  return bfloat4(as_type<bfloat>(raw[3]), as_type<bfloat>(raw[2]), as_type<bfloat>(raw[1]), as_type<bfloat>(raw[0]));
}

inline void ink_w4_qk_fast(thread const tfp::frag<bfloat>* qf, const device bfloat* k_tile,
                           uint hx, uint hy, thread tfp::frag<float>* score) {
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const tfp::frag<bfloat> kb0 = ink_w4_load_fast(k_tile, 0u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb1 = ink_w4_load_fast(k_tile, 16u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[0], score[1], qf[d], kb0, kb1);
    const tfp::frag<bfloat> kb2 = ink_w4_load_fast(k_tile, 32u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb3 = ink_w4_load_fast(k_tile, 48u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[2], score[3], qf[d], kb2, kb3);
  }
}

inline void ink_w4_qk_safe(thread const tfp::frag<bfloat>* qf, const device bfloat* k_head, uint kt,
                           uint tile_end, uint ring, uint hx, uint hy, thread tfp::frag<float>* score) {
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const tfp::frag<bfloat> kb0 = ink_w4_load_safe(k_head, kt, tile_end, ring, 0u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb1 = ink_w4_load_safe(k_head, kt, tile_end, ring, 16u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[0], score[1], qf[d], kb0, kb1);
    const tfp::frag<bfloat> kb2 = ink_w4_load_safe(k_head, kt, tile_end, ring, 32u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb3 = ink_w4_load_safe(k_head, kt, tile_end, ring, 48u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[2], score[3], qf[d], kb2, kb3);
  }
}

inline void ink_w4_qk_swa_safe(thread const tfp::frag<bfloat>* qf, const device bfloat* k_head,
    const device bfloat* swa_k_head, uint kt, uint tile_end, uint ring, uint p0, uint persist_lo,
    uint hx, uint hy, thread tfp::frag<float>* score) {
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) {
    const tfp::frag<bfloat> kb0 = ink_w4_load_swa_safe(k_head, swa_k_head, kt, tile_end, ring, p0, persist_lo, 0u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb1 = ink_w4_load_swa_safe(k_head, swa_k_head, kt, tile_end, ring, p0, persist_lo, 16u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[0], score[1], qf[d], kb0, kb1);
    const tfp::frag<bfloat> kb2 = ink_w4_load_swa_safe(k_head, swa_k_head, kt, tile_end, ring, p0, persist_lo, 32u, 16u * d, hx, hy);
    const tfp::frag<bfloat> kb3 = ink_w4_load_swa_safe(k_head, swa_k_head, kt, tile_end, ring, p0, persist_lo, 48u, 16u * d, hx, hy);
    tfp::mma_16x32<false, true>(score[2], score[3], qf[d], kb2, kb3);
  }
}

inline void ink_w4_pv_fast(thread const tfp::frag<bfloat>* p, const device bfloat* v_tile,
                           uint hx, uint hy, thread tfp::frag<float>* acc) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint d = 0; d < 8; d += 2) {
      const tfp::frag<bfloat> v0 = ink_w4_load_fast(v_tile, 16u * f, 16u * d, hx, hy);
      const tfp::frag<bfloat> v1 = ink_w4_load_fast(v_tile, 16u * f, 16u * d + 16u, hx, hy);
      tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
    }
  }
}

inline void ink_w4_pv_safe(thread const tfp::frag<bfloat>* p, const device bfloat* v_head, uint kt,
                           uint tile_end, uint ring, uint hx, uint hy, thread tfp::frag<float>* acc) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint d = 0; d < 8; d += 2) {
      const tfp::frag<bfloat> v0 = ink_w4_load_safe(v_head, kt, tile_end, ring, 16u * f, 16u * d, hx, hy);
      const tfp::frag<bfloat> v1 = ink_w4_load_safe(v_head, kt, tile_end, ring, 16u * f, 16u * d + 16u, hx, hy);
      tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
    }
  }
}

inline void ink_w4_pv_swa_safe(thread const tfp::frag<bfloat>* p, const device bfloat* v_head,
    const device bfloat* swa_v_head, uint kt, uint tile_end, uint ring, uint p0, uint persist_lo,
    uint hx, uint hy, thread tfp::frag<float>* acc) {
  TF_UNROLL
  for (uint f = 0; f < 4; ++f) {
    TF_UNROLL
    for (uint d = 0; d < 8; d += 2) {
      const tfp::frag<bfloat> v0 = ink_w4_load_swa_safe(v_head, swa_v_head, kt, tile_end, ring, p0, persist_lo, 16u * f, 16u * d, hx, hy);
      const tfp::frag<bfloat> v1 = ink_w4_load_swa_safe(v_head, swa_v_head, kt, tile_end, ring, p0, persist_lo, 16u * f, 16u * d + 16u, hx, hy);
      tfp::mma_16x32<false, false>(acc[d], acc[d + 1], p[f], v0, v1);
    }
  }
}

// Global-only 1,024-key sub-chunk parallel M5U attention (0 B TG, hoisted branchless far-key fast path).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_w4_sub(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkPromptSeg* segs [[buffer(4)]], device float* part_o [[buffer(5)]], device float2* part_ml [[buffer(6)]],
    constant InkPromptArgs& a [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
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
  const size_t prow_h[2] = { ink_w4_rh(s, a.heads, group, kvh, pair_a),
                             ink_w4_rh(s, a.heads, group, kvh, pair_b) };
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
      ink_w4_qk_fast(qf, k_tile, hx, hy, score);
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) score[f][e] = (score[f][e] * a.scale + 0.0f) * LOG2E;
      }
      float peak[2] = {top[0], top[1]};
      ink_w4_rows_max(score, peak);
      float keep[2], mu_h[2];
      TF_UNROLL
      for (uint h = 0; h < 2; ++h) {
        const float mu = peak[h] == -INFINITY ? 0.0f : peak[h];
        mu_h[h] = mu;
        keep[h] = precise::exp2(top[h] - mu);
        top[h] = peak[h];
        mass[h] *= keep[h];
      }
      tfp::frag<bfloat> p[4];
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) p[f][e] = bfloat(precise::exp2(score[f][e] - mu_h[e >> 2]));
      }
      ink_w4_rows_sum_p(p, mass);
      TF_UNROLL
      for (uint d = 0; d < 8; ++d) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) acc[d][e] *= keep[e >> 2];
      }
      ink_w4_pv_fast(p, v_tile, hx, hy, acc);
    }
  } else {
    for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
      const uint tile_end = min(kt + KEYS, tile_end_all);
      const bool fast_tile = (kt + KEYS <= tile_end);
      const device bfloat* k_tile = k_head + size_t(kt) * D;
      const device bfloat* v_tile = v_head + size_t(kt) * D;
      tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
      if (fast_tile) {
        ink_w4_qk_fast(qf, k_tile, hx, hy, score);
      } else {
        ink_w4_qk_safe(qf, k_head, kt, tile_end, a.ring, hx, hy, score);
      }
      const uint sub_hi = b_lo + 1023u;
      TF_UNROLL
      for (uint h = 0; h < 2; ++h) {
        const bool r_ok = row_live[h];
        const uint pos = pos_h[h], hi = min(pos, sub_hi);
        const device bfloat* tab_row = tab + prow_h[h] * EXTENT;
        if (r_ok && kt >= b_lo && kt + (KEYS - 1u) <= hi) {
          if (pos >= kt + (KEYS - 1u) + EXTENT) {
            TF_UNROLL
            for (uint f = 0; f < 4; ++f) {
              const uint base_e = 4u * h;
              TF_UNROLL
              for (uint c4 = 0; c4 < 4; ++c4) score[f][base_e + c4] = (score[f][base_e + c4] * a.scale + 0.0f) * LOG2E;
            }
          } else if (pos < kt + EXTENT) {
            TF_UNROLL
            for (uint f = 0; f < 4; ++f) {
              const uint kp0 = kt + 16u * f + hx;
              const bfloat4 tv = ink_w4_load_tab4(tab_row, pos - kp0);
              const uint base_e = 4u * h;
              score[f][base_e + 0] = (score[f][base_e + 0] * a.scale + float(tv[0])) * LOG2E;
              score[f][base_e + 1] = (score[f][base_e + 1] * a.scale + float(tv[1])) * LOG2E;
              score[f][base_e + 2] = (score[f][base_e + 2] * a.scale + float(tv[2])) * LOG2E;
              score[f][base_e + 3] = (score[f][base_e + 3] * a.scale + float(tv[3])) * LOG2E;
            }
          } else {
            TF_UNROLL
            for (uint f = 0; f < 4; ++f) {
              const uint kp0 = kt + 16u * f + hx;
              const uint base_e = 4u * h;
              TF_UNROLL
              for (uint c4 = 0; c4 < 4; ++c4) {
                const uint dist = pos - (kp0 + c4);
                const float bias = dist < EXTENT ? float(tab_row[dist]) : 0.0f;
                score[f][base_e + c4] = (score[f][base_e + c4] * a.scale + bias) * LOG2E;
              }
            }
          }
        } else {
          TF_UNROLL
          for (uint f = 0; f < 4; ++f) {
            const uint kp0 = kt + 16u * f + hx;
            const uint base_e = 4u * h;
            TF_UNROLL
            for (uint c4 = 0; c4 < 4; ++c4) {
              const uint kp = kp0 + c4;
              const bool live = r_ok && kp >= b_lo && kp <= hi;
              const uint dist = live ? pos - kp : 0u;
              const float bias = live && dist < EXTENT ? float(tab_row[dist]) : 0.0f;
              score[f][base_e + c4] = live ? (score[f][base_e + c4] * a.scale + bias) * LOG2E : -INFINITY;
            }
          }
        }
      }
      float peak[2] = {top[0], top[1]};
      ink_w4_rows_max(score, peak);
      float keep[2], mu_h[2];
      TF_UNROLL
      for (uint h = 0; h < 2; ++h) {
        const float mu = peak[h] == -INFINITY ? 0.0f : peak[h];
        mu_h[h] = mu;
        keep[h] = precise::exp2(top[h] - mu);
        top[h] = peak[h];
        mass[h] *= keep[h];
      }
      tfp::frag<bfloat> p[4];
      TF_UNROLL
      for (uint f = 0; f < 4; ++f) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) p[f][e] = bfloat(precise::exp2(score[f][e] - mu_h[e >> 2]));
      }
      ink_w4_rows_sum_p(p, mass);
      TF_UNROLL
      for (uint d = 0; d < 8; ++d) {
        TF_UNROLL
        for (uint e = 0; e < 8; ++e) acc[d][e] *= keep[e >> 2];
      }
      if (fast_tile) {
        ink_w4_pv_fast(p, v_tile, hx, hy, acc);
      } else {
        ink_w4_pv_safe(p, v_head, kt, tile_end, a.ring, hx, hy, acc);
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

// Sliding 64-pair 0-TG M5U prompt attention reading non-persistent keys [p0, persist_lo) from SLC-hot swa_k/swa_v.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_sliding_swa_skip(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkPromptSeg* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], device bfloat* att_out [[buffer(7)]],
    const device bfloat* swa_k [[buffer(8)]], const device bfloat* swa_v [[buffer(9)]],
    constant InkSwaPromptArgs& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const InkPromptSeg s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group, m0 = tg.x * PAIRS;
  const uint m = m0 + 16u * sg;
  if (m >= total) return;
  const uint kvh = tg.y, p0_seg = uint(s.p0);
  const uint ref_lo_pos = p0_seg + (m0 & ~127u) / group;
  const uint b_lo = ref_lo_pos + 1u > a.window ? ref_lo_pos + 1u - a.window : 0u;
  const uint sg_lo_pos = p0_seg + m / group;
  const uint sg_lo = sg_lo_pos + 1u > a.window ? sg_lo_pos + 1u - a.window : 0u;
  const uint sg_hi = p0_seg + min(m + 15u, total - 1u) / group;
  if (b_lo > sg_hi) return;
  const uint k_hi = sg_hi;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint row_h[2] = { m + hy, m + hy + 8u };
  const bool row_live[2] = { row_h[0] < total, row_h[1] < total };
  const uint pair_a = min(row_h[0], total - 1u), pair_b = min(row_h[1], total - 1u);
  const size_t prow_h[2] = { ink_w4_rh(s, a.heads, group, kvh, pair_a),
                             ink_w4_rh(s, a.heads, group, kvh, pair_b) };
  const uint pos_h[2] = { p0_seg + pair_a / group, p0_seg + pair_b / group };
  const uint win_lo_h[2] = {
    pos_h[0] + 1u > a.window ? pos_h[0] + 1u - a.window : 0u,
    pos_h[1] + 1u > a.window ? pos_h[1] + 1u - a.window : 0u,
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
  const size_t swa_hb = size_t(kvh) * a.swa_stride * D;
  const device bfloat* swa_k_head = swa_k + swa_hb;
  const device bfloat* swa_v_head = swa_v + swa_hb;
  tfp::frag<float> acc[8];
  TF_UNROLL
  for (uint d = 0; d < 8; ++d) acc[d] = tfp::frag<float>(0);
  float top[2] = {-INFINITY, -INFINITY}, mass[2] = {0.0f, 0.0f};
  const uint tile_end_all = k_hi + 1u;
  for (uint kt = b_lo; kt <= k_hi; kt += KEYS) {
    if (kt + KEYS <= sg_lo) continue;
    const uint tile_end = min(kt + KEYS, tile_end_all);
    const bool all_swa = (kt >= p0_seg) && (tile_end <= a.persist_lo);
    const bool any_swa = (tile_end > p0_seg) && (kt < a.persist_lo);
    const bool full_tile = (kt + KEYS <= tile_end);
    const uint phys0 = kt % a.ring;
    const bool fast_swa = all_swa && full_tile;
    const bool fast_ring = (!any_swa) && full_tile && (phys0 + KEYS <= a.ring);
    const device bfloat* k_tile = fast_swa ? (swa_k_head + size_t(kt - p0_seg) * D) : (k_head + size_t(phys0) * D);
    const device bfloat* v_tile = fast_swa ? (swa_v_head + size_t(kt - p0_seg) * D) : (v_head + size_t(phys0) * D);
    tfp::frag<float> score[4] = {tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0), tfp::frag<float>(0)};
    if (fast_swa || fast_ring) {
      ink_w4_qk_fast(qf, k_tile, hx, hy, score);
    } else if (!any_swa) {
      ink_w4_qk_safe(qf, k_head, kt, tile_end, a.ring, hx, hy, score);
    } else {
      ink_w4_qk_swa_safe(qf, k_head, swa_k_head, kt, tile_end, a.ring, p0_seg, a.persist_lo, hx, hy, score);
    }
    TF_UNROLL
    for (uint h = 0; h < 2; ++h) {
      const bool r_ok = row_live[h];
      const uint pos = pos_h[h], lo = win_lo_h[h], hi = pos;
      const device bfloat* tab_row = tab + prow_h[h] * EXTENT;
      if (r_ok && kt >= lo && kt + (KEYS - 1u) <= hi) {
        TF_UNROLL
        for (uint f = 0; f < 4; ++f) {
          const uint kp0 = kt + 16u * f + hx;
          const bfloat4 tv = ink_w4_load_tab4(tab_row, pos - kp0);
          const uint base_e = 4u * h;
          score[f][base_e + 0] = (score[f][base_e + 0] * a.scale + float(tv[0])) * LOG2E;
          score[f][base_e + 1] = (score[f][base_e + 1] * a.scale + float(tv[1])) * LOG2E;
          score[f][base_e + 2] = (score[f][base_e + 2] * a.scale + float(tv[2])) * LOG2E;
          score[f][base_e + 3] = (score[f][base_e + 3] * a.scale + float(tv[3])) * LOG2E;
        }
      } else {
        TF_UNROLL
        for (uint f = 0; f < 4; ++f) {
          const uint kp0 = kt + 16u * f + hx;
          const uint base_e = 4u * h;
          TF_UNROLL
          for (uint c4 = 0; c4 < 4; ++c4) {
            const uint kp = kp0 + c4;
            const bool live = r_ok && kp >= lo && kp <= hi;
            const uint dist = live ? pos - kp : 0u;
            const float bias = live && dist < EXTENT ? float(tab_row[dist]) : 0.0f;
            score[f][base_e + c4] = live ? (score[f][base_e + c4] * a.scale + bias) * LOG2E : -INFINITY;
          }
        }
      }
    }
    float peak[2] = {top[0], top[1]};
    ink_w4_rows_max(score, peak);
    float keep[2], mu_h[2];
    TF_UNROLL
    for (uint h = 0; h < 2; ++h) {
      const float mu = peak[h] == -INFINITY ? 0.0f : peak[h];
      mu_h[h] = mu;
      keep[h] = precise::exp2(top[h] - mu);
      top[h] = peak[h];
      mass[h] *= keep[h];
    }
    tfp::frag<bfloat> p[4];
    TF_UNROLL
    for (uint f = 0; f < 4; ++f) {
      TF_UNROLL
      for (uint e = 0; e < 8; ++e) p[f][e] = bfloat(precise::exp2(score[f][e] - mu_h[e >> 2]));
    }
    ink_w4_rows_sum_p(p, mass);
    TF_UNROLL
    for (uint d = 0; d < 8; ++d) {
      TF_UNROLL
      for (uint e = 0; e < 8; ++e) acc[d][e] *= keep[e >> 2];
    }
    if (fast_swa || fast_ring) {
      ink_w4_pv_fast(p, v_tile, hx, hy, acc);
    } else if (!any_swa) {
      ink_w4_pv_safe(p, v_head, kt, tile_end, a.ring, hx, hy, acc);
    } else {
      ink_w4_pv_swa_safe(p, v_head, swa_v_head, kt, tile_end, a.ring, p0_seg, a.persist_lo, hx, hy, acc);
    }
  }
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
}
