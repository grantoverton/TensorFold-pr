//! Decode Wave 4 EXL3 kernels: 1-TG 256-thr ballot group+compact (2KB TG) and fused combine+mlp_post (<=8KB TG).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint W4_EXL3_ACTIVE_WORDS = 4u;
constant constexpr uint W4_EXL3_DOWN_ARG = 136u;
constant constexpr uint W4_EXL3_GU2_ARG = 140u;

struct W4GroupCompactArgs {
  uint pairs, cap, experts, gu_tiles, down_tiles, pad;
};

// Single-launch 1-TG 256-thread ballot group + EXL3 compact (2,064 B TG, 0-ULP for pairs <= 512, experts <= 128).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exl3_group_compact_1tg(
    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    constant W4GroupCompactArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort s_ids[512];
  threadgroup uint s_counts[128];
  threadgroup uint s_sg_cnt[4];
  for (uint p = t; p < a.pairs; p += 256u) {
    const uint e = ids[p];
    s_ids[p] = ushort(e < a.experts ? e : 0xFFFFu);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p0 = t * 2u;
  const uint e0 = (p0 < a.pairs) ? uint(s_ids[p0]) : 0xFFFFu;
  const uint e1 = (p0 + 1u < a.pairs) ? uint(s_ids[p0 + 1u]) : 0xFFFFu;
  if (t < a.experts) {
    uint c = 0u;
    for (uint p = 0u; p < a.pairs; ++p) c += uint(uint(s_ids[p]) == t);
    s_counts[t] = c;
    counts[t] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 128u) {
    const uint active = (t < a.experts && s_counts[t] != 0u) ? 1u : 0u;
    const uint mask = uint(simd_vote::vote_t(simd_ballot(active != 0u)));
    const uint local_off = popcount(mask & ((1u << lane) - 1u));
    if (lane == 0u) s_sg_cnt[sg] = popcount(mask);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_base = 0u;
    for (uint s = 0u; s < sg; ++s) sg_base += s_sg_cnt[s];
    if (active != 0u) meta[W4_EXL3_ACTIVE_WORDS + sg_base + local_off] = t;
    if (t == 0u) {
      const uint nactive = s_sg_cnt[0] + s_sg_cnt[1] + s_sg_cnt[2] + s_sg_cnt[3];
      meta[0] = a.gu_tiles;
      meta[1] = nactive;
      meta[2] = 1u;
      meta[W4_EXL3_DOWN_ARG] = a.down_tiles;
      meta[W4_EXL3_DOWN_ARG + 1u] = nactive;
      meta[W4_EXL3_DOWN_ARG + 2u] = 1u;
      meta[W4_EXL3_GU2_ARG] = a.gu_tiles;
      meta[W4_EXL3_GU2_ARG + 1u] = nactive;
      meta[W4_EXL3_GU2_ARG + 2u] = 2u;
    }
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (e0 < a.experts) {
    uint pos = 0u;
    for (uint q = 0u; q < p0; ++q) pos += uint(uint(s_ids[q]) == e0);
    if (pos < a.cap) members[size_t(e0) * a.cap + pos] = p0;
  }
  if (e1 < a.experts) {
    uint pos = 0u;
    for (uint q = 0u; q < p0 + 1u; ++q) pos += uint(uint(s_ids[q]) == e1);
    if (pos < a.cap) members[size_t(e1) * a.cap + pos] = p0 + 1u;
  }
}

struct W4Exl3Expert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

struct W4ConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct W4CombinePostArgs {
  ulong raw_base;
  uint topk, hidden, experts, n_segs;
};

#pragma METAL fp contract(fast)
inline float w4_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void w4_exl3_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

inline float w4_exl3_epi_term(float v, const device ushort* sv, uint n, uint signs,
                              const device half* bias, uint has_bias) {
  float out = (v * 0.08838834764831845f) * w4_exl3_scale(sv, n, signs);
  if (has_bias != 0u) out += float(bias[n]);
  return out;
}
#pragma METAL fp contract(off)

inline uint w4_route_order(const device uint* ids, uint topk, uint experts) {
  uint order = 0xffffffffu, remaining = (1u << topk) - 1u, shift = 0u;
  while (remaining != 0u) {
    uint expert = experts, slot = 0u;
    for (uint slots = remaining; slots != 0u; slots &= slots - 1u) {
      const uint j = ctz(slots), id = ids[j];
      if (id < expert) {
        expert = id;
        slot = j;
      }
    }
    if (expert == experts) break;
    order ^= (0xfu ^ slot) << shift;
    shift += 4u;
    remaining &= ~(1u << slot);
  }
  return order;
}

// Fast 1-row-per-segment fused rotate_out(down) + top-8 combine + static conv + residual (256 thr, 4 KB TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exl3_combine_mlp_post_r1(
    device const float* sums [[buffer(0)]], const device W4Exl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    const device W4ConvSeg* segs [[buffer(4)]], const device bfloat* weight [[buffer(5)]],
    const device float* partial [[buffer(6)]], device bfloat* p_out [[buffer(7)]],
    constant W4CombinePostArgs& a [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u, si = tg.y;
  if (base >= a.hidden || si >= a.n_segs) return;
  const device W4ConvSeg& seg = segs[si];
  device bfloat* hist = (device bfloat*)seg.hist0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.hidden;
  const size_t base_elem = size_t((seg.raw0 - a.raw_base) >> 1u);
  const uint row0 = uint(base_elem / w);
  const float norm = precise::sqrt(5.0f);
  threadgroup float prod[8][128];
  const ulong routes = ulong(row0) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? w4_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  if (sg < a.topk) {
    const uint slot = (order >> (4u * sg)) & 0xfu;
    if (slot != 0xfu) {
      const ulong pair = routes + slot;
      const device W4Exl3Expert* d = desc + ids[pair];
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
      w4_exl3_hadamard(v, lane);
      const float gmw = gammas[pair];
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        const float o = w4_exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
        prod[sg][lane + 32u * j] = float(bfloat(o)) * gmw;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 128u) {
    const uint c = base + t;
    const bfloat t0 = hist[c], t1 = hist[w + c], t2 = hist[2u * w + c];
    staged[c] = t0;
    staged[w + c] = t1;
    staged[2u * w + c] = t2;
    float acc = 0.0f;
    for (uint rank = 0u; rank < a.topk && rank < 8u; ++rank) {
      if (((order >> (4u * rank)) & 0xfu) == 0xfu) break;
      acc += prod[rank][t];
    }
    const bfloat t3 = bfloat(acc);
    staged[3u * w + c] = t3;
    float sum = float(t3);
    sum += float(weight[size_t(c) * 4u + 0u]) * float(t0);
    sum += float(weight[size_t(c) * 4u + 1u]) * float(t1);
    sum += float(weight[size_t(c) * 4u + 2u]) * float(t2);
    sum += float(weight[size_t(c) * 4u + 3u]) * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t idx = base_elem + c;
    p_out[idx] = bfloat(partial[idx] + float(conv_bf));
    if (seg.commit != 0u) {
      hist[c] = t1;
      hist[w + c] = t2;
      hist[2u * w + c] = t3;
    }
  }
}

// Multi-row fused rotate_out(down) + top-8 combine + static conv + residual (512 thr = 2x8 SG, 8 KB TG).
[[max_total_threads_per_threadgroup(512)]]
kernel void tf_exl3_combine_mlp_post_2x8(
    device const float* sums [[buffer(0)]], const device W4Exl3Expert* desc [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* gammas [[buffer(3)]],
    const device W4ConvSeg* segs [[buffer(4)]], const device bfloat* weight [[buffer(5)]],
    const device float* partial [[buffer(6)]], device bfloat* p_out [[buffer(7)]],
    constant W4CombinePostArgs& a [[buffer(8)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u, si = tg.y;
  if (base >= a.hidden || si >= a.n_segs) return;
  const device W4ConvSeg& seg = segs[si];
  device bfloat* hist = (device bfloat*)seg.hist0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.hidden;
  const size_t base_elem = size_t((seg.raw0 - a.raw_base) >> 1u);
  const uint row0 = uint(base_elem / w);
  const float norm = precise::sqrt(5.0f);
  threadgroup float prod[2][8][128];
  bfloat t0 = 0, t1 = 0, t2 = 0;
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  const uint c = base + t;
  if (t < 128u) {
    t0 = hist[c];
    t1 = hist[w + c];
    t2 = hist[2u * w + c];
    staged[c] = t0;
    staged[w + c] = t1;
    staged[2u * w + c] = t2;
    w0 = float(weight[size_t(c) * 4u + 0u]);
    w1 = float(weight[size_t(c) * 4u + 1u]);
    w2 = float(weight[size_t(c) * 4u + 2u]);
    w3 = float(weight[size_t(c) * 4u + 3u]);
  }
  const uint r_slot = sg >> 3u;
  const uint rank_sg = sg & 7u;
  for (uint r0 = 0u; r0 < seg.rows; r0 += 2u) {
    const uint nr = min(2u, seg.rows - r0);
    uint ord0 = 0xffffffffu, ord1 = 0xffffffffu;
    if (r_slot < nr) {
      const uint row = row0 + r0 + r_slot;
      const ulong routes = ulong(row) * a.topk;
      const uint order = simd_broadcast(lane == 0u ? w4_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
      if (rank_sg < a.topk) {
        const uint slot = (order >> (4u * rank_sg)) & 0xfu;
        if (slot != 0xfu) {
          const ulong pair = routes + slot;
          const device W4Exl3Expert* d = desc + ids[pair];
          float v[4];
          for (uint j = 0u; j < 4u; ++j) v[j] = sums[pair * a.hidden + base + lane + 32u * j];
          w4_exl3_hadamard(v, lane);
          const float gmw = gammas[pair];
          for (uint j = 0u; j < 4u; ++j) {
            const uint n = base + lane + 32u * j;
            const float o = w4_exl3_epi_term(v[j], d->sv, n, d->sv_signs, d->bias, d->has_bias);
            prod[r_slot][rank_sg][lane + 32u * j] = float(bfloat(o)) * gmw;
          }
        }
      }
      if (r_slot == 0u) ord0 = order;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128u) {
      if (nr > 1u) {
        const ulong routes1 = ulong(row0 + r0 + 1u) * a.topk;
        ord1 = simd_broadcast(lane == 0u ? w4_route_order(ids + routes1, a.topk, a.experts) : 0u, 0u);
      }
      for (uint rr = 0u; rr < nr; ++rr) {
        const uint ord = (rr == 0u) ? ord0 : ord1;
        float acc = 0.0f;
        for (uint rank = 0u; rank < a.topk && rank < 8u; ++rank) {
          if (((ord >> (4u * rank)) & 0xfu) == 0xfu) break;
          acc += prod[rr][rank][t];
        }
        const bfloat t3 = bfloat(acc);
        const uint r = r0 + rr;
        staged[size_t(3u + r) * w + c] = t3;
        float sum = float(t3);
        sum += w0 * float(t0);
        sum += w1 * float(t1);
        sum += w2 * float(t2);
        sum += w3 * float(t3);
        const bfloat conv_bf = bfloat(precise::divide(sum, norm));
        const size_t idx = base_elem + size_t(r) * w + c;
        p_out[idx] = bfloat(partial[idx] + float(conv_bf));
        t0 = t1;
        t1 = t2;
        t2 = t3;
      }
    }
    if (r0 + 2u < seg.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t < 128u && seg.commit != 0u) {
    hist[c] = t0;
    hist[w + c] = t1;
    hist[2u * w + c] = t2;
  }
}
