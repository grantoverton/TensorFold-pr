//! Single-pass 0-ULP direct GQA 3:1 decode attention (TF_INK_ATTN_GQA3_DIRECT): 0 B TG (1c) and 6.1 KB TG (2..33c).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128u, EXTENT = 1024u, DECODE_TK = 32u;
constant constexpr float LOG2E = 1.4426950408889634f;

struct InkSeg {
  int row0, n, p0, pad;
  long off;
};
struct InkBatchedSeg {
  ulong k_cache, v_cache;
  int row0, n, p0;
  uint ring;
};
struct InkAttnArgs {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
  uint rows, chunk_max;
};

inline float ink_gqa3d_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}
inline uint ink_gqa3d_decode_chunk(uint pos, uint stride, uint chunk_max) {
  uint chunk = DECODE_TK;
  const uint cap = chunk_max ? min(max(stride, 1u), 64u) : max(stride, 1u);
  while (chunk < 16384u && pos / chunk >= cap) chunk <<= 1u;
  if (chunk_max && pos >= 4096u && chunk > chunk_max) chunk = chunk_max;
  if (chunk_max) {
    const uint full = max(stride, 1u);
    while (chunk < 16384u && pos / chunk >= full) chunk <<= 1u;
  }
  return chunk;
}
inline uint ink_gqa3d_find_seg(constant InkBatchedSeg* segs, uint n_segs, uint row) {
  uint lo = 0u, hi = n_segs;
  while (lo + 1u < hi) {
    const uint mid = (lo + hi) >> 1u;
    if (int(row) < segs[mid].row0) hi = mid;
    else lo = mid;
  }
  return lo;
}

// Accumulates one KV chunk [max(lo, c*chunk), min(pos+1, (c+1)*chunk)) across all 3 GQA heads into registers.
inline void ink_gqa3_chunk(const device bfloat* kc, const device bfloat* vc, const device bfloat* tab,
    thread const float4 (&qv)[3], uint pos, uint ring, size_t prow0, uint kvh, uint lo, uint chunk, uint c,
    float scale, uint lane, thread float4 (&acc)[3], thread float (&top)[3], thread float (&total)[3]) {
  const uint from = max(lo, c * chunk), to = min(pos + 1u, (c + 1u) * chunk);
  const size_t head = size_t(kvh) * ring * D;
  for (uint g = 0u; g < 3u; ++g) {
    acc[g] = float4(0.0f);
    top[g] = -INFINITY;
    total[g] = 0.0f;
  }
  uint phys = from % ring;
  for (uint kp = from; kp < to; ++kp) {
    const size_t at = head + size_t(phys) * D + lane * 4u;
    const float4 kv = float4(*(const device bfloat4*)(kc + at));
    const float4 vv = float4(*(const device bfloat4*)(vc + at));
    const uint dist = pos - kp;
    const bool in_ext = dist < EXTENT;
    for (uint g = 0u; g < 3u; ++g) {
      const float dot_score = ink_gqa3d_warp_sum(dot(qv[g], kv));
      const float bias = in_ext ? float(tab[(prow0 + g) * EXTENT + dist]) : 0.0f;
      const float score = (dot_score * scale + bias) * LOG2E;
      const float next = max(top[g], score);
      const float a0 = precise::exp2(top[g] - next);
      const float b0 = precise::exp2(score - next);
      const bfloat p = bfloat(b0);
      total[g] = total[g] * a0 + float(p);
      acc[g] = acc[g] * a0 + float(p) * vv;
      top[g] = next;
    }
    if (++phys == ring) phys = 0u;
  }
}

// 0-B TG single-chunk direct GQA3 core: applies exact sink + sigmoid gate in registers and stores directly to out.
inline void ink_gqa3_direct1_core(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* tab, const device bfloat* sink, const device bfloat* gate, device bfloat* out,
    uint pos, uint ring, uint row, uint kvh, constant InkAttnArgs& a, uint lane) {
  const uint chunk = a.chunk ? a.chunk : ink_gqa3d_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : a.c0;
  const size_t prow0 = size_t(row) * a.heads + size_t(kvh) * 3u;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * D + lane * 4u));
  float4 acc[3];
  float top[3], total[3];
  ink_gqa3_chunk(kc, vc, tab, qv, pos, ring, prow0, kvh, lo, chunk, first, a.scale, lane, acc, top, total);
  for (uint g = 0u; g < 3u; ++g) {
    const size_t rh = prow0 + g;
    const float mn = max(-INFINITY, top[g]);
    const float x = precise::exp2(-INFINITY - mn), y0 = precise::exp2(top[g] - mn);
    const float ll = 0.0f * x + total[g] * y0;
    const float4 oo = float4(0.0f) * x + acc[g] * y0;
    const float sk = float(sink[rh]) * LOG2E, mf = max(mn, sk), a0 = precise::exp2(mn - mf);
    const float denom = ll * a0 + precise::exp2(sk - mf);
    const float4 gv = float4(*(const device bfloat4*)(gate + rh * D + lane * 4u));
    bfloat4 res;
    for (uint i = 0u; i < 4u; ++i) {
      const float yi = oo[i] * a0 / denom;
      res[i] = bfloat(yi * (1.0f / (1.0f + precise::exp(-gv[i]))));
    }
    *(device bfloat4*)(out + rh * D + lane * 4u) = res;
  }
}

// 6.1-KB TG 4-SG wave-folded 0-ULP direct GQA3 core: folds chunks in exact left-to-right order without part_o DRAM I/O.
inline void ink_gqa3_direct4_core(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* tab, const device bfloat* sink, const device bfloat* gate, device bfloat* out,
    uint pos, uint ring, uint row, uint kvh, constant InkAttnArgs& a, uint sg, uint lane,
    threadgroup float (&tg_o)[4][3][D], threadgroup float2 (&tg_ml)[4][3]) {
  const uint chunk = a.chunk ? a.chunk : ink_gqa3d_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : a.c0;
  const uint n_chunks = pos / chunk - first + 1u;
  const size_t prow0 = size_t(row) * a.heads + size_t(kvh) * 3u;
  const uint d = sg * 32u + lane;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * D + lane * 4u));
  float mm[3] = { -INFINITY, -INFINITY, -INFINITY };
  float ll[3] = { 0.0f, 0.0f, 0.0f };
  float oo[3] = { 0.0f, 0.0f, 0.0f };
  for (uint wave = 0u; wave < n_chunks; wave += 4u) {
    const uint take = min(4u, n_chunks - wave);
    if (sg < take) {
      float4 acc[3];
      float top[3], total[3];
      ink_gqa3_chunk(kc, vc, tab, qv, pos, ring, prow0, kvh, lo, chunk, first + wave + sg, a.scale, lane, acc, top, total);
      for (uint g = 0u; g < 3u; ++g) {
        if (lane == 0u) tg_ml[sg][g] = float2(top[g], total[g]);
        *(threadgroup float4*)(&tg_o[sg][g][lane * 4u]) = acc[g];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < take; ++s) {
      for (uint g = 0u; g < 3u; ++g) {
        const float2 ml = tg_ml[s][g];
        const float mn = max(mm[g], ml.x);
        const float x = precise::exp2(mm[g] - mn), y = precise::exp2(ml.x - mn);
        ll[g] = ll[g] * x + ml.y * y;
        oo[g] = oo[g] * x + tg_o[s][g][d] * y;
        mm[g] = mn;
      }
    }
    if (wave + 4u < n_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint g = 0u; g < 3u; ++g) {
    const size_t rh = prow0 + g;
    const float sk = float(sink[rh]) * LOG2E, mf = max(mm[g], sk), a0 = precise::exp2(mm[g] - mf);
    const float y = oo[g] * a0 / (ll[g] * a0 + precise::exp2(sk - mf));
    const float gv = float(gate[rh * D + d]);
    out[rh * D + d] = bfloat(y * (1.0f / (1.0f + precise::exp(-gv))));
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa_direct1(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkSeg* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device int* rseg [[buffer(8)]], device bfloat* out [[buffer(9)]],
    constant InkAttnArgs& a [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (row >= a.rows) return;
  const InkSeg s = segs[rseg[row]];
  ink_gqa3_direct1_core(q, kc + s.off, vc + s.off, tab, sink, gate, out, uint(rpos[row]), a.ring, row, kvh, a, lane);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_scalar_gqa_batched_direct1(const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    constant InkBatchedSeg* segs [[buffer(2)]], const device bfloat* sink [[buffer(3)]],
    const device bfloat* gate [[buffer(4)]], const device int* rpos [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant InkAttnArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (row >= a.rows) return;
  const InkBatchedSeg bseg = segs[ink_gqa3d_find_seg(segs, a.ring, row)];
  const device bfloat* kc = (const device bfloat*)bseg.k_cache;
  const device bfloat* vc = (const device bfloat*)bseg.v_cache;
  ink_gqa3_direct1_core(q, kc, vc, tab, sink, gate, out, uint(rpos[row]), bseg.ring, row, kvh, a, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_scalar_gqa_direct(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkSeg* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device int* rseg [[buffer(8)]], device bfloat* out [[buffer(9)]],
    constant InkAttnArgs& a [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float tg_o[4][3][D];
  threadgroup float2 tg_ml[4][3];
  const uint row = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (row >= a.rows) return;
  const InkSeg s = segs[rseg[row]];
  ink_gqa3_direct4_core(q, kc + s.off, vc + s.off, tab, sink, gate, out, uint(rpos[row]), a.ring, row, kvh, a, sg, lane, tg_o, tg_ml);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_scalar_gqa_batched_direct(const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    constant InkBatchedSeg* segs [[buffer(2)]], const device bfloat* sink [[buffer(3)]],
    const device bfloat* gate [[buffer(4)]], const device int* rpos [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant InkAttnArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float tg_o[4][3][D];
  threadgroup float2 tg_ml[4][3];
  const uint row = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (row >= a.rows) return;
  const InkBatchedSeg bseg = segs[ink_gqa3d_find_seg(segs, a.ring, row)];
  const device bfloat* kc = (const device bfloat*)bseg.k_cache;
  const device bfloat* vc = (const device bfloat*)bseg.v_cache;
  ink_gqa3_direct4_core(q, kc, vc, tab, sink, gate, out, uint(rpos[row]), bseg.ring, row, kvh, a, sg, lane, tg_o, tg_ml);
}
