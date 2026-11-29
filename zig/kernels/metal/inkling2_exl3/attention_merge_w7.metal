//! Wave 7 fast attention merge (TF_INK_PREFILL_ATTN_W7): 1-lane SFU exp2 reduction in 1 KB TG (128x fewer exp2, 0-ULP).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint MERGE_W7_D = 128u;
constant constexpr uint MERGE_W7_MAX_PARTS = 64u;
constant constexpr float MERGE_W7_LOG2E = 1.4426950408889634f;

struct InkMergeW7Args {
  uint heads, window, chunk, c0, chunks, subs, chunk_max, pad;
};

// Single-lane part_ml + exp2 fold via 1 KB TG; all 128 lanes FMA part_o (0-ULP vs tf_ink2_merge).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_merge_w7(
    const device float* part_o [[buffer(0)]], const device float2* part_ml [[buffer(1)]],
    const device bfloat* sink [[buffer(2)]], const device bfloat* gate [[buffer(3)]],
    const device int* rpos [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant InkMergeW7Args& a [[buffer(6)]], uint rh [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
  const uint row = rh / a.heads, pos = uint(rpos[row]);
  const uint chunk = a.chunk;
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint c_first = lo / chunk;
  const uint c_last = pos / chunk;
  threadgroup float2 sub_xy[MERGE_W7_MAX_PARTS];
  threadgroup float2 chk_xy[MERGE_W7_MAX_PARTS];
  threadgroup float final_scale[2];
  if (d == 0u) {
    float mm = -INFINITY, ll = 0.0f;
    uint sub_idx = 0u;
    for (uint c = c_first; c <= c_last; ++c) {
      float cm, cl;
      if (a.subs > 1u) {
        float sm = -INFINITY, sl = 0.0f;
        const uint last = min(a.subs - 1u, (pos - c * chunk) / 1024u);
        for (uint u = 0u; u <= last; ++u) {
          const size_t at = size_t(rh) * a.chunks + (c - a.c0) * a.subs + u;
          const float2 ml = part_ml[at];
          const float mn = max(sm, ml.x);
          const float x = precise::exp2(sm - mn), y = precise::exp2(ml.x - mn);
          sl = sl * x + ml.y * y;
          sm = mn;
          sub_xy[sub_idx++] = float2(x, y);
        }
        cm = sm; cl = sl;
      } else {
        const size_t at = size_t(rh) * a.chunks + c - (a.window ? c_first : a.c0);
        const float2 ml = part_ml[at];
        cm = ml.x; cl = ml.y;
      }
      const float mn = max(mm, cm);
      const float x = precise::exp2(mm - mn), y = precise::exp2(cm - mn);
      ll = ll * x + cl * y;
      mm = mn;
      chk_xy[c - c_first] = float2(x, y);
    }
    const float sk = float(sink[rh]) * MERGE_W7_LOG2E;
    const float mf = max(mm, sk);
    const float a0 = precise::exp2(mm - mf);
    final_scale[0] = a0;
    final_scale[1] = ll * a0 + precise::exp2(sk - mf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float o = 0.0f;
  uint sub_idx = 0u;
  for (uint c = c_first; c <= c_last; ++c) {
    float co;
    if (a.subs > 1u) {
      float so = 0.0f;
      const uint last = min(a.subs - 1u, (pos - c * chunk) / 1024u);
      for (uint u = 0u; u <= last; ++u) {
        const size_t at = size_t(rh) * a.chunks + (c - a.c0) * a.subs + u;
        const float2 xy = sub_xy[sub_idx++];
        so = so * xy.x + part_o[at * MERGE_W7_D + d] * xy.y;
      }
      co = so;
    } else {
      const size_t at = size_t(rh) * a.chunks + c - (a.window ? c_first : a.c0);
      co = part_o[at * MERGE_W7_D + d];
    }
    const float2 cxy = chk_xy[c - c_first];
    o = o * cxy.x + co * cxy.y;
  }
  const float y = o * final_scale[0] / final_scale[1];
  const float gv = float(gate[rh * MERGE_W7_D + d]);
  out[rh * MERGE_W7_D + d] = bfloat(y * (1.0f / (1.0f + precise::exp(-gv))));
}
