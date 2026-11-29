//! Single-pass 0-ULP GQA 3:1 direct decode/verify attention pipelines and encoders (TF_INK_ATTN_GQA3_DIRECT).
const std = @import("std");
const mtl = @import("metal");
const planning = @import("attention_plan.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Cache = struct { k: Ref, v: Ref };
pub const RowMeta = struct { pos: Ref, seg_of: Ref, segs: Ref };
pub const BatchedCache = struct { k: Ref, v: Ref, row0: i32, n: i32, p0: i32, ring: u32 };

pub const Pipelines = struct {
    lib: mtl.Library,
    direct1: mtl.Pipeline,
    direct: mtl.Pipeline,
    batched_direct1: mtl.Pipeline,
    batched_direct: mtl.Pipeline,

    pub fn load(device: mtl.Device, source: []const u8) !Pipelines {
        var lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const direct1 = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_scalar_gqa_direct1", false);
        errdefer direct1.deinit();
        const direct = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_scalar_gqa_direct", false);
        errdefer direct.deinit();
        const batched_direct1 = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_scalar_gqa_batched_direct1", false);
        errdefer batched_direct1.deinit();
        const batched_direct = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_scalar_gqa_batched_direct", false);
        errdefer batched_direct.deinit();
        if (direct1.maxThreads() < planning.gqa3_threads or batched_direct1.maxThreads() < planning.gqa3_threads or
            direct.maxThreads() < planning.gqa3_direct_threads or batched_direct.maxThreads() < planning.gqa3_direct_threads)
            return error.AttentionThreads;
        return .{ .lib = lib, .direct1 = direct1, .direct = direct, .batched_direct1 = batched_direct1, .batched_direct = batched_direct };
    }

    pub fn deinit(p: *Pipelines) void {
        p.batched_direct.deinit();
        p.batched_direct1.deinit();
        p.direct.deinit();
        p.direct1.deinit();
        p.lib.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref, first: usize) void {
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, first + i);
}

pub fn fillBatchedSegs(e: mtl.ComputeEncoder, caches: []const BatchedCache, usage: usize, out: *[planning.max_batched_segments]planning.BatchedSeg) ![]const planning.BatchedSeg {
    if (caches.len == 0 or caches.len > planning.max_batched_segments) return error.Inkling2Segments;
    for (caches, 0..) |cache, i| {
        e.useResource(cache.k.buf, usage);
        if (cache.v.buf.id != cache.k.buf.id) e.useResource(cache.v.buf, usage);
        out[i] = .{
            .k_cache = try std.math.add(u64, cache.k.buf.gpuAddress(), cache.k.off),
            .v_cache = try std.math.add(u64, cache.v.buf.gpuAddress(), cache.v.off),
            .row0 = cache.row0,
            .n = cache.n,
            .p0 = cache.p0,
            .ring = cache.ring,
        };
    }
    return out[0..caches.len];
}

/// Encodes single-segment direct 0-ULP GQA3 attention directly to `out` (skipping part_o/part_ml and merge).
pub fn encodeSingle(p: *const Pipelines, e: mtl.ComputeEncoder, mode: planning.DirectMode, r: planning.Rows, l: planning.Layer, stride: u32, decode_chunk_max: u32, scale: f32, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, sink: Ref, gate: Ref, out: Ref) void {
    const chunk: u32 = if (l.window == 0) 0 else l.chunk;
    const cmax: u32 = if (l.window == 0) decode_chunk_max else 0;
    const threads: u32 = if (mode == .direct1) planning.gqa3_threads else planning.gqa3_direct_threads;
    e.setPipeline(if (mode == .direct1) p.direct1 else p.direct);
    bind(e, &.{ q, kv.k, kv.v, tab, meta.segs, sink, gate, meta.pos, meta.seg_of, out }, 0);
    e.setValue(planning.AttnArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = chunk, .c0 = 0, .chunks = stride, .scale = scale, .rows = r.rows, .chunk_max = cmax }, 10);
    e.dispatchGroups(mtl.Size.of(r.rows * r.kv_heads, 1, 1), mtl.Size.of(threads, 1, 1));
}

/// Encodes multi-segment batched direct 0-ULP GQA3 attention directly to `out` (skipping part_o/part_ml and merge).
pub fn encodeBatched(p: *const Pipelines, e: mtl.ComputeEncoder, mode: planning.DirectMode, batch: planning.BatchedLaunch, heads: u32, kv_heads: u32, stride: u32, decode_chunk_max: u32, scale: f32, pos: Ref, caches: []const BatchedCache, q: Ref, tab: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    var seg_buf: [planning.max_batched_segments]planning.BatchedSeg = undefined;
    const segs = try fillBatchedSegs(e, caches, mtl.ResourceUsage.read, &seg_buf);
    const cmax: u32 = if (batch.window == 0) decode_chunk_max else 0;
    const threads: u32 = if (mode == .direct1) planning.gqa3_threads else planning.gqa3_direct_threads;
    e.setPipeline(if (mode == .direct1) p.batched_direct1 else p.batched_direct);
    bind(e, &.{ q, tab }, 0);
    e.setBytes(std.mem.sliceAsBytes(segs), 2);
    bind(e, &.{ sink, gate, pos, out }, 3);
    e.setValue(planning.AttnArgs{ .heads = heads, .kv_heads = kv_heads, .ring = @intCast(caches.len), .window = batch.window, .chunk = batch.chunk, .c0 = 0, .chunks = stride, .scale = scale, .rows = batch.total_rows, .chunk_max = cmax }, 7);
    e.dispatchGroups(mtl.Size.of(batch.total_rows * kv_heads, 1, 1), mtl.Size.of(threads, 1, 1));
}
