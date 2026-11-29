//! Real Metal pipeline loading and encoder dispatch for Inkling 2 Mini attention.
const std = @import("std");
const mtl = @import("metal");
const direct_mod = @import("attention_gqa3_direct.zig");
pub const planning = @import("attention_plan.zig");
const attention_rel = @import("attention_rel.zig");
const attn_w7 = @import("prefill_attn_w7.zig");
const gqa3_v2_mod = @import("attention_gqa3_v2.zig");
const attention_tree = @import("attention_tree.zig");
pub const Ref = direct_mod.Ref;
pub const Cache = direct_mod.Cache;
pub const RowMeta = direct_mod.RowMeta;
pub const Slot = struct { kv: Cache, ring: u32, chunk: u32 = 0, last_pos: u32 = 0, rows: u32 = 0 };
pub const BatchedCache = direct_mod.BatchedCache;
pub const Kernels = @import("attention_kernels.zig").Kernels;
fn bind(e: mtl.ComputeEncoder, refs: []const Ref, first: usize) void {
    for (refs, first..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}
/// raw holds independent q/k/v rows followed by q-side relative rows; gated sliding visits never infer K or V from Q.
pub fn prep(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, kv: Cache) void {
    e.setPipeline(k.prep);
    bind(e, &raw, 0);
    bind(e, &scales, 4);
    bind(e, &.{ meta.pos, meta.seg_of, meta.segs, q, rel, kv.k, kv.v }, 6);
    e.setValue(planning.PrepArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .global = @intFromBool(l.tau), .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor_pos = c.floor, .alpha = c.alpha, .eps = c.eps }, 13);
    e.dispatchGroups(mtl.Size.of(r.rows, r.heads + 2 * r.kv_heads, 1), mtl.Size.of(32, 1, 1));
}
/// Batched prep for up to 8 stream slots; unused slots bind safely to slots[0].
pub fn prepSlots(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, global: bool, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, slots: []const Slot) void {
    std.debug.assert(slots.len > 0 and slots.len <= planning.max_slots);
    e.setPipeline(k.prep_slots);
    bind(e, &raw, 0);
    bind(e, &scales, 4);
    bind(e, &.{ meta.pos, meta.seg_of, q, rel }, 6);
    var rings: [planning.max_slots]u32 = undefined;
    for (0..planning.max_slots) |i| {
        const s = if (i < slots.len) slots[i] else slots[0];
        e.setBuffer(s.kv.k.buf, s.kv.k.off, 10 + i);
        e.setBuffer(s.kv.v.buf, s.kv.v.off, 18 + i);
        rings[i] = s.ring;
    }
    e.setValue(planning.PrepSlotsArgs{
        .heads = r.heads,
        .kv_heads = r.kv_heads,
        .global = @intFromBool(global),
        .n_slots = @intCast(slots.len),
        .rings = rings,
        .qk_clip = c.qk_clip,
        .rel_clip = c.rel_clip,
        .floor_pos = c.floor,
        .alpha = c.alpha,
        .eps = c.eps,
    }, 26);
    e.dispatchGroups(mtl.Size.of(r.rows, r.heads + 2 * r.kv_heads, 1), mtl.Size.of(32, 1, 1));
}
pub fn relTable(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, rel: Ref, proj: Ref, tab: Ref) void {
    e.setPipeline(k.rel_table);
    bind(e, &.{ rel, proj, tab }, 0);
    e.dispatchGroups(mtl.Size.of(r.rows * r.heads, 1, 1), mtl.Size.of(256, 1, 1));
}
/// Fuses relative-bias prep into rel_table without an intermediate rel_prep round-trip.
pub fn relTableFromRaw(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, global: bool, c: planning.Prep, rpos: Ref, rel_raw: Ref, rel_scale: Ref, proj: Ref, tab: Ref) void {
    if (k.gqa3_v2d != null and r.rows <= gqa3_v2_mod.max_rows) if (k.gqa3_v2) |*v| return v.encodeRelTable(e, r, global, c, rpos, rel_raw, rel_scale, proj, tab);
    e.setPipeline(k.rel_table_from_raw.?);
    bind(e, &.{ rel_raw, rel_scale, rpos, proj, tab }, 0);
    e.setValue(planning.RelTableFromRawArgs{
        .heads = r.heads,
        .global = @intFromBool(global),
        .rel_clip = c.rel_clip,
        .floor_pos = c.floor,
        .alpha = c.alpha,
    }, 5);
    e.dispatchGroups(mtl.Size.of(r.rows * r.heads, 1, 1), mtl.Size.of(planning.rel_table_threads, 1, 1));
}
/// Fuses static K/V short-conv staging and KV cache prep with Q (and optional rel_out) prep in one launch.
pub fn staticKvConvPrep(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, global: bool, write_rel: bool, c: planning.Prep, conv_segs: Ref, kv_weights: [2]Ref, q_raw: Ref, rel_raw: Ref, scales: [2]Ref, rpos: Ref, q_out: Ref, rel_out: Ref, targets: []const planning.KvTarget) void {
    std.debug.assert(targets.len > 0 and targets.len <= planning.max_kv_targets);
    e.setPipeline(k.static_kv_conv_prep.?);
    bind(e, &.{ conv_segs, kv_weights[0], kv_weights[1], q_raw, rel_raw, scales[0], scales[1], rpos, q_out, rel_out }, 0);
    e.setBytes(std.mem.sliceAsBytes(targets), 10);
    e.setValue(planning.StaticKvConvPrepArgs{
        .heads = r.heads,
        .kv_heads = r.kv_heads,
        .global = @intFromBool(global),
        .write_rel = @intFromBool(write_rel),
        .n_segs = @intCast(targets.len),
        .qk_clip = c.qk_clip,
        .rel_clip = c.rel_clip,
        .floor_pos = c.floor,
        .alpha = c.alpha,
        .eps = c.eps,
    }, 11);
    e.dispatchGroups(mtl.Size.of(r.heads + 2 * r.kv_heads, @intCast(targets.len), 1), mtl.Size.of(32, 1, 1));
}
fn promptSlidingLaunch(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, launch: planning.Launch, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, sink: Ref, gate: Ref, out: Ref) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    e.setPipeline((if (k.w7) |w| w.sliding_w7 else null) orelse k.prompt_sliding_m5u orelse k.prompt_sliding);
    bind(e, &.{ q, kv.k, kv.v, tab, meta.segs, sink, gate, out }, 0);
    e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale }, 8);
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

/// Single-pass 0-ULP batched direct GQA3 attention writing directly to `out`; returns false if split-KV + merge stays.
pub fn attendBatchedDirect(k: *const Kernels, e: mtl.ComputeEncoder, batch: planning.BatchedLaunch, heads: u32, kv_heads: u32, stride: u32, pos: Ref, caches: []const BatchedCache, q: Ref, tab: Ref, sink: Ref, gate: Ref, out: Ref) !bool {
    if (k.gqa3_v2d) |*v| if (try v.encodeBatched(e, batch, heads, kv_heads, stride, k.decode_chunk_max, naxScale(), pos, caches, q, tab, sink, gate, out)) return true;
    const gd = &(k.gqa3_direct orelse return false);
    const mode = planning.directMode(batch.total_rows, batch.max_chunks, heads, kv_heads);
    if (mode == .none) return false;
    try direct_mod.encodeBatched(gd, e, mode, batch, heads, kv_heads, stride, k.decode_chunk_max, naxScale(), pos, caches, q, tab, sink, gate, out);
    return true;
}
fn naxScale() f32 {
    return 1.0 / @sqrt(@as(f32, planning.head_dim));
}
pub fn prepBatched(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, tau: bool, skip_rel: bool, c: planning.Prep, pos: Ref, caches: []const BatchedCache, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref) !void {
    var seg_buf: [planning.max_batched_segments]planning.BatchedSeg = undefined;
    const segs = try direct_mod.fillBatchedSegs(e, caches, mtl.ResourceUsage.read | mtl.ResourceUsage.write, &seg_buf);
    const gflags: u32 = @as(u32, @intFromBool(tau)) | (@as(u32, @intFromBool(skip_rel)) << 1);
    e.setPipeline(k.prep_batched.?);
    bind(e, &raw, 0);
    bind(e, &scales, 4);
    e.setBuffer(pos.buf, pos.off, 6);
    e.setBytes(std.mem.sliceAsBytes(segs), 7);
    bind(e, &.{ q, rel }, 8);
    e.setValue(planning.PrepArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = @intCast(caches.len), .global = gflags, .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor_pos = c.floor, .alpha = c.alpha, .eps = c.eps }, 10);
    e.dispatchGroups(mtl.Size.of(r.rows, r.heads + 2 * r.kv_heads, 1), mtl.Size.of(32, 1, 1));
}

/// Multi-segment 0-TG GQA 3:1 decode partials across up to 64 segments in one launch.
pub fn partialsBatched(k: *const Kernels, e: mtl.ComputeEncoder, launch: planning.BatchedLaunch, heads: u32, kv_heads: u32, stride: u32, pos: Ref, caches: []const BatchedCache, q: Ref, tab: Ref, part_o: Ref, part_ml: Ref) !void {
    var seg_buf: [planning.max_batched_segments]planning.BatchedSeg = undefined;
    const segs = try direct_mod.fillBatchedSegs(e, caches, mtl.ResourceUsage.read, &seg_buf);
    const cmax: u32 = if (launch.window == 0) k.decode_chunk_max else 0;
    if (launch.total_rows <= gqa3_v2_mod.max_rows) if (k.gqa3_v2) |*v| return v.encodeBatched(e, launch, heads, kv_heads, stride, k.decode_chunk_max, naxScale(), pos, segs, caches, q, tab, part_o, part_ml);
    e.setPipeline(k.decode_gqa_batched.?);
    bind(e, &.{ q, tab }, 0);
    e.setBytes(std.mem.sliceAsBytes(segs), 2);
    bind(e, &.{ part_o, part_ml, pos }, 3);
    e.setValue(planning.AttnArgs{ .heads = heads, .kv_heads = kv_heads, .ring = @intCast(caches.len), .window = launch.window, .chunk = launch.chunk, .c0 = 0, .chunks = stride, .scale = naxScale(), .rows = launch.total_rows, .chunk_max = cmax }, 6);
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

fn partialsLaunch(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, launch: planning.Launch, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, part_o: Ref, part_ml: Ref) void {
    const scale: f32 = naxScale();
    if (launch.path == .decode or launch.path == .decode_gqa) {
        const decode_chunk = if (l.window == 0) @as(u32, 0) else l.chunk;
        const cmax: u32 = if (l.window == 0) k.decode_chunk_max else 0;
        if (launch.path == .decode_gqa and r.rows <= gqa3_v2_mod.max_rows) if (k.gqa3_v2) |*v| return v.encodeSingle(e, r, l, launch, k.decode_chunk_max, scale, meta, q, kv, tab, part_o, part_ml);
        e.setPipeline(if (launch.path == .decode_gqa) k.decode_gqa.? else k.decode);
        bind(e, &.{ q, kv.k, kv.v, tab, meta.segs, part_o, part_ml, meta.pos, meta.seg_of }, 0);
        e.setValue(planning.AttnArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = decode_chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale, .rows = r.rows, .chunk_max = cmax }, 9);
    } else {
        const w4p = (if (k.w7) |w| w.w4_sub_w7 else null) orelse k.prompt_w4_sub;
        const pipe = if (launch.w4_sub) (w4p orelse k.prompt_m5u orelse k.prompt) else if (l.window == 0 and l.chunk <= planning.global_sub) (k.prompt_m5u_single orelse k.prompt) else (k.prompt_m5u orelse k.prompt);
        const eff_chunk = if (launch.w4_sub) planning.global_sub else l.chunk;
        e.setPipeline(pipe);
        bind(e, &.{ q, kv.k, kv.v, tab, meta.segs, part_o, part_ml }, 0);
        e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = eff_chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale }, 7);
    }
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

/// Batched scalar attention partials for up to 8 stream slots; unused slots bind safely to slots[0].
pub fn partialsSlots(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, window: u32, stride: u32, meta: RowMeta, q: Ref, tab: Ref, part_o: Ref, part_ml: Ref, slots: []const Slot) !void {
    std.debug.assert(slots.len > 0 and slots.len <= planning.max_slots);
    var slot_meta: [planning.max_slots]planning.SlotMeta = undefined;
    var max_slot_rows: u32 = 0;
    var max_last_pos: u32 = 0;
    var max_win_slots: u32 = 1;
    const cmax: u32 = if (window == 0) k.decode_chunk_max else 0;
    for (0..planning.max_slots) |i| {
        const s = if (i < slots.len) slots[i] else slots[0];
        const layer = planning.Layer{ .window = window, .ring = s.ring, .chunk = s.chunk, .tau = window == 0 };
        const need = planning.slotsFor(layer, @as(usize, s.last_pos) + 1);
        if (i < slots.len and need > stride) return error.Inkling2Partials;
        slot_meta[i] = .{ .ring = s.ring, .chunk = if (window == 0) @as(u32, 0) else s.chunk, .chunk_max = cmax };
        if (i < slots.len) {
            max_slot_rows = @max(max_slot_rows, if (s.rows > 0) s.rows else r.rows);
            max_last_pos = @max(max_last_pos, s.last_pos);
            max_win_slots = @max(max_win_slots, need);
        }
    }
    const scale: f32 = naxScale();
    const row_blocks = std.math.divCeil(u32, max_slot_rows, planning.decode_row_block) catch unreachable;
    const grid_chunks: u32 = if (k.decode_chunk_max == 0)
        stride
    else if (window > 0)
        @min(stride, max_win_slots)
    else
        planning.activeGlobalChunks(max_last_pos, stride, k.decode_chunk_max);
    e.setPipeline(k.decode_slots);
    bind(e, &.{ q, tab, part_o, part_ml, meta.pos, meta.seg_of }, 0);
    for (0..planning.max_slots) |i| {
        const s = if (i < slots.len) slots[i] else slots[0];
        e.setBuffer(s.kv.k.buf, s.kv.k.off, 6 + i);
        e.setBuffer(s.kv.v.buf, s.kv.v.off, 14 + i);
    }
    e.setValue(planning.AttnSlotsArgs{
        .heads = r.heads,
        .kv_heads = r.kv_heads,
        .window = window,
        .c0 = 0,
        .chunks = stride,
        .n_slots = @intCast(slots.len),
        .scale = scale,
        .rows = r.rows,
        .slots = slot_meta,
    }, 22);
    e.dispatchGroups(mtl.Size.of(@as(u32, @intCast(slots.len)) * r.kv_heads, grid_chunks, row_blocks), mtl.Size.of(planning.decode_threads, 1, 1));
}
fn mergeLaunch(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, launch: planning.Launch, meta: RowMeta, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) void {
    if (k.w7) |*w| if (attn_w7.Pipelines.canMerge(launch, l)) return w.encodeMerge(e, r, l, launch, meta, part_o, part_ml, sink, gate, out);
    if (r.rows <= gqa3_v2_mod.max_rows and (launch.path == .decode or launch.path == .decode_gqa)) if (k.gqa3_v2) |*v| return v.encodeMerge(e, r, l, launch, k.decode_chunk_max, meta, part_o, part_ml, sink, gate, out);
    const single_sliding = launch.path == .prompt and l.window > 0;
    const decode_global = (launch.path == .decode or launch.path == .decode_gqa) and l.window == 0;
    e.setPipeline(k.merge);
    bind(e, &.{ part_o, part_ml, sink, gate, meta.pos, out }, 0);
    e.setValue(planning.MergeArgs{
        .heads = r.heads,
        .window = if (single_sliding) 0 else l.window,
        .chunk = if (single_sliding) r.last_pos + 1 else if (decode_global) 0 else l.chunk,
        .c0 = 0,
        .chunks = launch.partials_rh,
        .subs = launch.subs,
        .chunk_max = if (decode_global) k.decode_chunk_max else 0,
    }, 6);
    e.dispatchGroups(mtl.Size.of(launch.merge_grid[0], 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
}

/// The partial sums of every row and head: `merge` reads them after a barrier.
pub fn partials(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, part_o: Ref, part_ml: Ref) !void {
    const launch = try planning.attendWith(r, l, stride, slots, k.attendOpts());
    partialsLaunch(k, e, r, l, launch, meta, q, kv, tab, part_o, part_ml);
}

/// The partials of `partials` merged, with the sink and gate, into each row's attention output.
pub fn merge(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    const launch = try planning.attendWith(r, l, stride, slots, k.attendOpts());
    mergeLaunch(k, e, r, l, launch, meta, part_o, part_ml, sink, gate, out);
}
pub fn attendSwaSkip(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, sink: Ref, gate: Ref, out: Ref, swa_k: Ref, swa_v: Ref, persist_lo: u32, swa_stride: u32) !void {
    const launch = try planning.attendWith(r, l, stride, slots, .{ .decode_chunk_max = k.decode_chunk_max, .prefill_m5u = true });
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    e.setPipeline(k.prompt_sliding_swa_skip.?);
    bind(e, &.{ q, kv.k, kv.v, tab, meta.segs, sink, gate, out, swa_k, swa_v }, 0);
    e.setValue(planning.SwaPromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale, .persist_lo = persist_lo, .swa_stride = swa_stride }, 10);
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

pub fn attend(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, tab: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    const launch = try planning.attendWith(r, l, stride, slots, k.attendOpts());
    if (launch.path == .prompt and l.window > 0) {
        promptSlidingLaunch(k, e, r, l, launch, meta, q, kv, tab, sink, gate, out);
        return;
    }
    if (launch.path == .decode_gqa) if (k.gqa3_v2d) |*v| if (v.encodeSingleIf(e, r, l, launch, k.decode_chunk_max, naxScale(), meta, q, kv, tab, sink, gate, out)) return;
    if (launch.path == .decode_gqa) if (k.gqa3_direct) |*gd| {
        const mode = planning.directMode(r.rows, launch.grid[1], r.heads, r.kv_heads);
        if (mode != .none) return direct_mod.encodeSingle(gd, e, mode, r, l, launch.partials_rh, k.decode_chunk_max, naxScale(), meta, q, kv, tab, sink, gate, out);
    };
    partialsLaunch(k, e, r, l, launch, meta, q, kv, tab, part_o, part_ml);
    e.barrier();
    mergeLaunch(k, e, r, l, launch, meta, part_o, part_ml, sink, gate, out);
}
pub fn attendRelOnfly(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel_prep: Ref, rel_proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    const launch = try planning.attendWith(r, l, stride, slots, k.attendOpts());
    if (attention_rel.encode(&k.rel_onfly.?, e, r, l, launch, meta.segs, q, kv, rel_prep, rel_proj, part_o, part_ml, sink, gate, out)) return;
    e.barrier();
    mergeLaunch(k, e, r, l, launch, meta, part_o, part_ml, sink, gate, out);
}
test {
    _ = @import("attention_plan.zig");
}
