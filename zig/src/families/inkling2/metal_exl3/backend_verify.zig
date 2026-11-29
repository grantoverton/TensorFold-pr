//! Decode queueing, tree/plain verify, keep and stream release for Inkling 2 Metal EXL3 backend.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const snapshot = @import("snapshot.zig");
const dspark = @import("dspark.zig");
const dspark_state = @import("dspark_state.zig");
const dflash2 = @import("dflash2.zig");
const df2_tree = @import("../dflash2_tree.zig");
const readout_trace = @import("readout_trace.zig");
const twodsd_tick = @import("twodsd_tick.zig");
const twodsd_x = @import("twodsd_x.zig");
const twodsd_df2 = @import("twodsd_df2.zig");
const twodsd = @import("../twodsd.zig");
const cfg = @import("../config.zig");
const sample_plan = @import("../sample_plan.zig");
const sample_mod = @import("sample.zig");
const prefill_warm = @import("../prefill_warm.zig");
const be = lanes.backend;
const be_base = @import("backend.zig");
const Metal = be_base.Metal;
const SavedSnap = be_base.SavedSnap;
const SlotReq = be_base.SlotReq;
const BatchPlan = be_base.BatchPlan;
const ring = be_base.ring;
const meta_slots = be_base.meta_slots;
const sharedDrafts = be_base.sharedDrafts;
const cast = Metal.cast;
const sampled = Metal.sampled;
const minMaskWords = be_base.minMaskWords;
const maskStride = be_base.maskStride;
const heldWindowValid = be_base.heldWindowValid;
const planVerifyBatchWith = be_base.planVerifyBatchWith;
const greedyArgmax = be_base.greedyArgmax;
const firstLogprobRow = be_base.firstLogprobRow;
const logprobRow = @import("backend_prefill.zig").logprobRow;

pub fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
    return cast(ptr).firstSlot(stream, position, &.{});
}

pub fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
    return cast(ptr).firstSlot(stream, position, mask);
}

pub fn firstSlot(self: *Metal, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
    try self.drain();
    const cache = try self.cacheOf(stream);
    if (position != cache.len or cache.pending != null) return error.InvalidInklingPosition;
    if (mask.len > 0 and mask.len < minMaskWords(self.vocab())) return error.InvalidInklingMask;
    const token = try self.draw(self.logits(cache), stream.sampling, position, mask);
    cache.first_token = token;
    return self.put(token);
}

pub fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, what: be.Feed, position: u64) !u64 {
    const self = cast(ptr);
    const cache = try self.cacheOf(stream);
    if (position != cache.len + 1 or cache.pending != null) return error.InvalidInklingPosition;
    const generation = if (self.prepared) self.nextTapGeneration() else 0;
    const taps: ?st.Ref = if (self.prepared) .{ .buf = self.scratch.taps.? } else null;
    if (sampled(stream.sampling) == null and stream.logprobs == null) {
        const in_h: u64 = switch (what) {
            .handle => |h| blk: {
                if (h >= self.next) return error.InvalidInklingTokenHandle;
                break :blk h;
            },
            .value => |v| blk: {
                if (v >= self.vocab()) return error.InvalidInklingToken;
                break :blk self.put(v);
            },
        };
        if (self.df2) |t| if (t.drafter) |d| if (self.caches.count() == 1 and self.trace == null) {
            // TF_INK_2DSD_DF2: ticks until this row's last pass reads out; later blocks stay in flight
            while (self.flights.items.len > 0) try self.land();
            try self.flushCommit(cache);
            const token = try self.read(in_h);
            const last = stream.prompt_len + @as(usize, stream.max_new) -| 2;
            const lane = try dflash2.Drafter.direct.lane(d, stream);
            return self.put(try t.next(self.model, cache, token, last, lane, null));
        } else if (t.cache != null) try t.drop(self.model);
        if (self.c0) |c| {
            const alive = c.cache == cache;
            if (!self.prepared and self.trace == null and self.c0_gate.row(@intFromPtr(stream), alive)) {
                // TF_INK_2DSD_C0: ticks until this row's last pass has read out.
                if (!alive) {
                    self.c0_run_from = c.stats.tokens;
                    self.c0_starts += 1;
                }
                while (self.flights.items.len > 0) try self.land();
                try self.flushCommit(cache);
                const token = try self.read(in_h);
                const last = stream.prompt_len + @as(usize, stream.max_new) -| 2;
                return self.put(try c.next(self.model, cache, token, last, null));
            }
            // a plain row at full depth; ticks of another stream, if any, end here
            if (c.cache != null) {
                self.c0_gate.other(c.stats.tokens - self.c0_run_from);
                _ = self.c0_gate.row(@intFromPtr(stream), false);
                try c.drop(self.model);
            }
        }
        if (self.trace) |t| {
            // side work on the row about to run: the stream is as it was when this returns
            try self.drain();
            try self.flushCommit(cache);
            _ = try t.readouts(self.model, cache, self.slotOf(in_h));
        }
        if (self.flights.items.len >= meta_slots) try self.land();
        const out = self.take();
        const meta_slot = self.meta_cursor % meta_slots;
        self.meta_cursor +%= 1;
        var cb: mtl.CommandBuffer = undefined;
        try fwd.run(self.model, &self.scratch, cache, &.{0}, .{ .ids = self.slotOf(in_h), .meta = self.metaOf(meta_slot), .taps = taps, .logits_mode = .argmax, .argmax_out = self.slotOf(out), .flight = &cb });
        self.flights.append(self.gpa, .{ .end = out + 1, .cb = cb }) catch |err| {
            cb.wait();
            cb.release();
            return err;
        };
        cache.first_token = null;
        if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
        cache.len += 1;
        if (self.trace) |t| t.record(@intFromPtr(stream), cache.len - 1, self.tokens.slice(u32, ring)[in_h % ring], try self.read(out));
        return out;
    }
    if (self.c0 == null and self.df2 == null and sample_plan.canGpuSample(self.model.gpu_sample != null, stream.sampling, false, stream.logprobs != null, stream.penalties.active(), false)) {
        const in_h: u64 = switch (what) {
            .handle => |h| blk: {
                if (h >= self.next) return error.InvalidInklingTokenHandle;
                break :blk h;
            },
            .value => |v| blk: {
                if (v >= self.vocab()) return error.InvalidInklingToken;
                break :blk self.put(v);
            },
        };
        if (self.trace) |t| t.skip(.{ .sampled = 1 });
        if (self.flights.items.len >= meta_slots) try self.land();
        const out = self.take();
        const meta_slot = self.meta_cursor % meta_slots;
        self.meta_cursor +%= 1;
        const row_cfg = [1]sample_plan.RowParams{sample_plan.rowParamsFrom(stream.sampling.?, @intCast(position))};
        var cb: mtl.CommandBuffer = undefined;
        try fwd.run(self.model, &self.scratch, cache, &.{0}, .{ .ids = self.slotOf(in_h), .meta = self.metaOf(meta_slot), .taps = taps, .sample = .{ .rows = &row_cfg, .out_ids = self.slotOf(out), .write_logits = false }, .flight = &cb });
        self.flights.append(self.gpa, .{ .end = out + 1, .cb = cb }) catch |err| {
            cb.wait();
            cb.release();
            return err;
        };
        cache.first_token = null;
        if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
        cache.len += 1;
        return out;
    }
    try self.drain();
    if (self.trace) |t| t.skip(.{ .sampled = 1 });
    const token = switch (what) {
        .handle => |h| try self.read(h),
        .value => |v| v,
    };
    if (token >= self.vocab()) return error.InvalidInklingToken;
    try fwd.run(self.model, &self.scratch, cache, &.{token}, .{ .taps = taps });
    cache.first_token = null;
    if (self.prepared) cache.tap = .{ .buf = self.scratch.taps, .start = @intCast(cache.len), .rows = 1, .gen = generation };
    cache.len += 1;
    return self.put(try self.draw(self.logits(cache), stream.sampling, position, &.{}));
}

pub fn read(self: *Metal, handle: u64) !u32 {
    if (handle >= self.next) return error.InvalidInklingTokenHandle;
    while (handle >= self.landed and self.flights.items.len > 0) try self.land();
    const token = self.tokens.slice(u32, ring)[handle % ring];
    if (token >= self.vocab()) return error.InvalidInklingToken;
    return token;
}

pub fn readFn(ptr: *anyopaque, handle: u64) !u32 {
    return cast(ptr).read(handle);
}

pub fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
    const self = cast(ptr);
    try self.drain();
    const cache = try self.cacheOf(stream);
    return firstLogprobRow(self.logits(cache), cache.first_token, stream.logprobs orelse 0);
}

pub fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
    const self = cast(ptr);
    try self.drain();
    if (windows.len != out.len or windows.len > st.batch_rows) return error.InvalidInklingWindows;
    if (windows.len == 0) return;
    const x = self.x orelse return self.verifyPlain(windows, out);
    // TF_INK_2DSD_X: the rows that may run as ticks, then the others in one full-depth forward as ever.
    var plain_w: [st.batch_rows]be.Window = undefined;
    var plain_o: [st.batch_rows]be.Verified = undefined;
    var caches: [twodsd_x.max_lanes]*st.Cache = undefined;
    var at: [twodsd_x.max_lanes]usize = undefined;
    var n_plain: usize = 0;
    var n_x: usize = 0;
    for (windows, 0..) |w, i| for (windows[0..i]) |prev| if (prev.stream == w.stream) return error.InklingWindowAlreadyOpen;
    const gated = x.gate.engages(windows.len) and !self.prepared and self.trace == null;
    for (windows, out, 0..) |w, o, i| {
        const cache = try self.cacheRaw(w.stream);
        self.x_rows += w.rows();
        if (gated) self.x_gated_rows += w.rows();
        const eligible = gated and n_x < twodsd_x.max_lanes and w.rows() == 1 and w.parents == null and w.masks.len == 0 and o.sampled.len == 1 and o.drafts.len == 0 and o.rows.len == 0 and w.positions.len == 1 and w.positions[0] == cache.len + 1 and sampled(w.stream.sampling) == null and w.stream.logprobs == null;
        const last = w.stream.prompt_len + @as(usize, w.stream.max_new) -| 2;
        if (eligible) try self.flushCommit(cache);
        if (try x.admit(self.model, cache, w.pending, last, eligible)) {
            caches[n_x] = cache;
            at[n_x] = i;
            n_x += 1;
        } else {
            plain_w[n_plain] = w;
            plain_o[n_plain] = o;
            n_plain += 1;
        }
    }
    if (n_plain > 0) try self.verifyPlain(plain_w[0..n_plain], plain_o[0..n_plain]);
    if (n_x == 0) return;
    var next: [twodsd_x.max_lanes]u32 = undefined;
    x.round(self.model, caches[0..n_x], next[0..n_x]) catch |err| {
        for (plain_w[0..n_plain]) |w| (self.cacheRaw(w.stream) catch continue).rollback(self.model.queue) catch {};
        return err;
    };
    for (at[0..n_x], next[0..n_x]) |i, z| out[i].sampled[0] = z;
}

/// The windows of a round in one full-depth forward.
pub fn verifyPlain(self: *Metal, windows: []const be.Window, out: []be.Verified) !void {
    var segments: [st.batch_rows]fwd.Segment = undefined;
    var tree_metas: [st.batch_rows]df2_tree.TreeMeta = undefined;
    var reqs: [st.batch_rows]SlotReq = undefined;
    var strides: [st.batch_rows]usize = undefined;
    var ids: [st.batch_rows]u32 = undefined;
    var id_copies: [st.batch_rows]fwd.IdCopy = undefined;
    var n_id_copies: usize = 0;
    var total: usize = 0;
    var begun: usize = 0;
    errdefer {
        for (segments[0..begun]) |seg| seg.cache.rollback(self.model.queue) catch {};
        if (self.drafter) |dr| if (dr == .dflash2) dr.dflash2.settleHold() catch {};
    }
    const has_df2 = self.drafter != null and self.drafter.? == .dflash2;
    for (windows, out, 0..) |w, o, i| {
        const rows = w.rows();
        const held_ok = heldWindowValid(w.held, w.tokens.len, has_df2);
        if (rows == 0 or rows > st.window_rows or total + rows > st.batch_rows or (w.parents != null and w.held > 0) or !held_ok or o.sampled.len != rows or o.drafts.len != rows - 1 or w.positions.len != rows) return error.UnsupportedInklingWindow;
        strides[i] = try maskStride(w.masks.len, rows, self.vocab());
        const cache = try self.cacheRaw(w.stream);
        if (cache.pending != null) return error.InklingWindowAlreadyOpen;
        for (segments[0..i]) |prev| if (prev.cache == cache) return error.InklingWindowAlreadyOpen;
        if (w.parents) |parents| {
            if (parents.len != rows) return error.UnsupportedInklingWindow;
            tree_metas[i] = try df2_tree.buildMeta(parents, @intCast(cache.len));
            for (w.positions, 0..) |p, r| if (p != cache.len + tree_metas[i].depths[r] + 1) return error.InvalidInklingPosition;
            segments[i] = .{ .cache = cache, .rows = rows, .tree = &tree_metas[i] };
        } else {
            for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidInklingPosition;
            segments[i] = .{ .cache = cache, .rows = rows };
        }
        reqs[i] = .{ .rows = rows, .sampling = w.stream.sampling, .has_masks = strides[i] > 0, .has_logprobs = w.stream.logprobs != null or o.rows.len > 0, .has_penalties = w.stream.penalties.active() };
        ids[total] = w.pending;
        if (w.held > 0) {
            const df2 = self.drafter.?.dflash2;
            if (df2.gpuHeld(w.stream)) |ref| {
                if (w.held > ref.depth) return error.DraftHeldFewer;
                @memset(ids[total + 1 ..][0..w.held], 0);
                id_copies[n_id_copies] = .{ .src = ref.buf, .src_off = ref.off, .dst_row = total + 1, .count = w.held };
                n_id_copies += 1;
            } else try df2.copyHeld(w.stream, ids[total + 1 ..][0..w.held]);
        } else @memcpy(ids[total + 1 ..][0..w.tokens.len], w.tokens);
        total += rows;
    }
    const gpu_sample_on = self.model.gpu_sample != null;
    const batch = planVerifyBatchWith(reqs[0..windows.len], gpu_sample_on);
    if (self.trace) |t| {
        var skipped: readout_trace.Untraced = .{};
        for (segments[0..windows.len]) |seg| {
            if (seg.rows > 1) skipped.drafted += seg.rows else skipped.shared += 1;
        }
        t.skip(skipped);
    }
    for (segments[0..windows.len], windows) |seg, w| {
        try seg.cache.beginStage(seg.rows);
        if (w.parents) |parents| {
            seg.cache.pending_is_tree = true;
            @memcpy(seg.cache.pending_parents[0..seg.rows], parents);
        }
        begun += 1;
    }
    const generation = if (self.prepared) self.nextTapGeneration() else 0;
    const taps: ?st.Ref = if (self.prepared) .{ .buf = self.scratch.taps.? } else null;
    var row_cfgs: [st.batch_rows]sample_plan.RowParams = undefined;
    if (batch.gpu_sample) {
        var rbase: usize = 0;
        for (windows, reqs[0..windows.len]) |w, req| {
            const can_argmax = sampled(req.sampling) == null and !req.has_masks;
            const can_gpu = sample_plan.canGpuSample(gpu_sample_on, req.sampling, req.has_masks, req.has_logprobs, req.has_penalties, req.has_logit_bias);
            for (0..req.rows) |r| {
                row_cfgs[rbase + r] = if (can_gpu)
                    sample_plan.rowParamsFrom(req.sampling.?, @intCast(w.positions[r]))
                else if (can_argmax)
                    sample_plan.greedyRowParams()
                else
                    sample_plan.inactiveRowParams();
            }
            rbase += req.rows;
        }
    }
    const sample_run: ?sample_mod.Run = if (batch.gpu_sample) .{ .rows = row_cfgs[0..total], .out_ids = .{ .buf = self.scratch.argmax_ids, .off = 0 }, .write_logits = batch.write_logits } else null;
    try fwd.runShared(self.model, &self.scratch, segments[0..windows.len], ids[0..total], .{ .all = true, .taps = taps, .logits_mode = batch.mode, .sample = sample_run, .id_copies = id_copies[0..n_id_copies] });
    if (self.drafter) |dr| if (dr == .dflash2) try dr.dflash2.finishGpuHold();
    const verified_ids = self.scratch.ids.slice(u32, total);
    const all: []const f32 = if (batch.write_logits) self.scratch.logits_all.slice(f32, total * self.vocab()) else &.{};
    const gpu_ids: []const u32 = if (batch.gpu_sample or batch.mode != .logits) self.scratch.argmax_ids.slice(u32, total) else &.{};
    var base: usize = 0;
    for (windows, out, segments[0..windows.len], strides[0..windows.len], reqs[0..windows.len]) |w, o, seg, words, req| {
        seg.cache.first_token = null;
        if (self.prepared) seg.cache.tap = .{ .buf = self.scratch.taps, .off = base * st.feature_row_bytes, .start = @intCast(seg.cache.len), .rows = seg.rows, .gen = generation };
        if (w.held > 0) @memcpy(o.drafts, verified_ids[base + 1 ..][0..w.held]) else @memcpy(o.drafts, w.tokens);
        const can_argmax = sampled(w.stream.sampling) == null and words == 0;
        const can_gpu = can_argmax or sample_plan.canGpuSample(gpu_sample_on, req.sampling, req.has_masks, req.has_logprobs, req.has_penalties, req.has_logit_bias);
        for (0..seg.rows) |r| {
            const l: []const f32 = if (batch.write_logits) all[(base + r) * self.vocab() ..][0..self.vocab()] else &.{};
            const mask = if (words > 0) w.masks[r * words ..][0..words] else &.{};
            o.sampled[r] = if (can_gpu) gpu_ids[base + r] else try self.draw(l, w.stream.sampling, w.positions[r], mask);
            if (o.rows.len == seg.rows) o.rows[r] = logprobRow(l, o.sampled[r], w.stream.logprobs orelse 0);
        }
        if (batch.write_logits) @memcpy(seg.cache.logits.slice(f32, self.vocab()), all[(base + seg.rows - 1) * self.vocab() ..][0..self.vocab()]);
        base += seg.rows;
    }
}

pub fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const self = cast(ptr);
    try self.drain();
    if (windows.len != paths.len or windows.len > st.batch_rows) return error.InvalidInklingWindows;
    const KeepItem = struct { cache: *st.Cache, path: []const u32, is_tree: bool, tree_dt: df2_tree.DeferredTreeCommit };
    var items: [st.batch_rows]KeepItem = undefined;
    var n: usize = 0;
    var need_commit = false;
    for (windows, paths, 0..) |w, path, i| {
        const cache = try self.cacheRaw(w.stream);
        for (windows[0..i]) |prev| if (prev.stream == w.stream) return error.UnsupportedInklingWindow;
        if (self.x) |x| if (x.took(cache)) {
            // TF_INK_2DSD_X ran the row: the stream is already one longer
            if (path.len != 1 or path[0] != 0 or w.rows() != 1 or cache.pending != null) return error.UnsupportedInklingWindow;
            continue;
        };
        if (path.len == 0 or path.len > w.rows() or cache.pending == null or cache.pending.? != w.rows()) return error.UnsupportedInklingWindow;
        var tree_dt: df2_tree.DeferredTreeCommit = undefined;
        if (cache.pending_is_tree) {
            try df2_tree.validatePath(cache.pending_parents[0..w.rows()], path);
            tree_dt = .{ .conv_idx = try df2_tree.commitConvIndices(path), .base_pos = @intCast(cache.len), .path_len = @intCast(path.len), .path = @splat(0), .compact_kv = !df2_tree.isLinearPrefix(path) };
            @memcpy(tree_dt.path[0..path.len], path);
            need_commit = true;
        } else {
            for (path, 0..) |r, j| if (r != j) return error.UnsupportedInklingTree;
            if (path.len < w.rows()) need_commit = true;
        }
        items[n] = .{ .cache = cache, .path = path, .is_tree = cache.pending_is_tree, .tree_dt = tree_dt };
        n += 1;
    }
    if (self.fuse_cb or self.merge_post_cb) {
        for (items[0..n]) |it| {
            if (it.is_tree) {
                std.debug.assert(it.cache.deferred_commit == null and it.cache.deferred_tree == null);
                it.cache.deferred_tree = it.tree_dt;
                it.cache.finishCommitRows(it.path.len, it.path[it.path.len - 1] + 1);
            } else {
                if (it.path.len < it.cache.pending.?) {
                    std.debug.assert(it.cache.deferred_commit == null and it.cache.deferred_tree == null);
                    it.cache.deferred_commit = it.path.len;
                }
                it.cache.finishCommit(it.path.len);
            }
        }
        return;
    }
    if (need_commit) {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.model.commandBuffer();
        const e = cb.compute(.concurrent);
        for (items[0..n]) |it| {
            if (it.is_tree) {
                fwd.commitTreeHistories(self.model, e, it.cache, it.tree_dt.conv_idx);
                if (it.tree_dt.compact_kv) fwd.commitTreeKv(self.model, e, it.cache, it.tree_dt.base_pos, it.path);
            } else if (it.path.len < it.cache.pending.?) fwd.commitHistories(self.model, e, it.cache, it.path.len);
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop keep commit: {s}", .{msg});
            return error.GpuFailed;
        }
    }
    for (items[0..n]) |it| {
        if (it.is_tree) it.cache.finishCommitRows(it.path.len, it.path[it.path.len - 1] + 1) else it.cache.finishCommit(it.path.len);
    }
}

pub fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    _ = ptr;
    for (requests) |r| if (r.depth != 0 or r.lanes != null or r.plan != null) return error.InklingHasNoDraftHead;
}

pub fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
    if (out.len > 0) return error.InklingDraftsNotHeld;
}

pub fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
    const self = cast(ptr);
    self.drain() catch |err| std.log.err("inkling2_loop drain at release: {s}", .{@errorName(err)});
    if (self.drafter) |dr| if (dr == .dflash2) dr.dflash2.settleAll() catch {};
    if (self.c0) |c| if (c.stats.tokens > self.c0_mark.tokens) {
        const x = c.stats;
        const y = self.c0_mark;
        const tokens = x.tokens - y.tokens;
        const ticks = x.ticks - y.ticks;
        std.log.info("inkling2_loop: {s} stream: {d} tokens in {d} ticks ({d:.3} a token; {d} drafts accepted, {d} restarts after a wrong draft, {d} core rows, {d} readouts; {d:.2} ms a tick, {d:.2} on the GPU)", .{ twodsd_tick.env, tokens, ticks, @as(f64, @floatFromInt(ticks)) / @as(f64, @floatFromInt(tokens)), x.accepted - y.accepted, x.bonus - y.bonus, x.core_rows - y.core_rows, x.exit_rows - y.exit_rows, (x.wall_ms - y.wall_ms) / @as(f64, @floatFromInt(ticks)), (x.gpu_ms - y.gpu_ms) / @as(f64, @floatFromInt(ticks)) });
        self.c0_mark = x;
    };
    if (self.df2) |t| if (t.stats.tokens > self.df2_mark.tokens) {
        const x = t.stats;
        const y = self.df2_mark;
        const tokens = x.tokens - y.tokens;
        const ticks = @max(x.ticks - y.ticks, 1);
        std.log.info("inkling2_loop: {s} stream: {d} tokens in {d} ticks ({d:.3} tokens a tick; {d} restarts, {d} window moves, {d} drafter blocks, {d} context rows absorbed in ticks, {d} core rows, {d} readouts; {d:.2} ms a tick, {d:.2} on the GPU, {d:.2} encoding)", .{ twodsd_df2.env, tokens, x.ticks - y.ticks, @as(f64, @floatFromInt(tokens)) / @as(f64, @floatFromInt(ticks)), x.restarts - y.restarts, x.shifts - y.shifts, x.drafts_run - y.drafts_run, x.absorbed - y.absorbed, x.core_rows - y.core_rows, x.exit_rows - y.exit_rows, (x.wall_ms - y.wall_ms) / @as(f64, @floatFromInt(ticks)), (x.gpu_ms - y.gpu_ms) / @as(f64, @floatFromInt(ticks)), (x.encode_ms - y.encode_ms) / @as(f64, @floatFromInt(ticks)) });
        std.log.info("inkling2_loop: {s} review{s}: {d} drafts in {d} blocks, {d} kept by the first pass ({d} dropped); {d} blocks verified gave {d} tokens with {d} drafts accepted; block ends: {d} hits, {d} wrong anchors ({d} the dropped draft), {d} kept drafts not verified, {d} ends", .{ twodsd_df2.env, "", x.review.drafted - y.review.drafted, x.review.blocks - y.review.blocks, x.review.kept - y.review.kept, (x.review.drafted - y.review.drafted) - (x.review.kept - y.review.kept), x.review.rounds - y.review.rounds, x.review.tokens - y.review.tokens, x.review.accepted - y.review.accepted, x.review.hits - y.review.hits, x.review.wrong_anchor - y.review.wrong_anchor, x.review.kept_few - y.review.kept_few, x.review.kept_many - y.review.kept_many, x.review.ends - y.review.ends });
        self.df2_mark = x;
    };
    if (self.caches.fetchRemove(stream)) |entry| {
        const cache = entry.value;
        if (self.c0) |c| c.forget(cache);
        if (self.df2) |t| {
            t.forget(cache);
            if (t.drafter) |d| dflash2.Drafter.direct.release(d, stream);
        }
        if (self.x) |x| {
            if (x.forget(cache)) |lane| std.log.info("inkling2_loop: {s} stream: {d} tokens through ticks in {d} ticks of its rows, {d} rows at full depth", .{ twodsd_x.env, lane.tokens, lane.ticks, lane.plain });
            self.logX(x);
        }
        if (cache.pending != null) cache.rollback(self.model.queue) catch |err| std.log.err("inkling2_loop rollback at release: {s}", .{@errorName(err)});
        self.held -= cache.byteSize();
        cache.deinit();
        self.gpa.destroy(cache);
        if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, null, &.{});
    }
}
