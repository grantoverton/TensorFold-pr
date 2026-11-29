//! Inkling 2 Mini behind the lane engine: independent visit state and exact copy-window rollback.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const img = @import("images.zig");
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

pub const SavedSnap = struct {
    target: snapshot.Snap,
    dspark: ?dspark_state.Snap = null,
};

pub const Options = struct { capacity: usize, streams: u32 = 4, budget: u64, images: ?img.Encoder = null };
pub const ring = 4096;
pub const meta_slots = 64;
pub const Flight = struct { end: u64, cb: mtl.CommandBuffer };
pub const SlotReq = struct { rows: usize, sampling: ?lanes.Sampling, has_masks: bool, has_logprobs: bool, has_penalties: bool = false, has_logit_bias: bool = false };
pub const BatchPlan = struct { mode: fwd.LogitMode, write_logits: bool, gpu_sample: bool = false };

/// The prompt cache gets the bytes left by live streams and never evicts the state being restored.
pub const Room = struct { ctx: *anyopaque, fit: *const fn (ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void };

/// The attached drafter as the backend sees it: DSpark's snapshots are per-lane state.
pub const Drafter = union(enum) {
    dspark: *dspark.Drafter,
    dflash2: *dflash2.Drafter,

    pub fn resetLane(d: Drafter, stream: *lanes.Stream) void {
        switch (d) {
            inline else => |x| x.resetLane(stream),
        }
    }

    /// A drafter lane's snap beside the target's: only DSpark keeps one (DFlash2's rings refill).
    pub fn saveSnap(d: Drafter, stream: *lanes.Stream, at: u32, tap: ?mtl.Buffer, start: u64, rows: usize) !?dspark_state.Snap {
        return switch (d) {
            .dspark => |x| try x.saveSnap(stream, at, tap, start, rows),
            .dflash2 => null,
        };
    }

    /// A restored stream's rows are re-fed and absorbed: DFlash2's ring needs no state of its own here.
    pub fn restoreSnap(d: Drafter, stream: *lanes.Stream, snap: ?*const dspark_state.Snap, at: usize) !void {
        switch (d) {
            .dspark => |x| try x.restoreSnap(stream, snap, at),
            .dflash2 => {},
        }
    }

    pub fn snapBytes(d: Drafter, at: usize) u64 {
        return switch (d) {
            .dspark => dspark_state.Snap.bytes(at),
            .dflash2 => 0,
        };
    }
};

/// Mini's four visit taps in checkpoint order; `mtp_config` is optional when using an external drafter (e.g. DFlash2).
pub fn validateTaps(c: *const cfg.Config, taps: []const u32) !void {
    const expected = [_]u32{ 5, 23, 41, 48 };
    if (c.mtp) |mtp| {
        if (mtp.taps_n != expected.len or !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &expected))
            return error.UnsupportedInkling2Taps;
    }
    if (!std.mem.eql(u32, taps, &expected)) return error.UnsupportedInkling2Taps;
}

/// Drafts a stream of a shared round takes at most: four streams' rows then fill one window's 16.
pub const shared_drafts = 3;

/// TF_INK_SHARED_DRAFTS: that cap for this run (1 to 7), for a drafter whose own chances cut each chain.
pub fn sharedDrafts() u32 {
    const n = @import("sys").environment.read(u32, "TF_INK_SHARED_DRAFTS", shared_drafts) catch return shared_drafts;
    return std.math.clamp(n, 1, 7);
}

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    prompt: st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    held: u64 = 0,
    room: ?Room = null,
    tokens: mtl.Buffer,
    flight_meta: mtl.Buffer,
    flights: std.ArrayListUnmanaged(Flight) = .empty,
    next: u64 = 0,
    landed: u64 = 0,
    meta_cursor: usize = 0,
    values: []f32,
    prepared: bool = false,
    sink: ?be.FeatureSink = null,
    /// A forward's ms by window width, timed by `warm`: the depth rule prices a lone stream's drafts with them.
    costs: [st.window_rows]lanes.config.Cost = undefined,
    timed: usize = 0,
    /// Load-timed argmax verify curve across 1..64 rows when TF_INK_COST_CONTROLLER=1.
    wide_costs: [11]lanes.config.Cost = undefined,
    timed_wide: usize = 0,
    cost_controller: bool = false,
    prefill_warm_drafter: bool = false,
    tap_gen: u64 = 0,
    drafter: ?Drafter = null,
    /// TF_INK_DF2_FUSE_CB: defers partial keep commits into next verify CB and consumes GPU-held DFlash2 drafts.
    fuse_cb: bool = false,
    /// TF_INK_DF2_MERGE_POST_CB: defers keep conv-history commits into DFlash2's merged post-verify command buffer.
    merge_post_cb: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,
    /// TF_INK_VL_READOUT_TRACE: early-loop readouts beside every greedy decode row; null runs none.
    trace: ?*readout_trace.Trace = null,
    /// TF_INK_2DSD_C0: a greedy stream's rows run as 2DSD ticks; null runs every row at its full depth.
    c0: ?*twodsd_tick.Stream = null,
    /// The tick counts at the last stream's release.
    c0_mark: twodsd_tick.Stats = .{},
    /// Which plain rows start ticks.
    c0_gate: twodsd.Gate = .{},
    /// The driver's token count when its run of ticks started, and the runs started.
    c0_run_from: u64 = 0,
    c0_starts: u64 = 0,
    /// TF_INK_2DSD_DF2: a lone greedy stream's rows as 2DSD ticks of DFlash2 blocks (drafter set by `prepareDf2`).
    df2: ?*twodsd_df2.Stream = null,
    /// The tick counts at the last stream's release.
    df2_mark: twodsd_df2.Stats = .{},
    /// TF_INK_2DSD_X: the streams of a small shared round run as 2DSD ticks too.
    x: ?*twodsd_x.X = null,
    /// Rows of shared rounds since load, and those of rounds the stream-count gate let run as ticks.
    x_rows: u64 = 0,
    x_gated_rows: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        const visits: usize = model.weight_plan.n_visits;
        var scratch = try st.Scratch.initFor(model.device, st.batch_rows, st.decodeStride(options.capacity, model.attention.decode_chunk_max), visits);
        errdefer scratch.deinit();
        var prompt = try st.Scratch.initFor(model.device, model.prompt_rows, @min(st.max_attention_stride, st.globalStride(options.capacity)), visits);
        errdefer prompt.deinit();
        if (model.skip_swa_kv) try prompt.ensureSwaKv(model.device);
        const tokens = try model.device.buffer(ring * 4, mtl.ResourceOptions.shared);
        errdefer tokens.deinit();
        const flight_meta = try model.device.buffer(meta_slots * @sizeOf(fwd.Meta), mtl.ResourceOptions.shared);
        errdefer flight_meta.deinit();
        const values = try gpa.alloc(f32, model.config.text.unpadded_vocab);
        errdefer gpa.free(values);
        const c0: ?*twodsd_tick.Stream = if (twodsd_tick.wanted()) blk: {
            const c = try gpa.create(twodsd_tick.Stream);
            errdefer gpa.destroy(c);
            c.* = twodsd_tick.Stream.init(model) catch |err| {
                std.log.err("inkling2_loop: {s} cannot start ({s})", .{ twodsd_tick.env, @errorName(err) });
                return err;
            };
            std.log.info("inkling2_loop: {s} on: a greedy stream's rows run as 2DSD ticks at {d} core passes: each token is drafted from the first pass's readout of the one before it, and commits only when that one's last pass names it; one stream at a time keeps its drafts, sampled rows and shared rounds run at full depth{s}", .{ twodsd_tick.env, c.passes, if (c.ahead) "; " ++ twodsd_tick.ahead_env ++ " encodes the next tick while one runs" else "" });
            break :blk c;
        } else null;
        errdefer if (c0) |c| {
            c.deinit();
            gpa.destroy(c);
        };
        const x: ?*twodsd_x.X = if (twodsd_x.wanted()) blk: {
            if (c0 == null) {
                std.log.err("inkling2_loop: {s} runs the shared rounds of {s}; set both", .{ twodsd_x.env, twodsd_tick.env });
                return error.Inkling2XNeedsC0;
            }
            const made = try gpa.create(twodsd_x.X);
            errdefer gpa.destroy(made);
            made.* = twodsd_x.X.init(model) catch |err| {
                std.log.err("inkling2_loop: {s} cannot start ({s})", .{ twodsd_x.env, @errorName(err) });
                return err;
            };
            std.log.info("inkling2_loop: {s} on: in a shared round of at most {d} streams ({s}), each greedy stream's row runs as 2DSD ticks beside the others'; a stream's path holds at most {d} tokens ahead of it ({s}) and is dropped for that stream alone; a stream's first {d} rows, sampled rows and larger rounds run at full depth", .{ twodsd_x.env, made.gate.max_n, twodsd_x.max_n_env, made.lead, twodsd_x.lead_env, made.plain_first });
            if (made.ahead) std.log.info("inkling2_loop: {s} on: while a shared tick runs, the next one is encoded as it is if every stream's draft holds, and dropped when a scheduler asks for another", .{twodsd_x.ahead_env});
            if (made.parts) std.log.info("inkling2_loop: {s} on: a measurement, every part of a shared tick is its own command buffer; ticks are slower and none is encoded ahead", .{twodsd_x.parts_env});
            break :blk made;
        } else null;
        errdefer if (x) |made| {
            made.deinit();
            gpa.destroy(made);
        };
        const df2: ?*twodsd_df2.Stream = if (twodsd_df2.wanted()) blk: {
            const t = try gpa.create(twodsd_df2.Stream);
            errdefer gpa.destroy(t);
            t.* = twodsd_df2.Stream.init(model, twodsd_df2.kWanted()) catch |err| {
                std.log.err("inkling2_loop: {s} cannot start ({s})", .{ twodsd_df2.env, @errorName(err) });
                return err;
            };
            std.log.info("inkling2_loop: {s} on: a lone greedy stream's rows run as 2DSD ticks at {d} core passes: DFlash2 drafts blocks of up to {d} rows ({s}), each block is reviewed by its first pass's readout and verified by its last, and blocks at every pass share one launch; other rows run at full depth", .{ twodsd_df2.env, t.passes, t.sched.options.k, twodsd_df2.k_env });
            break :blk t;
        } else null;
        errdefer if (df2) |t| {
            t.deinit();
            gpa.destroy(t);
        };
        const trace: ?*readout_trace.Trace = if (readout_trace.path()) |file| blk: {
            const t = try gpa.create(readout_trace.Trace);
            errdefer gpa.destroy(t);
            t.* = readout_trace.Trace.open(model, file) catch |err| {
                std.log.err("inkling2_loop: {s}={s} cannot start ({s})", .{ readout_trace.env, file, @errorName(err) });
                return err;
            };
            const lp = model.config.text.loop.?;
            std.log.info("inkling2_loop: {s} on: every greedy decode row also runs readouts 1..{d} and appends a line to {s}; decode is several times slower; rows verified as a window (drafts, shared rounds) and sampled rows are not traced, so serve one stream with --no-drafts for every row{s}{s}", .{ readout_trace.env, lp.passes, file, if (lp.varloop) "" else " (this checkpoint is not variable-loop: its early readouts are untrained)", if (t.capture) "; " ++ readout_trace.taps_env ++ " keeps each readout's drafter taps" else "" });
            break :blk t;
        } else null;
        const cost_controller = try @import("sys").environment.read(bool, "TF_INK_COST_CONTROLLER", false);
        const prefill_warm_drafter = try @import("sys").environment.read(bool, prefill_warm.env_name, false);
        out.* = .{ .gpa = gpa, .model = model, .options = options, .scratch = scratch, .prompt = prompt, .tokens = tokens, .flight_meta = flight_meta, .values = values, .trace = trace, .c0 = c0, .x = x, .df2 = df2, .cost_controller = cost_controller, .prefill_warm_drafter = prefill_warm_drafter };
        return out;
    }

    pub fn deinit(self: *Metal) void {
        while (self.flights.items.len > 0) {
            const f = self.flights.orderedRemove(0);
            f.cb.wait();
            f.cb.release();
        }
        self.flights.deinit(self.gpa);
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        if (self.trace) |t| {
            std.log.info("inkling2_loop: {s} traced {d} rows and left {d} untraced ({d} in draft windows, {d} in one-row windows of a round, {d} sampled); readouts agreeing with the real token by pass: {any}", .{ readout_trace.env, t.rows, t.untraced.total(), t.untraced.drafted, t.untraced.shared, t.untraced.sampled, t.agree[0..t.passes] });
            t.deinit();
            self.gpa.destroy(t);
        }
        if (self.c0) |c| {
            const x = c.stats;
            std.log.info("inkling2_loop: {s} ran {d} tokens in {d} ticks ({d} drafts accepted, {d} restarts after a wrong draft; {d} ticks ran as encoded ahead, {d} encoded ahead were dropped; {d} runs of ticks started, a start now needs {d} plain rows of one stream in a row)", .{ twodsd_tick.env, x.tokens, x.ticks, x.accepted, x.bonus, x.ahead_used, x.ahead_dropped, self.c0_starts, self.c0_gate.need });
            const y = x.steady;
            if (y.ticks > 0) {
                const k: f64 = @floatFromInt(y.ticks);
                var core: f64 = 0;
                for (y.part_ms[2..14]) |v| core += v;
                var per: [twodsd_tick.part_count]f64 = undefined;
                for (&per, y.part_ms) |*to, v| to.* = v / k;
                std.log.info("inkling2_loop: {s} steady ticks: {d}, mean ms a tick: gpu {d:.3}, encode {d:.3}, commit to GPU end {d:.3}, land {d:.3}, gap before {d:.3}{s}", .{ twodsd_tick.env, y.ticks, y.gpu_ms / k, y.encode_ms / k, y.wait_ms / k, y.land_ms / k, y.gap_ms / k, if (c.parts) "" else " (unsplit: no parts)" });
                if (c.parts) std.log.info("inkling2_loop: {s} steady tick GPU ms by part: moves {d:.3}, prelude {d:.3}, core {d:.3}, coda {d:.3}, head {d:.3}; core layers {any}", .{ twodsd_tick.parts_env, per[0], per[1], core / k, per[14], per[15], per[2..14] });
            }
            c.deinit();
            self.gpa.destroy(c);
        }
        if (self.df2) |t| {
            const x = t.stats;
            std.log.info("inkling2_loop: {s} ran {d} tokens in {d} ticks ({d} from the bank, {d} restarts, {d} window moves, {d} drafter blocks, {d} core rows, {d} readouts)", .{ twodsd_df2.env, x.tokens, x.ticks, x.banked, x.restarts, x.shifts, x.drafts_run, x.core_rows, x.exit_rows });
            std.log.info("inkling2_loop: {s} review{s}: {d} drafts in {d} blocks, {d} kept by the first pass ({d} dropped); {d} blocks verified gave {d} tokens with {d} drafts accepted; block ends: {d} hits, {d} wrong anchors ({d} the dropped draft), {d} kept drafts not verified, {d} ends", .{ twodsd_df2.env, " total", x.review.drafted, x.review.blocks, x.review.kept, x.review.drafted - x.review.kept, x.review.rounds, x.review.tokens, x.review.accepted, x.review.hits, x.review.wrong_anchor, x.review.kept_few, x.review.kept_many, x.review.ends });
            t.deinit();
            self.gpa.destroy(t);
        }
        if (self.x) |x| {
            self.logX(x);
            for (x.stats.by, 0..) |b, lanes_run| {
                if (b.ticks == 0) continue;
                const k: f64 = @floatFromInt(b.ticks);
                var core: f64 = 0;
                for (b.part_ms[2..14]) |v| core += v;
                std.log.info("inkling2_loop: {s} ticks of {d} streams: ticks={d} rows_a_tick={d:.2} readouts_a_tick={d:.2} ms a tick: encode={d:.3} commit_to_gpu_end={d:.3} gpu={d:.3} land={d:.3} gap_in_round={d:.3} (n={d}) gap_between_rounds={d:.3} (n={d}){s}", .{ twodsd_x.env, lanes_run, b.ticks, @as(f64, @floatFromInt(b.rows)) / k, @as(f64, @floatFromInt(b.readouts)) / k, b.encode_ms / k, b.wait_ms / k, b.gpu_ms / k, b.land_ms / k, if (b.inner > 0) b.gap_ms / @as(f64, @floatFromInt(b.inner)) else 0, b.inner, if (b.first > 0) b.first_gap_ms / @as(f64, @floatFromInt(b.first)) else 0, b.first, if (x.parts) "" else " (unsplit: no parts)" });
                if (x.parts) std.log.info("inkling2_loop: {s} ticks of {d} streams, GPU ms a tick by part: moves_gather={d:.3} prelude={d:.3} core={d:.3} scatter_coda={d:.3} head={d:.3}", .{ twodsd_x.parts_env, lanes_run, b.part_ms[0] / k, b.part_ms[1] / k, core / k, b.part_ms[14] / k, b.part_ms[15] / k });
            }
            x.deinit();
            self.gpa.destroy(x);
        }
        self.scratch.deinit();
        self.prompt.deinit();
        self.tokens.deinit();
        self.flight_meta.deinit();
        self.gpa.free(self.values);
        self.gpa.destroy(self);
    }

    pub fn setResident(self: *Metal, hook: ?mtl.ResidencySet.Follow) void {
        self.follow = hook;
        var it = self.caches.valueIterator();
        while (it.next()) |cache| cache.*.setResident(hook);
    }

    pub fn createCache(self: *Metal, capacity: usize) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.initForRing(self.model.device, capacity, &self.model.weight_plan, self.model.slidingRing());
        if (self.follow) |f| cache.setResident(f);
        return cache;
    }

    pub fn facts(self: *const Metal) lanes.Model {
        // TF_INK_2DSD_DF2: a copy-verify window would drain the driver's in-flight rows
        return .{ .exact_width = st.window_rows, .gpu_tokens = true, .hidden_rows = true, .batch_rows = st.batch_rows, .mtp = false, .speculate = false, .speculate_early = false, .drafts = 1, .max_streams = self.options.streams, .streams_exact = true, .window_costs = self.costs[0..self.timed], .window_costs_lone = true, .shared_drafts = sharedDrafts(), .copy_drafts = self.df2 == null };
    }

    pub fn prepareFn(ptr: *anyopaque, taps: []const u32) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (self.prepared) return;
        const device = self.model.device;
        const decode = self.scratch.taps orelse try device.buffer(st.captureBytes(st.batch_rows), mtl.ResourceOptions.shared);
        errdefer if (self.scratch.taps == null) decode.deinit();
        const prompt = self.prompt.taps orelse try device.buffer(st.captureBytes(self.prompt.rows), mtl.ResourceOptions.shared);
        errdefer if (self.prompt.taps == null) prompt.deinit();
        if (self.follow) |f| {
            if (self.scratch.taps == null) f.join(f.ctx, decode);
            if (self.prompt.taps == null) f.join(f.ctx, prompt);
        }
        self.scratch.taps = decode;
        self.prompt.taps = prompt;
        self.prepared = true;
    }

    /// TF_INK_2DSD_DF2: the drafter's taps from every forward, with no engine to ask for them.
    pub fn prepareDf2(self: *Metal, d: *dflash2.Drafter) !void {
        const t = self.df2 orelse return;
        t.drafter = d;
        if (self.prepared) return;
        const device = self.model.device;
        const decode = self.scratch.taps orelse try device.buffer(st.captureBytes(st.batch_rows), mtl.ResourceOptions.shared);
        errdefer if (self.scratch.taps == null) decode.deinit();
        const prompt = self.prompt.taps orelse try device.buffer(st.captureBytes(self.prompt.rows), mtl.ResourceOptions.shared);
        errdefer if (self.prompt.taps == null) prompt.deinit();
        if (self.follow) |f| {
            if (self.scratch.taps == null) f.join(f.ctx, decode);
            if (self.prompt.taps == null) f.join(f.ctx, prompt);
        }
        self.scratch.taps = decode;
        self.prompt.taps = prompt;
        self.prepared = true;
    }

    pub fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        try self.drain();
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        const tp = (try self.cacheOf(stream)).tap;
        const buf = tp.buf orelse return error.Inkling2TapsNotHeld;
        const off = try st.featureOffset(tp, start, count, self.tap_gen);
        return .{ .buffer = @intFromPtr(buf.id), .offset = off, .rows = count, .row_bytes = @intCast(st.feature_row_bytes), .space = .device, .dtype = .bf16 };
    }

    pub fn prefillFeaturesFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        self.sink = sink;
        defer self.sink = null;
        return prefillFn(ptr, stream);
    }

    pub fn nextTapGeneration(self: *Metal) u64 {
        self.tap_gen +%= 1;
        return self.tap_gen;
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .keep_full_lone = true, .ptr = self, .vtable = &.{ .prefill = prefillFn, .prepare_features = prepareFn, .features = featuresFn, .prefill_features = prefillFeaturesFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
    }

    pub fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    /// The stream's cache for anything but a shared round's own rows.
    pub fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        const cache = try self.cacheRaw(stream);
        if (self.x) |x| try x.drop(self.model, cache);
        return cache;
    }

    /// The stream's cache as it stands (a shared round, which knows the stream's lane).
    pub fn cacheRaw(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownInklingStream;
    }

    /// The running totals of TF_INK_2DSD_X, one line: a bench reads two of them and subtracts.
    pub fn logX(self: *const Metal, x: *const twodsd_x.X) void {
        const y = x.stats;
        std.log.info("inkling2_loop: {s} totals: shared_rows={d} gated_rows={d} tokens={d} plain_rows={d} ticks={d} lane_ticks={d} core_rows={d} enter_rows={d} readouts={d} accepted={d} restarts={d} starts={d} drops={d} unused={d} moves={d} rounds={d} gpu_ms={d:.1} wall_ms={d:.1} ahead_used={d} ahead_dropped={d} ahead_encode_ms={d:.1} ticks_by_lanes={any}", .{ twodsd_x.env, self.x_rows, self.x_gated_rows, y.tokens, y.plain_rows, y.ticks, y.lane_ticks, y.core_rows, y.enter_rows, y.exit_rows, y.accepted, y.bonus, y.starts, y.drops, y.unused, y.rebases, y.rounds, y.gpu_ms, y.wall_ms, y.ahead_used, y.ahead_dropped, y.ahead_encode_ms, y.by_lanes });
    }

    pub fn vocab(self: *const Metal) usize {
        return self.model.config.text.unpadded_vocab;
    }

    pub fn logits(self: *Metal, cache: *st.Cache) []const f32 {
        return cache.logits.slice(f32, self.vocab());
    }

    pub fn draw(self: *Metal, l: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const t = sampled(sampling) orelse {
            if (mask.len == 0) return greedyArgmax(l);
            var best: ?usize = null;
            for (l, 0..) |w, id| {
                if (!lanes.grammar.allows(mask, id)) continue;
                if (best == null or w > l[best.?]) best = id;
            }
            return @intCast(best orelse return error.InklingEmptyTokenMask);
        };
        const values = if (mask.len == 0) l else blk: {
            for (l, self.values, 0..) |w, *v, id| v.* = if (lanes.grammar.allows(mask, id)) w else -std.math.inf(f32);
            break :blk self.values;
        };
        return lanes.gpu_full.draw(self.gpa, values, t, @intCast(position), null);
    }

    pub fn sampled(sampling: ?lanes.Sampling) ?lanes.Sampling {
        const t = sampling orelse return null;
        return if (t.temperature > 0) t else null;
    }

    pub fn take(self: *Metal) u64 {
        const h = self.next;
        self.next += 1;
        return h;
    }

    pub fn put(self: *Metal, token: u32) u64 {
        const h = self.take();
        self.tokens.slice(u32, ring)[h % ring] = token;
        return h;
    }

    pub fn slotOf(self: *Metal, h: u64) st.Ref {
        return .{ .buf = self.tokens, .off = @intCast((h % ring) * 4) };
    }

    pub fn metaOf(self: *Metal, slot: usize) st.Ref {
        return .{ .buf = self.flight_meta, .off = slot * @sizeOf(fwd.Meta) };
    }

    pub fn land(self: *Metal) !void {
        const f = self.flights.orderedRemove(0);
        defer f.cb.release();
        f.cb.wait();
        if (f.cb.failure()) |msg| {
            std.log.err("inkling2_loop step: {s}", .{msg});
            return error.GpuFailed;
        }
        self.landed = @max(self.landed, f.end);
    }

    pub fn encodeDeferredCommits(ctx: *anyopaque, e: mtl.ComputeEncoder) usize {
        const self = cast(ctx);
        var count: usize = 0;
        var it = self.caches.valueIterator();
        while (it.next()) |cp| {
            const cache = cp.*;
            if (cache.deferred_commit) |accepted| {
                fwd.commitHistories(self.model, e, cache, accepted);
                count += 1;
            }
            if (cache.deferred_tree) |dt| {
                fwd.commitTreeHistories(self.model, e, cache, dt.conv_idx);
                if (dt.compact_kv) fwd.commitTreeKv(self.model, e, cache, dt.base_pos, dt.path[0..dt.path_len]);
                count += 1;
            }
        }
        return count;
    }

    pub fn clearDeferredCommits(ctx: *anyopaque) void {
        const self = cast(ctx);
        var it = self.caches.valueIterator();
        while (it.next()) |cp| {
            cp.*.deferred_commit = null;
            cp.*.deferred_tree = null;
        }
    }

    pub fn flushCommit(self: *Metal, cache: *st.Cache) !void {
        if (cache.deferred_commit == null and cache.deferred_tree == null) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.model.commandBuffer();
        const e = cb.compute(.concurrent);
        if (cache.deferred_commit) |accepted| fwd.commitHistories(self.model, e, cache, accepted);
        if (cache.deferred_tree) |dt| {
            fwd.commitTreeHistories(self.model, e, cache, dt.conv_idx);
            if (dt.compact_kv) fwd.commitTreeKv(self.model, e, cache, dt.base_pos, dt.path[0..dt.path_len]);
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop keep commit: {s}", .{msg});
            return error.GpuFailed;
        }
        cache.deferred_commit = null;
        cache.deferred_tree = null;
    }

    pub fn drain(self: *Metal) !void {
        while (self.flights.items.len > 0) try self.land();
        // anything but the next greedy row of the same stream: the 2DSD rows in flight are dropped
        if (self.c0) |c| {
            self.c0_gate.other(if (c.cache != null) c.stats.tokens - self.c0_run_from else null);
            try c.drop(self.model);
        }
        if (self.df2) |t| try t.drop(self.model);
    }

    const pf_mod = @import("backend_prefill.zig");
    const vf_mod = @import("backend_verify.zig");
    pub const feed = pf_mod.feed;
    pub const prefillFn = pf_mod.prefillFn;
    pub const restoreSnap = pf_mod.restoreSnap;
    pub const warm = pf_mod.warm;
    pub const wideCosts = pf_mod.wideCosts;
    pub const warmWide = pf_mod.warmWide;
    pub const now = pf_mod.now;
    pub const snapBytes = pf_mod.snapBytes;
    pub const snapSave = pf_mod.snapSave;
    pub const snapRestore = pf_mod.snapRestore;
    pub const snapDrop = pf_mod.snapDrop;
    pub const firstFn = vf_mod.firstFn;
    pub const firstMaskedFn = vf_mod.firstMaskedFn;
    pub const firstSlot = vf_mod.firstSlot;
    pub const queueFn = vf_mod.queueFn;
    pub const read = vf_mod.read;
    pub const readFn = vf_mod.readFn;
    pub const firstRowFn = vf_mod.firstRowFn;
    pub const verifyFn = vf_mod.verifyFn;
    pub const verifyPlain = vf_mod.verifyPlain;
    pub const keepFn = vf_mod.keepFn;
    pub const draftFn = vf_mod.draftFn;
    pub const heldFn = vf_mod.heldFn;
    pub const releaseFn = vf_mod.releaseFn;
};

const util = @import("backend_prefill.zig");
pub const minMaskWords = util.minMaskWords;
pub const maskStride = util.maskStride;
pub const heldWindowValid = util.heldWindowValid;
pub const planVerifyBatch = util.planVerifyBatch;
pub const planVerifyBatchWith = util.planVerifyBatchWith;
pub const greedyArgmax = util.greedyArgmax;
pub const firstLogprobRow = util.firstLogprobRow;
