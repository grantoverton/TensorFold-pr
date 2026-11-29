//! TF_INK_2DSD_C0: 2DSD slice C0 on Metal, single-path overlapped early drafting at k = 1 for one greedy stream of a
const std = @import("std");
const mtl = @import("metal");
const layer_plan = @import("../plan.zig");
const twodsd = @import("../twodsd.zig");
const ap = @import("attention_plan.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const layers = @import("forward_layers.zig");
const conv = @import("forward_conv.zig");
const Model = @import("model.zig").Model;

pub const env = "TF_INK_2DSD_C0";

pub fn wanted() bool {
    return @import("sys").environment.read(bool, env, false) catch false;
}

/// TF_INK_2DSD_C0_PARTS: a measurement.
pub const parts_env = "TF_INK_2DSD_C0_PARTS";

pub fn partsWanted() bool {
    return @import("sys").environment.read(bool, parts_env, false) catch false;
}

/// TF_INK_2DSD_C0_AHEAD.
pub const ahead_env = "TF_INK_2DSD_C0_AHEAD";
pub fn aheadWanted() bool {
    return @import("sys").environment.read(bool, ahead_env, true) catch true;
}

/// A tick's parts in run order.
pub const part_count = 16;

/// Sums over the steady ticks: a row at every pass, one entering, two readouts.
pub const Steady = struct {
    ticks: u64 = 0,
    part_ms: [part_count]f64 = @splat(0),
    gpu_ms: f64 = 0,
    /// Host ms from the tick's start to its commit, from the commit to the GPU's end, and from there to the
    encode_ms: f64 = 0,
    wait_ms: f64 = 0,
    land_ms: f64 = 0,
    /// Host ms between the tick before's end and this tick's start.
    gap_ms: f64 = 0,
};

/// A test's hand on a tick's readouts before the scheduler sees them. Serving passes none.
pub const Edit = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, plan: *const twodsd.TickPlan, readouts: *twodsd.Readouts) void,
};
pub const Stats = struct {
    tokens: u64 = 0,
    ticks: u64 = 0,
    accepted: u64 = 0,
    bonus: u64 = 0,
    restarts: u64 = 0,
    rebases: u64 = 0,
    core_rows: u64 = 0,
    exit_rows: u64 = 0,
    enter_rows: u64 = 0,
    gpu_ms: f64 = 0,
    encode_ms: f64 = 0,
    wall_ms: f64 = 0,
    /// Ticks that ran as encoded ahead, and ticks encoded ahead and dropped.
    ahead_used: u64 = 0,
    ahead_dropped: u64 = 0,
    steady: Steady = .{},
};
const h2 = state.hidden * 2;
const rows_cap = state.window_rows;

/// The host-written tables of a tick, and its readouts' argmax.
const Set = struct {
    /// Views of the stream's scratches with this set's own position, segment and convolution tables.
    main: state.Scratch,
    io: state.Scratch,
    /// The entering row's own position, segment and convolution tables.
    meta: mtl.Buffer,
    /// The readouts' argmax, the last-pass row first.
    out: mtl.Buffer,
};
const table_fields = [_][]const u8{ "pos", "seg_of", "segs", "conv_segs", "conv_dyn_segs" };

/// An encoded tick: its command buffer, ended and not committed, and what it was encoded for.
const Job = struct {
    cb: mtl.CommandBuffer,
    set: usize,
    plan: twodsd.TickPlan,
    cache: *state.Cache,
    cursor_pos: usize,
    /// The staging origin and the owed history move the tick was encoded from.
    origin_in: usize,
    owed_in: ?usize,
    /// The origin once the tick has run.
    origin: usize,
    shifted: bool,
    enter: ?usize,
    /// The entering row's token is read from the tick before's readouts on the GPU.
    fed: bool,
    exits: [twodsd.max_nodes]usize,
    n_exits: usize,
    part_ms: [part_count]f64,
    encode_ms: f64,
};
pub const Stream = struct {
    /// The rows in flight, one a node, kept between ticks.
    main: state.Scratch,
    /// The entering row's prelude, then the readouts.
    io: state.Scratch,
    /// The entering row's token, when the host names it.
    ids: mtl.Buffer,
    sets: [2]Set,
    /// The set the next tick encoded here uses.
    cur: usize = 0,
    sched: twodsd.Scheduler,
    passes: u32,
    visits: usize,
    cache: ?*state.Cache = null,
    /// The position whose convolution rows are staged row 3 of every slot.
    origin: usize = 0,
    /// A verified position's `commit_histories` offset, not yet run.
    owed: ?usize = null,
    /// Also keep each readout's logits in `io.logits_all` (tests).
    keep_logits: bool = false,
    /// TF_INK_2DSD_C0_PARTS, read at init.
    parts: bool = false,
    /// TF_INK_2DSD_C0_AHEAD, read at init.
    ahead: bool = false,
    /// The next tick, encoded ahead.
    ready: ?Job = null,
    /// The last tick's early readout as the GPU gave it: the token a tick encoded ahead feeds its entering row.
    raw_draft: ?u32 = null,
    /// When the tick before ended.
    last_end: f64 = 0,
    stats: Stats = .{},
    pub fn init(m: *const Model) !Stream {
        const lp = m.config.text.loop orelse return error.Inkling2NotMini;
        const sched = try twodsd.Scheduler.init(.{ .passes = @intCast(lp.passes) });
        const visits: usize = m.weight_plan.n_visits;
        var main = try state.Scratch.initFor(m.device, rows_cap, state.max_attention_stride, visits);
        errdefer main.deinit();
        var io = try state.Scratch.initFor(m.device, rows_cap, state.max_attention_stride, visits);
        errdefer io.deinit();
        const shared = mtl.ResourceOptions.shared;
        const ids = try m.device.buffer(16, shared);
        errdefer ids.deinit();
        var made: [2 * table_fields.len + 4]mtl.Buffer = undefined;
        var n_made: usize = 0;
        errdefer for (made[0..n_made]) |b| b.deinit();
        var sets: [2]Set = undefined;
        for (&sets, 0..) |*set, i| {
            set.main = main;
            set.io = io;
            if (i == 1) inline for (table_fields) |f| {
                @field(set.main, f) = try m.device.buffer(@field(main, f).length(), shared);
                made[n_made] = @field(set.main, f);
                n_made += 1;
                @field(set.io, f) = try m.device.buffer(@field(io, f).length(), shared);
                made[n_made] = @field(set.io, f);
                n_made += 1;
            };
            set.meta = try m.device.buffer(@sizeOf(state.Meta), shared);
            made[n_made] = set.meta;
            n_made += 1;
            set.out = try m.device.buffer(twodsd.max_nodes * 4, shared);
            made[n_made] = set.out;
            n_made += 1;
        }
        const parts = partsWanted();
        return .{ .main = main, .io = io, .ids = ids, .sets = sets, .sched = sched, .passes = lp.passes, .visits = visits, .parts = parts, .ahead = aheadWanted() and !parts };
    }

    pub fn deinit(t: *Stream) void {
        t.discard();
        inline for (table_fields) |f| {
            @field(t.sets[1].main, f).deinit();
            @field(t.sets[1].io, f).deinit();
        }
        for (t.sets) |set| {
            set.meta.deinit();
            set.out.deinit();
        }
        t.main.deinit();
        t.io.deinit();
        t.ids.deinit();
        t.* = undefined;
    }

    /// Bytes of GPU buffers a stream driver holds.
    pub fn bytes(visits: usize) u64 {
        return 2 * state.scratchBytesFor(rows_cap, state.max_attention_stride, visits) + 2 * visits * state.max_segments * (3 * @sizeOf(state.InkConvSeg) + 2 * @sizeOf(glue.InkConvDynSeg)) + 2 * @sizeOf(state.Meta) + 4096;
    }

    /// Drop a tick encoded ahead: it was never committed.
    fn discard(t: *Stream) void {
        if (t.ready) |job| {
            job.cb.release();
            t.stats.ahead_dropped += 1;
        }
        t.ready = null;
    }

    /// Run a verified position's history move now. After it the stream is the fixed-depth stream at `cache.len`.
    pub fn flush(t: *Stream, m: *const Model) !void {
        t.discard();
        const offset = t.owed orelse return;
        const cache = t.cache.?;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        layers.commitHistories(m, e, cache, offset);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop 2dsd commit: {s}", .{msg});
            return error.GpuFailed;
        }
        t.owed = null;
    }

    /// Forget everything in flight. The stream is left as the fixed-depth stream at its length.
    pub fn drop(t: *Stream, m: *const Model) !void {
        try t.flush(m);
        t.sched.clear();
        t.cache = null;
    }

    /// The same without the GPU: for a stream that is being destroyed.
    pub fn forget(t: *Stream, cache: *const state.Cache) void {
        if (t.cache != cache) return;
        t.discard();
        t.owed = null;
        t.sched.clear();
        t.cache = null;
    }

    /// `token` is the stream's next row, at `cache.len`.
    pub fn next(t: *Stream, m: *const Model, cache: *state.Cache, token: u32, limit: usize, edit: ?Edit) !u32 {
        if (cache.pending != null or cache.visits != t.visits or m.weight_plan.n_visits != t.visits) return error.Inkling2CacheShape;
        if (cache.len >= cache.capacity or token >= m.config.text.vocab) return error.Inkling2ContextFull;
        if (t.cache != cache or !t.sched.holds(token, cache.len)) {
            try t.flush(m);
            t.cache = cache;
            t.last_end = 0;
            t.raw_draft = null;
            t.sched.start(token, cache.len, @min(@max(limit, cache.len), cache.capacity - 1));
            t.origin = cache.len;
            t.stats.restarts += 1;
        }
        while (true) switch (try t.tick(m, edit)) {
            .running => {},
            .accepted, .bonus => |z| return z,
        };
    }

    fn now() f64 {
        if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
    }

    fn copyRow(m: *const Model, e: mtl.ComputeEncoder, from: mtl.Buffer, from_row: usize, to: mtl.Buffer, to_row: usize, row_values: usize) void {
        layers.copyBf16(m, e, layers.at(from, from_row * row_values * 2), layers.at(to, to_row * row_values * 2), row_values);
    }

    /// With `parts`: end the command buffer here, wait, and bill its GPU ms to `part`.
    fn cut(t: *Stream, m: *const Model, st: *layers.Stages, set: *Set, seg: []const layers.Segment, ms: *[part_count]f64, part: usize) !void {
        if (!t.parts) return;
        const cb = st.cb.?;
        st.e.?.end();
        cb.commit();
        cb.wait();
        st.cb = m.queue.commandBuffer();
        st.e = st.cb.?.compute(.concurrent);
        layers.declareConvResources(st.e.?, &set.main, seg);
        layers.declareConvResources(st.e.?, &set.io, seg);
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop 2dsd tick part {d}: {s}", .{ part, msg });
            return error.GpuFailed;
        }
        ms[part] += cb.gpuSeconds() * 1e3;
    }

    /// What a tick is encoded from: the stream as it is when the tick starts.
    const From = struct {
        cache: *state.Cache,
        cursor_pos: usize,
        origin: usize,
        owed: ?usize,
        set: usize,
        /// The entering row's token on the GPU, for a tick encoded ahead; null takes the plan's.
        feed: ?state.Ref = null,
    };

    /// Encode `plan` as one command buffer (several with `parts`), ended and not committed.
    fn encode(t: *Stream, m: *const Model, plan: *const twodsd.TickPlan, from: From) !Job {
        const t0 = now();
        const cache = from.cache;
        const set = &t.sets[from.set];
        const plan_ = &m.weight_plan;
        const n: usize = plan.n;
        const cursor_pos = from.cursor_pos;
        const coda0: usize = 6 + conv.core_span * t.passes;
        std.debug.assert(coda0 + 6 == t.visits);

        // Keep the staged rows inside the window: move the three before the cursor and the rows in flight to the front.
        const back = cursor_pos - from.origin;
        const live = 3 + t.passes;
        const shift: usize = if (back >= live) back else 0;
        if (back + t.passes + 3 > 3 + state.window_rows) return error.Inkling2CacheTransaction;
        const origin = from.origin + shift;

        // host tables
        var enter: ?usize = null;
        var exits: [twodsd.max_nodes]usize = undefined;
        var n_exits: usize = 0;
        var segs: [twodsd.max_nodes]layers.Segment = undefined;
        const main_pos = set.main.pos.slice(i32, rows_cap);
        const main_seg_of = set.main.seg_of.slice(i32, rows_cap);
        const main_segs = set.main.segs.slice(ap.Seg, state.max_segments);
        for (plan.rows[0..n], 0..) |r, row| {
            const pos: usize = @intCast(r.pos);
            if (pos >= cache.capacity or pos < cursor_pos or pos - origin + 4 > 3 + state.window_rows) return error.Inkling2ContextFull;
            if (r.enter) {
                std.debug.assert(enter == null);
                enter = row;
            }
            segs[row] = .{ .cache = cache, .rows = 1, .pos = pos, .pass = r.pass };
            main_pos[row] = @intCast(pos);
            main_seg_of[row] = @intCast(row % ap.max_slots);
            main_segs[row] = .{ .row0 = 0, .n = 1, .p0 = @intCast(pos), .off = 0 };
            for (6..6 + conv.core_span) |layer| conv.tickConvRow(m, &set.main, cache, null, .{ .table = layer, .seg = row, .slot = layer + conv.core_span * (r.pass - 1), .row = row, .back = pos - origin });
        }
        // the last-pass readout first: an early readout two positions on reads the coda rows it stages
        for ([_]twodsd.Exit{ .final, .r1 }) |kind| for (plan.rows[0..n], 0..) |r, row| if (r.exit == kind) {
            exits[n_exits] = row;
            n_exits += 1;
        };
        var exit_segs: [twodsd.max_nodes]layers.Segment = undefined;
        const io_pos = set.io.pos.slice(i32, rows_cap);
        const io_seg_of = set.io.seg_of.slice(i32, rows_cap);
        const io_segs = set.io.segs.slice(ap.Seg, state.max_segments);
        for (exits[0..n_exits], 0..) |row, k| {
            const pos: usize = @intCast(plan.rows[row].pos);
            exit_segs[k] = .{ .cache = cache, .rows = 1, .pos = pos, .ordered = true };
            io_pos[k] = @intCast(pos);
            io_seg_of[k] = @intCast(k % ap.max_slots);
            io_segs[k] = .{ .row0 = 0, .n = 1, .p0 = @intCast(pos), .off = 0 };
            for (coda0..t.visits) |slot| conv.tickConvRow(m, &set.io, cache, null, .{ .table = slot, .seg = k, .slot = slot, .row = k, .back = pos - origin });
        }
        const meta_ref: state.Ref = .{ .buf = set.meta, .off = 0 };
        var enter_seg: [1]layers.Segment = undefined;
        var ids_ref: state.Ref = layers.at(t.ids, 0);
        if (enter) |row| {
            const r = plan.rows[row];
            const pos: usize = @intCast(r.pos);
            const mp: *state.Meta = @ptrCast(@alignCast(set.meta.contents()));
            mp.seg = .{ .row0 = 0, .n = 1, .p0 = @intCast(pos), .off = 0 };
            mp.pos = @intCast(pos);
            mp.seg_of = 0;
            for (0..6) |slot| conv.tickConvRow(m, &set.io, cache, mp, .{ .table = slot, .seg = 0, .slot = slot, .row = 0, .back = pos - origin });
            if (from.feed) |ref| {
                ids_ref = ref;
            } else t.ids.slice(u32, 4)[0] = r.token;
            enter_seg[0] = .{ .cache = cache, .rows = 1, .pos = pos };
        }

        var st: layers.Stages = .{ .queue = m.queue, .split = false };
        var e = st.enc();
        var part_ms: [part_count]f64 = @splat(0);
        layers.declareConvResources(e, &set.main, segs[0..1]);
        layers.declareConvResources(e, &set.io, segs[0..1]);
        // an error leaves the buffer ended and never committed
        errdefer st.e.?.end();
        // a position verified by the last tick: its histories, before anything reads them
        if (from.owed) |offset| {
            layers.commitHistories(m, e, cache, offset);
            e.barrier();
        }
        if (shift > 0) {
            for (0..t.visits) |slot| for (0..state.conv_states) |cs| {
                layers.copyBf16(m, e, cache.staged(slot, cs, shift), cache.staged(slot, cs, 0), live * state.convWidth(cs));
            };
            e.barrier();
        }
        if (plan.n_moves > 0) {
            for (plan.moves[0..plan.n_moves]) |mv| {
                copyRow(m, e, t.main.p, mv.from, t.main.p, mv.to, state.hidden);
                copyRow(m, e, t.main.prelude, mv.from, t.main.prelude, mv.to, state.hidden);
                copyRow(m, e, t.main.blocks, mv.from, t.main.blocks, mv.to, state.block_slots * state.hidden);
            }
            e.barrier();
        }
        try t.cut(m, &st, set, segs[0..1], &part_ms, 0);
        e = st.enc();
        // 1. the new row's prelude
        if (enter) |row| {
            layers.embedNorm(m, e, ids_ref, layers.at(t.io.p, 0), 1);
            e.barrier();
            for (0..6) |vi| try layers.visit(m, &st, &set.io, plan_.visit(@intCast(vi)), &enter_seg, 1, null, meta_ref, false);
            e = st.enc();
            e.barrier();
            copyRow(m, e, t.io.p, 0, t.main.p, row, state.hidden);
            copyRow(m, e, t.io.prelude, 0, t.main.prelude, row, state.hidden);
            copyRow(m, e, t.io.blocks, 0, t.main.blocks, row, state.block_slots * state.hidden);
            e.barrier();
            try t.cut(m, &st, set, segs[0..1], &part_ms, 1);
        }
        // 2. one core pass for every row
        for (6..6 + conv.core_span) |layer| {
            try layers.visitMixed(m, &st, &set.main, @intCast(layer), segs[0..n]);
            try t.cut(m, &st, set, segs[0..1], &part_ms, 2 + layer - 6);
        }
        // 3. readouts
        if (n_exits > 0) {
            e = st.enc();
            for (exits[0..n_exits], 0..) |row, k| {
                copyRow(m, e, t.main.p, row, t.io.p, k, state.hidden);
                copyRow(m, e, t.main.blocks, row, t.io.blocks, k, state.block_slots * state.hidden);
            }
            e.barrier();
            for (coda0..t.visits) |vi| try layers.visit(m, &st, &set.io, plan_.visit(@intCast(vi)), exit_segs[0..n_exits], n_exits, null, null, false);
            try t.cut(m, &st, set, segs[0..1], &part_ms, 14);
            e = st.enc();
            layers.arMix(m, e, layers.at(t.io.blocks, 0), layers.at(t.io.p, 0), layers.r(m.weights.output_query), layers.at(t.io.mlp_ar, 0), plan_.final_sources, 1, @intCast(n_exits), true);
            e.barrier();
            layers.norm(m, e, layers.at(t.io.mlp_ar, 0), m.weights.norm, layers.at(t.io.mlp_normed, 0), n_exits);
            e.barrier();
            layers.logitsArgmax(m, e, layers.at(t.io.mlp_normed, 0), layers.at(t.io.logits_all, 0), layers.at(t.io.argmax_vals, 0), layers.at(t.io.argmax_part_ids, 0), layers.at(set.out, 0), @intCast(n_exits), t.keep_logits);
        }
        e = st.enc();
        e.end();
        return .{
            .cb = st.cb.?.retain(),
            .set = from.set,
            .plan = plan.*,
            .cache = cache,
            .cursor_pos = cursor_pos,
            .origin_in = from.origin,
            .owed_in = from.owed,
            .origin = origin,
            .shifted = shift > 0,
            .enter = enter,
            .fed = from.feed != null and enter != null,
            .exits = exits,
            .n_exits = n_exits,
            .part_ms = part_ms,
            .encode_ms = now() - t0,
        };
    }

    /// Whether `job`, encoded ahead, is the tick `plan` asks for now.
    fn fits(t: *const Stream, job: *const Job, plan: *const twodsd.TickPlan, cache: *state.Cache) bool {
        if (job.cache != cache or job.cursor_pos != cache.len or job.origin_in != t.origin or job.owed_in != t.owed) return false;
        if (job.plan.n != plan.n or job.plan.n_moves != plan.n_moves) return false;
        for (job.plan.moves[0..plan.n_moves], plan.moves[0..plan.n_moves]) |a, b| if (a.from != b.from or a.to != b.to) return false;
        for (job.plan.rows[0..plan.n], plan.rows[0..plan.n]) |a, b| {
            if (a.pos != b.pos or a.pass != b.pass or a.enter != b.enter or a.exit != b.exit) return false;
            // the GPU fed the entering row the early readout itself
            if (b.enter and (!job.fed or t.raw_draft == null or t.raw_draft.? != b.token)) return false;
        }
        return true;
    }

    /// Encode the tick after `job` as it is if `job`'s drafts hold; null when that tick cannot be named yet.
    fn encodeAhead(t: *Stream, m: *const Model, job: *const Job) ?Job {
        var sched = t.sched;
        var readouts: twodsd.Readouts = undefined;
        var feed: ?state.Ref = null;
        var commits = false;
        for (job.exits[0..job.n_exits], 0..) |row, k| switch (job.plan.rows[row].exit) {
            .final => {
                // the draft holds: the last pass names the token after the cursor
                if (sched.n < 2) return null;
                readouts[row] = sched.nodes[1].token;
                commits = true;
            },
            .r1 => {
                // not known yet: the tick reads it on the GPU
                readouts[row] = std.math.maxInt(u32);
                feed = layers.at(t.sets[job.set].out, k * 4);
            },
            .none => unreachable,
        };
        switch (sched.land(&readouts)) {
            .bonus => return null,
            .running, .accepted => {},
        }
        if (sched.n == 0) return null;
        var plan: twodsd.TickPlan = undefined;
        sched.plan(&plan);
        return t.encode(m, &plan, .{
            .cache = job.cache,
            .cursor_pos = job.cursor_pos + @intFromBool(commits),
            .origin = job.origin,
            .owed = if (commits) job.cursor_pos + 1 - job.origin else null,
            .set = 1 - job.set,
            .feed = feed,
        }) catch null;
    }

    /// One tick: the scheduler's plan on the GPU, then its readouts back to the scheduler.
    pub fn tick(t: *Stream, m: *const Model, edit: ?Edit) !twodsd.Landed {
        const t0 = now();
        const cache = t.cache orelse return error.Inkling2NoTransaction;
        var plan: twodsd.TickPlan = undefined;
        t.sched.plan(&plan);
        const n: usize = plan.n;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        var job: Job = undefined;
        var have = false;
        if (t.ready) |ready| {
            if (t.fits(&ready, &plan, cache)) {
                job = ready;
                t.ready = null;
                have = true;
                t.stats.ahead_used += 1;
            } else t.discard();
        }
        if (!have) job = try t.encode(m, &plan, .{ .cache = cache, .cursor_pos = cache.len, .origin = t.origin, .owed = t.owed, .set = t.cur });
        const cb = job.cb;
        defer cb.release();
        cb.commit();
        const t1 = now();
        // the tick after this one, while this one runs (a tick in parts commits as it is encoded: never ahead)
        if (t.ahead and !t.parts) t.ready = t.encodeAhead(m, &job);
        cb.wait();
        const t2 = now();
        if (cb.failure()) |msg| {
            t.discard();
            std.log.err("inkling2_loop 2dsd tick: {s}", .{msg});
            return error.GpuFailed;
        }
        var part_ms = job.part_ms;
        part_ms[if (job.n_exits > 0) 15 else 13] += cb.gpuSeconds() * 1e3;
        var gpu_ms: f64 = 0;
        for (part_ms) |v| gpu_ms += v;
        t.owed = null;
        t.origin = job.origin;
        t.cur = 1 - job.set;
        if (job.shifted) t.stats.rebases += 1;

        var readouts: twodsd.Readouts = undefined;
        const got = t.sets[job.set].out.slice(u32, twodsd.max_nodes);
        t.raw_draft = null;
        for (job.exits[0..job.n_exits], 0..) |row, k| {
            readouts[row] = got[k];
            if (plan.rows[row].exit == .r1) t.raw_draft = got[k];
        }
        if (edit) |x| x.f(x.ctx, &plan, &readouts);
        const cursor_pos = job.cursor_pos;
        const landed = t.sched.land(&readouts);
        switch (landed) {
            .running => {},
            .accepted, .bonus => {
                // every visit of the cursor's position has run: its histories are the three staged rows ending at it
                t.owed = cursor_pos + 1 - t.origin;
                cache.len += 1;
                cache.tap = .{};
                cache.first_token = null;
                t.stats.tokens += 1;
                if (landed == .bonus) {
                    t.stats.bonus += 1;
                    // nothing is in flight: the restart stages from the histories again
                    t.origin = cache.len;
                } else t.stats.accepted += 1;
            },
        }
        t.stats.ticks += 1;
        t.stats.core_rows += n;
        t.stats.exit_rows += job.n_exits;
        t.stats.enter_rows += @intFromBool(job.enter != null);
        t.stats.gpu_ms += gpu_ms;
        t.stats.encode_ms += t1 - t0;
        const t3 = now();
        t.stats.wall_ms += t3 - t0;
        if (n == t.passes and job.enter != null and job.n_exits == 2 and plan.n_moves == 0 and !job.shifted and t.last_end != 0) {
            const x = &t.stats.steady;
            x.ticks += 1;
            for (&x.part_ms, part_ms) |*to, v| to.* += v;
            x.gpu_ms += gpu_ms;
            x.encode_ms += t1 - t0;
            x.wait_ms += t2 - t1;
            x.land_ms += t3 - t2;
            x.gap_ms += t0 - t.last_end;
        }
        t.last_end = t3;
        return landed;
    }
};
