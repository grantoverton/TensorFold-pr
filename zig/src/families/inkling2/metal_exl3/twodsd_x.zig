//! TF_INK_2DSD_X: concurrent 2DSD (2DSD-CONCURRENT.md).
const std = @import("std");
const mtl = @import("metal");
const twodsd = @import("../twodsd.zig");
const ap = @import("attention_plan.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const layers = @import("forward_layers.zig");
const conv = @import("forward_conv.zig");
const Model = @import("model.zig").Model;

pub const env = "TF_INK_2DSD_X";
/// The most streams of a round that run as ticks (default 4, at most 8): a larger round runs plain.
pub const max_n_env = "TF_INK_2DSD_X_MAX_N";
/// The most tokens a stream's path holds ahead of it (default and most: `twodsd.leadCap`; 1 holds none past the round).
pub const lead_env = "TF_INK_2DSD_X_LEAD";
/// TF_INK_2DSD_X_AHEAD.
pub const ahead_env = "TF_INK_2DSD_X_AHEAD";
/// TF_INK_2DSD_X_PARTS: a measurement.
pub const parts_env = "TF_INK_2DSD_X_PARTS";

/// A tick's parts in run order.
pub const part_count = 16;

fn flag(name: [:0]const u8) bool {
    return @import("sys").environment.read(bool, name, false) catch false;
}

/// A switch that is on unless set to 0 or empty.
fn flagOn(name: [:0]const u8) bool {
    return @import("sys").environment.read(bool, name, true) catch true;
}

pub fn wanted() bool {
    return flag(env);
}

fn number(name: [:0]const u8, default: u32) u32 {
    return @import("sys").environment.read(u32, name, default) catch default;
}

pub const max_lanes = twodsd.XGate.hard_max_n;
pub const main_cap = twodsd.XGate.max_rows;
pub const exit_cap = max_lanes * 2;
pub const carry_cap = max_lanes * twodsd.max_nodes;
/// The staged rows move to the front once the stream is this many positions past the origin.
pub const rebase_at = 8;

/// A test's hand on a lane's readouts before its scheduler sees them. Serving passes none.
pub const Edit = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, cache: *state.Cache, plan: *const twodsd.TickPlan, readouts: *twodsd.Readouts) void,
};

/// A test's look at every last-pass readout: `logits` is that row of `io.logits_all` (with `keep_logits`).
pub const Final = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, cache: *state.Cache, pos: usize, token: u32, logits: []const u8) void,
};

/// Sums over the ticks that ran a given number of streams.
pub const Bucket = struct {
    ticks: u64 = 0,
    rows: u64 = 0,
    readouts: u64 = 0,
    /// Host ms from the tick's start to its commit, from the commit to the GPU's end, and from there to the
    encode_ms: f64 = 0,
    wait_ms: f64 = 0,
    land_ms: f64 = 0,
    gpu_ms: f64 = 0,
    part_ms: [part_count]f64 = @splat(0),
    /// Host ms between the tick before's end and this tick's start.
    inner: u64 = 0,
    gap_ms: f64 = 0,
    first: u64 = 0,
    first_gap_ms: f64 = 0,
};

pub const Stats = struct {
    /// Tokens streams took from their lanes.
    tokens: u64 = 0,
    ticks: u64 = 0,
    /// Lanes summed over ticks, and ticks by how many lanes ran.
    lane_ticks: u64 = 0,
    by_lanes: [max_lanes + 1]u64 = @splat(0),
    core_rows: u64 = 0,
    enter_rows: u64 = 0,
    exit_rows: u64 = 0,
    accepted: u64 = 0,
    bonus: u64 = 0,
    /// Lanes started, lanes dropped while alive, and tokens committed that no stream took.
    starts: u64 = 0,
    drops: u64 = 0,
    unused: u64 = 0,
    rebases: u64 = 0,
    /// Rounds with a lane, and rows of such streams that ran plain (the gate's rows before ticks start).
    rounds: u64 = 0,
    plain_rows: u64 = 0,
    gpu_ms: f64 = 0,
    wall_ms: f64 = 0,
    /// Ticks that ran as encoded ahead, ticks encoded ahead and dropped, and the host ms the used ones took to encode.
    ahead_used: u64 = 0,
    ahead_dropped: u64 = 0,
    ahead_encode_ms: f64 = 0,
    by: [max_lanes + 1]Bucket = @splat(.{}),
};

pub const Lane = struct {
    cache: ?*state.Cache = null,
    host: twodsd.Lane,
    /// The stream's plain rows before its ticks start.
    gate: twodsd.Gate = .{},
    /// The position whose convolution rows are staged row 3 of every slot.
    origin: usize = 0,
    /// The histories are behind the stream's length: a `commit_histories` is owed.
    stale: bool = false,
    /// The stream took its token in the round being run: `keep` has nothing to do for it.
    answered: bool = false,
    /// This stream's tokens through ticks, the ticks its rows ran in, and its plain rows since the lane was made.
    tokens: u64 = 0,
    ticks: u64 = 0,
    plain: u64 = 0,
    /// The lane's last early readout as the GPU wrote it, and the tick it came from (0: none).
    raw_draft: u32 = 0,
    raw_tick: u64 = 0,
};

pub const RowRef = struct { lane: usize, row: usize };

/// Row copies between two sets of carried state, neighbours merged into one launch.
pub const Copies = struct {
    const Run = struct { from: usize, to: usize, n: usize };
    runs: [2 * main_cap]Run = undefined,
    n: usize = 0,

    pub fn add(c: *Copies, from: usize, to: usize) void {
        if (c.n > 0) {
            const last = &c.runs[c.n - 1];
            if (last.from + last.n == from and last.to + last.n == to) {
                last.n += 1;
                return;
            }
        }
        c.runs[c.n] = .{ .from = from, .to = to, .n = 1 };
        c.n += 1;
    }
};

pub const Carried = struct { p: mtl.Buffer, prelude: mtl.Buffer, blocks: mtl.Buffer };

pub const table_fields = [_][]const u8{ "pos", "seg_of", "segs", "conv_segs", "conv_dyn_segs" };

/// The host-written tables of a tick, its entering rows' tokens and its readouts' argmax.
pub const Set = struct {
    /// Views of the driver's scratches with this set's own position, segment and convolution tables.
    pre: state.Scratch,
    main: state.Scratch,
    io: state.Scratch,
    ids: mtl.Buffer,
    /// The readouts' argmax, every lane's last-pass row first.
    out: mtl.Buffer,
};

/// A lane as a tick is encoded for it.
pub const View = struct {
    lane: *Lane,
    /// It runs in the tick.
    on: bool,
    /// The stream's length, the staging origin and whether a history move is owed when the tick starts.
    len: usize,
    origin: usize,
    stale: bool,
    plan: twodsd.TickPlan = undefined,
};

/// The segments of a tick, declared to every encoder that runs a part of it.
pub const Declared = struct {
    main: [main_cap]layers.Segment,
    pre: [max_lanes]layers.Segment,
    exit: [exit_cap]layers.Segment,
    k_rows: usize,
    n_enter: usize,
    n_exits: usize,

    pub fn declare(d: *const Declared, e: mtl.ComputeEncoder, set: *Set) void {
        layers.declareConvResources(e, &set.main, d.main[0..d.k_rows]);
        if (d.n_enter > 0) layers.declareConvResources(e, &set.pre, d.pre[0..d.n_enter]);
        if (d.n_exits > 0) layers.declareConvResources(e, &set.io, d.exit[0..d.n_exits]);
    }
};

/// An encoded tick: its command buffer, ended and not committed, and what it was encoded for.
pub const Job = struct {
    cb: mtl.CommandBuffer,
    set: usize,
    n: usize,
    views: [max_lanes]View,
    /// Each lane's staging origin once the tick has run, and whether its staged rows moved.
    origin: [max_lanes]usize,
    shifted: [max_lanes]bool,
    exits: [exit_cap]RowRef,
    n_exits: usize,
    k_rows: usize,
    n_enter: usize,
    ran: usize,
    /// The tick whose early readouts its fed rows read; 0: none are fed.
    after: u64,
    part_ms: [part_count]f64,
    encode_ms: f64,
};

pub fn copyRows(m: *const Model, e: mtl.ComputeEncoder, c: *const Copies, from: Carried, to: Carried, prelude: bool) void {
    const h = state.hidden;
    for (c.runs[0..c.n]) |r| {
        layers.copyBf16(m, e, layers.at(from.p, r.from * h * 2), layers.at(to.p, r.to * h * 2), r.n * h);
        if (prelude) layers.copyBf16(m, e, layers.at(from.prelude, r.from * h * 2), layers.at(to.prelude, r.to * h * 2), r.n * h);
        layers.copyBf16(m, e, layers.at(from.blocks, r.from * state.block_slots * h * 2), layers.at(to.blocks, r.to * state.block_slots * h * 2), r.n * state.block_slots * h);
    }
}

pub fn now() f64 {
    if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

pub const X = struct {
    /// The entering rows' prelude, the rows of a tick, the readouts.
    pre: state.Scratch,
    main: state.Scratch,
    io: state.Scratch,
    /// Every lane's rows between ticks: lane i's row r is row i * max_nodes + r.
    carry: Carried,
    sets: [2]Set,
    /// The set the next tick encoded here uses.
    cur: usize = 0,
    /// TF_INK_2DSD_X_AHEAD and TF_INK_2DSD_X_PARTS, read at init.
    ahead: bool = false,
    parts: bool = false,
    /// The next tick, encoded ahead.
    ready: ?Job = null,
    /// Ticks run: a tick's serial is the count after it.
    serial: u64 = 0,
    /// When the tick before ended.
    last_end: f64 = 0,
    lanes: [max_lanes]Lane,
    passes: u32,
    visits: usize,
    gate: twodsd.XGate,
    lead: u8,
    /// Plain rows of a stream before its lane starts (`twodsd.Gate.need` of a new lane).
    plain_first: u32 = twodsd.Gate.base,
    /// Also keep each readout's logits in `io.logits_all` (tests).
    keep_logits: bool = false,
    edit: ?Edit = null,
    final: ?Final = null,
    stats: Stats = .{},

    pub fn init(m: *const Model) !X {
        const lp = m.config.text.loop orelse return error.Inkling2NotMini;
        const passes: u8 = @intCast(lp.passes);
        const cap = twodsd.leadCap(passes);
        const lead: u8 = @intCast(std.math.clamp(number(lead_env, cap), 1, @max(cap, 1)));
        const host = try twodsd.Lane.init(.{ .passes = passes }, lead);
        const gate = twodsd.XGate.init(number(max_n_env, twodsd.XGate.default_max_n), passes);
        const visits: usize = m.weight_plan.n_visits;
        const shared = mtl.ResourceOptions.shared;
        var made: [3 + 4 + 3 * table_fields.len]mtl.Buffer = undefined;
        var n_made: usize = 0;
        errdefer for (made[0..n_made]) |b| b.deinit();
        var pre = try state.Scratch.initFor(m.device, max_lanes, state.max_attention_stride, visits);
        errdefer pre.deinit();
        var main = try state.Scratch.initFor(m.device, main_cap, state.max_attention_stride, visits);
        errdefer main.deinit();
        var io = try state.Scratch.initFor(m.device, exit_cap, state.max_attention_stride, visits);
        errdefer io.deinit();
        const h2 = state.hidden * 2;
        for ([_]usize{ carry_cap * h2, carry_cap * h2, carry_cap * state.block_slots * h2 }) |size| {
            made[n_made] = try m.device.buffer(size, shared);
            n_made += 1;
        }
        var sets: [2]Set = undefined;
        for (&sets, 0..) |*set, i| {
            set.pre = pre;
            set.main = main;
            set.io = io;
            if (i == 1) inline for (table_fields) |f| {
                inline for (.{ "pre", "main", "io" }) |which| {
                    @field(@field(set, which), f) = try m.device.buffer(@field(@field(set, which), f).length(), shared);
                    made[n_made] = @field(@field(set, which), f);
                    n_made += 1;
                }
            };
            set.ids = try m.device.buffer(max_lanes * 4, shared);
            made[n_made] = set.ids;
            n_made += 1;
            set.out = try m.device.buffer(exit_cap * 4, shared);
            made[n_made] = set.out;
            n_made += 1;
        }
        var lanes: [max_lanes]Lane = undefined;
        for (&lanes) |*l| l.* = .{ .host = host };
        const parts = flag(parts_env);
        return .{ .pre = pre, .main = main, .io = io, .carry = .{ .p = made[0], .prelude = made[1], .blocks = made[2] }, .sets = sets, .ahead = flagOn(ahead_env) and !parts, .parts = parts, .lanes = lanes, .passes = passes, .visits = visits, .gate = gate, .lead = lead };
    }

    pub fn deinit(x: *X) void {
        x.discard();
        inline for (table_fields) |f| {
            inline for (.{ "pre", "main", "io" }) |which| @field(@field(x.sets[1], which), f).deinit();
        }
        for (x.sets) |set| {
            set.ids.deinit();
            set.out.deinit();
        }
        x.pre.deinit();
        x.main.deinit();
        x.io.deinit();
        for ([_]mtl.Buffer{ x.carry.p, x.carry.prelude, x.carry.blocks }) |b| b.deinit();
        x.* = undefined;
    }

    /// Bytes of GPU buffers the driver holds.
    pub fn bytes(visits: usize) u64 {
        const h2 = state.hidden * 2;
        var out: u64 = 0;
        for ([_]usize{ max_lanes, main_cap, exit_cap }) |rows| out += state.scratchBytesFor(rows, state.max_attention_stride, visits);
        // the second set's tables: a segment's convolution entries a visit, for each of the three scratches
        return out + carry_cap * h2 * (2 + state.block_slots) + 3 * visits * state.max_segments * (3 * @sizeOf(state.InkConvSeg) + 2 * @sizeOf(glue.InkConvDynSeg)) + 8192;
    }

    pub fn find(x: *X, cache: *const state.Cache) ?*Lane {
        for (&x.lanes) |*l| if (l.cache == cache) return l;
        return null;
    }

    fn claim(x: *X, cache: *state.Cache) ?*Lane {
        for (&x.lanes) |*l| if (l.cache == null) {
            const host = l.host;
            l.* = .{ .cache = cache, .host = host, .gate = .{ .need = x.plain_first } };
            l.host.clear();
            return l;
        };
        return null;
    }

    pub fn index(x: *const X, lane: *const Lane) usize {
        return (@intFromPtr(lane) - @intFromPtr(&x.lanes[0])) / @sizeOf(Lane);
    }

    /// Run the history move a lane owes now. The lane goes on as it was.
    fn flush(x: *X, m: *const Model, lane: *Lane) !void {
        if (!lane.stale) return;
        // a tick encoded ahead would run this move itself
        x.discard();
        const cache = lane.cache.?;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        layers.commitHistories(m, e, cache, cache.len - lane.origin);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop 2dsd x commit: {s}", .{msg});
            return error.GpuFailed;
        }
        lane.stale = false;
    }

    /// Every lane's owed history move, now (tests: the streams can then be compared as they stand).
    pub fn flushAll(x: *X, m: *const Model) !void {
        for (&x.lanes) |*l| if (l.cache != null) try x.flush(m, l);
    }

    fn dropLane(x: *X, m: *const Model, lane: *Lane) !void {
        try x.flush(m, lane);
        if (lane.host.alive) {
            // its rows are no longer what a tick encoded ahead runs
            x.discard();
            x.stats.drops += 1;
            x.stats.unused += lane.host.lead;
            lane.gate.other(lane.host.taken);
        } else lane.gate.other(null);
        lane.host.clear();
    }

    /// The stream is about to be used at fixed depth, or not at all: forget what is in flight for it.
    pub fn drop(x: *X, m: *const Model, cache: *const state.Cache) !void {
        if (x.find(cache)) |lane| try x.dropLane(m, lane);
    }

    /// The same without the GPU, for a stream that is being destroyed: its lane is free again.
    pub fn forget(x: *X, cache: *const state.Cache) ?Lane {
        const lane = x.find(cache) orelse return null;
        x.discard();
        const was = lane.*;
        if (lane.host.alive) {
            x.stats.drops += 1;
            x.stats.unused += lane.host.lead;
        }
        lane.host.clear();
        lane.cache = null;
        lane.stale = false;
        return was;
    }

    /// Whether the stream's row of this round, `token` at `cache.len`, runs as ticks.
    pub fn admit(x: *X, m: *const Model, cache: *state.Cache, token: u32, limit: usize, eligible: bool) !bool {
        const ok = eligible and cache.pending == null and cache.visits == x.visits and m.weight_plan.n_visits == x.visits and cache.len < cache.capacity and token < m.config.text.vocab;
        const lane = x.find(cache) orelse blk: {
            if (!ok) return false;
            break :blk x.claim(cache) orelse return false;
        };
        lane.answered = false;
        if (!ok or (lane.host.alive and !lane.host.holds(token, cache.len))) try x.dropLane(m, lane);
        if (!ok or !lane.gate.row(1, lane.host.alive)) {
            lane.plain += 1;
            x.stats.plain_rows += 1;
            return false;
        }
        if (!lane.host.alive) {
            lane.host.start(token, cache.len, @min(@max(limit, cache.len), cache.capacity - 1));
            lane.origin = cache.len;
            x.stats.starts += 1;
        }
        return true;
    }

    /// Whether `cache`'s stream took its token from its lane in the last round; asked once (`keep`).
    pub fn took(x: *X, cache: *const state.Cache) bool {
        const lane = x.find(cache) orelse return false;
        defer lane.answered = false;
        return lane.answered;
    }

    /// One shared round for the admitted streams.
    pub fn round(x: *X, m: *const Model, caches: []const *state.Cache, out: []u32) !void {
        std.debug.assert(caches.len == out.len and caches.len > 0 and caches.len <= max_lanes);
        var ls: [max_lanes]*Lane = undefined;
        var hosts: [max_lanes]*const twodsd.Lane = undefined;
        var owes: [max_lanes]bool = undefined;
        var run: [max_lanes]bool = undefined;
        const n = caches.len;
        for (caches, 0..) |cache, i| {
            const lane = x.find(cache) orelse return error.Inkling2NoTransaction;
            if (!lane.host.alive or lane.host.at != cache.len) return error.Inkling2NoTransaction;
            ls[i] = lane;
            hosts[i] = &lane.host;
            owes[i] = true;
        }
        x.stats.rounds += 1;
        var first = true;
        while (true) {
            for (ls[0..n], 0..) |lane, i| if (owes[i]) {
                const z = lane.host.take() orelse continue;
                const cache = lane.cache.?;
                // every visit of the stream's row has run: it is one longer, its histories owed
                cache.len += 1;
                cache.tap = .{};
                cache.first_token = null;
                lane.stale = true;
                lane.answered = true;
                lane.tokens += 1;
                x.stats.tokens += 1;
                out[i] = z;
                owes[i] = false;
            };
            if (!twodsd.pick(hosts[0..n], owes[0..n], run[0..n])) return;
            try x.tick(m, ls[0..n], run[0..n], owes[0..n], first);
            first = false;
        }
    }

    /// Drop a tick encoded ahead: it was never committed.
    pub fn discard(x: *X) void {
        if (x.ready) |job| {
            job.cb.release();
            x.stats.ahead_dropped += 1;
        }
        x.ready = null;
    }

    const enc = @import("twodsd_x_encode.zig");
    pub const cut = enc.cut;
    pub const encode = enc.encode;
    pub const fits = enc.fits;
    pub const encodeAhead = enc.encodeAhead;
    pub const tick = enc.tick;
};
