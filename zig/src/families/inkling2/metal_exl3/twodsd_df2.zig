//! TF_INK_2DSD_DF2: DFlash2 blocks through 2DSD ticks, one greedy stream (docs/design/inkling2-2dsd-df2.md).
const std = @import("std");
const mtl = @import("metal");
const blocks = @import("../twodsd_blocks.zig");
const ap = @import("attention_plan.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const layers = @import("forward_layers.zig");
const conv = @import("forward_conv.zig");
const dflash2 = @import("dflash2.zig");
const Model = @import("model.zig").Model;

const types = @import("twodsd_df2_types.zig");
pub const env = types.env;
pub const k_env = types.k_env;
pub const wanted = types.wanted;
pub const kWanted = types.kWanted;
pub const openProblem = types.openProblem;
pub const Edit = types.Edit;
pub const Force = types.Force;
pub const Stats = types.Stats;
pub const Fault = types.Fault;

/// Rows of the feature ring, by position.
pub const ring_rows = 64;
const rows_cap = state.window_rows;
const h2 = state.hidden * 2;
const tap_rows = 3 + state.window_rows;

const Placed = struct { id: u32, row: u8, n: u8 };

/// An id the embed table cannot hold becomes 0, a safe in-range stand-in. The scheduler still sees the raw id.
pub fn clampEmbedId(id: u32, vocab: u32) u32 {
    return if (id >= vocab) 0 else id;
}

/// What a tick encoded: the readouts' rows and the entering block.
const Job = struct {
    cb: mtl.CommandBuffer,
    final_seg: ?usize,
    r1_seg: ?usize,
    nf: usize,
    n1: usize,
    enter: ?blocks.Want,
    origin: usize,
    shifted: bool,
    drafted: bool,
};

pub const Stream = struct {
    /// The rows in flight between ticks: a tick gathers them from one scratch into the other.
    scr: [2]state.Scratch,
    /// The readouts.
    io: state.Scratch,
    /// The drafter's features by position (`ring_rows` rows of `state.feature_row_bytes`).
    feat: mtl.Buffer,
    /// The entering block's ids when the host names them (forced drafts, or a block with no drafts).
    ids: mtl.Buffer,
    /// The readouts' argmax, the last-pass block's rows first.
    out: mtl.Buffer,
    /// A copy of the staged rows while the window moves (source and target overlap).
    spare: mtl.Buffer,
    /// The scratch the last tick ran in, and where its blocks' rows are.
    cur: usize = 0,
    placed: [blocks.max_blocks]Placed = undefined,
    n_placed: usize = 0,
    sched: blocks.Scheduler,
    passes: u32,
    visits: usize,
    cache: ?*state.Cache = null,
    /// The position whose convolution rows are staged row 3 of every slot.
    origin: usize = 0,
    /// The position `cache.conv`'s histories end before.
    hist_at: usize = 0,
    /// The verified tokens of the last verification not handed out yet, and the token each one follows.
    bank: [blocks.max_block]u32 = undefined,
    bank_n: u8 = 0,
    bank_i: u8 = 0,
    bank_in: u32 = 0,
    drafter: ?*dflash2.Drafter = null,
    lane: ?*dflash2.Lane = null,
    /// Positions before this were absorbed with their final features.
    fresh: u64 = 0,
    /// Tests: drafts from the host, not the drafter.
    force: ?Force = null,
    /// Tests: keep each readout's logits in `io.logits_all`; `last_row` is the row of the token last handed out.
    keep_logits: bool = false,
    last_row: usize = 0,
    /// Tests: a planted fault, which the GPU test must see go red.
    fault: Fault = .none,
    stats: Stats = .{},

    pub fn init(m: *const Model, k: u8) !Stream {
        const lp = m.config.text.loop orelse return error.Inkling2NotMini;
        const sched = try blocks.Scheduler.init(.{ .passes = @intCast(lp.passes), .k = k });
        const visits: usize = m.weight_plan.n_visits;
        var a = try state.Scratch.initFor(m.device, rows_cap, state.max_attention_stride, visits);
        errdefer a.deinit();
        var b = try state.Scratch.initFor(m.device, rows_cap, state.max_attention_stride, visits);
        errdefer b.deinit();
        var io = try state.Scratch.initFor(m.device, rows_cap, state.max_attention_stride, visits);
        errdefer io.deinit();
        const shared = mtl.ResourceOptions.shared;
        const feat = try m.device.buffer(ring_rows * state.feature_row_bytes, shared);
        errdefer feat.deinit();
        const ids = try m.device.buffer(rows_cap * 4, shared);
        errdefer ids.deinit();
        const out = try m.device.buffer(rows_cap * 4, shared);
        errdefer out.deinit();
        const spare = try m.device.buffer(state.tapsBytesFor(visits), mtl.ResourceOptions.private);
        errdefer spare.deinit();
        return .{ .scr = .{ a, b }, .io = io, .feat = feat, .ids = ids, .out = out, .spare = spare, .sched = sched, .passes = lp.passes, .visits = visits };
    }

    pub fn deinit(t: *Stream) void {
        for (&t.scr) |*s| s.deinit();
        t.io.deinit();
        t.feat.deinit();
        t.ids.deinit();
        t.out.deinit();
        t.spare.deinit();
        t.* = undefined;
    }

    /// Bytes of GPU buffers a stream driver holds.
    pub fn bytes(visits: usize) u64 {
        return 3 * state.scratchBytesFor(rows_cap, state.max_attention_stride, visits) + ring_rows * state.feature_row_bytes + state.tapsBytesFor(visits) + 4096;
    }

    fn now() f64 {
        if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
    }

    /// The histories to the stream's length now. After it the stream is the fixed-depth stream at `cache.len`.
    pub fn flush(t: *Stream, m: *const Model) !void {
        const cache = t.cache orelse return;
        if (t.hist_at == cache.len or t.fault == .no_commit) return;
        std.debug.assert(cache.len >= t.origin and cache.len - t.origin <= state.window_rows);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        layers.commitHistories(m, e, cache, cache.len - t.origin);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop 2dsd df2 commit: {s}", .{msg});
            return error.GpuFailed;
        }
        t.hist_at = cache.len;
    }

    fn clearPath(t: *Stream) void {
        t.sched.clear();
        t.bank_n = 0;
        t.bank_i = 0;
        t.n_placed = 0;
    }

    /// Forget everything in flight. The stream is left as the fixed-depth stream at its length.
    pub fn drop(t: *Stream, m: *const Model) !void {
        try t.flush(m);
        t.clearPath();
        t.cache = null;
        t.lane = null;
    }

    /// The same without the GPU: for a stream that is being destroyed.
    pub fn forget(t: *Stream, cache: *const state.Cache) void {
        if (t.cache != cache) return;
        t.clearPath();
        t.cache = null;
        t.lane = null;
    }

    /// Whether the path in flight goes on from `token` at `pos`.
    fn holds(t: *const Stream, token: u32, pos: usize) bool {
        const s = &t.sched;
        if (s.planned != 0 or s.base != pos) return false;
        if (s.n > 0) return s.blocks[0].pos == pos and s.blocks[0].tokens[0] == token and s.blocks[0].sure;
        if (s.want) |w| return w.pos == pos and w.token == token and w.sure;
        return false;
    }

    /// The verified token after `token` at `cache.len`, the length then one more; `lane` null with forced drafts.
    pub fn next(t: *Stream, m: *const Model, cache: *state.Cache, token: u32, limit: usize, lane: ?*dflash2.Lane, edit: ?Edit) !u32 {
        if (cache.pending != null or cache.visits != t.visits or m.weight_plan.n_visits != t.visits) return error.Inkling2CacheShape;
        if (cache.len >= cache.capacity or token >= m.config.text.vocab) return error.Inkling2ContextFull;
        if (t.force == null and (lane == null or t.drafter == null)) return error.Inkling2NoDrafter;
        if (t.cache == cache and t.bank_i < t.bank_n) {
            if (token == t.bank_in) {
                const z = t.bank[t.bank_i];
                t.last_row = t.bank_i;
                t.bank_i += 1;
                t.bank_in = z;
                t.take(cache);
                t.stats.banked += 1;
                return z;
            }
            // another token than the verified one: what follows it goes
            try t.flush(m);
            t.clearPath();
        }
        if (t.cache != cache or !t.holds(token, cache.len)) {
            if (t.cache != null) try t.flush(m);
            t.clearPath();
            t.cache = cache;
            t.lane = lane;
            t.sched.start(token, cache.len, @min(@max(limit, cache.len), cache.capacity - 1));
            t.origin = cache.len;
            t.hist_at = cache.len;
            t.fresh = cache.len;
            // rows the lane never saw (they ran at full depth without features): it holds from here
            if (lane) |l| if (l.end < cache.len) {
                l.from = cache.len;
            };
            t.stats.restarts += 1;
        }
        while (true) {
            const landed = try t.tick(m, edit);
            if (landed.n == 0) continue;
            t.bank = landed.out;
            t.bank_n = landed.n;
            t.bank_i = 1;
            t.bank_in = landed.out[0];
            t.last_row = 0;
            t.take(cache);
            return landed.out[0];
        }
    }

    fn take(t: *Stream, cache: *state.Cache) void {
        cache.len += 1;
        cache.tap = .{};
        cache.first_token = null;
        t.stats.tokens += 1;
    }

    /// `rows` rows from `from` into the feature ring at `pos`.., channel `ch`.
    fn capture(t: *Stream, m: *const Model, e: mtl.ComputeEncoder, from: state.Ref, pos: u64, rows: usize, ch: usize) void {
        var done: usize = 0;
        while (done < rows) {
            const q: usize = @intCast((pos + done) % ring_rows);
            const n = @min(rows - done, ring_rows - q);
            layers.captureTap(m, e, .{ .buf = from.buf, .off = from.off + done * h2 }, layers.at(t.feat, q * state.feature_row_bytes), n, ch);
            done += n;
        }
    }

    /// The ring's rows [p0, p0 + rows) into the lane.
    fn absorb(t: *Stream, e: mtl.ComputeEncoder, d: *dflash2.Drafter, l: *dflash2.Lane, p0: u64, rows: usize) void {
        var done: usize = 0;
        while (done < rows) {
            const q: usize = @intCast((p0 + done) % ring_rows);
            const n = @min(rows - done, ring_rows - q);
            dflash2.Drafter.direct.absorb(d, e, l, layers.at(t.feat, q * state.feature_row_bytes), p0 + done, n);
            done += n;
        }
        t.stats.absorbed += rows;
    }

    /// The tap channel a core visit's entry fills for a row at `pass` of `layer`: its slot's pass or an earlier one.
    fn coreTap(m: *const Model, layer: usize, pass: u32) ?usize {
        for (m.tap_cache_slots, 0..) |slot, ch| {
            if (slot < 6 or slot >= 6 + conv.core_span * m.config.text.loop.?.passes) continue;
            const l = 6 + (slot - 6) % conv.core_span;
            const p: u32 = @intCast((slot - 6) / conv.core_span + 1);
            if (l == layer and pass <= p) return ch;
        }
        return null;
    }

    fn visitTap(m: *const Model, slot: usize) ?usize {
        for (m.tap_cache_slots, 0..) |s, ch| if (s == slot) return ch;
        return null;
    }

    fn encode(t: *Stream, m: *const Model, cache: *state.Cache, plan: *const blocks.TickPlan, enter: ?blocks.Want) !Job {
        const plan_ = &m.weight_plan;
        const n: usize = plan.n;
        const nxt = 1 - t.cur;
        const s = &t.scr[nxt];
        const prev = &t.scr[t.cur];
        const coda0: usize = 6 + conv.core_span * t.passes;
        std.debug.assert(coda0 + 6 == t.visits);
        const base: usize = @intCast(t.sched.base);
        std.debug.assert(base == cache.len);

        // the rows: newest block first
        var off: [blocks.max_blocks]usize = undefined;
        var total: usize = 0;
        for (plan.segs[0..n], 0..) |sg, j| {
            off[j] = total;
            total += sg.n;
        }
        if (total > rows_cap) return error.Inkling2RowsExceeded;
        const pos_end: usize = @intCast(plan.segs[0].pos + plan.segs[0].n);
        // keep the rows in flight inside the staging window: move the verified position's rows to the front
        const shift: usize = if (pos_end - t.origin > state.window_rows) base - t.origin else 0;
        const origin = t.origin + shift;
        if (pos_end - origin > state.window_rows or pos_end > cache.capacity) return error.Inkling2CacheTransaction;

        // host tables
        var segs: [blocks.max_blocks]layers.Segment = undefined;
        const pos_t = s.pos.slice(i32, rows_cap);
        const seg_of = s.seg_of.slice(i32, rows_cap);
        const tab = s.segs.slice(ap.Seg, state.max_segments);
        for (plan.segs[0..n], 0..) |sg, j| {
            const pos: usize = @intCast(sg.pos);
            if (pos < base) return error.Inkling2CacheTransaction;
            for (0..sg.n) |r| {
                pos_t[off[j] + r] = @intCast(pos + r);
                seg_of[off[j] + r] = @intCast(j % ap.max_slots);
            }
            tab[j] = .{ .row0 = 0, .n = sg.n, .p0 = @intCast(pos), .off = 0 };
            segs[j] = .{ .cache = cache, .rows = sg.n, .pos = pos, .pass = sg.pass };
            for (6..6 + conv.core_span) |layer| conv.tickConvRow(m, s, cache, null, .{ .table = layer, .seg = j, .slot = layer + conv.core_span * (if (t.fault == .pass_slot and sg.pass > 1) sg.pass - 2 else sg.pass - 1), .row = off[j], .back = pos - origin, .rows = sg.n });
            if (sg.enter) {
                std.debug.assert(j == 0);
                for (0..6) |slot| conv.tickConvRow(m, s, cache, null, .{ .table = slot, .seg = 0, .slot = slot, .row = 0, .back = pos - origin, .rows = sg.n });
            }
        }
        // readouts: the last-pass block first, then the first-pass block
        const final_seg: ?usize = if (plan.segs[n - 1].exit == .final) n - 1 else null;
        const r1_seg: ?usize = if (plan.segs[0].exit == .r1) 0 else null;
        var exit_j: [2]usize = undefined;
        var n_exit: usize = 0;
        if (final_seg) |j| {
            exit_j[n_exit] = j;
            n_exit += 1;
        }
        if (r1_seg) |j| {
            exit_j[n_exit] = j;
            n_exit += 1;
        }
        var exit_segs: [2]layers.Segment = undefined;
        var io_off: [2]usize = undefined;
        var rows_x: usize = 0;
        {
            const io_pos = t.io.pos.slice(i32, rows_cap);
            const io_seg_of = t.io.seg_of.slice(i32, rows_cap);
            const io_tab = t.io.segs.slice(ap.Seg, state.max_segments);
            for (exit_j[0..n_exit], 0..) |j, k| {
                const sg = plan.segs[j];
                const pos: usize = @intCast(sg.pos);
                io_off[k] = rows_x;
                for (0..sg.n) |r| {
                    io_pos[rows_x + r] = @intCast(pos + r);
                    io_seg_of[rows_x + r] = @intCast(k);
                }
                io_tab[k] = .{ .row0 = 0, .n = sg.n, .p0 = @intCast(pos), .off = 0 };
                exit_segs[k] = .{ .cache = cache, .rows = sg.n, .pos = pos, .ordered = true };
                for (coda0..t.visits) |slot| conv.tickConvRow(m, &t.io, cache, null, .{ .table = slot, .seg = k, .slot = slot, .row = rows_x, .back = pos - origin, .rows = sg.n });
                rows_x += sg.n;
            }
        }

        // the entering block's ids: the drafter's seq, or the host's
        const ids_ref: state.Ref = layers.at(t.ids, 0);
        var drafted = false;
        var cb = m.queue.commandBuffer();
        if (enter) |w| {
            const ids = t.ids.slice(u32, rows_cap);
            ids[0] = w.token;
            if (w.rows > 1) {
                if (t.force) |f| {
                    f.f(f.ctx, w.pos, w.token, ids[1..w.rows]);
                    for (ids[1..w.rows]) |*x| if (x.* >= m.config.text.vocab) {
                        x.* = 0;
                    };
                } else {
                    const d = t.drafter.?;
                    const l = t.lane.?;
                    const se = cb.compute(.serial);
                    // the context the drafter has not seen since it changed (older rows went in with stand-ins)
                    const from = @max(t.fresh, w.pos -| (ring_rows - state.window_rows));
                    if (w.pos > from) t.absorb(se, d, l, from, @intCast(w.pos - from));
                    l.end = w.pos;
                    l.held_len = 0;
                    dflash2.Drafter.direct.draft(d, se, .{ .lane = l, .pending = w.token, .anchor = w.pos, .depth = w.rows - 1 });
                    se.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure()) |msg| {
                        std.log.err("inkling2_loop 2dsd df2 draft: {s}", .{msg});
                        return error.GpuFailed;
                    }
                    // embed from a clamped copy; the scheduler still reads the raw seq after the tick
                    const seq = dflash2.Drafter.direct.seq(d).slice(u32, rows_cap);
                    const vocab = m.config.text.vocab;
                    ids[0] = w.token;
                    for (1..w.rows) |i| ids[i] = clampEmbedId(seq[i], vocab);
                    drafted = true;
                    t.fresh = base;
                    cb = m.queue.commandBuffer();
                }
            }
        }

        var st: layers.Stages = .{ .queue = m.queue, .split = false, .cb = cb, .e = cb.compute(.concurrent) };
        var e = st.e.?;
        // an error leaves the buffer ended and never committed
        errdefer st.e.?.end();
        layers.declareConvResources(e, s, segs[0..1]);
        layers.declareConvResources(e, &t.io, segs[0..1]);
        // the positions verified since the last tick: their histories, before anything reads them
        if (t.hist_at != base and t.fault != .no_commit) {
            layers.commitHistories(m, e, cache, base - t.origin);
            e.barrier();
        }
        if (shift > 0) {
            const live = tap_rows - shift;
            for (0..t.visits) |slot| for (0..state.conv_states) |cs| {
                const at0 = cache.staged(slot, cs, 0);
                layers.copyBf16(m, e, cache.staged(slot, cs, shift), layers.at(t.spare, at0.off), live * state.convWidth(cs));
            };
            e.barrier();
            for (0..t.visits) |slot| for (0..state.conv_states) |cs| {
                const at0 = cache.staged(slot, cs, 0);
                layers.copyBf16(m, e, layers.at(t.spare, at0.off), at0, live * state.convWidth(cs));
            };
            e.barrier();
        }
        // the blocks in flight, from where the last tick left them
        var moved = false;
        for (plan.segs[0..n], 0..) |sg, j| {
            if (sg.enter) continue;
            const from: Placed = for (t.placed[0..t.n_placed]) |p| {
                if (p.id == sg.id) break p;
            } else return error.Inkling2CacheTransaction;
            std.debug.assert(sg.n <= from.n);
            const fr: usize = if (t.fault != .gather_row) from.row else if (from.row + sg.n < rows_cap) from.row + 1 else from.row - 1;
            layers.copyBf16(m, e, layers.at(prev.p, fr * h2), layers.at(s.p, off[j] * h2), @as(usize, sg.n) * state.hidden);
            layers.copyBf16(m, e, layers.at(prev.prelude, fr * h2), layers.at(s.prelude, off[j] * h2), @as(usize, sg.n) * state.hidden);
            layers.copyBf16(m, e, layers.at(prev.blocks, fr * state.block_slots * h2), layers.at(s.blocks, off[j] * state.block_slots * h2), @as(usize, sg.n) * state.block_slots * state.hidden);
            moved = true;
        }
        if (moved) e.barrier();
        // 1. the entering block: embed and the prelude, in place at rows 0..
        if (enter) |w| {
            layers.embedNorm(m, e, ids_ref, layers.at(s.p, 0), w.rows);
            e.barrier();
            for (0..6) |vi| {
                if (visitTap(m, vi)) |ch| {
                    t.capture(m, st.enc(), layers.at(s.p, 0), w.pos, w.rows, ch);
                    st.enc().barrier();
                }
                try layers.visit(m, &st, s, plan_.visit(@intCast(vi)), segs[0..1], w.rows, null, null, false);
            }
            e = st.enc();
            e.barrier();
        }
        // 2. one core pass for every block
        for (6..6 + conv.core_span) |layer| {
            e = st.enc();
            // a row's entry to the layer, before the layer (and, at layer 6, the bank's reset of p) runs
            var captured = false;
            for (plan.segs[0..n], 0..) |sg, j| if (coreTap(m, layer, sg.pass)) |ch| {
                t.capture(m, e, layers.at(s.p, off[j] * h2), sg.pos, sg.n, ch);
                captured = true;
            };
            if (captured) e.barrier();
            try layers.visitMixed(m, &st, s, @intCast(layer), segs[0..n]);
        }
        // 3. readouts
        if (n_exit > 0) {
            e = st.enc();
            for (exit_j[0..n_exit], 0..) |j, k| {
                const sg = plan.segs[j];
                layers.copyBf16(m, e, layers.at(s.p, off[j] * h2), layers.at(t.io.p, io_off[k] * h2), @as(usize, sg.n) * state.hidden);
                layers.copyBf16(m, e, layers.at(s.blocks, off[j] * state.block_slots * h2), layers.at(t.io.blocks, io_off[k] * state.block_slots * h2), @as(usize, sg.n) * state.block_slots * state.hidden);
            }
            e.barrier();
            for (coda0..t.visits) |vi| {
                if (visitTap(m, vi)) |ch| {
                    for (exit_j[0..n_exit], 0..) |j, k| t.capture(m, st.enc(), layers.at(t.io.p, io_off[k] * h2), plan.segs[j].pos, plan.segs[j].n, ch);
                    st.enc().barrier();
                }
                try layers.visit(m, &st, &t.io, plan_.visit(@intCast(vi)), exit_segs[0..n_exit], rows_x, null, null, false);
            }
            e = st.enc();
            e.barrier();
            layers.arMix(m, e, layers.at(t.io.blocks, 0), layers.at(t.io.p, 0), layers.r(m.weights.output_query), layers.at(t.io.mlp_ar, 0), plan_.final_sources, 1, @intCast(rows_x), true);
            e.barrier();
            layers.norm(m, e, layers.at(t.io.mlp_ar, 0), m.weights.norm, layers.at(t.io.mlp_normed, 0), rows_x);
            e.barrier();
            for (exit_j[0..n_exit], 0..) |j, k| t.capture(m, e, layers.at(t.io.mlp_normed, io_off[k] * h2), plan.segs[j].pos, plan.segs[j].n, state.feature_taps - 1);
            layers.logitsArgmax(m, e, layers.at(t.io.mlp_normed, 0), layers.at(t.io.logits_all, 0), layers.at(t.io.argmax_vals, 0), layers.at(t.io.argmax_part_ids, 0), layers.at(t.out, 0), @intCast(rows_x), t.keep_logits);
        }
        e = st.enc();
        e.end();
        return .{
            .cb = cb,
            .final_seg = final_seg,
            .r1_seg = r1_seg,
            .nf = if (final_seg) |j| plan.segs[j].n else 0,
            .n1 = if (r1_seg) |j| plan.segs[j].n else 0,
            .enter = enter,
            .origin = origin,
            .shifted = shift > 0,
            .drafted = drafted,
        };
    }

    /// One tick: the waiting block opened, the scheduler's plan on the GPU, then its readouts back to it.
    pub fn tick(t: *Stream, m: *const Model, edit: ?Edit) !blocks.Landed {
        const t0 = now();
        const cache = t.cache orelse return error.Inkling2NoTransaction;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var enter: ?blocks.Want = null;
        if (t.sched.wants()) |w| {
            t.sched.open(w.rows);
            enter = w;
        }
        if (t.sched.n == 0) return error.Inkling2ContextFull;
        var plan: blocks.TickPlan = undefined;
        t.sched.plan(&plan);
        const job = try t.encode(m, cache, &plan, enter);
        const cb = job.cb;
        cb.commit();
        const t1 = now();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop 2dsd df2 tick: {s}", .{msg});
            return error.GpuFailed;
        }
        const gpu_ms = cb.gpuSeconds() * 1e3;
        t.hist_at = cache.len;
        t.origin = job.origin;
        if (job.shifted) t.stats.shifts += 1;
        if (job.drafted) t.stats.drafts_run += 1;
        // the entering block's drafts, as its rows ran them
        if (enter) |w| {
            var drafts: [blocks.max_block]u32 = undefined;
            const src = if (job.drafted) dflash2.Drafter.direct.seq(t.drafter.?).slice(u32, rows_cap) else t.ids.slice(u32, rows_cap);
            for (1..w.rows) |i| {
                const x = src[i];
                // an id the head cannot name is never a token: a wrong draft
                drafts[i - 1] = if (x >= m.config.text.unpadded_vocab) std.math.maxInt(u32) else x;
            }
            t.sched.fill(drafts[0 .. w.rows - 1]);
            // the plan was taken before the drafts were in: the edit seam sees the rows as they ran
            plan.segs[0].tokens = t.sched.blocks[t.sched.n - 1].tokens;
        }
        var readouts: blocks.Readouts = undefined;
        const got = t.out.slice(u32, rows_cap);
        var k: usize = 0;
        if (job.final_seg) |j| for (0..job.nf) |r| {
            readouts[j][r] = got[k];
            k += 1;
        };
        if (job.r1_seg) |j| for (0..job.n1) |r| {
            readouts[j][r] = got[k];
            k += 1;
        };
        if (edit) |x| x.f(x.ctx, &plan, &readouts);
        // where this tick left each block's rows
        t.cur = 1 - t.cur;
        t.n_placed = plan.n;
        var row: usize = 0;
        for (plan.segs[0..plan.n], 0..) |sg, j| {
            t.placed[j] = .{ .id = sg.id, .row = @intCast(row), .n = sg.n };
            row += sg.n;
        }
        const landed = t.sched.land(&readouts);
        t.stats.review = t.sched.stats;
        t.stats.ticks += 1;
        t.stats.core_rows += row;
        t.stats.exit_rows += job.nf + job.n1;
        t.stats.gpu_ms += gpu_ms;
        t.stats.encode_ms += t1 - t0;
        t.stats.wall_ms += now() - t0;
        return landed;
    }
};

test {
    _ = types;
}

test "Inkling native TF_INK_2DSD_DF2: an embed id at or past vocab clamps to 0" {
    try std.testing.expectEqual(@as(u32, 0), clampEmbedId(0, 1));
    try std.testing.expectEqual(@as(u32, 7), clampEmbedId(7, 8));
    try std.testing.expectEqual(@as(u32, 0), clampEmbedId(8, 8));
    try std.testing.expectEqual(@as(u32, 0), clampEmbedId(std.math.maxInt(u32), 8));
}
