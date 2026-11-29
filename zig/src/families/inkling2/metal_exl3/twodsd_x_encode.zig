//! GPU command encoding, encode-ahead validation and tick execution for concurrent 2DSD X.
const std = @import("std");
const mtl = @import("metal");
const twodsd = @import("../twodsd.zig");
const ap = @import("attention_plan.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const layers = @import("forward_layers.zig");
const conv = @import("forward_conv.zig");
const Model = @import("model.zig").Model;
const root = @import("twodsd_x.zig");
const X = root.X;
const Lane = root.Lane;
const RowRef = root.RowRef;
const Copies = root.Copies;
const Carried = root.Carried;
const Set = root.Set;
const View = root.View;
const Declared = root.Declared;
const Job = root.Job;
const max_lanes = root.max_lanes;
const main_cap = root.main_cap;
const exit_cap = root.exit_cap;
const carry_cap = root.carry_cap;
const rebase_at = root.rebase_at;
const part_count = root.part_count;
const copyRows = root.copyRows;
const now = root.now;

/// With `parts`: end the command buffer here, wait, and bill its GPU ms to `part`.
pub fn cut(x: *X, m: *const Model, st: *layers.Stages, set: *Set, d: *const Declared, ms: *[part_count]f64, part: usize) !void {
    if (!x.parts) return;
    const cb = st.cb.?;
    st.e.?.end();
    cb.commit();
    cb.wait();
    st.cb = m.queue.commandBuffer();
    st.e = st.cb.?.compute(.concurrent);
    d.declare(st.e.?, set);
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop 2dsd x tick part {d}: {s}", .{ part, msg });
        return error.GpuFailed;
    }
    ms[part] += cb.gpuSeconds() * 1e3;
}

/// Encode the tick `views` ask for as one command buffer (several with `parts`), ended and not committed.
pub fn encode(x: *X, m: *const Model, views: []const View, set_i: usize, feeds: ?*const [max_lanes]?state.Ref, after: u64) !Job {
    const t0 = now();
    const set = &x.sets[set_i];
    const plan_ = &m.weight_plan;
    const coda0: usize = 6 + conv.core_span * x.passes;
    std.debug.assert(coda0 + 6 == x.visits);
    var job: Job = undefined;
    job.set = set_i;
    job.n = views.len;
    job.after = after;
    job.part_ms = @splat(0);

    // Each lane's staging: the rows from three before the stream's length on stay inside the window.
    var shift: [max_lanes]usize = undefined;
    var live: [max_lanes]usize = undefined;
    var origin: [max_lanes]usize = undefined;
    var ran: usize = 0;
    var total: usize = 0;
    for (views, 0..) |v, i| {
        job.views[i] = v;
        job.origin[i] = v.origin;
        job.shifted[i] = false;
        if (!v.on) continue;
        const cache = v.lane.cache.?;
        var first: usize = std.math.maxInt(usize);
        var last: usize = 0;
        for (v.plan.rows[0..v.plan.n]) |r| {
            first = @min(first, @as(usize, @intCast(r.pos)));
            last = @max(last, @as(usize, @intCast(r.pos)));
        }
        const back = v.len - v.origin;
        if (v.plan.n == 0 or last >= cache.capacity or first < v.len) return error.Inkling2ContextFull;
        live[i] = 3 + (last + 1 - v.len);
        shift[i] = if (back >= rebase_at) back else 0;
        origin[i] = v.origin + shift[i];
        if (live[i] > rebase_at or last - origin[i] + 4 > 3 + state.window_rows or back + live[i] > 3 + state.window_rows) return error.Inkling2CacheTransaction;
        job.origin[i] = origin[i];
        job.shifted[i] = shift[i] > 0;
        ran += 1;
        total += v.plan.n;
    }
    if (ran == 0 or total > main_cap) return error.Inkling2CacheTransaction;

    // the rows of the tick: those past their first pass, then the entering ones (two pass runs)
    var rows: [main_cap]RowRef = undefined;
    var k_rows: usize = 0;
    var n_gated: usize = 0;
    for ([_]bool{ true, false }) |gated| {
        for (views, 0..) |v, i| {
            if (!v.on) continue;
            for (v.plan.rows[0..v.plan.n], 0..) |r, row| {
                if ((r.pass > 1) != gated) continue;
                std.debug.assert(r.enter == !gated);
                rows[k_rows] = .{ .lane = i, .row = row };
                k_rows += 1;
            }
        }
        if (gated) n_gated = k_rows;
    }
    std.debug.assert(k_rows == total);
    const n_enter = k_rows - n_gated;

    // host tables
    var d: Declared = undefined;
    var n_exits: usize = 0;
    var moves: Copies = .{};
    var gather: Copies = .{};
    var enter: Copies = .{};
    var scatter: Copies = .{};
    var leave: Copies = .{};
    var row_feed: [max_lanes]?state.Ref = @splat(null);
    var any_fed = false;
    const main_pos = set.main.pos.slice(i32, main_cap);
    const main_seg_of = set.main.seg_of.slice(i32, main_cap);
    const main_tab = set.main.segs.slice(ap.Seg, state.max_segments);
    const pre_pos = set.pre.pos.slice(i32, max_lanes);
    const pre_seg_of = set.pre.seg_of.slice(i32, max_lanes);
    const pre_tab = set.pre.segs.slice(ap.Seg, state.max_segments);
    const ids = set.ids.slice(u32, max_lanes);
    for (views) |v| if (v.on) {
        const base = x.index(v.lane) * twodsd.max_nodes;
        for (v.plan.moves[0..v.plan.n_moves]) |mv| moves.add(base + mv.from, base + mv.to);
    };
    for (rows[0..k_rows], 0..) |rr, k| {
        const v = &views[rr.lane];
        const cache = v.lane.cache.?;
        const r = v.plan.rows[rr.row];
        const pos: usize = @intCast(r.pos);
        const carried = x.index(v.lane) * twodsd.max_nodes + rr.row;
        d.main[k] = .{ .cache = cache, .rows = 1, .pos = pos, .pass = r.pass };
        main_pos[k] = @intCast(pos);
        main_seg_of[k] = @intCast(k % ap.max_slots);
        main_tab[k] = .{ .row0 = 0, .n = 1, .p0 = @intCast(pos), .off = 0 };
        for (6..6 + conv.core_span) |layer| conv.tickConvRow(m, &set.main, cache, null, .{ .table = layer, .seg = k, .slot = layer + conv.core_span * (r.pass - 1), .row = k, .back = pos - origin[rr.lane] });
        if (r.enter) {
            const j = k - n_gated;
            d.pre[j] = .{ .cache = cache, .rows = 1, .pos = pos };
            pre_pos[j] = @intCast(pos);
            pre_seg_of[j] = @intCast(j % ap.max_slots);
            pre_tab[j] = .{ .row0 = 0, .n = 1, .p0 = @intCast(pos), .off = 0 };
            if (r.token == twodsd.fed) {
                // the running tick's early readout names it: read on the GPU
                const fs = feeds orelse return error.Inkling2CacheTransaction;
                row_feed[j] = fs[rr.lane] orelse return error.Inkling2CacheTransaction;
                any_fed = true;
                ids[j] = 0;
            } else ids[j] = r.token;
            for (0..6) |slot| conv.tickConvRow(m, &set.pre, cache, null, .{ .table = slot, .seg = j, .slot = slot, .row = j, .back = pos - origin[rr.lane] });
            enter.add(j, k);
        } else gather.add(carried, k);
        // a row at its last pass leaves with its readout; every other row is the lane's again
        if (r.exit != .final) scatter.add(k, carried);
    }
    // readouts: every lane's last-pass row first.
    const io_pos = set.io.pos.slice(i32, exit_cap);
    const io_seg_of = set.io.seg_of.slice(i32, exit_cap);
    const io_tab = set.io.segs.slice(ap.Seg, state.max_segments);
    for ([_]twodsd.Exit{ .final, .r1 }) |kind| for (rows[0..k_rows], 0..) |rr, k| {
        const v = &views[rr.lane];
        const r = v.plan.rows[rr.row];
        if (r.exit != kind) continue;
        const cache = v.lane.cache.?;
        const pos: usize = @intCast(r.pos);
        const q = n_exits;
        job.exits[q] = rr;
        d.exit[q] = .{ .cache = cache, .rows = 1, .pos = pos, .ordered = true };
        io_pos[q] = @intCast(pos);
        io_seg_of[q] = @intCast(q % ap.max_slots);
        io_tab[q] = .{ .row0 = 0, .n = 1, .p0 = @intCast(pos), .off = 0 };
        for (coda0..x.visits) |slot| conv.tickConvRow(m, &set.io, cache, null, .{ .table = slot, .seg = q, .slot = slot, .row = q, .back = pos - origin[rr.lane] });
        leave.add(k, q);
        n_exits += 1;
    };
    d.k_rows = k_rows;
    d.n_enter = n_enter;
    d.n_exits = n_exits;

    const in_main: Carried = .{ .p = x.main.p, .prelude = x.main.prelude, .blocks = x.main.blocks };
    const in_pre: Carried = .{ .p = x.pre.p, .prelude = x.pre.prelude, .blocks = x.pre.blocks };
    const in_io: Carried = .{ .p = x.io.p, .prelude = x.io.prelude, .blocks = x.io.blocks };
    var st: layers.Stages = .{ .queue = m.queue, .split = false };
    var e = st.enc();
    // an error leaves the buffer ended and never committed
    errdefer st.e.?.end();
    d.declare(e, set);
    // 0. each lane's owed history move, then its staged rows to the front; the rows that changed place
    var any = false;
    for (views) |v| if (v.on and v.stale) {
        layers.commitHistories(m, e, v.lane.cache.?, v.len - v.origin);
        any = true;
    };
    if (any) e.barrier();
    any = false;
    for (views, 0..) |v, i| if (v.on and shift[i] > 0) {
        const cache = v.lane.cache.?;
        for (0..x.visits) |slot| for (0..state.conv_states) |cs| {
            layers.copyBf16(m, e, cache.staged(slot, cs, shift[i]), cache.staged(slot, cs, 0), live[i] * state.convWidth(cs));
        };
        any = true;
    };
    if (any) e.barrier();
    if (moves.n > 0) {
        // a lane's rows close ranks one after another: a move's target may be the move before's source
        for (moves.runs[0..moves.n]) |mv| {
            var one: Copies = .{};
            one.runs[0] = mv;
            one.n = 1;
            copyRows(m, e, &one, x.carry, x.carry, true);
            e.barrier();
        }
    }
    copyRows(m, e, &gather, x.carry, in_main, true);
    try x.cut(m, &st, set, &d, &job.part_ms, 0);
    e = st.enc();
    // 1. the entering rows' prelude
    if (n_enter > 0) {
        if (any_fed) {
            // a row a call: each reads its token where it is
            for (0..n_enter) |j| layers.embedNorm(m, e, row_feed[j] orelse layers.at(set.ids, j * 4), layers.at(x.pre.p, j * state.hidden * 2), 1);
        } else layers.embedNorm(m, e, layers.at(set.ids, 0), layers.at(x.pre.p, 0), @intCast(n_enter));
        e.barrier();
        for (0..6) |vi| try layers.visit(m, &st, &set.pre, plan_.visit(@intCast(vi)), d.pre[0..n_enter], n_enter, null, null, false);
        e = st.enc();
        e.barrier();
        copyRows(m, e, &enter, in_pre, in_main, true);
    }
    e.barrier();
    try x.cut(m, &st, set, &d, &job.part_ms, 1);
    // 2. one core pass for every row of every lane
    for (6..6 + conv.core_span) |layer| {
        try layers.visitMixed(m, &st, &set.main, @intCast(layer), d.main[0..k_rows]);
        try x.cut(m, &st, set, &d, &job.part_ms, 2 + layer - 6);
    }
    // 3. the rows back to their lanes, and the readouts
    e = st.enc();
    copyRows(m, e, &scatter, in_main, x.carry, true);
    if (n_exits > 0) {
        copyRows(m, e, &leave, in_main, in_io, false);
        e.barrier();
        for (coda0..x.visits) |vi| try layers.visit(m, &st, &set.io, plan_.visit(@intCast(vi)), d.exit[0..n_exits], n_exits, null, null, false);
        try x.cut(m, &st, set, &d, &job.part_ms, 14);
        e = st.enc();
        layers.arMix(m, e, layers.at(x.io.blocks, 0), layers.at(x.io.p, 0), layers.r(m.weights.output_query), layers.at(x.io.mlp_ar, 0), plan_.final_sources, 1, @intCast(n_exits), true);
        e.barrier();
        layers.norm(m, e, layers.at(x.io.mlp_ar, 0), m.weights.norm, layers.at(x.io.mlp_normed, 0), n_exits);
        e.barrier();
        layers.logitsArgmax(m, e, layers.at(x.io.mlp_normed, 0), layers.at(x.io.logits_all, 0), layers.at(x.io.argmax_vals, 0), layers.at(x.io.argmax_part_ids, 0), layers.at(set.out, 0), @intCast(n_exits), x.keep_logits);
    }
    e = st.enc();
    e.end();
    job.cb = st.cb.?.retain();
    job.n_exits = n_exits;
    job.k_rows = k_rows;
    job.n_enter = n_enter;
    job.ran = ran;
    job.encode_ms = now() - t0;
    return job;
}

/// Whether `job`, encoded ahead, is the tick `views` ask for now.
pub fn fits(x: *const X, job: *const Job, views: []const View) bool {
    if (job.n != views.len or job.after == 0 or job.after != x.serial) return false;
    for (job.views[0..job.n], views) |a, b| {
        if (a.lane != b.lane or a.on != b.on) return false;
        if (!b.on) continue;
        if (a.len != b.len or a.origin != b.origin or a.stale != b.stale) return false;
        const draft: ?u32 = if (b.lane.raw_tick == job.after) b.lane.raw_draft else null;
        if (!twodsd.planFits(&a.plan, &b.plan, draft)) return false;
    }
    return true;
}

/// TF_INK_2DSD_X_AHEAD: encode the tick after `job` as it is if every draft of `job` holds (`twodsd.foresee`).
pub fn encodeAhead(x: *X, m: *const Model, job: *const Job, views: []const View, owes: []const bool, id: u64) ?Job {
    const n = views.len;
    var hosts: [max_lanes]*const twodsd.Lane = undefined;
    var plans: [max_lanes]twodsd.TickPlan = undefined;
    var ran: [max_lanes]bool = undefined;
    for (views, 0..) |v, i| {
        hosts[i] = &v.lane.host;
        ran[i] = v.on;
        if (v.on) plans[i] = v.plan;
    }
    var next: twodsd.Next = undefined;
    if (!twodsd.foresee(hosts[0..n], plans[0..n], ran[0..n], owes, &next)) return null;
    var after: [max_lanes]View = undefined;
    var feeds: [max_lanes]?state.Ref = @splat(null);
    for (views, 0..) |v, i| {
        after[i] = .{
            .lane = v.lane,
            .on = next.run[i],
            .len = v.len + next.takes[i],
            // the running tick runs the lane's owed history move and leaves its staging at `job.origin`
            .origin = if (v.on) job.origin[i] else v.origin,
            .stale = (if (v.on) false else v.stale) or next.takes[i] > 0,
        };
        if (next.run[i]) after[i].plan = next.plans[i];
    }
    for (job.exits[0..job.n_exits], 0..) |rr, q| {
        if (views[rr.lane].plan.rows[rr.row].exit == .r1) feeds[rr.lane] = layers.at(x.sets[job.set].out, q * 4);
    }
    return x.encode(m, after[0..n], 1 - job.set, &feeds, id) catch null;
}

/// One tick: the plans of the lanes marked in `run` on the GPU, then each lane's readouts to its scheduler.
pub fn tick(x: *X, m: *const Model, ls: []const *Lane, run: []const bool, owes: []const bool, first: bool) !void {
    const t0 = now();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const n = ls.len;
    var views: [max_lanes]View = undefined;
    for (ls, run, 0..) |lane, on, i| {
        views[i] = .{ .lane = lane, .on = on, .len = lane.cache.?.len, .origin = lane.origin, .stale = lane.stale };
        if (on) lane.host.plan(&views[i].plan);
    }

    var job: Job = undefined;
    var have = false;
    if (x.ready) |ready| {
        if (x.fits(&ready, views[0..n])) {
            job = ready;
            x.ready = null;
            have = true;
            x.stats.ahead_used += 1;
            x.stats.ahead_encode_ms += ready.encode_ms;
        } else x.discard();
    }
    if (!have) job = try x.encode(m, views[0..n], x.cur, null, 0);
    const cb = job.cb;
    defer cb.release();
    cb.commit();
    const t1 = now();
    const id = x.serial + 1;
    // the tick after this one, while this one runs (a tick in parts commits as it is encoded: never ahead)
    if (x.ahead and !x.parts) x.ready = x.encodeAhead(m, &job, views[0..n], owes, id);
    cb.wait();
    const t2 = now();
    if (cb.failure()) |msg| {
        x.discard();
        std.log.err("inkling2_loop 2dsd x tick: {s}", .{msg});
        return error.GpuFailed;
    }
    x.serial = id;
    x.cur = 1 - job.set;

    // each lane's readouts to its own scheduler
    var readouts: [max_lanes]twodsd.Readouts = undefined;
    const got = x.sets[job.set].out.slice(u32, exit_cap);
    const vbytes: usize = @as(usize, m.config.text.unpadded_vocab) * 4;
    for (job.exits[0..job.n_exits], 0..) |rr, q| {
        readouts[rr.lane][rr.row] = got[q];
        const r = views[rr.lane].plan.rows[rr.row];
        if (r.exit == .r1) {
            // as the GPU wrote it: what a tick encoded ahead feeds this lane's entering row
            ls[rr.lane].raw_draft = got[q];
            ls[rr.lane].raw_tick = id;
        }
        if (r.exit == .final) if (x.final) |f| f.f(f.ctx, ls[rr.lane].cache.?, @intCast(r.pos), got[q], if (x.keep_logits) x.io.logits_all.slice(u8, (q + 1) * vbytes)[q * vbytes ..] else &.{});
    }
    for (ls, run, 0..) |lane, on, i| {
        if (!on) continue;
        if (x.edit) |ed| ed.f(ed.ctx, lane.cache.?, &views[i].plan, &readouts[i]);
        lane.stale = false;
        lane.origin = job.origin[i];
        if (job.shifted[i]) x.stats.rebases += 1;
        switch (lane.host.land(&readouts[i])) {
            .running => {},
            .accepted => x.stats.accepted += 1,
            .bonus => x.stats.bonus += 1,
        }
        lane.ticks += 1;
    }
    var part_ms = job.part_ms;
    part_ms[if (job.n_exits > 0) 15 else 13] += cb.gpuSeconds() * 1e3;
    var gpu_ms: f64 = 0;
    for (part_ms) |v| gpu_ms += v;
    x.stats.ticks += 1;
    x.stats.lane_ticks += job.ran;
    x.stats.by_lanes[job.ran] += 1;
    x.stats.core_rows += job.k_rows;
    x.stats.enter_rows += job.n_enter;
    x.stats.exit_rows += job.n_exits;
    x.stats.gpu_ms += gpu_ms;
    const t3 = now();
    x.stats.wall_ms += t3 - t0;
    const b = &x.stats.by[job.ran];
    b.ticks += 1;
    b.rows += job.k_rows;
    b.readouts += job.n_exits;
    b.encode_ms += t1 - t0;
    b.wait_ms += t2 - t1;
    b.land_ms += t3 - t2;
    b.gpu_ms += gpu_ms;
    for (&b.part_ms, part_ms) |*to, v| to.* += v;
    const gap = t0 - x.last_end;
    if (x.last_end != 0 and gap < 100) {
        if (first) {
            b.first += 1;
            b.first_gap_ms += gap;
        } else {
            b.inner += 1;
            b.gap_ms += gap;
        }
    }
    x.last_end = t3;
}
