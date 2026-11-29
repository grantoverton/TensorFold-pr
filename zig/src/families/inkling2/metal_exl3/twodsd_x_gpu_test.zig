//! TF_INK_2DSD_X's shared rounds on the GPU against each stream's own fixed-depth run (slice X1).
const std = @import("std");
const mtl = @import("metal");
const twodsd = @import("../twodsd.zig");
const state = @import("state.zig");
const forward = @import("forward.zig");
const xd = @import("twodsd_x.zig");
const Model = @import("model.zig").Model;

const capacity = 128;
const prompt_rows = 40;
const V = state.vocabulary * 4;
const max_streams = xd.max_lanes;
const held_slots = 8;

fn pull(m: *Model, cache: *const state.Cache, conv: []u8, kv: []u8) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const shared = mtl.ResourceOptions.shared;
    const conv_buf = try m.device.buffer(conv.len, shared);
    defer conv_buf.deinit();
    const kv_buf = try m.device.buffer(kv.len, shared);
    defer kv_buf.deinit();
    const cb = m.queue.commandBuffer();
    const b = cb.blit();
    b.copy(cache.conv, 0, conv_buf, 0, conv.len);
    b.copy(cache.kv, 0, kv_buf, 0, kv.len);
    b.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("2dsd x gpu test: {s}\n", .{msg});
        return error.GpuFailed;
    }
    @memcpy(conv, conv_buf.slice(u8, conv.len));
    @memcpy(kv, kv_buf.slice(u8, kv.len));
}

const Where = struct { case: []const u8, passes: u32, round: usize, stream: usize };

fn same(what: []const u8, w: Where, a: []const u8, b: []const u8) !void {
    if (a.len != b.len) return error.TwodsdMismatch;
    const i = std.mem.indexOfDiff(u8, a, b) orelse return;
    std.debug.print("MISMATCH {s}: case {s}, {d} passes, round {d}, stream {d}: first differing byte {d} of {d} (0x{x:0>2} against 0x{x:0>2})\n", .{ what, w.case, w.passes, w.round, w.stream, i, a.len, a[i], b[i] });
    return error.TwodsdMismatch;
}

fn sameKv(w: Where, cache: *const state.Cache, a: []const u8, b: []const u8, len: usize) !void {
    const head = state.kv_width / 8 * 2;
    for (0..cache.visits) |slot| {
        const ring: usize = cache.rings[slot];
        try std.testing.expect(len <= ring);
        for ([_]usize{ cache.key_at[slot], cache.value_at[slot] }) |base| for (0..8) |kvh| {
            const off = base + kvh * ring * head;
            const i = std.mem.indexOfDiff(u8, a[off..][0 .. len * head], b[off..][0 .. len * head]) orelse continue;
            std.debug.print("MISMATCH keys and values: case {s}, {d} passes, round {d}, stream {d}: slot {d}, head {d}, position {d}\n", .{ w.case, w.passes, w.round, w.stream, slot, kvh, i / head });
            return error.TwodsdMismatch;
        };
    }
}

fn argmax(logits: []const f32) u32 {
    var best: u32 = 0;
    for (logits, 0..) |v, i| if (v > logits[best]) {
        best = @intCast(i);
    };
    return best;
}

const Buffers = struct {
    conv_a: []u8,
    conv_b: []u8,
    kv_a: []u8,
    kv_b: []u8,

    fn init(gpa: std.mem.Allocator, visits: usize) !Buffers {
        const conv_a = try gpa.alloc(u8, state.convBytesFor(visits));
        errdefer gpa.free(conv_a);
        const conv_b = try gpa.alloc(u8, conv_a.len);
        errdefer gpa.free(conv_b);
        const kv_a = try gpa.alloc(u8, state.kvBytesFor(capacity, visits));
        errdefer gpa.free(kv_a);
        const kv_b = try gpa.alloc(u8, kv_a.len);
        return .{ .conv_a = conv_a, .conv_b = conv_b, .kv_a = kv_a, .kv_b = kv_b };
    }

    fn deinit(b: *Buffers, gpa: std.mem.Allocator) void {
        gpa.free(b.conv_a);
        gpa.free(b.conv_b);
        gpa.free(b.kv_a);
        gpa.free(b.kv_b);
    }

    /// Histories whole, keys and values at the committed positions.
    fn compare(b: *Buffers, m: *Model, w: Where, ref: *const state.Cache, got: *const state.Cache) !void {
        try std.testing.expectEqual(ref.len, got.len);
        try std.testing.expect(got.pending == null);
        try pull(m, ref, b.conv_a, b.kv_a);
        try pull(m, got, b.conv_b, b.kv_b);
        try same("convolution histories against the fixed-depth stream", w, b.conv_a, b.conv_b);
        try sameKv(w, ref, b.kv_a, b.kv_b, ref.len);
    }
};

/// One stream of a case.
const Side = struct {
    ref: state.Cache,
    got: state.Cache,
    scout: state.Cache,
    prompt: []const u32,
    /// A letter a decoded row: its early readout made right ('a'), made wrong ('x') or left alone ('r').
    drafts: []const u8,
    /// Row indexes where the stream feeds another token than the model named.
    forced: []const usize,
    /// natural[i]: the token the model names for row i (its answer to row i - 1; row 0: to the prompt).
    natural: std.ArrayListUnmanaged(u32) = .empty,
    /// Rows taken.
    at: usize = 0,
    joined: bool = false,
    gone: bool = false,
    /// The last-pass logits of the rows the lane committed and the stream has not taken, by position.
    held: [held_slots][]u8 = undefined,
    held_pos: [held_slots]usize = @splat(std.math.maxInt(usize)),
    right: usize = 0,
    wrong: usize = 0,
    real: usize = 0,
    plain: usize = 0,
    ticked: usize = 0,
};

const Case = struct {
    name: []const u8,
    passes: u32,
    streams: usize,
    /// A round a string, a letter a stream; "#n" sets the gate's `max_n` to n from the next round on.
    rounds: []const []const u8,
    drafts: []const []const u8,
    forced: []const []const usize = &.{},
    /// Compare every stream's whole state after every round (the history moves run at once).
    each: bool = false,
    max_n: u32 = twodsd.XGate.default_max_n,
    /// TF_INK_2DSD_X_AHEAD: the next tick is encoded while one runs.
    ahead: bool = false,
};

const Rig = struct {
    gpa: std.mem.Allocator,
    m: *Model,
    prompt: *state.Scratch,
    small: *state.Scratch,
    sides: []Side,
    vocab: u32,

    fn sideOf(rig: *Rig, cache: *const state.Cache) *Side {
        for (rig.sides) |*s| if (&s.got == cache) return s;
        unreachable;
    }

    /// The token stream `s` feeds at row `i`.
    fn fed(rig: *Rig, s: *Side, i: usize) u32 {
        const z = rig.named(s, i);
        return if (std.mem.indexOfScalar(usize, s.forced, i) != null) (z + 1) % rig.vocab else z;
    }

    /// The token the model names for row `i` of stream `s`: the scout runs ahead as far as asked.
    fn named(rig: *Rig, s: *Side, i: usize) u32 {
        while (s.natural.items.len <= i) {
            const j = s.natural.items.len - 1;
            const token = rig.fed(s, j);
            forward.run(rig.m, rig.small, &s.scout, &.{token}, .{}) catch @panic("scout row");
            s.scout.len += 1;
            s.natural.append(rig.gpa, argmax(s.scout.logits.slice(f32, state.vocabulary))) catch @panic("scout list");
        }
        return s.natural.items[i];
    }

    fn edit(ctx: *anyopaque, cache: *state.Cache, plan: *const twodsd.TickPlan, readouts: *twodsd.Readouts) void {
        const rig: *Rig = @ptrCast(@alignCast(ctx));
        const s = rig.sideOf(cache);
        for (plan.rows[0..plan.n], 0..) |r, row| {
            if (r.exit != .r1) continue;
            const i: usize = @intCast(r.pos - prompt_rows);
            // a row of a path the stream has left answers whatever it answers
            if (r.token != rig.fed(s, i)) continue;
            const truth = rig.named(s, i + 1);
            switch (if (i < s.drafts.len) s.drafts[i] else 'a') {
                'a' => {
                    readouts[row] = truth;
                    s.right += 1;
                },
                'x' => {
                    if (readouts[row] == truth) readouts[row] = (truth + 1) % rig.vocab;
                    s.wrong += 1;
                },
                else => s.real += 1,
            }
        }
    }

    fn final(ctx: *anyopaque, cache: *state.Cache, pos: usize, token: u32, logits: []const u8) void {
        _ = token;
        const rig: *Rig = @ptrCast(@alignCast(ctx));
        const s = rig.sideOf(cache);
        const slot = pos % held_slots;
        @memcpy(s.held[slot], logits[0..V]);
        s.held_pos[slot] = pos;
    }
};

const Seen = struct { stats: xd.Stats, plain: usize, drops_in_flight: usize, skipped_alive: usize, joins_in_flight: usize, held_most: u8, drops_ahead: usize = 0 };

fn runCase(gpa: std.mem.Allocator, m: *Model, c: Case, prompts: []const [prompt_rows]u32, prompt: *state.Scratch, small: *state.Scratch, bufs: *Buffers) !Seen {
    const n = c.streams;
    var sides: [max_streams]Side = undefined;
    var made: usize = 0;
    defer for (sides[0..made]) |*s| {
        s.ref.deinit();
        s.got.deinit();
        s.scout.deinit();
        s.natural.deinit(gpa);
        for (s.held) |h| gpa.free(h);
    };
    for (0..n) |i| {
        var ref = try state.Cache.init(m.device, capacity, &m.weight_plan);
        errdefer ref.deinit();
        var got = try state.Cache.init(m.device, capacity, &m.weight_plan);
        errdefer got.deinit();
        var scout = try state.Cache.init(m.device, capacity, &m.weight_plan);
        errdefer scout.deinit();
        var held: [held_slots][]u8 = undefined;
        var n_held: usize = 0;
        errdefer for (held[0..n_held]) |h| gpa.free(h);
        for (&held) |*h| {
            h.* = try gpa.alloc(u8, V);
            n_held += 1;
        }
        sides[i] = .{ .ref = ref, .got = got, .scout = scout, .prompt = &prompts[i], .drafts = if (i < c.drafts.len) c.drafts[i] else "", .forced = if (i < c.forced.len) c.forced[i] else &.{}, .held = held };
        made += 1;
    }
    var x = try xd.X.init(m);
    defer x.deinit();
    var rig: Rig = .{ .gpa = gpa, .m = m, .prompt = prompt, .small = small, .sides = sides[0..n], .vocab = m.config.text.unpadded_vocab };
    x.keep_logits = true;
    x.edit = .{ .ctx = &rig, .f = Rig.edit };
    x.final = .{ .ctx = &rig, .f = Rig.final };
    x.gate = twodsd.XGate.init(c.max_n, @intCast(c.passes));
    x.ahead = c.ahead and !x.parts;
    var seen: Seen = .{ .stats = .{}, .plain = 0, .drops_in_flight = 0, .skipped_alive = 0, .joins_in_flight = 0, .held_most = 0 };

    for (c.rounds, 0..) |ops, round| {
        if (ops[0] == '#') {
            x.gate = twodsd.XGate.init(try std.fmt.parseInt(u32, ops[1..], 10), @intCast(c.passes));
            continue;
        }
        try std.testing.expectEqual(n, ops.len);
        var in_flight: usize = 0;
        for (&x.lanes) |*l| in_flight += @intFromBool(l.cache != null and l.host.alive and l.host.sched.n > 1);
        // joins, drops and leaves first, as the backend sees them between rounds
        var in_round: usize = 0;
        for (ops, sides[0..n], 0..) |op, *s, i| {
            const w: Where = .{ .case = c.name, .passes = c.passes, .round = round, .stream = i };
            switch (op) {
                'J' => {
                    try std.testing.expect(!s.joined);
                    for ([_]*state.Cache{ &s.ref, &s.got, &s.scout }) |cache| {
                        try forward.run(m, prompt, cache, s.prompt, .{});
                        cache.len += prompt_rows;
                    }
                    try s.natural.append(gpa, argmax(s.ref.logits.slice(f32, state.vocabulary)));
                    try std.testing.expectEqual(s.natural.items[0], argmax(s.got.logits.slice(f32, state.vocabulary)));
                    s.joined = true;
                    seen.joins_in_flight += @intFromBool(in_flight > 0);
                },
                'D' => {
                    if (x.find(&s.got)) |l| seen.drops_in_flight += @intFromBool(l.host.alive and l.host.sched.n > 1);
                    if (x.find(&s.got)) |l| seen.drops_ahead += @intFromBool(l.host.alive and x.ready != null);
                    try x.drop(m, &s.got);
                    try bufs.compare(m, w, &s.ref, &s.got);
                },
                'L' => {
                    if (x.find(&s.got)) |l| seen.drops_in_flight += @intFromBool(l.host.alive and l.host.sched.n > 1);
                    if (x.find(&s.got)) |l| seen.drops_ahead += @intFromBool(l.host.alive and x.ready != null);
                    _ = x.forget(&s.got);
                    s.gone = true;
                },
                '.' => if (x.find(&s.got)) |l| {
                    seen.skipped_alive += @intFromBool(l.host.alive and (l.host.sched.n > 1 or l.host.lead > 0));
                },
                'x', 'p' => {
                    try std.testing.expect(s.joined and !s.gone);
                    in_round += 1;
                },
                else => unreachable,
            }
        }
        if (in_round == 0) continue;
        // the round, as the backend's verify runs it
        const engaged = x.gate.engages(in_round);
        var caches: [max_streams]*state.Cache = undefined;
        var who: [max_streams]usize = undefined;
        var out: [max_streams]u32 = undefined;
        var n_x: usize = 0;
        for (ops, sides[0..n], 0..) |op, *s, i| {
            if (op != 'x' and op != 'p') continue;
            const w: Where = .{ .case = c.name, .passes = c.passes, .round = round, .stream = i };
            const token = rig.fed(s, s.at);
            // the fixed-depth row, on the stream's reference
            try forward.run(m, small, &s.ref, &.{token}, .{});
            s.ref.len += 1;
            try std.testing.expectEqual(rig.named(s, s.at + 1), argmax(s.ref.logits.slice(f32, state.vocabulary)));
            if (try x.admit(m, &s.got, token, capacity - 1, op == 'x' and engaged)) {
                caches[n_x] = &s.got;
                who[n_x] = i;
                n_x += 1;
                continue;
            }
            // a plain row: the stream is the fixed-depth stream
            try forward.run(m, small, &s.got, &.{token}, .{});
            s.got.len += 1;
            try same("a plain row's logits against the fixed-depth row", w, s.ref.logits.slice(u8, V), s.got.logits.slice(u8, V));
            s.at += 1;
            s.plain += 1;
            seen.plain += 1;
        }
        if (n_x > 0) {
            try x.round(m, caches[0..n_x], out[0..n_x]);
            for (who[0..n_x], out[0..n_x]) |i, z| {
                const s = &sides[i];
                const w: Where = .{ .case = c.name, .passes = c.passes, .round = round, .stream = i };
                try std.testing.expectEqual(rig.named(s, s.at + 1), z);
                try std.testing.expectEqual(s.ref.len, s.got.len);
                try std.testing.expect(x.took(&s.got) and !x.took(&s.got));
                // the row the stream just took: its last-pass logits as the tick that ran them left them
                const pos = s.got.len - 1;
                try std.testing.expectEqual(pos, s.held_pos[pos % held_slots]);
                try same("last-pass logits against the fixed-depth row", w, s.ref.logits.slice(u8, V), s.held[pos % held_slots]);
                s.at += 1;
                s.ticked += 1;
            }
        }
        for (&x.lanes) |*l| if (l.cache != null) {
            seen.held_most = @max(seen.held_most, l.host.lead);
        };
        if (c.each) {
            try x.flushAll(m);
            for (sides[0..n], 0..) |*s, i| if (s.joined and !s.gone) try bufs.compare(m, .{ .case = c.name, .passes = c.passes, .round = round, .stream = i }, &s.ref, &s.got);
        }
    }
    // the requests end with rows in flight: every stream is its fixed-depth stream
    for (sides[0..n], 0..) |*s, i| {
        if (!s.joined or s.gone) continue;
        const w: Where = .{ .case = c.name, .passes = c.passes, .round = c.rounds.len, .stream = i };
        try x.drop(m, &s.got);
        try bufs.compare(m, w, &s.ref, &s.got);
        // and fixed-depth rows on it give the fixed-depth logits: what the ticks left past its length is rewritten
        for (0..2) |_| {
            const token = rig.fed(s, s.at);
            try forward.run(m, small, &s.ref, &.{token}, .{});
            s.ref.len += 1;
            try forward.run(m, small, &s.got, &.{token}, .{});
            s.got.len += 1;
            try same("a fixed-depth row's logits after the request", w, s.ref.logits.slice(u8, V), s.got.logits.slice(u8, V));
            s.at += 1;
        }
        try bufs.compare(m, w, &s.ref, &s.got);
    }
    seen.stats = x.stats;
    var ticked: usize = 0;
    for (sides[0..n]) |*s| ticked += s.ticked;
    try std.testing.expectEqual(@as(u64, ticked), x.stats.tokens);
    const st = x.stats;
    std.debug.print("2dsd x (TEST-ONLY: production Mini weights with is_varloop forced) case {s}, {d} passes, {d} streams, {d} rounds{s}: {d} tokens through {d} ticks ({d} lane-ticks; ticks by lanes {any}; {d} core rows, {d} entering, {d} readouts; {d} accepted, {d} restarts; {d} lanes started, {d} dropped alive ({d} with rows in flight), {d} committed tokens unused, {d} staging moves; most tokens held {d}); {d} plain rows; {d} rounds skipped a stream with rows in flight or tokens held; {d} joins beside rows in flight; every taken row's last-pass logits, every plain row's logits and, after every drop{s}, the histories and committed keys and values equal the stream's own fixed-depth stream bitwise\n", .{ c.name, c.passes, n, c.rounds.len, if (c.each) " (each)" else "", st.tokens, st.ticks, st.lane_ticks, st.by_lanes, st.core_rows, st.enter_rows, st.exit_rows, st.accepted, st.bonus, st.starts, st.drops, seen.drops_in_flight, st.unused, st.rebases, seen.held_most, seen.plain, seen.skipped_alive, seen.joins_in_flight, if (c.each) " and every round" else "" });
    std.debug.print("    encode-ahead {s}: {d} ticks ran as encoded ahead, {d} encoded ahead were dropped, {d} lanes dropped or left with a tick encoded ahead pending\n", .{ if (x.ahead) "on" else "off", st.ahead_used, st.ahead_dropped, seen.drops_ahead });
    if (!x.ahead) try std.testing.expectEqual(@as(u64, 0), st.ahead_used + st.ahead_dropped);
    return seen;
}

const all_a = "";
// wrong drafts alone, back to back, right after a restart; then real readouts
const mixed_a = "aaaaxaaxxaaaaxaxaaaaaaaaaaxaaaarrrraaaaaaaaaaaaaaaaaaaaaaaa";
const mixed_b = "aaaaaaxaaaaaaaaxxxaaaaaaaaaaaxaaaaaaaaaarraaaaaaaaaaaaaaaaa";
const mixed_c = "aaaxaaaaaaaaaaaaaxaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

// Two streams. A decodes alone through X (a lone verify window), B joins beside A's rows in flight and runs its plain
const two_rounds = [_][]const u8{
    "J.", "x.", "x.", "x.", "x.", "x.", "x.", "xJ", "xx", "xx", "xx", "xx", "xx", "xx", "xx", "xx",
    "x.", "x.", "x.", "xx", "xx", "xx", "xD", "xp", "xp", "xx", "xx", "xx", "xx", "xx", "xx", "xx",
    "#1", "xx", "xx", "#4", "xx", "xx", "xx", "xx", "xx", "xx", "xL", "x.", "x.", "x.", "x.", "x.",
};

// Four streams with staggered joins: every stream's first rows plain beside the others' ticks.
const four_rounds = [_][]const u8{
    "JJ..", "xx..", "xx..", "xx..", "xx..", "xx..", "xxJ.", "xxx.", "xxx.", "xxx.", "xxx.", "xxxJ",
    "xxxx", "xxxx", "xxxx", "xxxx", "xxxx", "xxxx", "x.xx", "x.xx", "x.xx", "xxxx", "xxxx", "xxxx",
    "xxx.", "xxx.", "xDxx", "xpxx", "xpxx", "xxxx", "xxxx", "xxxx", "xxxx", "xxxx", "xxLx", "xx.x",
    "xx.x", "xx.x", "xx.x", "xx.x", "xx.x",
};

// Eight streams at three passes: the largest tick, 24 rows from 8 streams' keys.
const eight_rounds = [_][]const u8{
    "JJJJJJJJ", "xxxxxxxx", "xxxxxxxx", "xxxxxxxx", "xxxxxxxx", "xxxxxxxx", "xxxxxxxx", "xxxxxxxx",
    "xxxxxxxx", "xxxxxxxx", "xxxxxxxx", "xxxx.xxx", "xxxx.xxx", "xxxxxxxx", "xxxxxxxx", "xxxxxxxx",
};

test "2dsd x rounds: N streams' mixed-pass ticks give every stream its own fixed-depth logits, histories and keys bitwise, through joins, leaves, cancels and drops in flight" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("2dsd x gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    try std.testing.expect(m.exl3 != null);
    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be planned at five passes.
    m.config.text.loop.?.varloop = true;

    var prng = std.Random.DefaultPrng.init(0x2d5d51);
    const rnd = prng.random();
    var ids: [max_streams][prompt_rows]u32 = undefined;
    for (&ids) |*row| for (row) |*v| {
        v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);
    };
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, state.max_visit_slots);
    defer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, state.max_visit_slots);
    defer small.deinit();

    for ([_]bool{ false, true }) |ahead| {
        try m.setLoops(3);
        var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
        defer bufs.deinit(gpa);
        for ([_]bool{ false, true }) |each| {
            const two = try runCase(gpa, m, .{ .ahead = ahead, .name = "two", .passes = 3, .streams = 2, .rounds = &two_rounds, .drafts = &.{ mixed_a, mixed_b }, .forced = &.{&.{27}}, .each = each }, &ids, &prompt, &small, &bufs);
            // both streams' rows shared ticks, a stream alone ran ticks too, and a stream ran ahead of a round
            try std.testing.expect(two.stats.by_lanes[2] >= 12 and two.stats.by_lanes[1] >= 12);
            try std.testing.expect(two.held_most >= 2);
            // each lane's first two rows ran plain, then B's two rows as a sampled stream and two after its cancel's
            try std.testing.expect(two.plain >= 2 + 2 + 2 + 2 + 2 + 4);
            try std.testing.expect(two.stats.drops >= 5 and two.drops_in_flight >= 1 and two.skipped_alive >= 2 and two.joins_in_flight >= 1);
            try std.testing.expect(two.stats.bonus >= 6 and two.stats.rebases >= 2);
        }
        const four = try runCase(gpa, m, .{ .ahead = ahead, .name = "four", .passes = 3, .streams = 4, .rounds = &four_rounds, .drafts = &.{ mixed_a, mixed_b, mixed_c, all_a }, .forced = &.{&.{30}} }, &ids, &prompt, &small, &bufs);
        try std.testing.expect(four.stats.by_lanes[4] >= 4 and four.stats.by_lanes[3] >= 4 and four.stats.by_lanes[2] >= 3);
        try std.testing.expect(four.stats.drops >= 3 and four.drops_in_flight >= 1 and four.skipped_alive >= 3 and four.joins_in_flight >= 2);
        try std.testing.expect(four.held_most >= 2 and four.stats.rebases >= 4);
        _ = try runCase(gpa, m, .{ .ahead = ahead, .name = "four", .passes = 3, .streams = 4, .rounds = &four_rounds, .drafts = &.{ mixed_a, mixed_b, mixed_c, all_a }, .forced = &.{&.{30}}, .each = true }, &ids, &prompt, &small, &bufs);
        // real early readouts only: Mini's are untrained, so nearly every token is a restart
        const real = "rrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr";
        const four_real = try runCase(gpa, m, .{ .ahead = ahead, .name = "four-real", .passes = 3, .streams = 4, .rounds = four_rounds[0..26], .drafts = &.{ real, real, real, real } }, &ids, &prompt, &small, &bufs);
        // the whole script on the GPU's own readouts.
        const two_real = try runCase(gpa, m, .{ .ahead = ahead, .name = "two-real", .passes = 3, .streams = 2, .rounds = &two_rounds, .drafts = &.{ real, real }, .forced = &.{&.{27}}, .each = false }, &ids, &prompt, &small, &bufs);
        if (ahead) {
            // ticks ran as encoded ahead, others were dropped, and lanes were dropped and left with one pending
            try std.testing.expect(four_real.stats.ahead_used >= 3 and two_real.stats.ahead_used >= 3);
            try std.testing.expect(four_real.stats.ahead_dropped >= 3 and two_real.stats.ahead_dropped >= 3);
            try std.testing.expect(two_real.drops_ahead + four_real.drops_ahead >= 2);
        }
        // the largest tick: 8 streams, 24 rows
        const eight = try runCase(gpa, m, .{ .ahead = ahead, .name = "eight", .passes = 3, .streams = 8, .rounds = &eight_rounds, .drafts = &.{ all_a, mixed_c, all_a, all_a, mixed_b, all_a, all_a, all_a }, .max_n = 8 }, &ids, &prompt, &small, &bufs);
        try std.testing.expect(eight.stats.by_lanes[8] >= 6);
        try std.testing.expect(eight.stats.core_rows >= 6 * 24);
    }
    for ([_]bool{ false, true }) |ahead| {
        try m.setLoops(5);
        var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
        defer bufs.deinit(gpa);
        const two = try runCase(gpa, m, .{ .ahead = ahead, .name = "two", .passes = 5, .streams = 2, .rounds = &two_rounds, .drafts = &.{ mixed_a, mixed_b }, .forced = &.{&.{27}}, .each = true }, &ids, &prompt, &small, &bufs);
        try std.testing.expect(two.stats.by_lanes[2] >= 8);
        // five passes leave room for one held token
        try std.testing.expectEqual(@as(u8, 1), two.held_most);
        const four = try runCase(gpa, m, .{ .ahead = ahead, .name = "four", .passes = 5, .streams = 4, .rounds = &four_rounds, .drafts = &.{ mixed_a, mixed_b, mixed_c, all_a }, .forced = &.{&.{30}} }, &ids, &prompt, &small, &bufs);
        try std.testing.expect(four.stats.by_lanes[4] >= 6);
        // six streams fill a tick's 32 rows at five passes: the gate holds a round to them
        try std.testing.expectEqual(@as(u32, 6), twodsd.XGate.init(8, 5).max_n);
        const six_rounds = [_][]const u8{ "JJJJJJ", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx", "xxxxxx" };
        const six = try runCase(gpa, m, .{ .ahead = ahead, .name = "six", .passes = 5, .streams = 6, .rounds = &six_rounds, .drafts = &.{ all_a, all_a, all_a, all_a, all_a, all_a }, .max_n = 8 }, &ids, &prompt, &small, &bufs);
        try std.testing.expect(six.stats.by_lanes[6] >= 4 and six.stats.core_rows >= 4 * 30);
    }
}
