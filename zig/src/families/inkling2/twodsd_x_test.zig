//! Concurrent 2DSD X scheduler and lane-round host tests.
const std = @import("std");
const twodsd = @import("twodsd.zig");
const base = @import("twodsd_test.zig");
const t = std.testing;
const vocab = base.vocab;
const max_len = base.max_len;
const mix = base.mix;
const Pattern = base.Pattern;
const Cells = base.Cells;
const Fake = base.Fake;

const XStream = struct {
    lane: twodsd.Lane,
    f: *Fake,
    ref: *Fake,
    oracle: *Fake,
    /// chain[i]: the token the stream feeds at row i. Known ahead of `len` as far as the oracle ran.
    chain: std.ArrayListUnmanaged(u32) = .empty,
    pattern: Pattern,
    seed: u64,
    first_pos: u64,
    /// Rows taken so far.
    len: usize = 0,
    ticks: u64 = 0,
    idle: u64 = 0,
    starts: u64 = 0,
    max_lead: u8 = 0,

    fn init(passes: u8, cap: u8, seed: u64, pattern: Pattern, first_pos: u64) !XStream {
        var fakes: [3]*Fake = undefined;
        var made: usize = 0;
        errdefer for (fakes[0..made]) |f| t.allocator.destroy(f);
        for (&fakes) |*f| {
            f.* = try t.allocator.create(Fake);
            made += 1;
            f.*.* = .{ .passes = passes, .cells = Cells.init(passes, seed) };
        }
        var x: XStream = .{ .lane = try twodsd.Lane.init(.{ .passes = passes }, cap), .f = fakes[0], .ref = fakes[1], .oracle = fakes[2], .pattern = pattern, .seed = seed, .first_pos = first_pos };
        try x.chain.append(t.allocator, @intCast(mix(seed, 7) % vocab));
        return x;
    }

    fn deinit(x: *XStream) void {
        x.chain.deinit(t.allocator);
        for ([_]*Fake{ x.f, x.ref, x.oracle }) |f| t.allocator.destroy(f);
    }

    fn pos(x: *const XStream) u64 {
        return x.first_pos + x.len;
    }

    /// The token the stream feeds at row `i`, from the oracle's fixed-depth run.
    fn at(x: *XStream, i: usize) !u32 {
        while (x.chain.items.len <= i) {
            const j = x.chain.items.len - 1;
            try x.chain.append(t.allocator, x.oracle.fixed(x.chain.items[j], x.first_pos + j));
        }
        return x.chain.items[i];
    }

    fn pending(x: *XStream) !u32 {
        return x.at(x.len);
    }

    /// The stream feeds `token` next, whatever its chain said: the chain goes on from it.
    fn force(x: *XStream, token: u32) !void {
        _ = try x.pending();
        x.chain.shrinkRetainingCapacity(x.len);
        try x.chain.append(t.allocator, token);
    }

    /// The fixed-depth model's answer to the stream's pending row, on the reference stream.
    fn truth(x: *XStream) !u32 {
        const z = x.ref.fixed(try x.pending(), x.pos());
        try t.expectEqual(try x.at(x.len + 1), z);
        return z;
    }

    /// The stream as a backend call that is not a tick leaves it: nothing in flight, nothing held.
    fn drop(x: *XStream) void {
        x.lane.clear();
        x.f.depth = @splat(255);
    }

    /// One tick of this stream's rows on its fake, in the engine's order inside a tick.
    fn tick(x: *XStream) !void {
        const f = x.f;
        const passes = x.lane.sched.options.passes;
        var plan: twodsd.TickPlan = undefined;
        var out: twodsd.Readouts = undefined;
        // room for the token this tick may commit
        try t.expect(x.lane.lead < x.lane.cap);
        x.lane.plan(&plan);
        x.ticks += 1;
        for (plan.moves[0..plan.n_moves]) |mv| {
            try t.expect(mv.to < mv.from and f.depth[mv.to] == 255);
            f.carry[mv.to] = f.carry[mv.from];
            f.depth[mv.to] = f.depth[mv.from];
            f.row_pos[mv.to] = f.row_pos[mv.from];
            f.depth[mv.from] = 255;
        }
        for (plan.rows[0..plan.n], 0..) |r, row| {
            // the staged window: a row is at most 4 positions past the stream's length when its tick starts
            try t.expect(r.pos >= x.pos() and r.pos - x.pos() <= 4);
            if (!r.enter) continue;
            try t.expectEqual(@as(u8, 255), f.depth[row]);
            f.carry[row] = f.enter(r.token, r.pos);
            f.depth[row] = 0;
            f.row_pos[row] = r.pos;
        }
        for (plan.rows[0..plan.n], 0..) |r, row| {
            try t.expectEqual(r.pass - 1, f.depth[row]);
            try t.expectEqual(r.pos, f.row_pos[row]);
            f.carry[row] = f.core(r.pass, r.pos, f.carry[row]);
            f.depth[row] = r.pass;
        }
        for ([_]twodsd.Exit{ .final, .r1 }) |kind| for (plan.rows[0..plan.n], 0..) |r, row| {
            if (r.exit != kind) continue;
            const said = f.readout(r.pass, r.pos, f.carry[row]);
            const i: usize = @intCast(r.pos - x.first_pos);
            if (kind == .final) {
                try t.expectEqual(passes, r.pass);
                // only a row of the stream's own chain reaches its last pass, and it names the chain's next token
                try t.expectEqual(try x.at(i), r.token);
                try t.expectEqual(try x.at(i + 1), said);
                out[row] = said;
                continue;
            }
            // the early readout: right where the pattern says so, for a row of the real chain; wrong otherwise
            const on_chain = (try x.at(i)) == r.token;
            const next = try x.at(i + 1);
            out[row] = if (on_chain and x.pattern.agrees(i)) next else blk: {
                const wrong = (said + 1 + @as(u32, @intCast(mix(x.seed, r.pos) % (vocab - 1)))) % vocab;
                break :blk if (wrong == next) (wrong + 1) % vocab else wrong;
            };
        };
        _ = x.lane.land(&out);
        x.max_lead = @max(x.max_lead, x.lane.lead);
        try t.expect(x.lane.lead <= x.lane.cap);
        for (0..twodsd.max_nodes) |row| {
            var held = false;
            for (x.lane.sched.nodes[0..x.lane.sched.n]) |node| held = held or (node.row == row and node.depth > 0);
            if (!held) f.depth[row] = 255;
        }
    }

    /// P5: at every position the stream has taken, the stream's cells are the fixed-depth run's.
    fn sameCommitted(x: *const XStream) !void {
        const passes = x.lane.sched.options.passes;
        for (0..passes + 2) |g| for (@intCast(x.first_pos)..@intCast(x.pos())) |p| {
            try t.expectEqual(x.ref.cells.at[g][p], x.f.cells.at[g][p]);
        };
    }
};

/// What the engine's shared round does with the streams `who`: each feeds its pending row and takes the token after it.
fn xRound(streams: []XStream, who: []const usize, limit: ?u64) !u64 {
    var lanes: [twodsd.XGate.hard_max_n]*const twodsd.Lane = undefined;
    var owes: [twodsd.XGate.hard_max_n]bool = undefined;
    var go: [twodsd.XGate.hard_max_n]bool = undefined;
    var want: [twodsd.XGate.hard_max_n]u32 = undefined;
    for (who, 0..) |si, i| {
        const x = &streams[si];
        const token = try x.pending();
        want[i] = try x.truth();
        if (!x.lane.holds(token, x.pos())) {
            x.drop();
            x.lane.start(token, x.pos(), limit);
            x.starts += 1;
        }
        lanes[i] = &x.lane;
        owes[i] = true;
    }
    var ticks: u64 = 0;
    while (true) {
        for (who, 0..) |si, i| if (owes[i]) {
            const x = &streams[si];
            const z = x.lane.take() orelse continue;
            // S3 for every stream: what it takes is its own fixed-depth chain
            try t.expectEqual(want[i], z);
            x.len += 1;
            owes[i] = false;
            try t.expectEqual(x.pos(), x.lane.at);
            try t.expectEqual(z, x.lane.expect);
            try x.sameCommitted();
        };
        if (!twodsd.pick(lanes[0..who.len], owes[0..who.len], go[0..who.len])) break;
        var ran: usize = 0;
        for (who, 0..) |si, i| {
            if (go[i]) {
                try streams[si].tick();
                ran += 1;
            } else streams[si].idle += 1;
        }
        try t.expect(ran > 0);
        ticks += 1;
        try t.expect(ticks <= 3 * twodsd.max_passes);
    }
    for (owes[0..who.len]) |o| try t.expect(!o);
    return ticks;
}

test "2dsd x: the lead a lane may hold leaves the staged window room at every pass count" {
    try t.expectEqual(@as(u8, 4), twodsd.leadCap(2));
    try t.expectEqual(@as(u8, 3), twodsd.leadCap(3));
    try t.expectEqual(@as(u8, 2), twodsd.leadCap(4));
    try t.expectEqual(@as(u8, 1), twodsd.leadCap(5));
    try t.expectError(error.Unsupported2dsd, twodsd.Lane.init(.{ .passes = 3 }, 0));
    try t.expectError(error.Unsupported2dsd, twodsd.Lane.init(.{ .passes = 3 }, twodsd.max_lead + 1));
}

test "2dsd x gate: rounds of up to max_n streams run as ticks, larger rounds plain, and a tick never exceeds 32 rows" {
    const g = twodsd.XGate.init(twodsd.XGate.default_max_n, 3);
    try t.expectEqual(@as(u32, 4), g.max_n);
    try t.expect(!g.engages(0));
    for (1..5) |n| try t.expect(g.engages(n));
    for (5..17) |n| try t.expect(!g.engages(n));
    // asked for more than a tick may hold: 8 streams at most, and 32 rows
    try t.expectEqual(@as(u32, 8), twodsd.XGate.init(64, 3).max_n);
    try t.expectEqual(@as(u32, 8), twodsd.XGate.init(8, 4).max_n);
    try t.expectEqual(@as(u32, 6), twodsd.XGate.init(8, 5).max_n);
    try t.expectEqual(@as(u32, 1), twodsd.XGate.init(0, 3).max_n);
    try t.expect(twodsd.XGate.init(1, 3).engages(1) and !twodsd.XGate.init(1, 3).engages(2));
}

test "2dsd x lane: tokens are held oldest first, and a row the path does not stand on is not its row" {
    var l = try twodsd.Lane.init(.{ .passes = 3 }, 3);
    try t.expect(!l.holds(5, 10) and !l.runs());
    l.start(5, 10, null);
    try t.expect(l.holds(5, 10));
    try t.expect(!l.holds(6, 10));
    try t.expect(!l.holds(5, 11));
    try t.expect(l.take() == null);
    var plan: twodsd.TickPlan = undefined;
    var out: twodsd.Readouts = undefined;
    const given = [3]u32{ 21, 22, 23 };
    var got: usize = 0;
    var ticks: usize = 0;
    while (got < 3) : (ticks += 1) {
        try t.expect(ticks < 9 and l.runs());
        l.plan(&plan);
        // every early readout names 9, so every draft is wrong and every token a restart
        for (plan.rows[0..plan.n], 0..) |r, row| out[row] = if (r.exit == .final) given[got] else 9;
        switch (l.land(&out)) {
            .running => {},
            .accepted, .bonus => got += 1,
        }
    }
    // three tokens held: the lane is full and waits for its stream
    try t.expectEqual(@as(u8, 3), l.lead);
    try t.expect(!l.runs());
    try t.expect(l.holds(5, 10));
    for (given, 0..) |z, i| {
        try t.expectEqual(z, l.take().?);
        try t.expectEqual(@as(u64, 11 + i), l.at);
        try t.expect(l.holds(z, 11 + i));
        try t.expect(!l.holds(z + 1, 11 + i));
    }
    try t.expect(l.take() == null);
    try t.expectEqual(@as(u64, 3), l.taken);
    try t.expect(l.runs());
    l.clear();
    try t.expect(!l.runs() and !l.holds(23, 13));
}

test "2dsd x pick: a tick runs while a stream of the round has nothing to hand, for every lane with room" {
    var a = try twodsd.Lane.init(.{ .passes = 3 }, 3);
    var b = try twodsd.Lane.init(.{ .passes = 3 }, 3);
    var c = try twodsd.Lane.init(.{ .passes = 3 }, 3);
    a.start(1, 10, null);
    b.start(2, 20, null);
    c.start(3, 30, null);
    const lanes = [_]*const twodsd.Lane{ &a, &b, &c };
    var go: [3]bool = undefined;
    // nobody has a token: every lane runs
    try t.expect(twodsd.pick(&lanes, &.{ true, true, true }, &go));
    try t.expectEqualSlices(bool, &.{ true, true, true }, &go);
    // a full lane waits; the round still needs a tick for the lane with nothing
    a.lead = 3;
    b.lead = 1;
    try t.expect(twodsd.pick(&lanes, &.{ true, true, true }, &go));
    try t.expectEqualSlices(bool, &.{ false, true, true }, &go);
    // every stream that still owes has a token: no tick
    c.lead = 1;
    try t.expect(!twodsd.pick(&lanes, &.{ true, true, true }, &go));
    // a stream that answered and holds nothing more does not hold the round
    c.lead = 0;
    try t.expect(!twodsd.pick(&lanes, &.{ true, true, false }, &go));
    try t.expect(twodsd.pick(&lanes, &.{ true, true, true }, &go));
    // a lane that is not alive never runs
    c.clear();
    b.lead = 0;
    try t.expect(twodsd.pick(&lanes, &.{ true, true, false }, &go));
    try t.expectEqualSlices(bool, &.{ false, true, false }, &go);
}

test "2dsd x rounds: every stream takes its own fixed-depth chain, for any stream count, pass count and disagreement pattern" {
    var runs: usize = 0;
    for ([_]u8{ 2, 3, 4, 5 }) |passes| for ([_]usize{ 1, 2, 4, 8 }) |n| for ([_]u8{ 100, 88, 50, 0 }) |percent| {
        var streams: [8]XStream = undefined;
        var made: usize = 0;
        defer for (streams[0..made]) |*x| x.deinit();
        for (0..n) |i| {
            streams[i] = try XStream.init(passes, twodsd.leadCap(passes), 1000 * @as(u64, passes) + 10 * n + i, .{ .random = .{ .seed = 77 + i, .percent = percent } }, 40 + 7 * i);
            made += 1;
        }
        var who: [8]usize = undefined;
        for (0..n) |i| who[i] = i;
        var ticks: u64 = 0;
        const rounds = 120;
        for (0..rounds) |_| ticks += try xRound(streams[0..n], who[0..n], null);
        for (streams[0..n]) |*x| {
            try t.expectEqual(@as(usize, rounds), x.len);
            try t.expectEqual(@as(u64, 1), x.starts);
            try x.sameCommitted();
        }
        // full agreement: after the ramp, a tick a round for every stream at once
        if (percent == 100) try t.expectEqual(@as(u64, rounds + passes - 1), ticks);
        // no agreement: every token is a restart, `passes` ticks a round, and nobody gets ahead
        if (percent == 0) {
            try t.expectEqual(@as(u64, rounds * @as(u64, passes)), ticks);
            for (streams[0..n]) |*x| try t.expectEqual(@as(u8, 1), x.max_lead);
        }
        runs += 1;
    };
    try t.expectEqual(@as(usize, 4 * 4 * 4), runs);
}

test "2dsd x rounds: a stream that ran ahead covers its own restart with the tokens it holds, so two streams' rounds need only the ticks the slower stream needs alone" {
    // three passes: an early readout is wrong at every fifth row of one stream, every fourth of the other
    const rounds = 400;
    const patterns = [2]Pattern{ .{ .every = 5 }, .{ .every = 4 } };
    // each alone: a token a tick, two more after each wrong draft, the ramp
    var alone: [2]u64 = .{ 0, 0 };
    for (patterns, 0..) |p, i| {
        var one = [_]XStream{try XStream.init(3, 3, 1 + i, p, 40 + 20 * i)};
        defer one[0].deinit();
        for (0..rounds) |_| alone[i] += try xRound(&one, &.{0}, null);
        try t.expectEqual(@as(u8, 1), one[0].max_lead);
    }
    try t.expectEqual(@as(u64, rounds + 2 + 2 * (rounds / 5 - 1)), alone[0]);
    try t.expectEqual(@as(u64, rounds + 2 + 2 * (rounds / 4 - 1)), alone[1]);
    // together: the faster stream runs ahead while the slower restarts, then pays its own restarts out of what it
    var streams = [_]XStream{
        try XStream.init(3, 3, 1, patterns[0], 40),
        try XStream.init(3, 3, 2, patterns[1], 60),
    };
    defer for (&streams) |*x| x.deinit();
    var ticks: u64 = 0;
    for (0..rounds) |_| ticks += try xRound(&streams, &.{ 0, 1 }, null);
    try t.expectEqual(alone[1], ticks);
    try t.expect(streams[0].max_lead > 1 and streams[0].max_lead <= 3);
    // the faster stream sat out only once it held all it may
    try t.expect(streams[0].idle > 0 and streams[0].idle < 60);
    try t.expectEqual(@as(u64, 0), streams[1].idle);
    // the rounds a restart of either stream would cost without tokens held: far more
    try t.expect(ticks + 100 < alone[0] + alone[1] - rounds);
}

test "2dsd x rounds: a round that skips a stream leaves its rows in flight and its held tokens as they were" {
    var streams = [_]XStream{
        try XStream.init(3, 3, 11, .{ .random = .{ .seed = 5, .percent = 85 } }, 40),
        try XStream.init(3, 3, 12, .{ .random = .{ .seed = 6, .percent = 85 } }, 50),
        try XStream.init(3, 3, 13, .{ .random = .{ .seed = 7, .percent = 85 } }, 60),
    };
    defer for (&streams) |*x| x.deinit();
    for (0..10) |_| _ = try xRound(&streams, &.{ 0, 1, 2 }, null);
    const before = streams[1].lane;
    const carry = streams[1].f.carry;
    const depth = streams[1].f.depth;
    const cells = try t.allocator.create(Cells);
    defer t.allocator.destroy(cells);
    cells.* = streams[1].f.cells;
    try t.expect(before.sched.n > 1);
    // stream 1 is prefilling, paused or not served: twenty rounds without it
    for (0..20) |_| _ = try xRound(&streams, &.{ 0, 2 }, null);
    const after = streams[1].lane;
    try t.expectEqual(before.sched.n, after.sched.n);
    for (before.sched.nodes[0..before.sched.n], after.sched.nodes[0..after.sched.n]) |a, b| {
        try t.expectEqual(a.token, b.token);
        try t.expectEqual(a.pos, b.pos);
        try t.expectEqual(a.depth, b.depth);
        try t.expectEqual(a.row, b.row);
    }
    try t.expectEqual(before.lead, after.lead);
    try t.expectEqualSlices(u32, before.bank[0..before.lead], after.bank[0..after.lead]);
    try t.expectEqual(before.at, after.at);
    try t.expectEqual(before.expect, after.expect);
    try t.expectEqualSlices(u8, &depth, &streams[1].f.depth);
    for (carry, streams[1].f.carry, depth) |a, b, d| if (d != 255) try t.expectEqual(a, b);
    for (0..5) |g| try t.expectEqualSlices(u64, &cells.at[g], &streams[1].f.cells.at[g]);
    // it comes back where it was: no restart, its chain goes on
    for (0..30) |_| _ = try xRound(&streams, &.{ 0, 1, 2 }, null);
    try t.expectEqual(@as(u64, 1), streams[1].starts);
    try t.expectEqual(@as(usize, 40), streams[1].len);
    try t.expectEqual(@as(usize, 60), streams[0].len);
}

test "2dsd x rounds: joins, leaves, cancels and a token the path did not expect touch only that stream" {
    const passes = 3;
    var streams: [4]XStream = undefined;
    for (&streams, 0..) |*x, i| x.* = try XStream.init(passes, 3, 30 + i, .{ .random = .{ .seed = 90 + i, .percent = 80 } }, 40 + 11 * i);
    defer for (&streams) |*x| x.deinit();
    // the tokens each stream fed, row by row
    var fed: [4]std.ArrayListUnmanaged(u32) = @splat(.empty);
    defer for (&fed) |*l| l.deinit(t.allocator);

    // 0 and 1 decode; 2 joins at round 5; 1 leaves at round 12 with rows in flight; 3 joins at round 15; 0 is fed a
    for (0..60) |round| {
        var who: [4]usize = undefined;
        var n: usize = 0;
        who[n] = 0;
        n += 1;
        if (round < 12) {
            who[n] = 1;
            n += 1;
        }
        if (round >= 5 and round < 30) {
            who[n] = 2;
            n += 1;
        }
        if (round >= 15) {
            who[n] = 3;
            n += 1;
        }
        if (round == 20 or round == 21) try streams[0].force(((try streams[0].pending()) + 1) % vocab);
        if (round == 12) {
            try t.expect(streams[1].lane.sched.n > 0);
            streams[1].drop();
        }
        if (round == 30) {
            try t.expect(streams[2].lane.sched.n > 0);
            streams[2].drop();
            try streams[2].sameCommitted();
        }
        for (who[0..n]) |si| try fed[si].append(t.allocator, try streams[si].pending());
        _ = try xRound(&streams, who[0..n], null);
        if (round >= 30) {
            // the cancelled stream's later rows at fixed depth, on what the ticks left: the same chain
            const x = &streams[2];
            const token = try x.pending();
            try fed[2].append(t.allocator, token);
            const want = try x.truth();
            try t.expectEqual(want, x.f.fixed(token, x.pos()));
            x.len += 1;
            try x.sameCommitted();
        }
    }
    try t.expectEqual(@as(u64, 3), streams[0].starts);
    try t.expectEqual(@as(u64, 1), streams[1].starts);
    try t.expectEqual(@as(u64, 1), streams[2].starts);
    try t.expectEqual(@as(u64, 1), streams[3].starts);
    try t.expectEqual(@as(usize, 60), streams[0].len);
    try t.expectEqual(@as(usize, 12), streams[1].len);
    try t.expectEqual(@as(usize, 55), streams[2].len);
    try t.expectEqual(@as(usize, 45), streams[3].len);
    // each stream alone, fed the same tokens, takes the same tokens and is left the same.
    for (&streams, 0..) |*multi, i| {
        var solo = [_]XStream{try XStream.init(passes, 3, 30 + i, .{ .random = .{ .seed = 90 + i, .percent = 80 } }, 40 + 11 * i)};
        defer solo[0].deinit();
        const x = &solo[0];
        for (fed[i].items, 0..) |token, j| {
            if (token != try x.pending()) try x.force(token);
            if (i == 2 and j >= 25) {
                if (j == 25) x.drop();
                _ = try x.truth();
                _ = x.f.fixed(token, x.pos());
                x.len += 1;
                continue;
            }
            _ = try xRound(&solo, &.{0}, null);
        }
        try t.expectEqual(multi.len, x.len);
        try t.expectEqual(try multi.pending(), try x.pending());
        for (0..passes + 2) |g| for (@intCast(x.first_pos)..@intCast(x.pos())) |p| {
            try t.expectEqual(x.f.cells.at[g][p], multi.f.cells.at[g][p]);
        };
    }
}

test "2dsd x rounds: a path stops at the request's last position, and the stream still takes every token" {
    var streams = [_]XStream{
        try XStream.init(3, 3, 51, .{ .all = true }, 40),
        try XStream.init(3, 3, 52, .{ .random = .{ .seed = 3, .percent = 70 } }, 40),
    };
    defer for (&streams) |*x| x.deinit();
    const rounds = 25;
    // the last row a request of `rounds` tokens feeds is at 40 + rounds - 1
    for (0..rounds) |_| _ = try xRound(&streams, &.{ 0, 1 }, 40 + rounds - 1);
    for (&streams) |*x| {
        try t.expectEqual(@as(usize, rounds), x.len);
        for (x.lane.sched.nodes[0..x.lane.sched.n]) |node| try t.expect(node.pos <= 40 + rounds - 1);
    }
}

// ---- TF_INK_2DSD_X_AHEAD: the tick after the running one, named before the running one lands (slice X2) ----
