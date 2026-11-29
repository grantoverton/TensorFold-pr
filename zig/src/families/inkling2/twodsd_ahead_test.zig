//! Concurrent 2DSD X encode-ahead scheduler host tests.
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

const AStream = struct {
    lane: twodsd.Lane,
    seed: u64,
    pattern: Pattern,
    first_pos: u64,
    len: u64 = 0,
    /// The early readout of the lane's last tick as the GPU wrote it, and the serial of that tick.
    raw: ?u32 = null,

    fn chainAt(x: *const AStream, i: u64) u32 {
        return @intCast(mix(x.seed, 1000 + i) % vocab);
    }
};

const AheadSeen = struct { ticks: usize = 0, named: usize = 0, fit: usize = 0, surprised: usize = 0, crossed: usize = 0 };

/// Rounds of `streams`, the way the X driver runs them, with `foresee` asked during every tick and its answer checked
fn aheadRounds(streams: []AStream, rounds: usize, tamper: bool) !AheadSeen {
    const n = streams.len;
    var seen: AheadSeen = .{};
    var have = false;
    var pred: twodsd.Next = undefined;
    var bonus_last: [twodsd.XGate.hard_max_n]bool = @splat(false);
    var tampered: [twodsd.XGate.hard_max_n]bool = @splat(false);
    var taken_since: [twodsd.XGate.hard_max_n]u8 = @splat(0);
    var ptrs: [twodsd.XGate.hard_max_n]*const twodsd.Lane = undefined;
    for (streams, 0..) |*s, i| {
        s.lane.start(s.chainAt(0), s.first_pos, null);
        ptrs[i] = &s.lane;
    }
    for (0..rounds) |_| {
        var owes: [twodsd.XGate.hard_max_n]bool = @splat(true);
        var first = true;
        while (true) {
            for (streams, 0..) |*s, i| if (owes[i]) {
                const z = s.lane.take() orelse continue;
                s.len += 1;
                try t.expectEqual(s.chainAt(s.len), z);
                taken_since[i] += 1;
                owes[i] = false;
            };
            var go: [twodsd.XGate.hard_max_n]bool = undefined;
            if (!twodsd.pick(ptrs[0..n], owes[0..n], go[0..n])) break;
            var plans: [twodsd.XGate.hard_max_n]twodsd.TickPlan = undefined;
            for (streams, 0..) |*s, i| if (go[i]) s.lane.plan(&plans[i]);
            seen.ticks += 1;
            // the tick named while the one before ran: is it this one?
            if (have) {
                var fits = true;
                for (0..n) |i| {
                    if (pred.run[i] != go[i] or pred.takes[i] != taken_since[i]) fits = false;
                    if (go[i] and pred.run[i] and !twodsd.planFits(&pred.plans[i], &plans[i], streams[i].raw)) fits = false;
                }
                // a tick named ahead fits unless a lane that runs in it had a wrong draft at its last pass in the tick
                var must_miss = false;
                for (0..n) |i| must_miss = must_miss or ((tampered[i] or bonus_last[i]) and go[i]);
                try t.expectEqual(!must_miss, fits);
                seen.surprised += @intFromBool(must_miss);
                seen.fit += @intFromBool(fits);
                seen.crossed += @intFromBool(fits and first);
            }
            first = false;
            taken_since = @splat(0);
            // the tick runs: its readouts
            var outs: [twodsd.XGate.hard_max_n]twodsd.Readouts = undefined;
            for (streams, 0..) |*s, i| {
                s.raw = null;
                tampered[i] = false;
                bonus_last[i] = false;
                if (!go[i]) continue;
                for (plans[i].rows[0..plans[i].n], 0..) |r, row| switch (r.exit) {
                    .none => {},
                    .final => outs[i][row] = s.chainAt(r.pos - s.first_pos + 1),
                    .r1 => {
                        const j = r.pos - s.first_pos;
                        const right = r.token == s.chainAt(j) and s.pattern.agrees(@intCast(j));
                        const said: u32 = if (right) s.chainAt(j + 1) else (s.chainAt(j + 1) + 1) % vocab;
                        s.raw = said;
                        outs[i][row] = said;
                        if (tamper and seen.ticks % 5 == 0) {
                            // the host is told another token than the GPU wrote
                            outs[i][row] = (said + 2) % vocab;
                            tampered[i] = true;
                        }
                    },
                };
            }
            // named now, before any readout is known to the host
            have = twodsd.foresee(ptrs[0..n], plans[0..n], go[0..n], owes[0..n], &pred);
            seen.named += @intFromBool(have);
            for (streams, 0..) |*s, i| if (go[i]) switch (s.lane.land(&outs[i])) {
                .running, .accepted => {},
                .bonus => bonus_last[i] = true,
            };
        }
    }
    return seen;
}

test "2dsd x ahead: planFits takes a tick encoded ahead only when it is the tick asked for, and a fed row only when the scheduler's token is the GPU's own readout" {
    var lane = try twodsd.Lane.init(.{ .passes = 3 }, 3);
    lane.start(11, 40, null);
    var a: twodsd.TickPlan = undefined;
    lane.plan(&a);
    var b = a;
    try t.expect(twodsd.planFits(&a, &b, null));
    // an entering row the host named: the same token only
    b.rows[0].token = 12;
    try t.expect(!twodsd.planFits(&a, &b, 12));
    // a fed row: the scheduler's token must be what the GPU wrote
    a.rows[0].token = twodsd.fed;
    try t.expect(twodsd.planFits(&a, &b, 12));
    try t.expect(!twodsd.planFits(&a, &b, 13));
    try t.expect(!twodsd.planFits(&a, &b, null));
    // another shape
    b = a;
    b.rows[0].pos += 1;
    try t.expect(!twodsd.planFits(&a, &b, 12));
    b = a;
    b.rows[0].pass = 2;
    try t.expect(!twodsd.planFits(&a, &b, 12));
    b = a;
    b.n = 2;
    try t.expect(!twodsd.planFits(&a, &b, 12));
    b = a;
    b.n_moves = 1;
    try t.expect(!twodsd.planFits(&a, &b, 12));
}

test "2dsd x ahead: with every draft right the tick named ahead is the next tick, at every stream count and pass count, across round ends" {
    for ([_]u8{ 2, 3, 4, 5 }) |passes| for ([_]usize{ 1, 2, 3, 4, 8 }) |n| {
        if (n * passes > twodsd.XGate.max_rows) continue;
        var streams: [8]AStream = undefined;
        for (streams[0..n], 0..) |*s, i| s.* = .{ .lane = try twodsd.Lane.init(.{ .passes = passes }, @max(twodsd.leadCap(passes), 1)), .seed = 77 + i, .pattern = .{ .all = true }, .first_pos = 40 + 3 * i };
        const seen = try aheadRounds(streams[0..n], 60, false);
        // nothing surprises: after the first tick every tick was named, and fit
        try t.expectEqual(@as(usize, 0), seen.surprised);
        try t.expectEqual(seen.ticks, seen.named);
        try t.expectEqual(seen.ticks - 1, seen.fit);
        // also the first tick of a round, named in the round before
        try t.expect(seen.crossed >= 20);
    };
}

test "2dsd x ahead: a wrong draft in any stream, or a readout the host is told differently, makes the tick named ahead not fit; every other one fits" {
    for ([_]u8{ 3, 5 }) |passes| for ([_]usize{ 2, 4 }) |n| for ([_]bool{ false, true }) |tamper| {
        var streams: [8]AStream = undefined;
        for (streams[0..n], 0..) |*s, i| s.* = .{ .lane = try twodsd.Lane.init(.{ .passes = passes }, @max(twodsd.leadCap(passes), 1)), .seed = 500 + i, .pattern = .{ .random = .{ .seed = 9 + i, .percent = 80 } }, .first_pos = 40 };
        // aheadRounds itself expects fit exactly where nothing surprised
        const seen = try aheadRounds(streams[0..n], 120, tamper);
        try t.expect(seen.surprised >= 10 and seen.fit >= 10);
        try t.expect(seen.fit + seen.surprised >= seen.ticks - 1);
    };
}
