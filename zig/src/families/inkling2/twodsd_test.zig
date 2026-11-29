//! 2DSD slice C0 host scheduler tests (design contract T2): no GPU and no checkpoint.
const std = @import("std");
const twodsd = @import("twodsd.zig");

const t = std.testing;
pub const vocab = 97;
pub const max_len = 4096;

pub fn mix(a: u64, b: u64) u64 {
    var x = a ^ (b +% 0x9e3779b97f4a7c15 +% (a << 6) +% (a >> 2));
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    return x;
}

/// How the pass-r1 readout of the row at chain index `i` (0 is the request's first row) answers.
pub const Pattern = union(enum) {
    /// agree[i]; rows past the list agree.
    list: []const bool,
    all: bool,
    /// Disagree on every `n`-th row.
    every: usize,
    random: struct { seed: u64, percent: u8 },

    pub fn agrees(p: Pattern, i: usize) bool {
        return switch (p) {
            .list => |l| if (i < l.len) l[i] else true,
            .all => |a| a,
            .every => |n| (i + 1) % n != 0,
            .random => |r| mix(r.seed, i) % 100 < r.percent,
        };
    }
};

/// The state one stream keeps for a plan of `passes` core passes.
pub const Cells = struct {
    passes: u8,
    at: [twodsd.max_passes + 2][max_len]u64 = undefined,

    pub fn init(passes: u8, seed: u64) Cells {
        var c: Cells = .{ .passes = passes };
        // whatever a stream held before: never zero, never equal across groups
        for (&c.at, 0..) |*g, gi| for (g, 0..) |*v, i| {
            v.* = mix(seed ^ 0xdead, gi * max_len + i);
        };
        return c;
    }

    pub fn before(c: *const Cells, group: usize, pos: u64) u64 {
        return if (pos == 0) 0x51 + group else c.at[group][pos - 1];
    }
};

pub const Fake = struct {
    passes: u8,
    cells: Cells,
    /// The value each scratch row carries between ticks, and how many passes made it.
    carry: [twodsd.max_nodes]u64 = undefined,
    depth: [twodsd.max_nodes]u8 = @splat(255),
    row_pos: [twodsd.max_nodes]u64 = undefined,

    pub fn enter(f: *Fake, token: u32, pos: u64) u64 {
        const v = mix(mix(0xe0, token), f.cells.before(0, pos));
        f.cells.at[0][pos] = v;
        return v;
    }

    pub fn core(f: *Fake, pass: u8, pos: u64, in: u64) u64 {
        const v = mix(mix(in, pass), f.cells.before(pass, pos));
        f.cells.at[pass][pos] = v;
        return v;
    }

    /// The coda on the value after `pass` passes: the token it names. It writes the coda cell whatever the pass.
    pub fn readout(f: *Fake, pass: u8, pos: u64, in: u64) u32 {
        const g = f.passes + 1;
        const v = mix(mix(in, 0xc0 + @as(u64, pass)), f.cells.before(g, pos));
        f.cells.at[g][pos] = v;
        return @intCast(v % vocab);
    }

    /// One token through every pass: the fixed-depth model. Returns its greedy next token.
    pub fn fixed(f: *Fake, token: u32, pos: u64) u32 {
        var v = f.enter(token, pos);
        for (1..f.passes + 1) |p| v = f.core(@intCast(p), pos, v);
        return f.readout(f.passes, pos, v);
    }
};

const Shape = struct { enter: u8 = 0, core: [twodsd.max_passes]u8 = @splat(0), r1: u8 = 0, final: u8 = 0 };

const Stats = struct {
    ticks: u64 = 0,
    core_rows: u64 = 0,
    exit_rows: u64 = 0,
    accepted: u64 = 0,
    bonus: u64 = 0,
    discarded_passes: u64 = 0,
    moves: u64 = 0,
    shapes: std.AutoHashMapUnmanaged(Shape, u64) = .empty,

    pub fn deinit(s: *Stats) void {
        s.shapes.deinit(t.allocator);
    }

    pub fn count(s: *const Stats, shape: Shape) u64 {
        return s.shapes.get(shape) orelse 0;
    }
};

const Case = struct {
    passes: u8 = 3,
    r1: u8 = 1,
    tokens: usize,
    pattern: Pattern,
    /// Whether nodes stop at the request's last token (the replay's `cap`).
    cap: bool = true,
    seed: u64 = 1,
    first_pos: u64 = 40,
};

/// Runs one request through the scheduler on the fake and checks it against the fixed-depth chain.
fn run(c: Case, stats: *Stats) !void {
    const n = c.tokens;
    try t.expect(c.first_pos + n + twodsd.max_passes + 2 < max_len);

    // the reference: the fixed-depth model on its own state
    const ref = try t.allocator.create(Fake);
    defer t.allocator.destroy(ref);
    ref.* = .{ .passes = c.passes, .cells = Cells.init(c.passes, c.seed) };
    var chain = try t.allocator.alloc(u32, n + 1);
    defer t.allocator.free(chain);
    chain[0] = @intCast(mix(c.seed, 7) % vocab);
    for (0..n) |i| chain[i + 1] = ref.fixed(chain[i], c.first_pos + i);

    // the scheduled run, on a stream whose state before the request is the same
    const f = try t.allocator.create(Fake);
    defer t.allocator.destroy(f);
    f.* = .{ .passes = c.passes, .cells = Cells.init(c.passes, c.seed) };
    var s = try twodsd.Scheduler.init(.{ .passes = c.passes, .r1 = c.r1 });
    s.start(chain[0], c.first_pos, if (c.cap) c.first_pos + n else null);
    var committed: usize = 0;
    var plan: twodsd.TickPlan = undefined;
    var out: twodsd.Readouts = undefined;
    while (committed < n) {
        const before = s;
        s.plan(&plan);
        stats.ticks += 1;
        stats.moves += plan.n_moves;
        for (plan.moves[0..plan.n_moves]) |mv| {
            try t.expect(mv.to < mv.from and f.depth[mv.to] == 255);
            f.carry[mv.to] = f.carry[mv.from];
            f.depth[mv.to] = f.depth[mv.from];
            f.row_pos[mv.to] = f.row_pos[mv.from];
            f.depth[mv.from] = 255;
        }
        var shape: Shape = .{};
        // S1: every in-flight node is one row of this tick, and no node is two
        try t.expectEqual(before.n, plan.n);
        var seen_final: u8 = 0;
        // the engine's order inside a tick: entering rows' prelude, then one core pass for every row
        for (plan.rows[0..plan.n], 0..) |r, row| if (r.enter) {
            try t.expectEqual(@as(u8, 1), r.pass);
            try t.expectEqual(@as(u8, 255), f.depth[row]);
            f.carry[row] = f.enter(r.token, r.pos);
            f.depth[row] = 0;
            f.row_pos[row] = r.pos;
            shape.enter += 1;
        };
        // rows at different passes touch different cells.
        for (plan.rows[0..plan.n], 0..) |r, row| {
            // P4: the row carries what this node's last pass left
            try t.expectEqual(r.pass - 1, f.depth[row]);
            try t.expectEqual(r.pos, f.row_pos[row]);
            f.carry[row] = f.core(r.pass, r.pos, f.carry[row]);
            f.depth[row] = r.pass;
            shape.core[r.pass - 1] += 1;
            try t.expect(shape.core[r.pass - 1] == 1);
        }
        // coda rows: the final row before the early ones, as the engine stages them
        for ([_]twodsd.Exit{ .final, .r1 }) |kind| for (plan.rows[0..plan.n], 0..) |r, row| {
            if (r.exit != kind) continue;
            const truth = f.readout(r.pass, r.pos, f.carry[row]);
            if (kind == .final) {
                seen_final += 1;
                shape.final += 1;
                out[row] = truth;
                try t.expectEqual(c.passes, r.pass);
            } else {
                shape.r1 += 1;
                try t.expectEqual(c.r1, r.pass);
                // the early readout: right where the pattern says so (and only for a row of the real chain.
                const i = r.pos - c.first_pos;
                const on_chain = i < chain.len and r.token == chain[i];
                const agree = on_chain and i + 1 < chain.len and c.pattern.agrees(@intCast(i));
                out[row] = if (agree) chain[@intCast(i + 1)] else blk: {
                    const wrong = (truth + 1 + @as(u32, @intCast(mix(c.seed, r.pos) % (vocab - 1)))) % vocab;
                    break :blk if (i + 1 < chain.len and wrong == chain[@intCast(i + 1)]) (wrong + 1) % vocab else wrong;
                };
            }
        };
        try t.expect(seen_final <= 1);
        stats.core_rows += plan.n;
        stats.exit_rows += shape.r1 + shape.final;
        const gop = try stats.shapes.getOrPut(t.allocator, shape);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;

        const landed = s.land(&out);
        // rows the scheduler let go of hold nothing
        for (0..twodsd.max_nodes) |row| {
            var held = false;
            for (s.nodes[0..s.n]) |node| held = held or (node.row == row and node.depth > 0);
            if (!held) f.depth[row] = 255;
        }
        switch (landed) {
            .running => try t.expectEqual(@as(u8, 0), seen_final),
            .accepted, .bonus => |z| {
                try t.expectEqual(@as(u8, 1), seen_final);
                // S3: the committed stream is the fixed-depth greedy chain
                try t.expectEqual(chain[committed + 1], z);
                committed += 1;
                if (landed == .accepted) stats.accepted += 1 else {
                    stats.bonus += 1;
                    for (before.nodes[1..before.n]) |node| stats.discarded_passes += node.depth + 1;
                    // a mismatch drops every speculative node: what is left is the restart alone
                    try t.expect(s.n <= 1);
                    if (s.n == 1) try t.expect(s.nodes[0].depth == 0 and s.nodes[0].origin == .bonus);
                }
                // P5: the stream's state at every committed position is the fixed-depth run's
                const len = c.first_pos + committed;
                const from: usize = @intCast(c.first_pos);
                const to: usize = @intCast(len);
                for (0..c.passes + 2) |g| for (from..to) |pos| {
                    try t.expectEqual(ref.cells.at[g][pos], f.cells.at[g][pos]);
                };
            },
        }
        // S2, S4, S5 on what is in flight now
        for (s.nodes[0..s.n], 0..) |node, i| {
            try t.expectEqual(c.first_pos + committed + i, node.pos);
            if (i == 0) {
                try t.expectEqual(chain[committed], node.token);
                continue;
            }
            try t.expect(s.nodes[i - 1].depth >= node.depth);
            if (c.cap) try t.expect(node.pos <= c.first_pos + n);
        }
        try t.expect(stats.ticks < (@as(usize, c.passes) + 1) * n + 16);
    }
}

fn shape3(enter: u8, core: [3]u8, r1: u8, final: u8) Shape {
    var s: Shape = .{ .enter = enter, .r1 = r1, .final = final };
    for (core, 0..) |c, i| s.core[i] = c;
    return s;
}

test "2dsd c0 scheduler: full agreement commits a token a tick after two ramp ticks (replay self-test 1)" {
    var st: Stats = .{};
    defer st.deinit();
    try run(.{ .tokens = 1000, .pattern = .{ .all = true }, .cap = false }, &st);
    try t.expectEqual(@as(u64, 1002), st.ticks);
    try t.expectEqual(@as(u64, 0), st.bonus);
    try t.expectEqual(@as(u64, 1000), st.accepted);
    try t.expectEqual(@as(u64, 1), st.count(shape3(1, .{ 1, 0, 0 }, 1, 0)));
    try t.expectEqual(@as(u64, 1), st.count(shape3(1, .{ 1, 1, 0 }, 1, 0)));
    try t.expectEqual(@as(u64, 1000), st.count(shape3(1, .{ 1, 1, 1 }, 1, 1)));
    try t.expectEqual(@as(u64, 0), st.moves);
}

test "2dsd c0 scheduler: disagreement at every early readout is three ticks a token, every token a restart (replay self-test 2)" {
    var st: Stats = .{};
    defer st.deinit();
    try run(.{ .tokens = 1000, .pattern = .{ .all = false }, .cap = false }, &st);
    try t.expectEqual(@as(u64, 3000), st.ticks);
    try t.expectEqual(@as(u64, 1000), st.bonus);
    try t.expectEqual(@as(u64, 0), st.accepted);
    try t.expectEqual(@as(u64, 1000), st.count(shape3(1, .{ 1, 0, 0 }, 1, 0)));
    try t.expectEqual(@as(u64, 1000), st.count(shape3(1, .{ 1, 1, 0 }, 1, 0)));
    try t.expectEqual(@as(u64, 1000), st.count(shape3(1, .{ 1, 1, 1 }, 1, 1)));
}

test "2dsd c0 scheduler: the replay's hand-computed five-row case, tick by tick (replay self-test 3)" {
    var st: Stats = .{};
    defer st.deinit();
    try run(.{ .tokens = 5, .pattern = .{ .list = &.{ true, true, false, true, true } } }, &st);
    try t.expectEqual(@as(u64, 9), st.ticks);
    try t.expectEqual(@as(u64, 20), st.core_rows);
    try t.expectEqual(@as(u64, 13), st.exit_rows);
    try t.expectEqual(@as(u64, 1), st.bonus);
    try t.expectEqual(@as(u64, 4), st.accepted);
    try t.expectEqual(@as(u64, 3), st.discarded_passes);
    try t.expectEqual(@as(u64, 2), st.count(shape3(1, .{ 1, 0, 0 }, 1, 0)));
    try t.expectEqual(@as(u64, 2), st.count(shape3(1, .{ 1, 1, 0 }, 1, 0)));
    try t.expectEqual(@as(u64, 4), st.count(shape3(1, .{ 1, 1, 1 }, 1, 1)));
    try t.expectEqual(@as(u64, 1), st.count(shape3(0, .{ 0, 1, 1 }, 0, 1)));
    try t.expectEqual(@as(u32, 4), st.shapes.count());
}

test "2dsd c0 scheduler: clustered and spread misses cost the same ticks (replay self-test 4)" {
    var clustered: [100]bool = undefined;
    var spread: [100]bool = undefined;
    for (0..100) |i| {
        clustered[i] = i < 60 or i >= 80;
        spread[i] = i % 5 != 0;
    }
    for ([_][]const bool{ &clustered, &spread }) |agree| {
        var st: Stats = .{};
        defer st.deinit();
        try run(.{ .tokens = 100, .pattern = .{ .list = agree }, .cap = false }, &st);
        // A + B + 100 F + 20 (A + B): 2 + 100 + 40 ticks
        try t.expectEqual(@as(u64, 142), st.ticks);
        try t.expectEqual(@as(u64, 20), st.bonus);
        try t.expectEqual(@as(u64, 21), st.count(shape3(1, .{ 1, 0, 0 }, 1, 0)));
        try t.expectEqual(@as(u64, 21), st.count(shape3(1, .{ 1, 1, 0 }, 1, 0)));
        try t.expectEqual(@as(u64, 100), st.count(shape3(1, .{ 1, 1, 1 }, 1, 1)));
    }
}

test "2dsd c0 scheduler: the committed stream is the fixed-depth greedy chain for any disagreement pattern, pass count and draft point" {
    var runs: usize = 0;
    var late: [64]bool = @splat(true);
    for (late[60..]) |*v| v.* = false;
    for ([_]u8{ 2, 3, 4, 5 }) |passes| for (1..passes) |r1| {
        const patterns = [_]Pattern{
            .{ .all = true },                              .{ .all = false },
            .{ .every = 2 },                               .{ .every = 3 },
            .{ .every = 7 },                               .{ .random = .{ .seed = 11, .percent = 88 } },
            .{ .random = .{ .seed = 12, .percent = 50 } }, .{ .random = .{ .seed = 13, .percent = 10 } },
            // wrong only at the request's last rows, and only at its first
            .{ .list = &late },                            .{ .list = &.{ false, false, true, false } },
        };
        for (patterns, 0..) |p, pi| for ([_]bool{ true, false }) |cap| for ([_]usize{ 1, 2, 3, 64 }) |n| {
            var st: Stats = .{};
            defer st.deinit();
            try run(.{ .passes = passes, .r1 = @intCast(r1), .tokens = n, .pattern = p, .cap = cap, .seed = 100 * @as(u64, passes) + pi, .first_pos = if (n == 3) 0 else 40 }, &st);
            try t.expectEqual(@as(u64, n), st.accepted + st.bonus);
            runs += 1;
        };
    };
    try t.expectEqual(@as(usize, (1 + 2 + 3 + 4) * 10 * 2 * 4), runs);
}

test "2dsd c0 scheduler: a token the caller did not get from the scheduler restarts the path at that token" {
    var s = try twodsd.Scheduler.init(.{ .passes = 3 });
    s.start(5, 10, null);
    var plan: twodsd.TickPlan = undefined;
    var out: twodsd.Readouts = @splat(9);
    s.plan(&plan);
    _ = s.land(&out);
    try t.expectEqual(@as(u8, 2), s.n);
    try t.expect(s.holds(5, 10));
    try t.expect(!s.holds(6, 10));
    try t.expect(!s.holds(5, 11));
    s.start(6, 10, null);
    try t.expectEqual(@as(u8, 1), s.n);
    try t.expectEqual(@as(u8, 0), s.nodes[0].depth);
    try t.expectEqual(@as(u8, 0), s.nodes[0].row);
}

test "2dsd c0 scheduler: pass counts and draft points outside the plan are refused" {
    try t.expectError(error.Unsupported2dsd, twodsd.Scheduler.init(.{ .passes = 1 }));
    try t.expectError(error.Unsupported2dsd, twodsd.Scheduler.init(.{ .passes = 6 }));
    try t.expectError(error.Unsupported2dsd, twodsd.Scheduler.init(.{ .passes = 3, .r1 = 3 }));
    try t.expectError(error.Unsupported2dsd, twodsd.Scheduler.init(.{ .passes = 3, .r1 = 0 }));
}

/// Drive a gate through `rows` plain rows of one stream with another backend call after every `period` of them.
fn gateStarts(g: *twodsd.Gate, rows: usize, period: usize) usize {
    var starts: usize = 0;
    var alive = false;
    var committed: u64 = 0;
    for (0..rows) |i| {
        const ticks = g.row(7, alive);
        if (ticks and !alive) {
            starts += 1;
            committed = 0;
        }
        if (ticks) {
            alive = true;
            committed += 1;
        }
        if ((i + 1) % period == 0) {
            g.other(if (alive) committed else null);
            alive = false;
        }
    }
    return starts;
}

test "2dsd gate: a stream decoding alone runs as ticks from its third plain row on" {
    var g: twodsd.Gate = .{};
    try std.testing.expect(!g.row(7, false));
    try std.testing.expect(!g.row(7, false));
    try std.testing.expect(g.row(7, false));
    for (0..100) |_| try std.testing.expect(g.row(7, true));
    // the request ends after a long run: the next request starts as soon again
    g.other(101);
    try std.testing.expectEqual(@as(u32, twodsd.Gate.base), g.need);
    try std.testing.expect(!g.row(7, false));
    try std.testing.expect(!g.row(7, false));
    try std.testing.expect(g.row(7, false));
}

test "2dsd gate: rows that alternate with other calls, or between two streams, never run as ticks" {
    var g: twodsd.Gate = .{};
    try std.testing.expectEqual(@as(usize, 0), gateStarts(&g, 10_000, 1));
    try std.testing.expectEqual(@as(usize, 0), gateStarts(&g, 10_000, 2));
    try std.testing.expectEqual(@as(u32, twodsd.Gate.base), g.need);
    var h: twodsd.Gate = .{};
    for (0..1000) |i| try std.testing.expect(!h.row(if (i % 2 == 0) 7 else 9, false));
    // rows in flight of the stream itself always go on as ticks
    try std.testing.expect(h.row(9, true));
}

test "2dsd gate: starts that are dropped before they pay back off, and the dropped starts stay bounded" {
    // an other call after every third row: the third row starts ticks, which are dropped at once
    var g: twodsd.Gate = .{};
    const starts = gateStarts(&g, 30_000, 3);
    // one start at need 2, then never again: need is 4 and a run is never longer than 3
    try std.testing.expectEqual(@as(usize, 1), starts);
    try std.testing.expectEqual(@as(u32, 4), g.need);
    // the worst spacing for every need: the run is always just long enough to start, and is dropped a row later
    var w: twodsd.Gate = .{};
    var wasted: usize = 0;
    var rows: usize = 0;
    var alive = false;
    while (rows < 100_000) : (rows += 1) {
        const ticks = w.row(7, alive);
        if (ticks) {
            wasted += 1;
            w.other(1);
            alive = false;
        }
    }
    try std.testing.expectEqual(@as(u32, twodsd.Gate.cap), w.need);
    // doubling to the cap takes 7 starts; after it a start needs 257 rows
    try std.testing.expect(wasted <= 7 + 100_000 / (twodsd.Gate.cap + 1) + 1);
    // a run that settles brings the need back
    w.other(null);
    for (0..twodsd.Gate.cap) |_| try std.testing.expect(!w.row(7, false));
    try std.testing.expect(w.row(7, false));
    w.other(twodsd.Gate.settled);
    try std.testing.expectEqual(@as(u32, twodsd.Gate.base), w.need);
    // a run between paying and settling leaves it
    var m: twodsd.Gate = .{ .need = 16 };
    m.other(twodsd.Gate.pays);
    try std.testing.expectEqual(@as(u32, 16), m.need);
    m.other(null);
    try std.testing.expectEqual(@as(u32, 16), m.need);
}

// ---- TF_INK_2DSD_X: several streams in one shared round (2DSD-CONCURRENT.md, slice X1) ----

test {
    _ = @import("twodsd_x_test.zig");
    _ = @import("twodsd_ahead_test.zig");
}
