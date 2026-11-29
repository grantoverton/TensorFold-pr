//! TF_INK_2DSD_DF2 host scheduler tests: no GPU and no checkpoint.
const std = @import("std");
const tb = @import("twodsd_blocks.zig");

const t = std.testing;
/// Chain tokens are below `wrong`.
const vocab = 97;
const wrong = vocab - 2;
const junk = vocab - 1;
const max_len = 1024;

fn mix(a: u64, b: u64) u64 {
    var x = a ^ (b +% 0x9e3779b97f4a7c15 +% (a << 6) +% (a >> 2));
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;
    return x;
}

/// A yes or no a position.
const Pattern = union(enum) {
    all: bool,
    /// No on every `n`-th position.
    every: usize,
    random: struct { seed: u64, percent: u8 },
    /// No at these offsets from the request's first row, yes elsewhere.
    not: []const usize,

    fn yes(p: Pattern, i: usize) bool {
        return switch (p) {
            .all => |a| a,
            .every => |n| (i + 1) % n != 0,
            .random => |r| mix(r.seed, i) % 100 < r.percent,
            .not => |l| std.mem.indexOfScalar(usize, l, i) == null,
        };
    }
};

const Cells = struct {
    passes: u8,
    at: [tb.max_passes + 2][max_len]u64 = undefined,

    fn init(passes: u8, seed: u64) Cells {
        var c: Cells = .{ .passes = passes };
        for (&c.at, 0..) |*g, gi| for (g, 0..) |*v, i| {
            v.* = mix(seed ^ 0xdead, gi * max_len + i);
        };
        return c;
    }

    fn enter(c: *Cells, token: u32, pos: usize) u64 {
        const v = mix(mix(7, token), c.at[0][pos - 1]);
        c.at[0][pos] = v;
        return v;
    }

    fn core(c: *Cells, carried: u64, pass: u8, pos: usize) u64 {
        const v = mix(carried, c.at[pass][pos - 1]);
        c.at[pass][pos] = v;
        return v;
    }

    fn coda(c: *Cells, carried: u64, pos: usize, early: bool) u32 {
        const v = mix(carried ^ @intFromBool(early), c.at[c.passes + 1][pos - 1]);
        c.at[c.passes + 1][pos] = v;
        return @intCast(v % wrong);
    }

    /// A fixed-depth row: the model's own next token.
    fn row(c: *Cells, token: u32, pos: usize) u32 {
        var v = c.enter(token, pos);
        for (1..@as(usize, c.passes) + 1) |p| v = c.core(v, @intCast(p), pos);
        return c.coda(v, pos, false);
    }
};

const Case = struct {
    passes: u8 = 3,
    k: u8 = tb.max_block,
    /// Tokens the request decodes.
    tokens: usize,
    /// Whether the drafter's token for a position is the chain's.
    drafts: Pattern = .{ .all = true },
    /// Whether the early readout of a row on the chain names the chain's next token.
    early: Pattern = .{ .all = true },
    seed: u64 = 1,
    /// The request's first row.
    first: usize = 40,
    /// Restart the path from the stream's own state after this many verified tokens (a drop), if set.
    drop_after: ?usize = null,
};

const Ran = struct { ticks: usize, stats: tb.Stats, by_tick: [64]usize = @splat(0) };

fn run(case: Case) !Ran {
    const gpa = t.allocator;
    const ref = try gpa.create(Cells);
    defer gpa.destroy(ref);
    const live = try gpa.create(Cells);
    defer gpa.destroy(live);
    ref.* = Cells.init(case.passes, case.seed);
    live.* = ref.*;
    const first = case.first;
    const n = case.tokens;
    // chain[i]: the token at position i; chain[first] is given, the rest is the fixed-depth model's
    var chain: [max_len]u32 = @splat(junk);
    chain[first] = @intCast(mix(case.seed, 99) % wrong);
    for (first..first + n + 2 * tb.span) |p| chain[p + 1] = ref.row(chain[p], p);

    var s = try tb.Scheduler.init(.{ .passes = case.passes, .k = case.k });
    const limit: u64 = first + n - 1;
    s.start(chain[first], first, limit);
    var carried: [max_len]u64 = undefined;
    var tok: [max_len]u32 = @splat(junk);
    var on_chain: [max_len]bool = @splat(false);
    var out: usize = 0;
    var ran: Ran = .{ .ticks = 0, .stats = .{} };
    var dropped = false;
    while (out < n) {
        try t.expect(ran.ticks < 8 * n + 16);
        if (s.wants()) |w| {
            try t.expect(w.rows >= 1 and w.rows <= case.k and w.pos + w.rows - 1 <= limit);
            var drafts: [tb.max_block]u32 = undefined;
            for (0..w.rows - 1) |j| {
                const p: usize = @intCast(w.pos + 1 + j);
                drafts[j] = if (case.drafts.yes(p - first)) chain[p] else wrong;
            }
            s.open(w.rows);
            s.fill(drafts[0 .. w.rows - 1]);
        }
        var plan: tb.TickPlan = undefined;
        s.plan(&plan);
        try t.expect(plan.n >= 1 and plan.n <= case.passes);
        var readouts: tb.Readouts = undefined;
        var enters: usize = 0;
        var rows: usize = 0;
        // the engine's order within a tick: the prelude, the core, then last-pass readouts before early ones
        for (plan.segs[0..plan.n]) |seg| {
            rows += seg.n;
            try t.expect(seg.pos >= s.base and seg.pos + seg.n <= s.base + tb.span and seg.pos + seg.n - 1 <= limit);
            for (0..seg.n) |r| {
                const p: usize = @intCast(seg.pos + r);
                if (seg.enter) {
                    try t.expectEqual(@as(u8, 1), seg.pass);
                    tok[p] = seg.tokens[r];
                    on_chain[p] = tok[p] == chain[p] and (p == first or on_chain[p - 1]);
                    carried[p] = live.enter(tok[p], p);
                } else try t.expectEqual(tok[p], seg.tokens[r]);
                carried[p] = live.core(carried[p], seg.pass, p);
            }
            enters += @intFromBool(seg.enter);
        }
        try t.expect(enters <= 1 and rows <= tb.span);
        for ([_]tb.Exit{ .final, .r1 }) |kind| for (plan.segs[0..plan.n], 0..) |seg, si| {
            if (seg.exit != kind) continue;
            for (0..seg.n) |r| {
                const p: usize = @intCast(seg.pos + r);
                const got = live.coda(carried[p], p, kind == .r1);
                readouts[si][r] = if (kind == .final) got else if (!on_chain[p]) junk else if (case.early.yes(p - first)) chain[p + 1] else wrong;
            }
        };
        const landed = s.land(&readouts);
        ran.ticks += 1;
        for (landed.out[0..landed.n]) |z| {
            try t.expect(out < n);
            try t.expectEqual(chain[first + out + 1], z);
            out += 1;
        }
        if (ran.ticks <= ran.by_tick.len) ran.by_tick[ran.ticks - 1] = out;
        if (case.drop_after) |d| if (!dropped and out >= d and out < n) {
            // the stream took `out` tokens and its state is the fixed-depth state there: start again
            dropped = true;
            s.start(chain[first + out], first + out, limit);
        };
    }
    try t.expectEqual(n, out);
    ran.stats = s.stats;
    return ran;
}

test "2dsd blocks: every draft and every early readout right, blocks of 4: four tokens a tick after the first two" {
    const r = try run(.{ .k = 4, .tokens = 16 });
    try t.expectEqual(@as(usize, 6), r.ticks);
    try t.expectEqualSlices(usize, &.{ 0, 0, 4, 8, 12, 16 }, r.by_tick[0..6]);
    try t.expectEqual(@as(u64, 4), r.stats.hits + r.stats.ends);
    try t.expectEqual(@as(u64, 0), r.stats.wrong_anchor + r.stats.kept_many);
}

test "2dsd blocks: every early readout wrong: one token every three ticks, each from a restart" {
    const r = try run(.{ .k = 4, .tokens = 5, .early = .{ .all = false } });
    try t.expectEqual(@as(usize, 15), r.ticks);
    try t.expectEqualSlices(usize, &.{ 0, 0, 1, 1, 1, 2, 2, 2, 3 }, r.by_tick[0..9]);
    try t.expectEqual(@as(u64, 0), r.stats.hits);
}

test "2dsd blocks: every draft wrong, early readouts right: one token a tick after the first two, as k = 1" {
    const r = try run(.{ .tokens = 12, .drafts = .{ .all = false } });
    try t.expectEqual(@as(usize, 14), r.ticks);
    try t.expectEqual(@as(u64, 0), r.stats.accepted);
}

test "2dsd blocks: a review that keeps a wrong draft is caught at the last pass (kept too many)" {
    // the draft at offset 3 is wrong and the early readout before it is made to name it
    const gpa = t.allocator;
    _ = gpa;
    const r = try run(.{ .k = 4, .tokens = 20, .drafts = .{ .not = &.{3} }, .early = .{ .not = &.{2} } });
    try t.expect(r.stats.kept_many + r.stats.wrong_anchor >= 1);
}

test "2dsd blocks: verified tokens equal the fixed-depth chain under adversarial drafts and early readouts" {
    const patterns = [_]Pattern{ .{ .all = true }, .{ .all = false }, .{ .every = 2 }, .{ .every = 3 }, .{ .every = 5 }, .{ .every = 8 }, .{ .random = .{ .seed = 3, .percent = 50 } }, .{ .random = .{ .seed = 9, .percent = 80 } }, .{ .random = .{ .seed = 5, .percent = 95 } } };
    var runs: usize = 0;
    for ([_]u8{ 2, 3, 4, 5 }) |passes| for ([_]u8{ 1, 2, 4, 8 }) |k| for (patterns) |drafts| for (patterns) |early| {
        _ = try run(.{ .passes = passes, .k = k, .tokens = 90, .drafts = drafts, .early = early, .seed = 11 + runs });
        runs += 1;
    };
    try t.expectEqual(@as(usize, 4 * 4 * 9 * 9), runs);
}

test "2dsd blocks: a request of one, two and three tokens stops at its last position" {
    for ([_]usize{ 1, 2, 3, 7, 9 }) |n| for ([_]u8{ 2, 3, 5 }) |passes| {
        _ = try run(.{ .passes = passes, .tokens = n });
        _ = try run(.{ .passes = passes, .tokens = n, .early = .{ .every = 2 }, .drafts = .{ .every = 3 } });
    };
}

test "2dsd blocks: a path dropped mid-request starts again from the stream's own state" {
    for ([_]usize{ 1, 5, 17 }) |d| {
        _ = try run(.{ .tokens = 60, .drop_after = d, .early = .{ .random = .{ .seed = 2, .percent = 75 } }, .drafts = .{ .random = .{ .seed = 4, .percent = 60 } } });
    }
}

test "2dsd blocks: only plans of 2 to 5 passes and blocks of 1 to 8 rows" {
    try t.expectError(error.Unsupported2dsd, tb.Scheduler.init(.{ .passes = 1 }));
    try t.expectError(error.Unsupported2dsd, tb.Scheduler.init(.{ .passes = 6 }));
    try t.expectError(error.Unsupported2dsd, tb.Scheduler.init(.{ .passes = 3, .k = 0 }));
    try t.expectError(error.Unsupported2dsd, tb.Scheduler.init(.{ .passes = 3, .k = 9 }));
}
