//! TF_INK_2DSD_DF2.
const std = @import("std");

/// A variable-loop plan runs at most five core passes.
pub const max_passes = 5;
/// Rows of a block at most: the drafter's block, an anchor and seven drafts.
pub const max_block = 8;
/// A block opens at most once a tick and leaves after `passes` ticks.
pub const max_blocks = max_passes;
/// Positions in flight: all lie in [base, base + span).
pub const span = 16;

pub const Options = struct {
    /// Core passes of the plan (R).
    passes: u8,
    /// Rows of a block at most.
    k: u8 = max_block,
};

pub const Exit = enum { none, r1, final };

pub const Block = struct {
    /// A serial number: the driver finds a block's rows of the tick before by it.
    id: u32,
    /// The anchor's position.
    pos: u64,
    /// Rows in flight: the anchor and the drafts kept.
    n: u8,
    tokens: [max_block]u32,
    /// Core passes finished.
    depth: u8 = 0,
    /// The anchor is a verified token.
    sure: bool,
    /// Drafts the block entered with.
    drafted: u8,
    /// The first draft the review dropped.
    cut: ?u32 = null,
    filled: bool = false,
};

/// What a block does in a tick.
pub const Seg = struct {
    id: u32,
    pos: u64,
    n: u8,
    tokens: [max_block]u32,
    /// The core pass its rows run, 1 to `passes`.
    pass: u8,
    /// The block is new: embed and the prelude run before its first pass.
    enter: bool,
    /// The readout every row takes after the pass.
    exit: Exit,
};

/// A tick: the blocks in flight, the newest first.
pub const TickPlan = struct { segs: [max_blocks]Seg, n: u8 };

/// The argmax of each row's readout, by the plan's segment and the row in it; read only where it exits.
pub const Readouts = [max_blocks][max_block]u32;

/// The block to open: `token` at `pos` with up to `rows - 1` drafts after it.
pub const Want = struct { token: u32, pos: u64, sure: bool, rows: u8 };

/// Tokens a tick verified, in order: each is the token after the one before it.
pub const Landed = struct { out: [max_block]u32 = undefined, n: u8 = 0 };

pub const Stats = struct {
    ticks: u64 = 0,
    /// Blocks opened, and the drafts they entered with.
    blocks: u64 = 0,
    drafted: u64 = 0,
    /// Drafts the review kept.
    kept: u64 = 0,
    /// Blocks verified, the tokens they gave, and their drafts verified.
    rounds: u64 = 0,
    tokens: u64 = 0,
    accepted: u64 = 0,
    /// A verified block's end: the next block's anchor was the token (hit).
    hits: u64 = 0,
    wrong_anchor: u64 = 0,
    kept_few: u64 = 0,
    kept_many: u64 = 0,
    ends: u64 = 0,
    core_rows: u64 = 0,
    early_rows: u64 = 0,
    final_rows: u64 = 0,
    /// Row passes of blocks dropped before their last pass.
    wasted_rows: u64 = 0,
};

pub const Scheduler = struct {
    options: Options,
    /// The path in position order; blocks[0] is the oldest.
    blocks: [max_blocks]Block = undefined,
    n: u8 = 0,
    /// The anchor waiting for its block; null for none.
    want: ?struct { token: u32, pos: u64, sure: bool } = null,
    /// The position of the newest verified token: every row in flight is at or after it.
    base: u64 = 0,
    /// The last position a row may take.
    limit: u64 = 0,
    planned: u8 = 0,
    serial: u32 = 0,
    stats: Stats = .{},

    pub fn init(options: Options) error{Unsupported2dsd}!Scheduler {
        if (options.passes < 2 or options.passes > max_passes or options.k == 0 or options.k > max_block) return error.Unsupported2dsd;
        return .{ .options = options };
    }

    /// Drop everything in flight: the path is `token` at `pos`, a verified token.
    pub fn start(s: *Scheduler, token: u32, pos: u64, limit: u64) void {
        std.debug.assert(limit >= pos);
        s.waste(0);
        s.n = 0;
        s.want = .{ .token = token, .pos = pos, .sure = true };
        s.base = pos;
        s.limit = limit;
        s.planned = 0;
    }

    pub fn clear(s: *Scheduler) void {
        s.waste(0);
        s.n = 0;
        s.want = null;
        s.planned = 0;
    }

    /// Whether anything is in flight or waiting.
    pub fn alive(s: *const Scheduler) bool {
        return s.n > 0 or s.want != null;
    }

    fn waste(s: *Scheduler, from: usize) void {
        for (s.blocks[from..s.n]) |b| s.stats.wasted_rows += @as(u64, b.depth) * b.n;
    }

    /// The block to open before the next tick, if one waits and has room.
    pub fn wants(s: *const Scheduler) ?Want {
        std.debug.assert(s.planned == 0);
        const w = s.want orelse return null;
        if (s.n == s.options.passes or w.pos > s.limit) return null;
        const used = w.pos - s.base;
        if (used >= span) return null;
        const rows = @min(@min(@as(u64, s.options.k), span - used), s.limit - w.pos + 1);
        return .{ .token = w.token, .pos = w.pos, .sure = w.sure, .rows = @intCast(rows) };
    }

    /// Open the waiting block with `rows` rows, at most what `wants` gave. Its drafts come with `fill`.
    pub fn open(s: *Scheduler, rows: u8) void {
        const w = s.wants().?;
        std.debug.assert(rows >= 1 and rows <= w.rows);
        var b: Block = .{ .id = s.serial, .pos = w.pos, .n = rows, .tokens = undefined, .sure = w.sure, .drafted = rows - 1 };
        b.tokens[0] = w.token;
        s.serial +%= 1;
        s.blocks[s.n] = b;
        s.n += 1;
        s.want = null;
        s.stats.blocks += 1;
        s.stats.drafted += rows - 1;
    }

    /// The drafts of the block just opened, one a row after its anchor.
    pub fn fill(s: *Scheduler, drafts: []const u32) void {
        const b = &s.blocks[s.n - 1];
        std.debug.assert(!b.filled and b.depth == 0 and drafts.len == b.n - 1);
        @memcpy(b.tokens[1..b.n], drafts);
        b.filled = true;
    }

    /// The next tick: every block in flight advances one pass. The newest block is segment 0.
    pub fn plan(s: *Scheduler, out: *TickPlan) void {
        std.debug.assert(s.n > 0 and s.planned == 0);
        const o = s.options;
        out.n = s.n;
        for (0..s.n) |j| {
            const i = s.n - 1 - j;
            const b = s.blocks[i];
            std.debug.assert(b.depth < o.passes and b.n >= 1);
            // positions are contiguous, and a block never runs a pass the block before it has not run
            if (i > 0) std.debug.assert(s.blocks[i - 1].pos + s.blocks[i - 1].n == b.pos and s.blocks[i - 1].depth > b.depth);
            if (i == 0) std.debug.assert(b.pos == s.base);
            std.debug.assert(b.pos + b.n <= s.base + span and b.pos + b.n - 1 <= s.limit);
            const pass = b.depth + 1;
            out.segs[j] = .{
                .id = b.id,
                .pos = b.pos,
                .n = b.n,
                .tokens = b.tokens,
                .pass = pass,
                .enter = b.depth == 0,
                .exit = if (pass == o.passes) .final else if (pass == 1) .r1 else .none,
            };
            s.stats.core_rows += b.n;
            if (pass == o.passes) s.stats.final_rows += b.n else if (pass == 1) s.stats.early_rows += b.n;
        }
        s.planned = s.n;
        s.stats.ticks += 1;
    }

    /// The planned tick ran: `readouts` holds the argmax of every row that exited.
    pub fn land(s: *Scheduler, readouts: *const Readouts) Landed {
        std.debug.assert(s.planned > 0 and s.planned == s.n);
        const planned = s.planned;
        s.planned = 0;
        const o = s.options;
        for (s.blocks[0..s.n]) |*b| {
            std.debug.assert(b.filled or b.n == 1);
            b.depth += 1;
        }
        var res: Landed = .{};
        const old = s.blocks[0];
        if (old.depth == o.passes) {
            // the only place a token is verified
            std.debug.assert(old.sure);
            const f = &readouts[planned - 1];
            var i: u8 = 0;
            while (i + 1 < old.n and f[i] == old.tokens[i + 1]) : (i += 1) {
                res.out[res.n] = old.tokens[i + 1];
                res.n += 1;
            }
            const z = f[i];
            res.out[res.n] = z;
            res.n += 1;
            const at = old.pos + i + 1;
            s.stats.rounds += 1;
            s.stats.tokens += res.n;
            s.stats.accepted += i;
            const full = i + 1 == old.n;
            var hit = false;
            if (full) {
                if (s.n > 1) {
                    std.debug.assert(s.blocks[1].pos == at);
                    hit = s.blocks[1].tokens[0] == z;
                } else if (s.want) |w| hit = w.pos == at and w.token == z;
            }
            s.base = at;
            if (hit) {
                for (0..s.n - 1) |j| s.blocks[j] = s.blocks[j + 1];
                s.n -= 1;
                if (s.n > 0) s.blocks[0].sure = true else s.want.?.sure = true;
                s.stats.hits += 1;
            } else {
                if (!full) s.stats.kept_many += 1 else if (s.n > 1 or s.want != null) {
                    s.stats.wrong_anchor += 1;
                    if (old.cut != null and old.cut.? == z) s.stats.kept_few += 1;
                } else s.stats.ends += 1;
                // nothing after an unverified token stays
                s.waste(1);
                s.n = 0;
                s.want = if (at <= s.limit) .{ .token = z, .pos = at, .sure = true } else null;
                return res;
            }
        }
        if (s.n > 0) {
            const b = &s.blocks[s.n - 1];
            if (b.depth == 1) {
                const g = &readouts[0];
                var a: u8 = 0;
                while (a + 1 < b.n and g[a] == b.tokens[a + 1]) a += 1;
                if (a + 1 < b.n) b.cut = b.tokens[a + 1];
                b.n = a + 1;
                s.stats.kept += a;
                const at = b.pos + a + 1;
                std.debug.assert(s.want == null);
                if (at <= s.limit) s.want = .{ .token = g[a], .pos = at, .sure = false };
            }
        }
        return res;
    }
};
