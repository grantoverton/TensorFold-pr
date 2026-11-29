//! 2DSD slice C0: the single-path overlapped early-drafting scheduler (k = 1).
const std = @import("std");

/// A variable-loop plan runs at most five core passes.
pub const max_passes = 5;
/// At k = 1 a node is created at most once a tick and leaves after `passes` ticks.
pub const max_nodes = max_passes;

pub const Options = struct {
    /// Core passes of the plan (R).
    passes: u8,
    /// The pass whose readout is the draft of the next token.
    r1: u8 = 1,
};

pub const Origin = enum { initial, r1_draft, bonus };
pub const Exit = enum { none, r1, final };

pub const Node = struct {
    token: u32,
    pos: u64,
    /// Core passes finished.
    depth: u8 = 0,
    /// The scratch row holding this node's state.
    row: u8,
    origin: Origin,
};

/// What one scratch row does in a tick.
pub const Row = struct {
    token: u32,
    pos: u64,
    /// The core pass this row runs, 1 to `passes`.
    pass: u8,
    /// The row is new: embed and the prelude run before its first pass.
    enter: bool,
    /// The readout taken after the pass.
    exit: Exit,
};

/// Row `from`'s state is row `to`'s from this tick on.
pub const Move = struct { from: u8, to: u8 };

pub const TickPlan = struct {
    /// One entry a scratch row, rows 0 to n - 1.
    rows: [max_nodes]Row,
    n: u8,
    /// Applied in order before the tick.
    moves: [max_nodes]Move,
    n_moves: u8,
};

/// The argmax of each row's readout, by scratch row; read only where the plan's row exits.
pub const Readouts = [max_nodes]u32;

pub const Landed = union(enum) {
    /// The cursor has passes left.
    running,
    /// The cursor's next token, which its child already was: the child is the cursor now.
    accepted: u32,
    /// The cursor's next token, which nothing in flight was: the path restarts at it.
    bonus: u32,
};

pub const Scheduler = struct {
    options: Options,
    /// The path in position order; nodes[0] is the cursor.
    nodes: [max_nodes]Node = undefined,
    n: u8 = 0,
    /// The last position a node may take; null for none.
    limit: ?u64 = null,
    planned: bool = false,

    pub fn init(options: Options) error{Unsupported2dsd}!Scheduler {
        if (options.passes < 2 or options.passes > max_passes or options.r1 == 0 or options.r1 >= options.passes) return error.Unsupported2dsd;
        return .{ .options = options };
    }

    /// Drop everything in flight: the path is `token` at `pos`, a final token, at depth 0.
    pub fn start(s: *Scheduler, token: u32, pos: u64, limit: ?u64) void {
        std.debug.assert(limit == null or limit.? >= pos);
        s.nodes[0] = .{ .token = token, .pos = pos, .row = 0, .origin = .initial };
        s.n = 1;
        s.limit = limit;
        s.planned = false;
    }

    pub fn clear(s: *Scheduler) void {
        s.n = 0;
        s.planned = false;
    }

    /// Whether the cursor is `token` at `pos`.
    pub fn holds(s: *const Scheduler, token: u32, pos: u64) bool {
        return s.n > 0 and !s.planned and s.nodes[0].token == token and s.nodes[0].pos == pos;
    }

    fn rowFree(s: *const Scheduler, row: u8) bool {
        for (s.nodes[0..s.n]) |node| if (node.row == row) return false;
        return true;
    }

    fn freeRow(s: *const Scheduler) u8 {
        var row: u8 = 0;
        while (!s.rowFree(row)) row += 1;
        std.debug.assert(row < max_nodes);
        return row;
    }

    /// The next tick: every node in flight advances one pass (S1).
    pub fn plan(s: *Scheduler, out: *TickPlan) void {
        std.debug.assert(s.n > 0 and !s.planned);
        out.n = s.n;
        out.n_moves = 0;
        // rows in use are 0 to n - 1: a node left above takes the lowest free row
        for (s.nodes[0..s.n]) |*node| if (node.row >= s.n) {
            const to = s.freeRow();
            std.debug.assert(to < s.n);
            out.moves[out.n_moves] = .{ .from = node.row, .to = to };
            out.n_moves += 1;
            node.row = to;
        };
        const o = s.options;
        for (s.nodes[0..s.n], 0..) |node, i| {
            std.debug.assert(node.depth < o.passes);
            if (i > 0) {
                const parent = s.nodes[i - 1];
                // S2: a node never runs a pass its parent has not run. S4: positions are contiguous.
                std.debug.assert(parent.depth > node.depth and node.pos == parent.pos + 1);
            }
            const pass = node.depth + 1;
            // only the cursor can finish: every other node is at least r1 passes behind its parent
            std.debug.assert(pass < o.passes or i == 0);
            out.rows[node.row] = .{
                .token = node.token,
                .pos = node.pos,
                .pass = pass,
                .enter = node.depth == 0,
                .exit = if (pass == o.passes) .final else if (pass == o.r1) .r1 else .none,
            };
        }
        s.planned = true;
    }

    /// The planned tick ran: `readouts` holds the argmax of every row that exited.
    pub fn land(s: *Scheduler, readouts: *const Readouts) Landed {
        std.debug.assert(s.planned and s.n > 0);
        s.planned = false;
        const o = s.options;
        for (s.nodes[0..s.n]) |*node| node.depth += 1;
        const tail = s.nodes[s.n - 1];
        const draft: ?u32 = if (tail.depth == o.r1) readouts[tail.row] else null;
        var landed: Landed = .running;
        const cursor = s.nodes[0];
        if (cursor.depth == o.passes) {
            // S3: the only place a token commits
            const z = readouts[cursor.row];
            if (s.n > 1 and s.nodes[1].token == z) {
                for (0..s.n - 1) |i| s.nodes[i] = s.nodes[i + 1];
                s.n -= 1;
                landed = .{ .accepted = z };
            } else {
                // S5: nothing after a rejected token stays
                s.n = 0;
                if (s.limit == null or cursor.pos + 1 <= s.limit.?) {
                    s.nodes[0] = .{ .token = z, .pos = cursor.pos + 1, .row = 0, .origin = .bonus };
                    s.n = 1;
                }
                return .{ .bonus = z };
            }
        }
        if (draft) |token| if (s.limit == null or tail.pos + 1 <= s.limit.?) {
            std.debug.assert(s.n < max_nodes);
            const row = s.freeRow();
            s.nodes[s.n] = .{ .token = token, .pos = tail.pos + 1, .row = row, .origin = .r1_draft };
            s.n += 1;
        };
        return landed;
    }
};

/// When a stream's plain greedy rows run as ticks.
pub const Gate = struct {
    /// Plain rows of one stream in a row before ticks start.
    need: u32 = base,
    run: u32 = 0,
    /// The stream of the last plain row; 0 for none.
    owner: usize = 0,

    pub const base = 2;
    pub const cap = 256;
    /// Tokens a run of ticks commits before its ramp is paid.
    pub const pays = 4;
    /// Tokens after which a run of ticks counts as the stream decoding alone.
    pub const settled = 32;

    /// A plain greedy row of stream `who` is about to run.
    pub fn row(g: *Gate, who: usize, alive: bool) bool {
        std.debug.assert(who != 0);
        if (g.owner != who) {
            g.owner = who;
            g.run = 0;
        }
        g.run +|= 1;
        return alive or g.run > g.need;
    }

    /// Any other backend call. `tokens`: what the run of ticks it ends committed; null when none was alive.
    pub fn other(g: *Gate, tokens: ?u64) void {
        g.owner = 0;
        g.run = 0;
        const n = tokens orelse return;
        if (n < pays) g.need = @min(g.need *| 2, cap) else if (n >= settled) g.need = base;
    }
};

/// The most tokens any lane holds for its stream.
pub const max_lead = 4;

/// TF_INK_2DSD_X: the most tokens a lane's path commits past its stream's length at `passes` core passes.
pub fn leadCap(passes: u8) u8 {
    return if (passes >= 6) 0 else @min(max_lead, 6 - passes);
}

/// One stream of a shared round (TF_INK_2DSD_X).
pub const Lane = struct {
    sched: Scheduler,
    /// The most tokens held for the stream.
    cap: u8,
    alive: bool = false,
    /// The position of the row the stream feeds next: its length.
    at: u64 = 0,
    /// The token that row must be for the path to hold.
    expect: u32 = 0,
    /// The tokens after it, oldest first.
    bank: [max_lead]u32 = undefined,
    lead: u8 = 0,
    /// Tokens the stream took since `start`.
    taken: u64 = 0,

    pub fn init(options: Options, cap: u8) error{Unsupported2dsd}!Lane {
        if (cap == 0 or cap > max_lead) return error.Unsupported2dsd;
        return .{ .sched = try Scheduler.init(options), .cap = cap };
    }

    /// The stream's next row is `token` at `pos`: the path starts there with nothing in flight.
    pub fn start(l: *Lane, token: u32, pos: u64, limit: ?u64) void {
        l.sched.start(token, pos, limit);
        l.alive = true;
        l.at = pos;
        l.expect = token;
        l.lead = 0;
        l.taken = 0;
    }

    pub fn clear(l: *Lane) void {
        l.sched.clear();
        l.alive = false;
        l.lead = 0;
    }

    /// Whether the stream's next row, `token` at `pos`, is the row the path stands on.
    pub fn holds(l: *const Lane, token: u32, pos: u64) bool {
        return l.alive and l.at == pos and l.expect == token;
    }

    /// Whether the lane runs a tick now: it has rows, and room for the token the tick may commit.
    pub fn runs(l: *const Lane) bool {
        return l.alive and l.sched.n > 0 and l.lead < l.cap;
    }

    pub fn plan(l: *Lane, out: *TickPlan) void {
        l.sched.plan(out);
    }

    /// The planned tick ran. A token the path commits is held for the stream.
    pub fn land(l: *Lane, readouts: *const Readouts) Landed {
        const landed = l.sched.land(readouts);
        switch (landed) {
            .running => {},
            .accepted, .bonus => |z| {
                std.debug.assert(l.lead < l.cap);
                l.bank[l.lead] = z;
                l.lead += 1;
            },
        }
        return landed;
    }

    /// The stream fed `expect`: the token after it, when the path has it. The stream is then one longer.
    pub fn take(l: *Lane) ?u32 {
        if (l.lead == 0) return null;
        const z = l.bank[0];
        l.lead -= 1;
        for (0..l.lead) |i| l.bank[i] = l.bank[i + 1];
        l.at += 1;
        l.expect = z;
        l.taken += 1;
        return z;
    }
};

/// A tick of a shared round.
pub fn pick(lanes: []const *const Lane, owes: []const bool, run: []bool) bool {
    var need = false;
    for (lanes, owes, run) |l, o, *r| {
        r.* = l.runs();
        need = need or (o and l.lead == 0);
    }
    return need;
}

/// Which shared rounds run as ticks.
pub const XGate = struct {
    max_n: u32 = default_max_n,

    pub const default_max_n = 4;
    pub const hard_max_n = 8;
    /// A tick stays within the rows the GPU test covers, and under the row count where a device without tensor units
    pub const max_rows = 32;

    /// `asked` streams, cut to what a tick of `passes` rows a stream may hold.
    pub fn init(asked: u32, passes: u8) XGate {
        return .{ .max_n = std.math.clamp(asked, 1, @min(hard_max_n, max_rows / @as(u32, @max(passes, 1)))) };
    }

    pub fn engages(g: XGate, n: usize) bool {
        return n >= 1 and n <= g.max_n;
    }
};

/// TF_INK_2DSD_X_AHEAD.
pub const fed = std.math.maxInt(u32);

/// Whether `job`, a tick encoded ahead for one lane, is the tick `now` asks for.
pub fn planFits(job: *const TickPlan, now: *const TickPlan, draft: ?u32) bool {
    if (job.n != now.n or job.n_moves != now.n_moves) return false;
    for (job.moves[0..job.n_moves], now.moves[0..now.n_moves]) |a, b| if (a.from != b.from or a.to != b.to) return false;
    for (job.rows[0..job.n], now.rows[0..now.n]) |a, b| {
        if (a.pos != b.pos or a.pass != b.pass or a.enter != b.enter or a.exit != b.exit) return false;
        if (!b.enter) continue;
        if (a.token == fed) {
            if (draft == null or draft.? != b.token) return false;
        } else if (a.token != b.token) return false;
    }
    return true;
}

/// The tick after the one that is running, as it is if every draft of the running tick holds.
pub const Next = struct {
    /// The lanes that run it, and each one's plan.
    run: [XGate.hard_max_n]bool,
    plans: [XGate.hard_max_n]TickPlan,
    /// Tokens each stream takes between the two ticks: its length is that much more.
    takes: [XGate.hard_max_n]u8,
};

/// TF_INK_2DSD_X_AHEAD.
pub fn foresee(lanes: []const *const Lane, plans: []const TickPlan, ran: []const bool, owes: []const bool, next: *Next) bool {
    const n = lanes.len;
    std.debug.assert(n <= XGate.hard_max_n and plans.len == n and ran.len == n and owes.len == n);
    var sim: [XGate.hard_max_n]Lane = undefined;
    var ptrs: [XGate.hard_max_n]*const Lane = undefined;
    var owe: [XGate.hard_max_n]bool = undefined;
    for (0..n) |i| {
        sim[i] = lanes[i].*;
        ptrs[i] = &sim[i];
        owe[i] = owes[i];
        next.takes[i] = 0;
        if (!ran[i]) continue;
        var readouts: Readouts = undefined;
        const s = &sim[i].sched;
        for (plans[i].rows[0..plans[i].n], 0..) |r, row| switch (r.exit) {
            .none => {},
            .r1 => readouts[row] = fed,
            .final => {
                if (s.n < 2) return false;
                readouts[row] = s.nodes[1].token;
            },
        };
        switch (sim[i].land(&readouts)) {
            .running, .accepted => {},
            .bonus => return false,
        }
    }
    // the rest of this round, then rounds of the same streams, until a tick is needed
    var rounds: usize = 0;
    while (true) {
        for (0..n) |i| if (owe[i] and sim[i].take() != null) {
            next.takes[i] += 1;
            owe[i] = false;
        };
        if (pick(ptrs[0..n], owe[0..n], next.run[0..n])) break;
        rounds += 1;
        if (rounds > max_lead) return false;
        for (0..n) |i| {
            // a stream that is out of tokens and out of rows has ended its request
            if (!sim[i].alive) return false;
            owe[i] = true;
        }
    }
    var any = false;
    for (0..n) |i| if (next.run[i]) {
        sim[i].plan(&next.plans[i]);
        any = true;
    };
    return any;
}
