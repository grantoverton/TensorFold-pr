//! TF_INK_2DSD_C0's ticks on the GPU against the fixed-depth forward (design contract T3 and T4).
const std = @import("std");
const mtl = @import("metal");
const twodsd = @import("../twodsd.zig");
const state = @import("state.zig");
const forward = @import("forward.zig");
const tick = @import("twodsd_tick.zig");
const Model = @import("model.zig").Model;

const capacity = 128;
const prompt_rows = 40;
const tail_rows = 2;
const V = state.vocabulary * 4;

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
        std.debug.print("2dsd gpu test: {s}\n", .{msg});
        return error.GpuFailed;
    }
    @memcpy(conv, conv_buf.slice(u8, conv.len));
    @memcpy(kv, kv_buf.slice(u8, kv.len));
}

const Where = struct { passes: u32, case: []const u8, step: usize };

fn same(what: []const u8, w: Where, a: []const u8, b: []const u8) !void {
    if (a.len != b.len) return error.TwodsdMismatch;
    const i = std.mem.indexOfDiff(u8, a, b) orelse return;
    std.debug.print("MISMATCH {s}: {d} passes, case {s}, decode row {d}: first differing byte {d} of {d} (0x{x:0>2} against 0x{x:0>2})\n", .{ what, w.passes, w.case, w.step, i, a.len, a[i], b[i] });
    return error.TwodsdMismatch;
}

/// The keys and values of positions before `len`, slot by slot and head by head.
fn sameKv(w: Where, cache: *const state.Cache, a: []const u8, b: []const u8, len: usize) !void {
    const head = state.kv_width / 8 * 2;
    for (0..cache.visits) |slot| {
        const ring: usize = cache.rings[slot];
        try std.testing.expect(len <= ring);
        for ([_]usize{ cache.key_at[slot], cache.value_at[slot] }) |base| for (0..8) |kvh| {
            const off = base + kvh * ring * head;
            const i = std.mem.indexOfDiff(u8, a[off..][0 .. len * head], b[off..][0 .. len * head]) orelse continue;
            std.debug.print("MISMATCH keys and values: {d} passes, case {s}, decode row {d}: slot {d}, head {d}, position {d}\n", .{ w.passes, w.case, w.step, slot, kvh, i / head });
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

const Case = struct {
    name: []const u8,
    /// A letter a decoded row: its early readout made right ('a'), made wrong ('x') or left alone ('r').
    drafts: []const u8,
    /// Compare the whole state after every committed token (the history move runs at once), not only at the end.
    each: bool,
    /// The last position the request may need is its last row's: the path stops growing there.
    tight: bool = false,
    /// TF_INK_2DSD_C0_AHEAD: the next tick is encoded while one runs.
    ahead: bool = false,
};

const real40 = "rrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr";

/// What a case's ticks looked like.
const Seen = struct {
    chain: []const u32,
    first: usize,
    drafts: []const u8,
    vocab: u32,
    ticks: usize = 0,
    moves: usize = 0,
    /// Ticks with a row at every pass, an entering row and both readouts.
    full: usize = 0,
    passes: u32,
    right: usize = 0,
    wrong: usize = 0,
    real_right: usize = 0,
    real: usize = 0,
    restarts: usize = 0,
    rebases: usize = 0,

    fn edit(ctx: *anyopaque, plan: *const twodsd.TickPlan, readouts: *twodsd.Readouts) void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        s.ticks += 1;
        s.moves += plan.n_moves;
        var enters: usize = 0;
        var exits: usize = 0;
        for (plan.rows[0..plan.n], 0..) |r, row| {
            enters += @intFromBool(r.enter);
            exits += @intFromBool(r.exit != .none);
            if (r.exit != .r1) continue;
            const i: usize = @intCast(r.pos - s.first);
            // a row of a path already rejected answers whatever it answers
            if (i + 1 >= s.chain.len or r.token != s.chain[i]) continue;
            const truth = s.chain[i + 1];
            switch (if (i < s.drafts.len) s.drafts[i] else 'r') {
                'a' => {
                    readouts[row] = truth;
                    s.right += 1;
                },
                'x' => {
                    if (readouts[row] == truth) readouts[row] = (truth + 1) % s.vocab;
                    s.wrong += 1;
                },
                else => {
                    s.real += 1;
                    s.real_right += @intFromBool(readouts[row] == truth);
                },
            }
        }
        if (plan.n == s.passes and enters == 1 and exits == 2) s.full += 1;
    }
};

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

fn runCase(gpa: std.mem.Allocator, m: *Model, prompt_ids: []const u32, passes: u32, c: Case, prompt: *state.Scratch, small: *state.Scratch, bufs: *Buffers) !Seen {
    const steps = c.drafts.len;
    var ref = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer ref.deinit();
    var got = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer got.deinit();
    var stream = try tick.Stream.init(m);
    defer stream.deinit();
    stream.keep_logits = true;
    stream.ahead = c.ahead;
    const chain = try gpa.alloc(u32, steps + 1 + tail_rows);
    defer gpa.free(chain);

    try forward.run(m, prompt, &ref, prompt_ids, .{});
    ref.len += prompt_rows;
    try forward.run(m, prompt, &got, prompt_ids, .{});
    got.len += prompt_rows;
    chain[0] = argmax(ref.logits.slice(f32, state.vocabulary));
    try std.testing.expectEqual(chain[0], argmax(got.logits.slice(f32, state.vocabulary)));
    {
        // the greedy chain first, on a stream of its own: a draft is set right or wrong against it
        var scout = try state.Cache.init(m.device, capacity, &m.weight_plan);
        defer scout.deinit();
        try forward.run(m, prompt, &scout, prompt_ids, .{});
        scout.len += prompt_rows;
        for (0..steps) |j| {
            try forward.run(m, small, &scout, chain[j..][0..1], .{});
            scout.len += 1;
            chain[j + 1] = argmax(scout.logits.slice(f32, state.vocabulary));
        }
    }

    var seen: Seen = .{ .chain = chain[0 .. steps + 1], .first = prompt_rows, .drafts = c.drafts, .vocab = m.config.text.unpadded_vocab, .passes = passes };
    const limit: usize = if (c.tight) prompt_rows + steps - 1 else capacity - 1;
    for (0..steps) |j| {
        const w: Where = .{ .passes = passes, .case = c.name, .step = j };
        // the fixed-depth row
        try forward.run(m, small, &ref, chain[j..][0..1], .{});
        ref.len += 1;
        try std.testing.expectEqual(chain[j + 1], argmax(ref.logits.slice(f32, state.vocabulary)));
        // the same row through the ticks
        const z = try stream.next(m, &got, chain[j], limit, .{ .ctx = &seen, .f = Seen.edit });
        try std.testing.expectEqual(chain[j + 1], z);
        try same("last-pass logits against the fixed-depth row", w, ref.logits.slice(u8, V), stream.io.logits_all.slice(u8, V));
        if (c.each) {
            try stream.flush(m);
            try bufs.compare(m, w, &ref, &got);
        }
    }
    const w_end: Where = .{ .passes = passes, .case = c.name, .step = steps };
    try stream.drop(m);
    try bufs.compare(m, w_end, &ref, &got);
    // the request is over: fixed-depth rows on both
    for (steps..steps + tail_rows) |j| {
        try forward.run(m, small, &ref, chain[j..][0..1], .{});
        ref.len += 1;
        chain[j + 1] = argmax(ref.logits.slice(f32, state.vocabulary));
        try forward.run(m, small, &got, chain[j..][0..1], .{});
        got.len += 1;
        try same("a fixed-depth row's logits after the request", .{ .passes = passes, .case = c.name, .step = j }, ref.logits.slice(u8, V), got.logits.slice(u8, V));
    }
    try bufs.compare(m, .{ .passes = passes, .case = c.name, .step = steps + tail_rows }, &ref, &got);
    try std.testing.expectEqual(@as(u64, steps), stream.stats.tokens);
    try std.testing.expectEqual(@as(u64, seen.ticks), stream.stats.ticks);
    std.debug.print("2dsd c0 (TEST-ONLY: production Mini weights with is_varloop forced) at {d} passes, case {s} ({s}{s}): {d} tokens in {d} ticks ({d} accepted, {d} restarts after a wrong draft, {d} staging moves, {d} row moves, {d} ticks with every pass, an entering row and two readouts); drafts set right {d}, set wrong {d}, left real {d} ({d} right); last-pass logits, histories and committed keys and values equal the fixed-depth stream bitwise\n", .{ passes, c.name, c.drafts, if (c.tight) ", path capped at the last row" else "", steps, stream.stats.ticks, stream.stats.accepted, stream.stats.bonus, stream.stats.rebases, seen.moves, seen.full, seen.right, seen.wrong, seen.real, seen.real_right });
    std.debug.print("    encode-ahead {s}: {d} ticks ran as encoded ahead, {d} encoded ahead were dropped\n", .{ if (c.ahead) "on" else "off", stream.stats.ahead_used, stream.stats.ahead_dropped });
    if (c.ahead and !stream.parts) {
        // every tick but the first and the one after each restart was named before the tick before it landed.
        try std.testing.expect(stream.stats.ahead_used >= 1);
        // (a compare after every token moves the histories at once, which drops the tick encoded ahead)
        if (!c.each and std.mem.indexOfNone(u8, c.drafts, "r") == null) try std.testing.expect(stream.stats.ahead_used + stream.stats.bonus + 1 >= stream.stats.ticks);
    } else try std.testing.expectEqual(@as(u64, 0), stream.stats.ahead_used + stream.stats.ahead_dropped);
    seen.rebases = @intCast(stream.stats.rebases);
    seen.restarts = @intCast(stream.stats.bonus);
    return seen;
}

test "2dsd c0 ticks: mixed-pass ticks give the fixed-depth rows' logits, histories and keys bitwise, and a wrong draft leaves the stream as the fixed-depth stream" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("2dsd gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    try std.testing.expect(m.exl3 != null);
    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be planned at five passes.
    m.config.text.loop.?.varloop = true;

    var prng = std.Random.DefaultPrng.init(0x2d5d);
    const rnd = prng.random();
    var ids: [prompt_rows]u32 = undefined;
    for (&ids) |*v| v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, state.max_visit_slots);
    defer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, state.max_visit_slots);
    defer small.deinit();

    for ([_]bool{ false, true }) |ahead| {
        {
            try m.setLoops(3);
            var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
            defer bufs.deinit(gpa);
            // every draft right: after two ramp ticks every tick is the full mixed tick, and the staged rows move
            const agree = try runCase(gpa, m, &ids, 3, .{ .name = "agree", .drafts = "aaaaaaaaaaaa", .each = false, .ahead = ahead }, &prompt, &small, &bufs);
            try std.testing.expectEqual(@as(usize, 12 + 2), agree.ticks);
            try std.testing.expectEqual(@as(usize, 12), agree.full);
            try std.testing.expect(agree.rebases >= 1);
            try std.testing.expectEqual(@as(usize, 0), agree.restarts);
            const agree_each = try runCase(gpa, m, &ids, 3, .{ .name = "agree-each", .drafts = "aaaaaaaaaaaa", .each = true, .ahead = ahead }, &prompt, &small, &bufs);
            try std.testing.expectEqual(@as(usize, 12 + 2), agree_each.ticks);
            // the path stops at the request's last row: the rows left close ranks
            const tight = try runCase(gpa, m, &ids, 3, .{ .name = "capped", .drafts = "aaaaaaaaaaaa", .each = false, .tight = true, .ahead = ahead }, &prompt, &small, &bufs);
            try std.testing.expectEqual(@as(usize, 12 + 2), tight.ticks);
            try std.testing.expect(tight.moves >= 1);
            // wrong drafts at every ramp phase.
            const mixed = "xaxxaaxaaaxaax";
            for ([_]bool{ true, false }) |each| {
                const got = try runCase(gpa, m, &ids, 3, .{ .name = if (each) "wrong-drafts-each" else "wrong-drafts", .drafts = mixed, .each = each, .ahead = ahead }, &prompt, &small, &bufs);
                try std.testing.expectEqual(@as(usize, 6), got.restarts);
                // a token a tick, two ramp ticks at the start and after each restart.
                try std.testing.expectEqual(@as(usize, 14 + 2 + 2 * 5), got.ticks);
            }
            const none = try runCase(gpa, m, &ids, 3, .{ .name = "all-wrong", .drafts = "xxxxxx", .each = true, .ahead = ahead }, &prompt, &small, &bufs);
            try std.testing.expectEqual(@as(usize, 3 * 6), none.ticks);
            _ = try runCase(gpa, m, &ids, 3, .{ .name = "real-each", .drafts = real40, .each = true, .ahead = ahead }, &prompt, &small, &bufs);
            _ = try runCase(gpa, m, &ids, 3, .{ .name = "real", .drafts = real40, .each = false, .ahead = ahead }, &prompt, &small, &bufs);
        }
        {
            try m.setLoops(5);
            var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
            defer bufs.deinit(gpa);
            const agree = try runCase(gpa, m, &ids, 5, .{ .name = "agree", .drafts = "aaaaaaaaaaaaaa", .each = false, .ahead = ahead }, &prompt, &small, &bufs);
            try std.testing.expectEqual(@as(usize, 14 + 4), agree.ticks);
            try std.testing.expectEqual(@as(usize, 14), agree.full);
            try std.testing.expect(agree.rebases >= 1);
            const got = try runCase(gpa, m, &ids, 5, .{ .name = "wrong-drafts-each", .drafts = "axaaxxaaaaax", .each = true, .ahead = ahead }, &prompt, &small, &bufs);
            try std.testing.expectEqual(@as(usize, 4), got.restarts);
            _ = try runCase(gpa, m, &ids, 5, .{ .name = "real-each", .drafts = real40, .each = true, .ahead = ahead }, &prompt, &small, &bufs);
            _ = try runCase(gpa, m, &ids, 5, .{ .name = "real", .drafts = real40, .each = false, .ahead = ahead }, &prompt, &small, &bufs);
        }
    }
}

/// Two streams and one tick driver, as the backend holds them.
const two_ops = "AAAAAA" ++ "B" ++ "AAAA" ++ "bbb" ++ "AAAA" ++ "D" ++ "aa" ++ "AAAA" ++ "BBBB" ++ "ABABAB" ++ "AAAAA" ++ "L" ++ "aaa" ++ "AAAAAA" ++ "D" ++ "AAA";

const Side = struct {
    ref: state.Cache,
    got: state.Cache,
    chain: []u32,
    at: usize = 0,
    gone: bool = false,
};

fn runTwo(gpa: std.mem.Allocator, m: *Model, prompts: [2][]const u32, passes: u32, ahead: bool, prompt: *state.Scratch, small: *state.Scratch, bufs: *Buffers) !void {
    var sides: [2]Side = undefined;
    var made: usize = 0;
    defer for (sides[0..made]) |*s| {
        s.ref.deinit();
        s.got.deinit();
        gpa.free(s.chain);
    };
    for (&sides, 0..) |*s, i| {
        var rows: usize = 0;
        for (two_ops) |op| rows += @intFromBool(op == "AB"[i] or op == "ab"[i]);
        const chain = try gpa.alloc(u32, rows + 1);
        errdefer gpa.free(chain);
        var ref = try state.Cache.init(m.device, capacity, &m.weight_plan);
        errdefer ref.deinit();
        var got = try state.Cache.init(m.device, capacity, &m.weight_plan);
        errdefer got.deinit();
        try forward.run(m, prompt, &ref, prompts[i], .{});
        ref.len += prompt_rows;
        try forward.run(m, prompt, &got, prompts[i], .{});
        got.len += prompt_rows;
        chain[0] = argmax(ref.logits.slice(f32, state.vocabulary));
        s.* = .{ .ref = ref, .got = got, .chain = chain };
        made += 1;
    }
    var stream = try tick.Stream.init(m);
    defer stream.deinit();
    stream.keep_logits = true;
    stream.ahead = ahead and !stream.parts;
    var drops_in_flight: usize = 0;
    var drops_ahead: usize = 0;
    var switches: usize = 0;
    var last: ?usize = null;
    for (two_ops, 0..) |op, step| {
        const w: Where = .{ .passes = passes, .case = if (ahead) "two streams, encode-ahead" else "two streams", .step = step };
        switch (op) {
            'A', 'B', 'a', 'b' => {
                const i: usize = if (op == 'A' or op == 'a') 0 else 1;
                const s = &sides[i];
                try std.testing.expect(!s.gone);
                const j = s.at;
                try forward.run(m, small, &s.ref, s.chain[j..][0..1], .{});
                s.ref.len += 1;
                s.chain[j + 1] = argmax(s.ref.logits.slice(f32, state.vocabulary));
                if (op == 'A' or op == 'B') {
                    if (last != null and last.? != i and stream.sched.n > 0) switches += 1;
                    const z = try stream.next(m, &s.got, s.chain[j], capacity - 1, null);
                    try std.testing.expectEqual(s.chain[j + 1], z);
                    try same("last-pass logits against the fixed-depth row", w, s.ref.logits.slice(u8, V), stream.io.logits_all.slice(u8, V));
                    last = i;
                } else {
                    drops_in_flight += @intFromBool(stream.sched.n > 1);
                    drops_ahead += @intFromBool(stream.ready != null);
                    try stream.drop(m);
                    try forward.run(m, small, &s.got, s.chain[j..][0..1], .{});
                    s.got.len += 1;
                    try same("a fixed-depth row's logits after a drop", w, s.ref.logits.slice(u8, V), s.got.logits.slice(u8, V));
                    last = null;
                }
                s.at += 1;
            },
            'D', 'L' => {
                drops_in_flight += @intFromBool(stream.sched.n > 1);
                drops_ahead += @intFromBool(stream.ready != null);
                try stream.drop(m);
                if (op == 'L') {
                    stream.forget(&sides[1].got);
                    sides[1].gone = true;
                }
                for (&sides) |*s| try bufs.compare(m, w, &s.ref, &s.got);
                last = null;
            },
            else => unreachable,
        }
    }
    try stream.drop(m);
    for (&sides) |*s| try bufs.compare(m, .{ .passes = passes, .case = "two streams, end", .step = two_ops.len }, &s.ref, &s.got);
    // the script did drop rows in flight, and a tick encoded ahead
    try std.testing.expect(drops_in_flight >= 4 and switches >= 6);
    if (stream.ahead) try std.testing.expect(drops_ahead >= 2 and stream.stats.ahead_used >= 10);
    std.debug.print("2dsd c0 two streams (TEST-ONLY: production Mini weights with is_varloop forced) at {d} passes, encode-ahead {s}: {d} ops, {d} tokens through {d} ticks, {d} switches between the streams, {d} drops with rows in flight ({d} with a tick encoded ahead; {d} ticks ran as encoded ahead, {d} were dropped); every row's last-pass logits and, after every drop, both streams' histories and committed keys and values equal their fixed-depth streams bitwise\n", .{ passes, if (stream.ahead) "on" else "off", two_ops.len, stream.stats.tokens, stream.stats.ticks, switches, drops_in_flight, drops_ahead, stream.stats.ahead_used, stream.stats.ahead_dropped });
}

test "2dsd c0 two streams: joins, leaves, drops with rows in flight and with a tick encoded ahead leave both streams as their fixed-depth streams" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("2dsd gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be planned at five passes.
    m.config.text.loop.?.varloop = true;
    var prng = std.Random.DefaultPrng.init(0x2d5d2);
    const rnd = prng.random();
    var ids: [2][prompt_rows]u32 = undefined;
    for (&ids) |*row| for (row) |*v| {
        v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);
    };
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, state.max_visit_slots);
    defer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, state.max_visit_slots);
    defer small.deinit();
    for ([_]u32{ 3, 5 }) |passes| {
        try m.setLoops(passes);
        var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
        defer bufs.deinit(gpa);
        for ([_]bool{ false, true }) |ahead| try runTwo(gpa, m, .{ &ids[0], &ids[1] }, passes, ahead, &prompt, &small, &bufs);
    }
}
