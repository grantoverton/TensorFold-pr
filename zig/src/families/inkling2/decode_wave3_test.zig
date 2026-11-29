//! Host unit and parity tests for Decode Wave 3: #123 copy drafts, #225 cost-model controller, #214 prefill warm.
const std = @import("std");
const lanes = @import("lanes");
const sys = @import("sys");
const copy_draft = @import("copy_draft.zig");
const round_controller = @import("round_controller.zig");
const prefill_warm = @import("prefill_warm.zig");

const CopyDraft = copy_draft.CopyDraft;
const Controller = round_controller.Controller;
const Cost = lanes.config.Cost;
const Stream = lanes.Stream;
const Engine = lanes.Engine;
const Config = lanes.Config;
const Fake = lanes.fake.Fake;
const FixedClock = lanes.fake.FixedClock;

const m5_ultra_costs = [_]Cost{
    .{ .width = 1, .ms = 15.0 },
    .{ .width = 2, .ms = 15.8 },
    .{ .width = 4, .ms = 17.3 },
    .{ .width = 6, .ms = 19.0 },
    .{ .width = 8, .ms = 20.7 },
    .{ .width = 12, .ms = 22.6 },
    .{ .width = 16, .ms = 24.3 },
    .{ .width = 24, .ms = 28.7 },
    .{ .width = 32, .ms = 33.0 },
    .{ .width = 48, .ms = 42.5 },
    .{ .width = 64, .ms = 52.0 },
};

const FakeConf = struct {
    map: std.AutoHashMapUnmanaged(*Stream, [7]f32) = .empty,
    len_map: std.AutoHashMapUnmanaged(*Stream, usize) = .empty,

    fn deinit(self: *FakeConf, gpa: std.mem.Allocator) void {
        self.map.deinit(gpa);
        self.len_map.deinit(gpa);
    }

    fn set(self: *FakeConf, gpa: std.mem.Allocator, s: *Stream, qs: []const f32) !void {
        var arr: [7]f32 = @splat(0.5);
        const n = @min(arr.len, qs.len);
        @memcpy(arr[0..n], qs[0..n]);
        try self.map.put(gpa, s, arr);
        try self.len_map.put(gpa, s, n);
    }

    fn reader(self: *FakeConf) round_controller.ConfReader {
        return .{ .ctx = self, .read = readFn };
    }

    fn readFn(ctx: *anyopaque, s: *Stream, out: []f32) anyerror!usize {
        const self: *FakeConf = @ptrCast(@alignCast(ctx));
        const arr = self.map.get(s) orelse return 0;
        const n = @min(out.len, self.len_map.get(s) orelse 0);
        if (n > 0) @memcpy(out[0..n], arr[0..n]);
        return n;
    }
};

test "decode wave3: new env switches default off and accept exact 0 or 1" {
    const env = sys.environment;
    inline for (.{ copy_draft.env_name, round_controller.env_name, prefill_warm.env_name }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try std.testing.expectEqual(false, try env.value(bool, name, raw, false));
        try std.testing.expectEqual(false, try env.value(bool, name, "0", false));
        try std.testing.expectEqual(true, try env.value(bool, name, "1", false));
        for ([_][]const u8{ "2", "yes", "on", "-1" }) |bad| try std.testing.expectError(error.InvalidEnvironment, env.value(bool, name, bad, false));
    }
}

test "copy draft #123: longest n-gram match, recency bias, match-scaled length and idempotence" {
    const gpa = std.testing.allocator;
    const cd = try CopyDraft.init(gpa, .{});
    defer cd.deinit();
    // Two occurrences of [10, 11, 12, 13]: older followed by [20..25], newer followed by [30..39] with 6-token match.
    const hist = [_]u32{ 1, 2, 10, 11, 12, 13, 20, 21, 22, 23, 24, 25, 8, 9, 10, 11, 12, 13, 30, 31, 32, 33, 34, 35, 36, 37, 8, 9, 10, 11, 12, 13 };
    const got1 = cd.proposeAfter(&hist, &.{}, 15);
    const got2 = cd.proposeAfter(&hist, &.{}, 15);
    try std.testing.expectEqual(@as(i64, 6), cd.last_match);
    try std.testing.expectEqualSlices(u32, &.{ 30, 31, 32, 33, 34, 35, 36 }, got1);
    try std.testing.expectEqualSlices(u32, got1, got2);
    // Short 4-token match scales conservatively to 4 tokens; long 16-token match scales up to 15.
    try std.testing.expectEqual(@as(usize, 4), CopyDraft.draftCountForMatch(4, 15));
    try std.testing.expectEqual(@as(usize, 7), CopyDraft.draftCountForMatch(6, 15));
    try std.testing.expectEqual(@as(usize, 11), CopyDraft.draftCountForMatch(10, 15));
    try std.testing.expectEqual(@as(usize, 15), CopyDraft.draftCountForMatch(18, 15));
}

test "copy draft #123: proposeAfter pending tail and exponential miss cooldown with adaptive recovery" {
    const gpa = std.testing.allocator;
    const cd = try CopyDraft.init(gpa, .{});
    defer cd.deinit();
    const hist = [_]u32{ 5, 6, 7, 8, 9, 100, 101, 102, 103, 104, 50, 5, 6, 7 };
    const got = cd.proposeAfter(&hist, &.{ 8, 9 }, 15);
    try std.testing.expectEqual(@as(i64, 5), cd.last_match);
    try std.testing.expectEqualSlices(u32, &.{ 100, 101, 102, 103, 104 }, got);
    // First 0-accept miss enters cooldown=2 and raises effective_min to 6.
    cd.observe(5, 0);
    try std.testing.expectEqual(@as(u32, 2), cd.cooldown);
    try std.testing.expectEqual(@as(usize, 6), cd.effective_min);
    // Multiple asks during cooldown remain empty without advancing cooldown.
    try std.testing.expectEqual(@as(usize, 0), cd.proposeAfter(&hist, &.{ 8, 9 }, 15).len);
    try std.testing.expectEqual(@as(usize, 0), cd.proposeAfter(&hist, &.{ 8, 9 }, 15).len);
    try std.testing.expectEqual(@as(u32, 2), cd.cooldown);
    // Two completed rounds clear cooldown; a 5-token match still waits while effective_min=6.
    cd.onRound(4, 2);
    cd.onRound(4, 2);
    try std.testing.expectEqual(@as(u32, 0), cd.cooldown);
    try std.testing.expectEqual(@as(usize, 0), cd.proposeAfter(&hist, &.{ 8, 9 }, 15).len);
    // Second consecutive miss escalates cooldown to 8; accepted >= 2 resets effective_min back to 4.
    cd.observe(6, 0);
    try std.testing.expectEqual(@as(u32, 8), cd.cooldown);
    cd.observe(6, 3);
    try std.testing.expectEqual(@as(u32, 0), cd.consec_misses);
    try std.testing.expectEqual(@as(usize, 4), cd.effective_min);
}

test "copy draft #123: bounded ring wraparound past 16384 tokens keeps recent matches" {
    const gpa = std.testing.allocator;
    const cd = try CopyDraft.init(gpa, .{});
    defer cd.deinit();
    const n = copy_draft.window_cap + 256;
    const hist = try gpa.alloc(u32, n);
    defer gpa.free(hist);
    for (hist, 0..) |*v, i| v.* = @intCast(1000 + i);
    // Repeat a 6-token code pattern near the recent end inside the ring window.
    const pat = [_]u32{ 42, 43, 44, 45, 46, 47 };
    const follow = [_]u32{ 77, 78, 79, 80, 81, 82, 83 };
    @memcpy(hist[n - 120 ..][0..pat.len], &pat);
    @memcpy(hist[n - 120 + pat.len ..][0..follow.len], &follow);
    @memcpy(hist[n - pat.len ..][0..pat.len], &pat);
    const got = cd.proposeAfter(hist, &.{}, 15);
    try std.testing.expectEqual(@as(i64, 6), cd.last_match);
    try std.testing.expectEqualSlices(u32, &follow, got);
}

test "cost controller #225: load curve interpolation, outlier-clamped EMA and confidence calibration" {
    const gpa = std.testing.allocator;
    var fc: FakeConf = .{};
    defer fc.deinit(gpa);
    const ctrl = try Controller.init(gpa, &m5_ultra_costs, 1.4, fc.reader(), .{});
    defer ctrl.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 15.0), ctrl.verifyMs(1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 18.15), ctrl.verifyMs(5), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 52.0), ctrl.verifyMs(64), 1e-6);
    // Extreme 500ms spike is outlier-clamped so verifyMs(4) shifts smoothly instead of exploding.
    const before = ctrl.verifyMs(4);
    ctrl.observeRound(1, 4, 1, 500.0);
    const after = ctrl.verifyMs(4);
    try std.testing.expect(after > before and after < before * 1.10);
    // Confidence calibration shifts overconfident bin 7 (q=0.95) downward on repeated rejections.
    var s = try Stream.init(gpa, .{ .id = "cal", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 32 });
    defer s.deinit(gpa);
    try fc.set(gpa, &s, &.{ 0.95, 0.95, 0.95 });
    const p0 = ctrl.calibrate(0.95);
    var out: [1]lanes.trim.Choice = undefined;
    for (0..12) |_| {
        try ctrl.choose(&.{.{ .stream = &s, .drafted = true, .rows = 4, .parents = null }}, true, &out);
        ctrl.commit(.{ .stream = &s, .drafted = true, .rows = 4, .parents = null, .path = &.{0}, .bonus = 9 });
    }
    try std.testing.expect(ctrl.calibrate(0.95) < p0 - 0.25);
}

test "cost controller #225: n=1 beats fixed 0.5 floor on high-conf code and moderate prose" {
    const gpa = std.testing.allocator;
    var fc: FakeConf = .{};
    defer fc.deinit(gpa);
    const ctrl = try Controller.init(gpa, &m5_ultra_costs, 1.4, fc.reader(), .{});
    defer ctrl.deinit();
    var s = try Stream.init(gpa, .{ .id = "n1", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
    defer s.deinit(gpa);
    // High-conf code: cumulative drops below 0.5 at pos 5..6, yet marginal tok/ms still beats T(R).
    try fc.set(gpa, &s, &.{ 0.95, 0.94, 0.92, 0.88, 0.82, 0.78, 0.75 });
    var out: [1]lanes.trim.Choice = undefined;
    try ctrl.choose(&.{.{ .stream = &s, .drafted = true, .rows = 8, .parents = null }}, true, &out);
    try std.testing.expect(out[0].count >= 6);
    // Moderate prose: fixed 0.5 floor would cut at 2 drafts, cost model verifies 3..5.
    try fc.set(gpa, &s, &.{ 0.78, 0.72, 0.68, 0.63, 0.55, 0.40, 0.30 });
    try ctrl.choose(&.{.{ .stream = &s, .drafted = true, .rows = 8, .parents = null }}, true, &out);
    try std.testing.expect(out[0].count >= 4);
}

test "cost controller #225: n=4 and n=8 allocate deeply to high-accept lanes and trim or park low-accept lanes" {
    const gpa = std.testing.allocator;
    var fc: FakeConf = .{};
    defer fc.deinit(gpa);
    const ctrl = try Controller.init(gpa, &m5_ultra_costs, 1.4, fc.reader(), .{});
    defer ctrl.deinit();
    var ss: [8]Stream = undefined;
    var ptrs: [8]*Stream = undefined;
    var wins: [8]lanes.trim.Window = undefined;
    for (&ss, &ptrs, &wins, 0..) |*s, *p, *w, i| {
        s.* = try Stream.init(gpa, .{ .id = "s", .prompt = &.{ 1, 2, 3 }, .max_new = 64 });
        p.* = s;
        w.* = .{ .stream = s, .drafted = true, .rows = 8, .parents = null };
        if (i < 4) {
            try fc.set(gpa, s, &.{ 0.95, 0.93, 0.91, 0.89, 0.85, 0.80, 0.75 });
        } else {
            try fc.set(gpa, s, &.{ 0.20, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10 });
        }
    }
    defer for (&ss) |*s| s.deinit(gpa);
    var out: [8]lanes.trim.Choice = undefined;
    try ctrl.choose(&wins, false, &out);
    for (0..4) |i| try std.testing.expect(out[i].count >= 5);
    for (4..8) |i| try std.testing.expect(out[i].count <= 1);
    // Budgets with copy_ahead=true skip DFlash2 (0 drafts) on copy lanes; ultra-low EMA parks at plain (0).
    for (4..8) |i| {
        for (0..12) |_| ctrl.commit(.{ .stream = ptrs[i], .drafted = true, .rows = 4, .parents = null, .path = &.{0}, .bonus = 2 });
    }
    for (0..4) |i| {
        for (0..12) |_| ctrl.commit(.{ .stream = ptrs[i], .drafted = true, .rows = 7, .parents = null, .path = &.{ 0, 1, 2, 3, 4, 5, 6 }, .bonus = 2 });
    }
    var copy_flags = [_]bool{ true, false, false, false, false, false, false, false };
    var budgets: [8]i64 = undefined;
    ctrl.chooseBudgets(&ptrs, &copy_flags, 7, 64, &budgets);
    try std.testing.expectEqual(@as(i64, 0), budgets[0]);
    try std.testing.expect(budgets[1] >= 5);
    for (4..8) |i| try std.testing.expectEqual(@as(i64, 0), budgets[i]);
    // Sum of 1 + budget never exceeds batch_rows.
    var total_rows: i64 = 0;
    for (budgets) |b| total_rows += 1 + b;
    try std.testing.expect(total_rows <= 64);
}

test "prefill warm #214: tail window gating skips pre-window chunks and warms last prompt row" {
    // 32K prompt with 4K chunks and DFlash2 window+block = 2056: only final chunk overlaps [30712, 32768).
    const prompt_len: usize = 32768;
    const win: usize = 2048;
    const blk: usize = 8;
    try std.testing.expectEqual(@as(usize, 30712), prefill_warm.tailStart(prompt_len, win, blk));
    for ([_]usize{ 4096, 8192, 12288, 16384, 20480, 24576, 28672 }) |end| {
        try std.testing.expect(!prefill_warm.chunkNeedsTaps(end, prompt_len, win, blk));
    }
    try std.testing.expect(prefill_warm.chunkNeedsTaps(32768, prompt_len, win, blk));
    // Warm takeRows includes prompt_len - 1 (including single-token prompt), legacy excludes it.
    try std.testing.expectEqual(@as(u32, 0), prefill_warm.takeRows(0, 1, 1, false));
    try std.testing.expectEqual(@as(u32, 1), prefill_warm.takeRows(0, 1, 1, true));
    try std.testing.expect(prefill_warm.reachedLastRow(0, 1, 1, true));
    try std.testing.expectEqual(@as(u32, 255), prefill_warm.takeRows(0, 256, 256, false));
    try std.testing.expectEqual(@as(u32, 256), prefill_warm.takeRows(0, 256, 256, true));
    try std.testing.expect(prefill_warm.reachedLastRow(0, 256, 256, true));
}

/// Minimal host drafter verifying #214 prefill warm, #123 copy hold skipping, and #225 exact greedy parity.
const MockDrafter = struct {
    gpa: std.mem.Allocator,
    warm_last: bool,
    holds: u32 = 0,
    absorbs: u32 = 0,
    post_prefill_absorbs: u32 = 0,
    ends: std.AutoHashMapUnmanaged(*Stream, u64) = .empty,
    held_tok: std.AutoHashMapUnmanaged(*Stream, [7]u32) = .empty,
    held_conf: std.AutoHashMapUnmanaged(*Stream, [7]f32) = .empty,
    held_len: std.AutoHashMapUnmanaged(*Stream, usize) = .empty,

    fn deinit(self: *MockDrafter) void {
        self.ends.deinit(self.gpa);
        self.held_tok.deinit(self.gpa);
        self.held_conf.deinit(self.gpa);
        self.held_len.deinit(self.gpa);
    }

    fn drafter(self: *MockDrafter) lanes.drafter.Drafter {
        return .{ .ptr = self, .vtable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn } };
    }

    fn confReader(self: *MockDrafter) round_controller.ConfReader {
        return .{ .ctx = self, .read = readConfFn };
    }

    fn readConfFn(ctx: *anyopaque, s: *Stream, out: []f32) anyerror!usize {
        const self: *MockDrafter = @ptrCast(@alignCast(ctx));
        const arr = self.held_conf.get(s) orelse return 0;
        const n = @min(out.len, self.held_len.get(s) orelse 0);
        if (n > 0) @memcpy(out[0..n], arr[0..n]);
        return n;
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        const t = [_]u32{ 5, 23, 41, 48 };
        return &t;
    }

    fn factsFn(ptr: *anyopaque) lanes.drafter.Facts {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        return .{ .depth = 7, .step_ms = 0.2, .plain_guard = true, .batched = true, .chances = true, .prefill_warm_last_row = self.warm_last };
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        try self.ends.put(self.gpa, s, 0);
    }

    fn absorbFn(ptr: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        self.absorbs += 1;
        for (items) |it| {
            if (it.start == it.stream.prompt_len - 1 and it.features.rows == 1) self.post_prefill_absorbs += 1;
            try self.ends.put(self.gpa, it.stream, it.start + it.features.rows);
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        self.holds += 1;
        for (items) |it| {
            const end = self.ends.get(it.stream) orelse return error.DraftStreamUnknown;
            if (end != it.position - 1) return error.DraftContextGap;
            var toks: [7]u32 = @splat(0);
            var confs: [7]f32 = @splat(0.5);
            const n = @min(@as(usize, it.depth), 7);
            var history: [256]u32 = undefined;
            const hlen = @min(it.tokens.len, 240);
            @memcpy(history[0..hlen], it.tokens[0..hlen]);
            for (0..n) |j| {
                const exact = lanes.fake.next(history[0 .. hlen + j], null, 0);
                // Alternate high-confidence exact drafts and occasional lower-confidence misses.
                const wrong = ((it.position + j) % 5 == 0);
                toks[j] = if (wrong) exact +% 1 else exact;
                confs[j] = if (wrong) 0.25 else 0.90;
                history[hlen + j] = toks[j];
            }
            try self.held_tok.put(self.gpa, it.stream, toks);
            try self.held_conf.put(self.gpa, it.stream, confs);
            try self.held_len.put(self.gpa, it.stream, n);
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        for (streams, out) |s, o| {
            const toks = self.held_tok.get(s) orelse return error.DraftStreamUnknown;
            @memcpy(o, toks[0..o.len]);
        }
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const self: *MockDrafter = @ptrCast(@alignCast(ptr));
        _ = self.ends.remove(s);
        _ = self.held_tok.remove(s);
        _ = self.held_conf.remove(s);
        _ = self.held_len.remove(s);
    }
};

/// Thin wrapper adding `prefill_features` streaming to `Fake` so `Drafted.take` runs like Metal prefill.
const StreamedFake = struct {
    inner: Fake,

    fn backend(self: *StreamedFake) lanes.backend.Backend {
        const base = self.inner.backend();
        const vt = struct {
            var table: lanes.backend.Backend.VTable = undefined;
            var ready = false;
            fn get(src: *const lanes.backend.Backend.VTable) *const lanes.backend.Backend.VTable {
                if (!ready) {
                    table = src.*;
                    table.prefill_features = prefillFeatures;
                    ready = true;
                }
                return &table;
            }
            fn prefillFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, sink: lanes.backend.FeatureSink) anyerror!void {
                const sf: *StreamedFake = @ptrCast(@alignCast(ptr));
                const b = sf.inner.backend();
                try b.prefill(s);
                const ids = s.prompt();
                const from: u64 = s.cached;
                if (ids.len > from) {
                    const n: u32 = @intCast(ids.len - from);
                    const f = try b.features(s, taps, from, n);
                    try sink.take(sink.ptr, s, f, from);
                }
            }
        };
        var out = base;
        out.ptr = self;
        out.vtable = vt.get(base.vtable);
        return out;
    }
};

fn runParity(gpa: std.mem.Allocator, n_streams: usize, enable_copy: bool, enable_ctrl: bool, enable_warm: bool) !struct { tokens: [8][32]u32, post_prefill_absorbs: u32, holds: u32 } {
    var sf: StreamedFake = .{ .inner = .{ .gpa = gpa } };
    defer sf.inner.deinit();
    var mock: MockDrafter = .{ .gpa = gpa, .warm_last = enable_warm };
    defer mock.deinit();
    var wrapped = try lanes.drafted.Drafted.init(gpa, sf.backend(), mock.drafter());
    defer wrapped.deinit();
    var facts = wrapped.facts(.{ .exact_width = 16, .gpu_tokens = true, .hidden_rows = true, .batch_rows = 64, .max_streams = 16, .streams_exact = true, .window_costs = m5_ultra_costs[0..7], .window_costs_lone = true, .copy_drafts = true });
    if (enable_copy) {
        facts.root_copies = true;
        facts.copy_first = true;
        facts.copy_match = copy_draft.default_min_match;
    }
    var cfg = try Config.init(gpa, facts, 16, 15);
    defer cfg.deinit(gpa);
    var clock: FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer eng.deinit();
    var ctrl: ?*Controller = null;
    if (enable_ctrl) {
        ctrl = try Controller.init(gpa, &m5_ultra_costs, 1.4, mock.confReader(), .{ .max_draft = 7 });
        eng.trim = ctrl.?.trim();
    }
    defer if (ctrl) |c| c.deinit();

    var streams: [8]Stream = undefined;
    var copiers: [8]?*CopyDraft = @splat(null);
    defer for (0..n_streams) |i| {
        eng.release(&streams[i]);
        streams[i].deinit(gpa);
        if (copiers[i]) |cd| cd.deinit();
    };
    for (0..n_streams) |i| {
        // Construct prompt with repeated n-gram patterns matching fake.next continuation.
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*t, k| t.* = @intCast(5 + ((k + i * 3) % 11));
        if (enable_copy) copiers[i] = try CopyDraft.init(gpa, .{});
        streams[i] = try Stream.init(gpa, .{ .id = "p", .prompt = &prompt, .max_new = 32, .proposer = if (copiers[i]) |cd| cd.proposer() else null });
        try eng.addStream(&streams[i]);
    }
    while (eng.activeCount() > 0) try eng.step();
    var out: [8][32]u32 = @splat(@splat(0));
    for (0..n_streams) |i| @memcpy(&out[i], streams[i].emitted()[0..32]);
    return .{ .tokens = out, .post_prefill_absorbs = mock.post_prefill_absorbs, .holds = mock.holds };
}

test "decode wave3: bit-exact greedy parity across n=1,2,4,8 with #123, #225, #214 solo and stacked" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 1, 2, 4, 8 }) |n| {
        const base = try runParity(gpa, n, false, false, false);
        try std.testing.expectEqual(@as(u32, @intCast(n)), base.post_prefill_absorbs);
        const w_copy = try runParity(gpa, n, true, false, false);
        const w_ctrl = try runParity(gpa, n, false, true, false);
        const w_warm = try runParity(gpa, n, false, false, true);
        const stacked = try runParity(gpa, n, true, true, true);
        try std.testing.expectEqual(@as(u32, 0), w_warm.post_prefill_absorbs);
        try std.testing.expectEqual(@as(u32, 0), stacked.post_prefill_absorbs);
        for (0..n) |i| {
            try std.testing.expectEqualSlices(u32, &base.tokens[i], &w_copy.tokens[i]);
            try std.testing.expectEqualSlices(u32, &base.tokens[i], &w_ctrl.tokens[i]);
            try std.testing.expectEqualSlices(u32, &base.tokens[i], &w_warm.tokens[i]);
            try std.testing.expectEqualSlices(u32, &base.tokens[i], &stacked.tokens[i]);
        }
    }
}
