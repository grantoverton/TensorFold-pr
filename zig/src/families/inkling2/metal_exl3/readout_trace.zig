//! TF_INK_VL_READOUT_TRACE: a measurement of what a looped checkpoint would answer after fewer core passes.
const std = @import("std");
const mtl = @import("metal");
const layer_plan = @import("../plan.zig");
const cfg = @import("../config.zig");
const state = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;

pub const env = "TF_INK_VL_READOUT_TRACE";
/// With the trace on, 1 also keeps every readout's slice-A drafter taps (`Trace.tapsOf`); nothing reads them yet.
pub const taps_env = "TF_INK_VL_READOUT_TAPS";
pub const max_passes = cfg.varloop_max_passes;
/// One readout's tap set: the inputs of `plan.slice_tap_layers`, `hidden` BF16 each.
pub const tap_set_bytes = layer_plan.slice_tap_layers.len * state.hidden * 2;

pub fn tapsWanted() bool {
    return @import("sys").environment.read(bool, taps_env, false) catch false;
}

/// The trace file named by the switch; null when it is unset, empty or "0".
pub fn path() ?[:0]const u8 {
    const v = @import("sys").environment.rawZ(env) orelse return null;
    return if (v.len == 0 or std.mem.eql(u8, v, "0")) null else v;
}

/// One traced row as its JSONL line.
pub fn line(buf: []u8, ms: i64, stream: usize, position: u64, input: u32, readouts: []const u32, token: u32) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{{\"t_ms\":{d},\"stream\":{d},\"pos\":{d},\"in\":{d},\"passes\":{d},\"readout\":[", .{ ms, stream, position, input, readouts.len });
    for (readouts, 0..) |id, i| try w.print("{s}{d}", .{ if (i == 0) "" else ",", id });
    try w.print("],\"token\":{d}}}\n", .{token});
    return w.buffered();
}

/// Why a decode row ran without readouts.
pub const Untraced = struct {
    /// Single rows drawn by sampling or asked for logprobs.
    sampled: u64 = 0,
    /// Rows of a verify window longer than one row: the pending row and its draft rows, accepted or not.
    drafted: u64 = 0,
    /// One-row windows of a verify round: rounds shared by several streams, and lone one-row windows.
    shared: u64 = 0,

    pub fn total(u: Untraced) u64 {
        return u.sampled + u.drafted + u.shared;
    }
};

/// The line a trace file starts with at every open: a reader that sees it knows rows left untraced are on record.
pub fn headerLine(buf: []u8, ms: i64, passes: u32) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{{\"t_ms\":{d},\"trace\":\"vl_readout\",\"version\":2,\"passes\":{d}}}\n", .{ ms, passes });
    return w.buffered();
}

/// Rows that ran without readouts since the last such line, by cause.
pub fn untracedLine(buf: []u8, ms: i64, u: Untraced) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("{{\"t_ms\":{d},\"untraced\":{{\"sampled\":{d},\"drafted\":{d},\"shared\":{d}}}}}\n", .{ ms, u.sampled, u.drafted, u.shared });
    return w.buffered();
}

pub const Trace = struct {
    /// Scratch of the full plan's visits for one-row windows: the readouts never touch the engine's.
    scratch: state.Scratch,
    ids: mtl.Buffer,
    plans: [max_passes]layer_plan.Plan,
    passes: u32,
    fd: if (@import("builtin").os.tag.isDarwin()) ?std.c.fd_t else ?i32 = null,
    rows: u64 = 0,
    /// Decode rows that ran without readouts, by cause.
    untraced: Untraced = .{},
    agree: [max_passes]u64 = @splat(0),
    /// Readout r's slice-A taps at `(r - 1) * tap_set_bytes`, written when `capture` is set.
    taps: mtl.Buffer,
    capture: bool = false,

    /// Readout plans of the model's current plan. A later `Model.setLoops` needs a new Trace.
    pub fn init(m: *const Model) !Trace {
        const lp = m.config.text.loop orelse return error.Inkling2NotMini;
        if (lp.passes == 0 or lp.passes > max_passes) return error.UnsupportedInkling2Loop;
        var plans: [max_passes]layer_plan.Plan = undefined;
        for (0..lp.passes) |i| plans[i] = try layer_plan.readout(&m.weight_plan, @intCast(i + 1));
        var scratch = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, m.weight_plan.n_visits);
        errdefer scratch.deinit();
        const ids = try m.device.buffer(max_passes * 4, mtl.ResourceOptions.shared);
        errdefer ids.deinit();
        const taps = try m.device.buffer(max_passes * tap_set_bytes, mtl.ResourceOptions.shared);
        return .{ .scratch = scratch, .ids = ids, .plans = plans, .passes = lp.passes, .taps = taps };
    }

    /// The same, appending a line a traced row to `file`.
    pub fn open(m: *const Model, file: [:0]const u8) !Trace {
        if (comptime !@import("builtin").os.tag.isDarwin()) return error.Inkling2ReadoutTraceFile;
        var t = try init(m);
        errdefer t.deinit();
        const fd = std.c.open(file.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.Inkling2ReadoutTraceFile;
        t.fd = fd;
        t.capture = tapsWanted();
        var buf: [128]u8 = undefined;
        t.write(headerLine(&buf, nowMs(), t.passes) catch return error.Inkling2ReadoutTraceFile);
        return t;
    }

    fn nowMs() i64 {
        if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.REALTIME, &ts);
        return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
    }

    fn write(t: *Trace, text: []const u8) void {
        if (comptime @import("builtin").os.tag.isDarwin()) {
            if (t.fd) |fd| _ = std.c.write(fd, text.ptr, text.len);
        }
    }

    /// Readout r's tap set from the last `readout` of r with `capture` set.
    pub fn tapsOf(t: *const Trace, r: u32) []const u8 {
        return t.taps.slice(u8, max_passes * tap_set_bytes)[(r - 1) * tap_set_bytes ..][0..tap_set_bytes];
    }

    /// Count rows that ran without readouts, and append their line.
    pub fn skip(t: *Trace, u: Untraced) void {
        if (u.total() == 0) return;
        t.untraced.sampled += u.sampled;
        t.untraced.drafted += u.drafted;
        t.untraced.shared += u.shared;
        var buf: [160]u8 = undefined;
        t.write(untracedLine(&buf, nowMs(), u) catch return);
    }

    pub fn deinit(t: *Trace) void {
        if (comptime @import("builtin").os.tag.isDarwin()) {
            if (t.fd) |fd| _ = std.c.close(fd);
        }
        t.scratch.deinit();
        t.ids.deinit();
        t.taps.deinit();
        t.* = undefined;
    }

    /// Readout r for the row at `cache.len` whose token id is at `id`.
    pub fn readout(t: *Trace, m: *const Model, cache: *state.Cache, id: state.Ref, r: u32, mode: fwd.LogitMode) !u32 {
        if (r == 0 or r > t.passes or mode == .logits) return error.Inkling2ReadoutPass;
        if (cache.visits != m.weight_plan.n_visits or t.scratch.visits < m.weight_plan.n_visits) return error.Inkling2CacheShape;
        // a rollback forgets the taps a drafter may still hold for the last real row: keep them
        const held = cache.tap;
        defer cache.tap = held;
        try cache.begin(m.queue, 1);
        const out: state.Ref = .{ .buf = t.ids, .off = (r - 1) * 4 };
        const taps: ?state.Ref = if (t.capture) .{ .buf = t.taps, .off = (r - 1) * tap_set_bytes } else null;
        fwd.run(m, &t.scratch, cache, &.{0}, .{ .ids = id, .all = true, .logits_mode = mode, .argmax_out = out, .plan = &t.plans[r - 1], .slice_taps = taps }) catch |err| {
            cache.rollback(m.queue) catch {};
            return err;
        };
        try cache.rollback(m.queue);
        return t.ids.slice(u32, max_passes)[r - 1];
    }

    /// Every readout 1..R for the row at `cache.len`; the slice is valid until the next call.
    pub fn readouts(t: *Trace, m: *const Model, cache: *state.Cache, id: state.Ref) ![]const u32 {
        for (1..t.passes + 1) |r| _ = try t.readout(m, cache, id, @intCast(r), .argmax);
        return t.ids.slice(u32, max_passes)[0..t.passes];
    }

    /// Count the row whose readouts were just taken against the token its real pass chose, and append its line.
    pub fn record(t: *Trace, stream: usize, position: u64, input: u32, token: u32) void {
        const got = t.ids.slice(u32, max_passes)[0..t.passes];
        t.rows += 1;
        for (got, 0..) |id, i| t.agree[i] += @intFromBool(id == token);
        if (t.fd == null) return;
        var buf: [256]u8 = undefined;
        t.write(line(&buf, nowMs(), stream, position, input, got, token) catch return);
    }
};

test "vl readout trace line: one JSON object a row, readouts in pass order, then the real token" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"t_ms\":1795000000123,\"stream\":2,\"pos\":41,\"in\":17,\"passes\":3,\"readout\":[5,9,9],\"token\":9}\n",
        try line(&buf, 1795000000123, 2, 41, 17, &.{ 5, 9, 9 }, 9),
    );
    try std.testing.expectEqualStrings(
        "{\"t_ms\":0,\"stream\":0,\"pos\":0,\"in\":200057,\"passes\":1,\"readout\":[200057],\"token\":200057}\n",
        try line(&buf, 0, 0, 0, 200057, &.{200057}, 200057),
    );
    var small: [16]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, line(&small, 0, 0, 0, 0, &.{ 1, 2, 3 }, 3));
}

test "vl readout trace header and untraced lines: the format version, then the rows left out by cause" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "{\"t_ms\":1795000000123,\"trace\":\"vl_readout\",\"version\":2,\"passes\":3}\n",
        try headerLine(&buf, 1795000000123, 3),
    );
    try std.testing.expectEqualStrings(
        "{\"t_ms\":1795000000456,\"untraced\":{\"sampled\":1,\"drafted\":9,\"shared\":4}}\n",
        try untracedLine(&buf, 1795000000456, .{ .sampled = 1, .drafted = 9, .shared = 4 }),
    );
    try std.testing.expectEqual(@as(u64, 14), (Untraced{ .sampled = 1, .drafted = 9, .shared = 4 }).total());
}
