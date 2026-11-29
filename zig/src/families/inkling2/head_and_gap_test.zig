//! CPU-only tests for Q8 unembed fast plan, post-verify CB merge dispatch, residency limit, and env flags.
const std = @import("std");
const env = @import("sys").environment;
const lanes = @import("lanes");
const sources = @import("inkling2_exl3_metal");
const residency = @import("metal_exl3/residency.zig");

test "head and gap: new TF_INK env flags default false and reject invalid values" {
    inline for (.{
        "TF_INK_DF2_MERGE_POST_CB",
        "TF_INK_RESIDENCY_SET",
        "TF_INK_UNRETAINED_CB",
    }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try std.testing.expectEqual(false, try env.value(bool, name, raw, false));
        try std.testing.expectEqual(false, try env.value(bool, name, "0", false));
        try std.testing.expectEqual(true, try env.value(bool, name, "1", false));
        try std.testing.expectError(error.InvalidEnvironment, env.value(bool, name, "2", false));
        try std.testing.expectError(error.InvalidEnvironment, env.value(bool, name, "yes", false));
    }
}

test "dflash2 merge post cb: Drafter.absorbAndHold dispatches merged hook, falls back and propagates errors" {
    const Fake = struct {
        absorbs: u32 = 0,
        holds: u32 = 0,
        merged: u32 = 0,
        last_absorbs: usize = 0,
        last_holds: usize = 0,
        fail_merged: bool = false,

        fn taps(_: *anyopaque) []const u32 {
            return &.{ 5, 23, 41, 48 };
        }
        fn facts(_: *anyopaque) lanes.drafter.Facts {
            return .{ .depth = 7, .step_ms = 1.0 };
        }
        fn open(_: *anyopaque, _: *lanes.Stream) anyerror!void {}
        fn absorb(ptr: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.absorbs += 1;
            self.last_absorbs = items.len;
        }
        fn hold(ptr: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.holds += 1;
            self.last_holds = items.len;
        }
        fn absorbAndHold(ptr: *anyopaque, ab: []const lanes.drafter.Absorb, ho: []const lanes.drafter.Hold) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.merged += 1;
            self.last_absorbs = ab.len;
            self.last_holds = ho.len;
            if (self.fail_merged) return error.DraftContextGap;
        }
        fn held(_: *anyopaque, _: []const *lanes.Stream, _: []const []u32) anyerror!void {}
        fn release(_: *anyopaque, _: *lanes.Stream) void {}
    };

    var dummy_stream: lanes.Stream = undefined;
    const ab_items = [_]lanes.drafter.Absorb{.{ .stream = &dummy_stream, .features = .{ .buffer = 0, .rows = 1, .row_bytes = 4 * 2304 * 2, .space = .device, .dtype = .bf16 }, .start = 0, .follow = &.{1} }};
    const ho_items = [_]lanes.drafter.Hold{.{ .stream = &dummy_stream, .pending = 1, .position = 1, .depth = 7 }};

    // Merged vtable calls absorb_and_hold once, never separate absorb or hold.
    var f1: Fake = .{};
    const vt_merged: lanes.drafter.Drafter.VTable = .{
        .taps = Fake.taps,
        .facts = Fake.facts,
        .open = Fake.open,
        .absorb = Fake.absorb,
        .hold = Fake.hold,
        .absorb_and_hold = Fake.absorbAndHold,
        .held = Fake.held,
        .release = Fake.release,
    };
    const d1: lanes.drafter.Drafter = .{ .ptr = &f1, .vtable = &vt_merged };
    try d1.absorbAndHold(&ab_items, &ho_items);
    try std.testing.expectEqual(@as(u32, 1), f1.merged);
    try std.testing.expectEqual(@as(u32, 0), f1.absorbs);
    try std.testing.expectEqual(@as(u32, 0), f1.holds);
    try std.testing.expectEqual(@as(usize, 1), f1.last_absorbs);
    try std.testing.expectEqual(@as(usize, 1), f1.last_holds);

    // Error propagation stops without calling separate hooks.
    f1.fail_merged = true;
    try std.testing.expectError(error.DraftContextGap, d1.absorbAndHold(&ab_items, &ho_items));
    try std.testing.expectEqual(@as(u32, 0), f1.absorbs);
    try std.testing.expectEqual(@as(u32, 0), f1.holds);

    // Unmerged vtable falls back to separate absorb and hold, skipping empty slices.
    var f2: Fake = .{};
    const vt_plain: lanes.drafter.Drafter.VTable = .{
        .taps = Fake.taps,
        .facts = Fake.facts,
        .open = Fake.open,
        .absorb = Fake.absorb,
        .hold = Fake.hold,
        .held = Fake.held,
        .release = Fake.release,
    };
    const d2: lanes.drafter.Drafter = .{ .ptr = &f2, .vtable = &vt_plain };
    try d2.absorbAndHold(&ab_items, &ho_items);
    try std.testing.expectEqual(@as(u32, 0), f2.merged);
    try std.testing.expectEqual(@as(u32, 1), f2.absorbs);
    try std.testing.expectEqual(@as(u32, 1), f2.holds);
    try d2.absorbAndHold(&.{}, &ho_items);
    try std.testing.expectEqual(@as(u32, 1), f2.absorbs);
    try std.testing.expectEqual(@as(u32, 2), f2.holds);
}

test "residency: INKLING2_LOAD_LIMIT_GB parser handles unset, valid GB and rejects invalid text" {
    try std.testing.expectEqual(@as(?u64, null), try residency.parseLoadLimit(null));
    try std.testing.expectEqual(@as(?u64, null), try residency.parseLoadLimit(""));
    try std.testing.expectEqual(@as(?u64, null), try residency.parseLoadLimit("  \t "));
    try std.testing.expectEqual(@as(?u64, 128_000_000_000), try residency.parseLoadLimit("128"));
    try std.testing.expectEqual(@as(?u64, 214_500_000_000), try residency.parseLoadLimit(" 214.5 "));
    try std.testing.expectError(error.BadLoadLimit, residency.parseLoadLimit("0"));
    try std.testing.expectError(error.BadLoadLimit, residency.parseLoadLimit("-4"));
    try std.testing.expectError(error.BadLoadLimit, residency.parseLoadLimit("nan"));
    try std.testing.expectError(error.BadLoadLimit, residency.parseLoadLimit("inf"));
    try std.testing.expectError(error.BadLoadLimit, residency.parseLoadLimit("bad"));
}
