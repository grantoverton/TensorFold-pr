//! Host and Metal admission tests for native Inkling 2 Mini EXL3.
const std = @import("std");
const api = @import("engine_api");
const cfg = @import("../families/inkling2/config.zig");
const mtl = @import("metal");
const Model = @import("../families/inkling2/metal_exl3/model.zig").Model;
const dspark = @import("../families/inkling2/metal_exl3/dspark.zig");
const st = @import("../families/inkling2/metal_exl3/state.zig");
const twodsd_df2 = @import("../families/inkling2/metal_exl3/twodsd_df2.zig");
const native = @import("inkling2_exl3.zig");
const open = native.open;
const drafterDirectory = native.drafterDirectory;
const drafterLoopsProblem = native.drafterLoopsProblem;
const twodsdProblem = native.twodsdProblem;
const twodsdXProblem = native.twodsdXProblem;
const draftGateWidth = native.draftGateWidth;
const cacheBudget = native.cacheBudget;
const longest = native.longest;
const longestFor = native.longestFor;
const refusal = native.refusal;
const twodsd_fixed_refusal = native.twodsd_fixed_refusal;
const twodsd_passes_refusal = native.twodsd_passes_refusal;
const twodsd_drafter_refusal = native.twodsd_drafter_refusal;
const twodsd_trace_refusal = native.twodsd_trace_refusal;
const twodsd_x_refusal = native.twodsd_x_refusal;
const Host = native.Host;
const contextProblem = native.contextProblem;
const loadProblem = native.loadProblem;
const drafter_loops_refusal = native.drafter_loops_refusal;

test "Inkling native admission keeps DSpark opt-in and refuses learned modes" {
    var o: api.Open = .{ .dir = "checkpoint", .model_type = "inkling2_loop" };
    try std.testing.expect(refusal(o) == null);
    try std.testing.expect(drafterDirectory(o) == null);
    o.drafter = "checkpoint";
    try std.testing.expectEqualStrings("checkpoint", drafterDirectory(o).?);
    o.drafts = false;
    try std.testing.expect(drafterDirectory(o) == null);
    o.speed_up = "distributed";
    try std.testing.expect(refusal(o) != null);
    o.speed_up = null;
    // --loops is the checkpoint's to refuse: only its loop_config says whether the weights take a count.
    o.loops = 2;
    try std.testing.expect(refusal(o) == null);
    o.loops = null;
    o.vision = .{};
    try std.testing.expect(refusal(o) == null);
    o.vision = null;
    o.cfg_enabled = true;
    try std.testing.expect(refusal(o) != null);
    o.cfg_enabled = false;
    o.learn = "learned";
    try std.testing.expect(refusal(o) != null);
    try std.testing.expect(contextProblem(0, 10) != null);
    try std.testing.expect(contextProblem(-1, 10) != null);
    try std.testing.expect(contextProblem(11, 10) != null);
    try std.testing.expect(contextProblem(10, 10) == null);
}

test "Inkling native open publishes the exact admission refusal" {
    var problem: []const u8 = "not published";
    const o: api.Open = .{ .dir = "unused", .model_type = "inkling2_loop", .learn_conversations = true };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations", problem);
}

test "Inkling native --loops: a fixed-loop checkpoint keeps its three passes and a varloop one takes 1 to 5" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: cfg.Why = .{};
    const fixed = try cfg.parse(a, @embedFile("../families/inkling2/fixtures/mini_config.json"), &why);
    const varloop = try cfg.parse(a, @embedFile("../families/inkling2/fixtures/varloop_config.json"), &why);
    for ([_]u32{ 1, 2, 3, 4, 5 }) |loops| {
        const err = cfg.withLoops(fixed, loops);
        try std.testing.expectError(error.LoopsNeedVarloop, err);
        try std.testing.expectEqualStrings("inkling2_loop: the model has exactly three core passes; --loops cannot override them", try loadProblem(a, error.LoopsNeedVarloop));
        try std.testing.expectEqual(loops, (try cfg.withLoops(varloop, loops)).text.loop.?.passes);
    }
    try std.testing.expectEqualStrings("inkling2_loop: --loops takes 1 to 5 core passes for a varloop checkpoint", try loadProblem(a, error.BadLoops));
    try std.testing.expectEqualStrings("the native Inkling 2 Mini engine cannot load this checkpoint (FileNotFound)", try loadProblem(a, error.FileNotFound));
    // a missing checkpoint is reported as that, with or without --loops
    var problem: []const u8 = "not published";
    const lo: api.Open = .{ .dir = "unused-inkling2-checkpoint", .model_type = "inkling2_loop", .loops = 2 };
    try std.testing.expect((try open(a, std.testing.allocator, std.testing.io, lo, &problem)) == null);
    try std.testing.expectStringStartsWith(problem, "the native Inkling 2 Mini engine cannot load this checkpoint (");
}

test "Inkling native --loops: a drafter serves only the checkpoint's own pass count" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: cfg.Why = .{};
    const varloop = try cfg.parse(arena.allocator(), @embedFile("../families/inkling2/fixtures/varloop_config.json"), &why);
    const fixed = try cfg.parse(arena.allocator(), @embedFile("../families/inkling2/fixtures/mini_config.json"), &why);
    try std.testing.expect(drafterLoopsProblem(&fixed, "drafter") == null);
    try std.testing.expect(drafterLoopsProblem(&varloop, "drafter") == null);
    try std.testing.expect(drafterLoopsProblem(&(try cfg.withLoops(varloop, 3)), "drafter") == null);
    for ([_]u32{ 1, 2, 4, 5 }) |loops| {
        const c = try cfg.withLoops(varloop, loops);
        try std.testing.expectEqualStrings(drafter_loops_refusal, drafterLoopsProblem(&c, "drafter").?);
        try std.testing.expect(drafterLoopsProblem(&c, null) == null);
    }
}

test {
    _ = twodsd_df2;
}

test "Inkling native TF_INK_2DSD_X: on, it opens only with TF_INK_2DSD_C0 on; off, it refuses nothing" {
    try std.testing.expect(twodsdXProblem(false, false) == null);
    try std.testing.expect(twodsdXProblem(false, true) == null);
    try std.testing.expect(twodsdXProblem(true, true) == null);
    try std.testing.expectEqualStrings(twodsd_x_refusal, twodsdXProblem(true, false).?);
}

test "Inkling native TF_INK_2DSD_C0: on, only a variable-loop plan of two or more passes with no drafter and no readout trace opens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: cfg.Why = .{};
    const varloop = try cfg.parse(arena.allocator(), @embedFile("../families/inkling2/fixtures/varloop_config.json"), &why);
    const fixed = try cfg.parse(arena.allocator(), @embedFile("../families/inkling2/fixtures/mini_config.json"), &why);
    // off: nothing is refused, whatever the checkpoint and the other switches
    try std.testing.expect(twodsdProblem(&fixed, "drafter", false, true) == null);
    try std.testing.expect(twodsdProblem(&(try cfg.withLoops(varloop, 1)), "drafter", false, true) == null);
    try std.testing.expectEqualStrings(twodsd_fixed_refusal, twodsdProblem(&fixed, null, true, false).?);
    try std.testing.expectEqualStrings(twodsd_passes_refusal, twodsdProblem(&(try cfg.withLoops(varloop, 1)), null, true, false).?);
    for ([_]u32{ 2, 3, 4, 5 }) |loops| {
        const c = try cfg.withLoops(varloop, loops);
        try std.testing.expect(twodsdProblem(&c, null, true, false) == null);
        try std.testing.expectEqualStrings(twodsd_drafter_refusal, twodsdProblem(&c, "drafter", true, false).?);
        try std.testing.expectEqualStrings(twodsd_trace_refusal, twodsdProblem(&c, null, true, true).?);
    }
}

test "Inkling native longest context shrinks as a varloop plan adds visits and matches Mini's at three passes" {
    const budget = st.cacheBytes(4096);
    try std.testing.expectEqual(longest(budget, 1 << 20, 1, 0, 0, 0), longestFor(48, budget, 1 << 20, 1, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 4096), longestFor(48, budget, 1 << 20, 1, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 4096), longestFor(72, st.cacheBytesFor(4096, 72), 1 << 20, 1, 0, 0, 0));
    try std.testing.expect(longestFor(72, budget, 1 << 20, 1, 0, 0, 0) < 4096);
    try std.testing.expect(longestFor(24, budget, 1 << 20, 1, 0, 0, 0) > 4096);
}

test "Inkling native open releases DSpark when the later context admission refuses (TF_INKLING2_METAL_DIR, TF_INKLING2_DSPARK_DIR)" {
    const dir = @import("sys").getenv("TF_INKLING2_METAL_DIR") orelse return error.SkipZigTest;
    const drafter_dir = @import("sys").getenv("TF_INKLING2_DSPARK_DIR") orelse return error.SkipZigTest;
    var problem: []const u8 = "not published";
    var o: api.Open = .{ .dir = dir, .model_type = "inkling2_loop", .context = 0, .drafter = drafter_dir };
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: --context must be at least one token, and the selected context must fit the Metal state budget", problem);
    o.context = std.math.maxInt(i64);
    problem = "not published";
    try std.testing.expect((try open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
    try std.testing.expectEqualStrings("inkling2_loop: --context exceeds the largest window this Mac can afford beside the checkpoint and DSpark state", problem);
    // Null skips errdefer; omitting explicit deinit leaks allocations caught by std.testing.allocator.
}

test "Inkling native open unwinds DSpark when the later Host allocation fails (TF_INKLING2_METAL_DIR, TF_INKLING2_DSPARK_DIR)" {
    const Fault = struct {
        drafter_allocated: bool = false,
        host_failed: bool = false,

        fn allocator(f: *@This()) std.mem.Allocator {
            return .{ .ptr = f, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }
        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
            const f: *@This() = @ptrCast(@alignCast(ctx));
            if (f.drafter_allocated and len == @sizeOf(Host)) {
                f.host_failed = true;
                return null;
            }
            const memory = std.testing.allocator.rawAlloc(len, alignment, ra) orelse return null;
            if (len == @sizeOf(dspark.Drafter)) f.drafter_allocated = true;
            return memory;
        }
        fn resize(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) bool {
            return std.testing.allocator.rawResize(memory, alignment, len, ra);
        }
        fn remap(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) ?[*]u8 {
            return std.testing.allocator.rawRemap(memory, alignment, len, ra);
        }
        fn free(_: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
            std.testing.allocator.rawFree(memory, alignment, ra);
        }
    };
    const dir = @import("sys").getenv("TF_INKLING2_METAL_DIR") orelse return error.SkipZigTest;
    const drafter_dir = @import("sys").getenv("TF_INKLING2_DSPARK_DIR") orelse return error.SkipZigTest;
    var fault: Fault = .{};
    var problem: []const u8 = "";
    const o: api.Open = .{ .dir = dir, .model_type = "inkling2_loop", .context = 1, .lanes = 1, .drafter = drafter_dir };
    try std.testing.expectError(error.OutOfMemory, open(std.testing.allocator, fault.allocator(), std.testing.io, o, &problem));
    try std.testing.expect(fault.drafter_allocated and fault.host_failed);
    // Removing errdefer leaks DSpark and its weights in std.testing.allocator.
}

test "Inkling native draft gate width refuses anything but a stream count" {
    try std.testing.expectEqual(@as(u32, 0), try draftGateWidth(""));
    try std.testing.expectEqual(@as(u32, 0), try draftGateWidth(" 0 "));
    try std.testing.expectEqual(@as(u32, 2), try draftGateWidth("1"));
    try std.testing.expectEqual(@as(u32, 13), try draftGateWidth("12")); // drafts while at most a dozen drafted streams
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), try draftGateWidth("4294967294"));
    for ([_][]const u8{ "-1", "1.5", "x", "4294967295" }) |bad| {
        try std.testing.expectError(error.BadDraftGate, draftGateWidth(bad));
    }
}

test "Inkling native load limit clamps before integer conversion" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(8_000_000_000 - 5 * gib, try cacheBudget(16 * gib, 14 * gib, "8", 3 * gib));
    try std.testing.expectEqual(9 * gib, try cacheBudget(16 * gib, 14 * gib, "1e30", 3 * gib));
    try std.testing.expectEqual(0, try cacheBudget(4 * gib, 4 * gib, null, 3 * gib));
    for ([_][]const u8{ "0", "-1", "nan", "inf", "bad" }) |text| {
        try std.testing.expectError(error.BadLoadLimit, cacheBudget(16 * gib, 14 * gib, text, 3 * gib));
    }
}

test "Inkling native longest context accounts target, streams and shared draft scores" {
    const budget = st.cacheBytes(7) + 2 * (11 + 7 * 13) + 7 * 17;
    try std.testing.expectEqual(@as(usize, 7), longest(budget, 8, 2, 11, 13, 17));
    try std.testing.expectEqual(@as(usize, 0), longest(st.cacheBytes(1) - 1, 8, 1, 0, 0, 0));
    // A stream's bytes are within the ring's slack of its fixed bytes and a token's bytes a token, never under.
    const token = dspark.Drafter.tokenBytes();
    const fixed = dspark.Drafter.streamBytes(0) + dspark.Drafter.ring_slack * token;
    for ([_]usize{ 1, 127, 128, 129, 4096, 262144 }) |n| {
        const bound = fixed + n * token;
        try std.testing.expect(bound >= dspark.Drafter.streamBytes(n));
        try std.testing.expect(bound - dspark.Drafter.streamBytes(n) <= dspark.Drafter.ring_slack * token);
    }
    // 36 GiB of state hold the model's whole window for eight drafted streams.
    const shared = dspark.Drafter.scoreBytes(1) - dspark.Drafter.scoreBytes(0);
    try std.testing.expectEqual(@as(usize, 262144), longest(36 << 30, 262144, 8, fixed, token, shared));
}
