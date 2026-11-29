//! TF_INK_2DSD_DF2's settings, the opener's gate and the driver's test seams and counts.
const std = @import("std");
const blocks = @import("../twodsd_blocks.zig");
const cfg = @import("../config.zig");

pub const env = "TF_INK_2DSD_DF2";

const environment = @import("sys").environment;

pub fn wanted() bool {
    return environment.read(bool, env, false) catch false;
}

/// TF_INK_2DSD_DF2_K: rows a block opens with at most, the anchor and its drafts (1 to 8; default 8).
pub const k_env = "TF_INK_2DSD_DF2_K";

pub fn kWanted() u8 {
    return @intCast(environment.read(u32, k_env, blocks.max_block) catch blocks.max_block);
}

/// A malformed setting of the switch's, which the opener refuses.
pub fn settingProblem() ?[]const u8 {
    _ = environment.read(bool, env, false) catch return "inkling2_loop: TF_INK_2DSD_DF2 takes 0 or 1";
    _ = environment.read(u32, k_env, blocks.max_block) catch return "inkling2_loop: TF_INK_2DSD_DF2_K takes 1 to 8";
    return null;
}

/// A test's hand on a tick's readouts before the scheduler sees them. Serving passes none.
pub const Edit = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, plan: *const blocks.TickPlan, readouts: *blocks.Readouts) void,
};

/// A test's drafts in place of the drafter's: `out` gets one id a draft after `anchor` at `pos`.
pub const Force = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, pos: u64, anchor: u32, out: []u32) void,
};

pub const Stats = struct {
    /// Tokens handed out, and those from the bank (no tick ran for them).
    tokens: u64 = 0,
    banked: u64 = 0,
    ticks: u64 = 0,
    restarts: u64 = 0,
    /// Staging window moves.
    shifts: u64 = 0,
    /// Blocks the drafter ran, and context rows it absorbed in ticks.
    drafts_run: u64 = 0,
    absorbed: u64 = 0,
    core_rows: u64 = 0,
    exit_rows: u64 = 0,
    gpu_ms: f64 = 0,
    encode_ms: f64 = 0,
    wall_ms: f64 = 0,
    /// The scheduler's counts after the last tick.
    review: blocks.Stats = .{},
};

pub const Fault = enum {
    none,
    /// The oldest block's core rows read and write the slot of the pass before theirs.
    pass_slot,
    /// A block in flight is gathered from the row after its own.
    gather_row,
    /// The histories are never committed from the staged rows.
    no_commit,
};

const fixed_refusal = "inkling2_loop: TF_INK_2DSD_DF2 serves a variable-loop checkpoint only; unset it for this checkpoint";
const passes_refusal = "inkling2_loop: TF_INK_2DSD_DF2 needs two or more core passes; serve --loops 2 to 5, or unset it";
const drafter_refusal = "inkling2_loop: TF_INK_2DSD_DF2 drafts with DFlash2; serve --drafter with a DFlash2 checkpoint, or unset it";
const alone_refusal = "inkling2_loop: TF_INK_2DSD_DF2 is its own decode path; unset TF_INK_2DSD_C0, TF_INK_2DSD_X and TF_INK_VL_READOUT_TRACE";

/// Why the opener refuses the switch: a bad setting, no variable-loop plan of 2+ passes, no DFlash2, another path.
pub fn openProblem(config: *const cfg.Config, dflash2_drafter: bool, others: bool) ?[]const u8 {
    return settingProblem() orelse problemIf(wanted(), config, dflash2_drafter, others);
}

/// The same rule with the switch given, for the host test.
fn problemIf(on: bool, config: *const cfg.Config, dflash2_drafter: bool, others: bool) ?[]const u8 {
    if (!on) return null;
    const lp = config.text.loop orelse return fixed_refusal;
    if (!lp.varloop) return fixed_refusal;
    if (lp.passes < 2) return passes_refusal;
    if (others) return alone_refusal;
    return if (dflash2_drafter) null else drafter_refusal;
}

test "Inkling native TF_INK_2DSD_DF2: only a variable-loop plan of 2+ passes with DFlash2 and no other 2DSD path or trace opens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: cfg.Why = .{};
    const varloop = try cfg.parse(arena.allocator(), @embedFile("../fixtures/varloop_config.json"), &why);
    const fixed = try cfg.parse(arena.allocator(), @embedFile("../fixtures/mini_config.json"), &why);
    try std.testing.expect(problemIf(false, &fixed, false, true) == null);
    try std.testing.expectEqualStrings(fixed_refusal, problemIf(true, &fixed, true, false).?);
    try std.testing.expectEqualStrings(passes_refusal, problemIf(true, &(try cfg.withLoops(varloop, 1)), true, false).?);
    for ([_]u32{ 2, 3, 4, 5 }) |loops| {
        const c = try cfg.withLoops(varloop, loops);
        try std.testing.expect(problemIf(true, &c, true, false) == null);
        try std.testing.expectEqualStrings(drafter_refusal, problemIf(true, &c, false, false).?);
        try std.testing.expectEqualStrings(alone_refusal, problemIf(true, &c, true, true).?);
    }
}

test "Inkling native TF_INK_2DSD_DF2: copy drafts off means a copy window cannot be proposed" {
    const lanes = @import("lanes");
    const a = std.testing.allocator;
    var lc = try lanes.Config.init(a, .{ .exact_width = 16, .copy_drafts = false, .lone_copies = true }, 16, 15);
    defer lc.deinit(a);
    try std.testing.expectEqual(@as(u32, 0), lc.max_copy);
}
