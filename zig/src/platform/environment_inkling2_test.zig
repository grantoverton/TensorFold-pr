//! Startup refusals carry names, values and accepted forms; valid settings preserve defaults and clamps.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const a = t.allocator;
const all: e.Flags = .{ .cuda = true, .metal = true, .xpu = true, .slide = true, .hooks = true, .dsv41 = true, .gemma4 = true, .drama3 = true, .glm = true, .flashnext = true, .nemotron = true, .minimax_m3 = true, .chat = true, .hub = true };
const Env = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(v: Env, name: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, v.name)) return v.raw;
        if (std.mem.eql(u8, name, "TF_CUDA_CARVEOUT")) return "1";
        return null;
    }
};

test "environment: every strict reader refuses bad text before opening a model, naming value and accepted forms" {
    for (e.rules) |r| {
        try t.expectEqual(@as(?u64, null), try e.parse(r.name, null));
        const bad: []const []const u8 = if (r.kind == .path) &.{ "key\nfile", "key\x1b[2Kfile", "\x7f" } else if (r.kind == .names) &.{ "a,b,c", ",", "1\nwrong" } else if (e.isReal(r.kind)) &.{ "typo", "nan", "-inf", "1\nwrong" } else &.{ "typo", "-1", "18446744073709551616", "1\nwrong" };
        for (bad) |raw| {
            try t.expectError(error.InvalidEnvironment, e.parse(r.name, raw));
            const why = (try e.refusal(a, Env{ .name = r.name, .raw = raw }, all)).?;
            defer a.free(why);
            try t.expect(std.mem.indexOf(u8, why, r.name) != null);
            try t.expect(std.mem.indexOf(u8, why, r.forms) != null);
            if (for (raw) |ch| {
                if (ch < 0x20 or ch == 0x7f) break false;
            } else true) try t.expect(std.mem.indexOf(u8, why, raw) != null);
            for (why) |byte| try t.expect(byte >= 0x20 and byte <= 0x7e);
        }
        const untouched = try e.refusal(a, Env{ .name = r.name, .raw = null }, all);
        try t.expect(untouched == null);
    }
}

test "environment: LFM2's page switch is exact 0 or 1, refused by name, and unset keeps pages on" {
    const name = "TENSORFOLD_LFM2_KV_PAGES";
    for ([_][]const u8{ "off", "false", "no", "on", "2", " 0" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, true));
        const why = (try e.refusal(a, Env{ .name = name, .raw = raw }, .{ .cuda = true })).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    try t.expect(try e.value(bool, name, null, true));
    try t.expect(try e.value(bool, name, "1", true));
    try t.expect(!try e.value(bool, name, "0", true));
}

test "environment: Qwen host GiB cap is strict, bounded and blank as unset" {
    const name = "TF_QWEN_KV_HOST_GIB";
    for ([_]?[]const u8{ null, "", " \t\r\n" }) |raw| try t.expectEqual(@as(u64, 0), try e.value(u64, name, raw, 0));
    try t.expectEqual(@as(u64, 8), try e.value(u64, name, "8", 0));
    try t.expectEqual(@as(u64, std.math.maxInt(u64) >> 30), try e.value(u64, name, "17179869183", 0));
    for ([_][]const u8{ "0", "-1", "bad", "1.5", "17179869184" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(u64, name, raw, 0));
}

test "environment: TF_INK_UNITS_PREFETCH is an exact 0 or 1 switch, off when unset or blank" {
    const name = "TF_INK_UNITS_PREFETCH";
    for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(false, try e.value(bool, name, raw, false));
    try t.expectEqual(true, try e.value(bool, name, "1", false));
    try t.expectEqual(false, try e.value(bool, name, "0", false));
    for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
}

test "environment: TF_INK_GPU_SAMPLE is an exact 0 or 1 switch, off when unset or blank" {
    const name = "TF_INK_GPU_SAMPLE";
    for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(false, try e.value(bool, name, raw, false));
    try t.expectEqual(true, try e.value(bool, name, "1", false));
    try t.expectEqual(false, try e.value(bool, name, "0", false));
    for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
}

test "environment: DFlash2 batch attend, fast topk, Q8 and Q4 switches default off and accept 0 or 1" {
    inline for (.{ "TF_INK_DF2_BATCH_ATTEND", "TF_INK_DF2_FAST_TOPK", "TF_INK_DF2_Q8", "TF_INK_DF2_Q8_HEAD", "TF_INK_DF2_Q4", "TF_INK_DF2_Q4_HEAD" }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(@as(u32, 0), try e.value(u32, name, raw, 0));
        try t.expectEqual(@as(u32, 1), try e.value(u32, name, "1", 0));
        try t.expectEqual(@as(u32, 0), try e.value(u32, name, "0", 0));
        for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(u32, name, raw, 0));
    }
}

test "environment: Inkling 2 wide prefill switches default off" {
    inline for (.{ "TF_INK_EXL3_PREFILL_ONCE", "TF_INK_PREFILL_CHUNK_1024", "TF_INK_PREFILL_CHUNK_2048", "TF_INK_PREFILL_NO_CUTS" }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(@as(u32, 0), try e.value(u32, name, raw, 0));
        try t.expectEqual(@as(u32, 1), try e.value(u32, name, "1", 0));
        try t.expectEqual(@as(u32, 0), try e.value(u32, name, "0", 0));
        for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(u32, name, raw, 0));
    }
}

test "environment: Inkling 2 EXL3 v2, M5U prefill, small-kernel and attention prep fuse switches default off and accept 0 or 1" {
    inline for (.{ "TF_INK_UNITS_V2", "TF_INK_EXL3_SHIFT32", "TF_INK_EXL3_PREFILL_V2", "TF_INK_EXL3_PREFILL_W3", "TF_INK_EXL3_ROT_ROW", "TF_INK_EXL3_FUSE_SWIGLU_ROT", "TF_INK_FUSE_REL_PREP", "TF_INK_FUSE_KV_CONV_PREP", "TF_INK_PREFILL_ATTN_M5U", "TF_INK_FUSE_MLP_POST", "TF_INK_FUSE_AR_NORM", "TF_INK_FUSE_GATE_NORM", "TF_INK_FUSE_ROUTER", "TF_INK_DF2_ADAPTIVE_DEPTH", "TF_INK_DF2_FUSE_OPS", "TF_INK_EXL3_EPI_FAST", "TF_INK_ATTN_GQA3", "TF_INK_FUSE_UNGATED_NORM", "TF_INK_LOOP_VEC4", "TF_INK_KV_CONV_PAIR", "TF_INK_ATTN_GQA3_DIRECT", "TF_INK_DF2_Q4_8KB", "TF_INK_EXL3_EPI_ZERO", "TF_INK_PREFILL_REL_ONFLY", "TF_INK_EXL3_PREFILL_W6", "TF_INK_PREFILL_ONE_TG", "TF_INK_STAGE_MS_PREFILL", "TF_INK_PREFILL_CONV_RES_FUSE", "TF_INK_EXL3_PREFILL_LOAD_SORT", "TF_INK_PREFILL_LOOP_W7", "TF_INK_PREFILL_ATTN_W7", "TF_INK_DF2_TREE", "TF_INK_EXL3_PREFILL_GROUP_PAR", "TF_INK_COPY_DRAFT", "TF_INK_COST_CONTROLLER", "TF_INK_PREFILL_WARM_DRAFTER", "TF_INK_UNITS_V3_GU", "TF_INK_FUSE_GATE_NORM_ROUTER", "TF_INK_EXL3_GROUP_COMPACT_1TG", "TF_INK_EXL3_COMBINE_MLP_POST", "TF_INK_ATTN_GQA3_V2", "TF_INK_EXL3_DECODE_SMALL_M", "TF_INK_ATTN_GQA3_V2_DIRECT", "TF_INK_DF2_FAST_HOLD", "TF_INK_DECODE_CB_BATCH", "TF_INK_LOOP_DECODE_W8", "TF_INK_EXL3_AUX_W9", "TF_INK_TREE_CONV_FUSE_W10", "TF_INK_GNR_GATED_W10", "TF_INK_PREP_W10", "TF_INK_UNITS_V3" }) |name| {
        for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(false, try e.value(bool, name, raw, false));
        try t.expectEqual(true, try e.value(bool, name, "1", false));
        try t.expectEqual(false, try e.value(bool, name, "0", false));
        for ([_][]const u8{ "2", "yes", "on", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
    }
}

test "environment: TF_INK_DECODE_CHUNK_MAX parses cleanly" {
    for ([_]?[]const u8{ null, "", " \t", "0" }) |raw| try t.expectEqual(@as(u32, 0), try e.value(u32, "TF_INK_DECODE_CHUNK_MAX", raw, 0));
    inline for ([_]u32{ 64, 128, 256, 512, 16384 }) |v| try t.expectEqual(v, try e.value(u32, "TF_INK_DECODE_CHUNK_MAX", std.fmt.comptimePrint("{d}", .{v}), 0));
    for ([_][]const u8{ "1", "32", "63", "16385", "-1", "yes" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(u32, "TF_INK_DECODE_CHUNK_MAX", raw, 0));
}

test "environment: TF_INK_DF2_TREE budget, slope and shared controls parse cleanly" {
    for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(@as(u32, 8), try e.value(u32, "TF_INK_DF2_TREE_BUDGET", raw, 8));
    inline for ([_]u32{ 2, 6, 8, 12, 16 }) |v| try t.expectEqual(v, try e.value(u32, "TF_INK_DF2_TREE_BUDGET", std.fmt.comptimePrint("{d}", .{v}), 8));
    for ([_][]const u8{ "0", "1", "17", "-1", "yes" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(u32, "TF_INK_DF2_TREE_BUDGET", raw, 8));
    try t.expectApproxEqAbs(@as(f64, 0.85), try e.value(f64, "TF_INK_DF2_TREE_SLOPE", null, 0.85), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.25), try e.value(f64, "TF_INK_DF2_TREE_SLOPE", "1.25", 0.85), 1e-9);
    for ([_][]const u8{ "0", "-0.5", "4.5", "nan" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(f64, "TF_INK_DF2_TREE_SLOPE", raw, 0.85));
    for ([_]?[]const u8{ null, "", "0" }) |raw| try t.expectEqual(@as(u32, 0), try e.value(u32, "TF_INK_DF2_TREE_SHARED", raw, 0));
    inline for ([_]u32{ 1, 2, 6, 16 }) |v| try t.expectEqual(v, try e.value(u32, "TF_INK_DF2_TREE_SHARED", std.fmt.comptimePrint("{d}", .{v}), 0));
    for ([_][]const u8{ "17", "-1", "yes" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(u32, "TF_INK_DF2_TREE_SHARED", raw, 0));
    for ([_]?[]const u8{ null, "", " \t", "1" }) |raw| try t.expectEqual(true, try e.value(bool, "TF_INK_DF2_GUMBEL_COUPLE", raw, true));
    try t.expectEqual(false, try e.value(bool, "TF_INK_DF2_GUMBEL_COUPLE", "0", true));
    for ([_][]const u8{ "2", "yes", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(bool, "TF_INK_DF2_GUMBEL_COUPLE", raw, true));
    try t.expectApproxEqAbs(@as(f64, 0.85), try e.value(f64, "TF_INK_DF2_GUMBEL_ALPHA", null, 0.85), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.7), try e.value(f64, "TF_INK_DF2_GUMBEL_ALPHA", "0.7", 0.85), 1e-9);
    for ([_]?[]const u8{ null, "", " \t", "1" }) |raw| try t.expectEqual(true, try e.value(bool, "TF_INK_FAST_PROFILE", raw, true));
    try t.expectEqual(false, try e.value(bool, "TF_INK_FAST_PROFILE", "0", true));
    for ([_][]const u8{ "0", "-0.5", "2.5", "nan" }) |raw| try t.expectError(error.InvalidEnvironment, e.value(f64, "TF_INK_DF2_GUMBEL_ALPHA", raw, 0.85));
}
