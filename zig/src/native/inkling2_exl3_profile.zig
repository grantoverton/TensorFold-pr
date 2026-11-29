//! Fast-profile defaults and EXL3/Varloop checkpoint dispatch detector for Inkling 2 Mini on Metal.
const std = @import("std");
const api = @import("engine_api");

fn setEnvDefault(name: [*:0]const u8, value: [*:0]const u8) void {
    if (comptime @import("builtin").os.tag != .windows) {
        const c = struct {
            extern "c" fn setenv(n: [*:0]const u8, v: [*:0]const u8, overwrite: c_int) c_int;
        };
        _ = c.setenv(name, value, 0);
    }
}

/// Portable 0-ULP exact Inkling 2 Mini Metal fast-path defaults safe across all Apple Silicon chips (M1-M6+).
pub const portable_defaults = [_][2][:0]const u8{
    .{ "TF_INK_DF2_TRIM", "1" },
    .{ "TF_INK_DF2_FROM_CLAMP", "1" },
    .{ "TF_INK_DRAFT_MAX_LANES", "12" },
    .{ "TF_INK_ROUTER_WIDE", "1" },
    .{ "TF_INK_WIDE_AR", "1" },
    .{ "TF_INK_ATTN_GQA3", "1" },
    .{ "TF_INK_ATTN_GQA3_V2", "1" },
    .{ "TF_INK_ATTN_GQA3_V2_DIRECT", "1" },
    .{ "TF_INK_FUSE_GATE_NORM_ROUTER", "1" },
    .{ "TF_INK_FUSE_UNGATED_NORM", "1" },
    .{ "TF_INK_SPLIT_CB", "4" },
    .{ "TF_INK_DF2_ONE_CB", "1" },
    .{ "TF_INK_DF2_BATCH_ATTEND", "1" },
    .{ "TF_INK_DF2_FAST_TOPK", "1" },
    .{ "TF_INK_DF2_Q4", "1" },
    .{ "TF_INK_DF2_Q4_HEAD", "1" },
    .{ "TF_INK_DF2_FAST_HOLD", "1" },
    .{ "TF_INK_DF2_TREE", "1" },
    .{ "TF_INK_DF2_TREE_BUDGET", "8" },
    .{ "TF_INK_SHARED_DRAFTS", "7" },
    .{ "TF_INK_DF2_FUSE_CB", "1" },
    .{ "TF_INK_DF2_FUSE_OPS", "1" },
    .{ "TF_INK_FUSE_REL_PREP", "1" },
    .{ "TF_INK_FUSE_KV_CONV_PREP", "1" },
    .{ "TF_INK_FUSE_MLP_POST", "1" },
    .{ "TF_INK_PREFILL_WARM_DRAFTER", "1" },
    .{ "TF_INK_PREFILL_LOOP_W7", "1" },
    .{ "TF_INK_PREFILL_CHUNK_4096", "1" },
    .{ "TF_INK_PREFILL_ONE_TG", "1" },
    .{ "TF_INK_PREFILL_CONV_FAST", "1" },
    .{ "TF_INK_PREFILL_LOOP_GEMM", "1" },
    .{ "TF_INK_DECODE_CB_BATCH", "1" },
    .{ "TF_EXL3_GU_PAR", "1" },
    .{ "TF_EXL3_ROT_HOIST", "1" },
    .{ "TF_INK_UNITS_CONST_CB", "1" },
    .{ "TF_INK_EXL3_FUSE_SWIGLU_ROT", "1" },
    .{ "TF_INK_EXL3_ROT_ROW", "1" },
    .{ "TF_INK_LOOP_DECODE_W8", "1" },
    .{ "TF_INK_EXL3_AUX_W9", "1" },
    .{ "TF_INK_TREE_CONV_FUSE_W10", "1" },
    .{ "TF_INK_GNR_GATED_W10", "1" },
    .{ "TF_INK_PREP_W10", "1" },
    .{ "TF_INK_GPU_SAMPLE", "1" },
    .{ "TF_INK_DF2_GUMBEL_COUPLE", "1" },
    .{ "TF_INK_DF2_FLOOR", "0.4" },
};

/// M5+ tensor-unit 0-ULP exact fast-path defaults applied only when `device.tensorUnits()` is true.
pub const tensor_unit_defaults = [_][2][:0]const u8{
    .{ "TF_INK_K2_FAST", "1" },
    .{ "TF_INK_K3_FAST", "1" },
    .{ "TF_INK_K4_FAST", "1" },
    .{ "TF_INK_K6_FAST", "1" },
    .{ "TF_INK_UNITS_PER_HALVES", "1" },
    .{ "TF_INK_PAR_REDUCE", "1" },
    .{ "TF_INK_UNITS_V2", "1" },
    .{ "TF_INK_UNITS_V3", "1" },
    .{ "TF_INK_EXL3_DECODE_SMALL_M", "1" },
    .{ "TF_INK_DF2_Q4_8KB", "1" },
    .{ "TF_INK_PREFILL_ATTN_M5U", "1" },
    .{ "TF_INK_PREFILL_ATTN_W4", "1" },
    .{ "TF_INK_EXL3_PREFILL_W3", "1" },
    .{ "TF_INK_EXL3_PREFILL_W6", "1" },
    .{ "TF_INK_EXL3_PREFILL_GROUP_PAR", "1" },
    .{ "TF_INK_EXL3_PREFILL_EPI_FAST", "1" },
};

/// Applies exact Inkling 2 Mini Metal fast-path defaults for any flag not explicitly set by the caller.
pub fn applyFastProfileDefaults(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, drafter_dir: ?[]const u8, tensor_units: bool) void {
    if (!(@import("sys").environment.read(bool, "TF_INK_FAST_PROFILE", true) catch true)) return;
    for (portable_defaults) |kv| setEnvDefault(kv[0].ptr, kv[1].ptr);
    if (tensor_units) {
        for (tensor_unit_defaults) |kv| setEnvDefault(kv[0].ptr, kv[1].ptr);
    }
    if (@import("sys").environment.rawText("TF_INK_DF2_VOCAB") == null) {
        const base = drafter_dir orelse model_dir;
        const cand1 = std.fmt.allocPrintSentinel(a, "{s}/df2-vocab-32k.u32", .{base}, 0) catch null;
        if (cand1) |p| {
            if (std.Io.Dir.cwd().access(io, p, .{})) |_| {
                setEnvDefault("TF_INK_DF2_VOCAB", p.ptr);
                return;
            } else |_| {}
        }
        const cand2 = std.fmt.allocPrintSentinel(a, "{s}/dflash2/df2-vocab-32k.u32", .{model_dir}, 0) catch null;
        if (cand2) |p| {
            if (std.Io.Dir.cwd().access(io, p, .{})) |_| {
                setEnvDefault("TF_INK_DF2_VOCAB", p.ptr);
            } else |_| {}
        }
    }
}

/// True when `dir` is an Inkling 2 Mini EXL3 or Block-FP8 checkpoint, or `--loops` requests Varloop.
pub fn shouldHandle(a: std.mem.Allocator, io: std.Io, dir: []const u8, o: api.Open) bool {
    if (o.loops != null) return true;
    const markers = [_][]const u8{ "exl3-layer-00.safetensors", "dense-00001.safetensors" };
    for (markers) |name| {
        const path = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(path);
        if (std.Io.Dir.cwd().statFile(io, path, .{})) |_| return true else |_| {}
    }
    const ck_path = std.fs.path.join(a, &.{ dir, "checkpoint.json" }) catch return false;
    defer a.free(ck_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, ck_path, a, .limited(1 << 20))) |bytes| {
        defer a.free(bytes);
        if (std.mem.indexOf(u8, bytes, "inkling2-mini-exl3") != null or
            std.mem.indexOf(u8, bytes, "exl3_modules") != null or
            std.mem.indexOf(u8, bytes, "block-fp8-e4m3") != null) return true;
    } else |_| {}
    return false;
}

fn hasDefault(table: []const [2][:0]const u8, name: []const u8) bool {
    for (table) |kv| if (std.mem.eql(u8, kv[0], name)) return true;
    return false;
}

test "fast profile splits exact portable Metal 3 defaults cleanly from exact M5 tensor-unit defaults" {
    try std.testing.expectEqual(@as(usize, 61), portable_defaults.len + tensor_unit_defaults.len);
    for (portable_defaults) |kv| try std.testing.expect(!hasDefault(&tensor_unit_defaults, kv[0]));
    for ([_][]const u8{
        "TF_INK_PREFILL_ATTN_M5U",
        "TF_INK_PREFILL_ATTN_W4",
        "TF_INK_EXL3_PREFILL_W3",
        "TF_INK_EXL3_PREFILL_W6",
        "TF_INK_UNITS_V3",
    }) |m5_only| {
        try std.testing.expect(!hasDefault(&portable_defaults, m5_only));
        try std.testing.expect(hasDefault(&tensor_unit_defaults, m5_only));
    }
    for ([_][]const u8{
        "TF_INK_ATTN_GQA3",
        "TF_INK_ATTN_GQA3_V2",
        "TF_INK_ATTN_GQA3_V2_DIRECT",
        "TF_INK_DF2_Q4",
        "TF_INK_DF2_Q4_HEAD",
        "TF_INK_DF2_FUSE_OPS",
        "TF_INK_DF2_FAST_HOLD",
        "TF_INK_DF2_TREE",
        "TF_INK_DF2_GUMBEL_COUPLE",
        "TF_INK_GPU_SAMPLE",
        "TF_EXL3_ROT_HOIST",
        "TF_INK_UNITS_CONST_CB",
    }) |portable| {
        try std.testing.expect(hasDefault(&portable_defaults, portable));
        try std.testing.expect(!hasDefault(&tensor_unit_defaults, portable));
    }
}
