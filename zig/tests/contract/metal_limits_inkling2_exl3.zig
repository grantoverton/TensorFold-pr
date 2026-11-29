//! Launch-to-shader resolver for Inkling 2 Mini EXL3 and native Block-FP8 Metal contract records.
const std = @import("std");
const limits = @import("contract").limits;
const src = @import("inkling2_exl3_metal");

pub const Resolved = struct { decl: limits.MetalLaunch, function: []const u8, here: []const u8, pre_m5: []const u8 };

pub fn resolve(d: limits.MetalLaunch, fun: []const u8) Resolved {
    const body = sourceFor(d.name);
    const pre_m5 = if (std.mem.startsWith(u8, d.name, "metal inkling2_exl3 prompt "))
        src.prompt_attention_pre_m5
    else
        body;
    return .{ .decl = d, .function = fun, .here = body, .pre_m5 = pre_m5 };
}

fn sourceFor(name: []const u8) []const u8 {
    if (std.mem.startsWith(u8, name, "metal inkling2 exl3_units ")) {
        if (std.mem.indexOf(u8, name, "_pre_m5_") != null) return src.experts_exl3_pre_m5;
        if (std.mem.indexOf(u8, name, "_v4_") != null) return "#define TF_INK_EXL3_DECODE_V4 1\n" ++ src.experts_exl3_units;
        if (std.mem.indexOf(u8, name, "_v3_") != null) return "#define TF_INK_UNITS_V3 1\n#define TF_INK_EXL3_DECODE_SMALL_M 1\n" ++ src.experts_exl3_units;
        return src.experts_exl3_units;
    }
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 fp8_nax ")) return src.fp8_matmul_nax;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 fp8 ")) return src.fp8_matmul;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 loop w8 ")) return src.decode_loop_w8;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 loop ")) return src.loop;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts group_w7 ")) return src.experts_exl3_group_w7;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts load_sort ")) return src.experts_exl3_load_sort;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts ")) return src.experts;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue aux_w9 ")) return src.decode_aux_w9;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue gnr_w10 ")) return src.decode_gnr_w10;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue prep_w10 ")) return src.decode_prep_w10;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue conv_res ")) return src.prefill_conv_res_fuse;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue ")) return src.glue;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 tree w10 ")) return src.decode_tree_post_w10;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 tree ")) return src.tree_ops;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dflash2 ")) return src.inkling2_dflash2;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dense ")) return src.dense_fuse;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt w7 ")) return src.prompt_attention_w7;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt m5u ")) return src.prompt_attention_m5u;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt ")) return src.prompt_attention;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention merge_w7 ")) return src.attention_merge_w7;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention gqa3 v2 ") or std.mem.startsWith(u8, name, "metal inkling2_exl3 attention tree gqa v2 ")) return src.attention_gqa3_v2_direct;
    if (std.mem.indexOf(u8, name, " direct") != null) return src.attention_gqa3_direct;
    if (std.mem.indexOf(u8, name, " tree ") != null) return src.tree_attention;
    return src.attention_gqa3;
}

pub fn tryResolve(comptime Target: type, d: limits.MetalLaunch, fun: []const u8, assemble: bool) ?Target {
    if (!std.mem.startsWith(u8, d.name, "metal inkling2_exl3 ") and !std.mem.startsWith(u8, d.name, "metal inkling2 exl3_units "))
        return null;
    if (!assemble) return @as(Target, undefined);
    const r = resolve(d, fun);
    return .{ .decl = r.decl, .function = r.function, .here = r.here, .pre_m5 = r.pre_m5 };
}
