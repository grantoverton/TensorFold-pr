//! ModelOpt NVFP4 (e2m1 codes, block-16 e4m3 scales, f32 weight_scale_2) detection and strip decode for DFlash2.
const std = @import("std");
const bf16_round = @import("bf16_round");
const core = @import("core");
const nvfp4 = core.quant.nvfp4;
const st = core.safetensors;
const fp8d = @import("fp8_dense.zig");
const plan = @import("dflash2_plan.zig");

/// Inputs one e4m3 local scale covers in ModelOpt NVFP4.
pub const group = nvfp4.group;

/// Exact f64 values of the 16 e2m1 4-bit codes matching core/quant/nvfp4.e2m1.
pub const e2m1_f64 = [16]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

/// Validates a ModelOpt NVFP4 global scale scalar (F32 shape [] or [1], positive finite) and returns its value.
pub fn validateGlobalScalar(dtype: st.DType, shape: []const usize, bytes: []const u8) error{UnexpectedTensor}!f32 {
    if (dtype != .f32 or bytes.len != 4) return error.UnexpectedTensor;
    if (!(shape.len == 0 or (shape.len == 1 and shape[0] == 1))) return error.UnexpectedTensor;
    const g = std.mem.bytesToValue(f32, bytes[0..4]);
    if (!std.math.isFinite(g) or g <= 0) return error.UnexpectedTensor;
    return g;
}

/// Validates NVFP4 weight [n, k/2] U8, scale [n, k/16] F8_E4M3, and global F32 scalar against logical [n, k].
pub fn validateMeta(
    weight_dtype: st.DType,
    weight_shape: []const usize,
    weight_bytes: usize,
    scale_dtype: st.DType,
    scale_shape: []const usize,
    scale_bytes: usize,
    global_dtype: st.DType,
    global_shape: []const usize,
    global_bytes: []const u8,
    n: usize,
    k: usize,
) error{UnexpectedTensor}!f32 {
    if (n == 0 or k == 0 or k % group != 0) return error.UnexpectedTensor;
    if (weight_dtype != .u8 or weight_shape.len != 2 or weight_shape[0] != n or weight_shape[1] != k / 2)
        return error.UnexpectedTensor;
    if (weight_bytes != n * (k / 2)) return error.UnexpectedTensor;
    if (scale_dtype != .f8_e4m3 or scale_shape.len != 2 or scale_shape[0] != n or scale_shape[1] != k / group)
        return error.UnexpectedTensor;
    if (scale_bytes != n * (k / group)) return error.UnexpectedTensor;
    return validateGlobalScalar(global_dtype, global_shape, global_bytes);
}

/// Decodes `row_count` contiguous NVFP4 rows into BF16 using exact core/quant/nvfp4.zig e2m1 * e4m3 * global math.
pub fn decodeStripBf16(
    src_u8: []const u8,
    scale_e4m3: []const u8,
    row_count: usize,
    k: usize,
    global: f32,
    dst_bf16: []u16,
) void {
    std.debug.assert(k > 0 and k % group == 0);
    const row_bytes = k / 2;
    const ng = k / group;
    std.debug.assert(src_u8.len == row_count * row_bytes);
    std.debug.assert(scale_e4m3.len == row_count * ng);
    std.debug.assert(dst_bf16.len == row_count * k);
    const g_f64: f64 = @floatCast(global);
    for (0..row_count) |r| {
        const codes = src_u8[r * row_bytes ..][0..row_bytes];
        const scales = scale_e4m3[r * ng ..][0..ng];
        const out = dst_bf16[r * k ..][0..k];
        for (0..ng) |g| {
            const sc_f64: f64 = @floatCast(fp8d.e4m3_f32[scales[g]]);
            const cbase = g * 8;
            const obase = g * group;
            for (0..8) |bi| {
                const byte = codes[cbase + bi];
                const v0: f32 = @floatCast((e2m1_f64[byte & 0xF] * sc_f64) * g_f64);
                const v1: f32 = @floatCast((e2m1_f64[byte >> 4] * sc_f64) * g_f64);
                out[obase + bi * 2] = bf16_round.bits(v0);
                out[obase + bi * 2 + 1] = bf16_round.bits(v1);
            }
        }
    }
}

/// Quantizes `live` (<= 32) BF16 rows into 4-bit g64 tile order [ng][32][8] words and interleaved [ng][n_pad][2] sb.
pub fn packTile4Rows(
    live_rows: []const u16,
    live: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: []u16,
    tile_words: []u32,
    tile_scales: []u16,
    tile_biases: []u16,
    out_tiled: []u32,
    out_sb: []u16,
) void {
    const ng = k / plan.q8_group;
    const wp = plan.q8_group / 8;
    const row_words = k / 8;
    const n0 = tile * 32;
    const tile_in: []const u16 = if (live == 32) live_rows[0 .. 32 * k] else blk: {
        @memcpy(tile_src[0 .. live * k], live_rows[0 .. live * k]);
        @memset(tile_src[live * k .. 32 * k], 0);
        break :blk tile_src[0 .. 32 * k];
    };
    plan.quantize4(tile_in, 32, k, tile_words, tile_scales, tile_biases);
    for (0..ng) |g| for (0..32) |col| {
        @memcpy(out_tiled[(g * 32 + col) * wp ..][0..wp], tile_words[col * row_words + g * wp ..][0..wp]);
        const sb = (g * n_pad + n0 + col) * 2;
        out_sb[sb] = tile_scales[col * ng + g];
        out_sb[sb + 1] = tile_biases[col * ng + g];
    };
}

/// Whether `name` is one of the 37 div128 DFlash2 linear weights quantized in ModelOpt NVFP4 checkpoints.
pub fn isDFlash2QuantLinearName(name: []const u8) bool {
    if (std.mem.eql(u8, name, "fc.weight") or std.mem.eql(u8, name, "candidate_selector.hidden_projection.weight"))
        return true;
    if (!std.mem.startsWith(u8, name, "layers.")) return false;
    inline for (.{
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    }) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) return true;
    }
    return false;
}

/// Whether `name` is the paired `weight_scale` tensor of a DFlash2 linear projection.
pub fn isDFlash2Nvfp4ScaleName(name: []const u8) bool {
    const tail = ".weight_scale";
    if (!std.mem.endsWith(u8, name, tail)) return false;
    var buf: [256]u8 = undefined;
    const wname = std.fmt.bufPrint(&buf, "{s}.weight", .{name[0 .. name.len - tail.len]}) catch return false;
    return fp8d.isDFlash2LinearName(wname);
}

/// Checkpoint.addFileSplit predicate deferring NVFP4 linear codes and block scales so neither stays resident in Metal.
pub fn deferDFlash2Nvfp4(name: []const u8, rank: usize) bool {
    return rank == 2 and (isDFlash2QuantLinearName(name) or isDFlash2Nvfp4ScaleName(name));
}

pub const DFlash2Nvfp4Header = struct {
    nvfp4_count: usize = 0,
    bf16_linear_count: usize = 0,
    any_nvfp4: bool = false,
    all_quant_linears_nvfp4: bool = false,
};

fn isScalarF32Entry(entry: st.Entry) bool {
    return entry.dtype == .f32 and (entry.rank == 0 or (entry.rank == 1 and entry.shape[0] == 1)) and (entry.end - entry.begin) == 4;
}

/// Inspects a DFlash2 safetensors header to auto-detect and validate ModelOpt NVFP4 linear triplets.
pub fn detectDFlash2Nvfp4Header(gpa: std.mem.Allocator, path: [:0]const u8) !DFlash2Nvfp4Header {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const entries = try fp8d.parseHeaderFd(arena.allocator(), path, null);
    var nvfp4_count: usize = 0;
    var bf16_count: usize = 0;
    var sbuf: [256]u8 = undefined;
    var gbuf: [256]u8 = undefined;
    var it = entries.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        if (!fp8d.isDFlash2LinearName(key)) continue;
        const e = entry.value_ptr.*;
        if (e.dtype == .u8) {
            if (!std.mem.endsWith(u8, key, ".weight") or e.rank != 2) return error.UnexpectedDFlash2Tensor;
            const n = e.shape[0];
            const k = e.shape[1] * 2;
            if (n == 0 or k == 0 or k % group != 0 or (e.end - e.begin) != n * (k / 2))
                return error.UnexpectedDFlash2Tensor;
            const prefix = key[0 .. key.len - ".weight".len];
            const sname = std.fmt.bufPrint(&sbuf, "{s}.weight_scale", .{prefix}) catch return error.UnexpectedDFlash2Tensor;
            const gname = std.fmt.bufPrint(&gbuf, "{s}.weight_scale_2", .{prefix}) catch return error.UnexpectedDFlash2Tensor;
            const se = entries.get(sname) orelse return error.UnexpectedDFlash2Tensor;
            const ge = entries.get(gname) orelse return error.UnexpectedDFlash2Tensor;
            if (se.dtype != .f8_e4m3 or se.rank != 2 or se.shape[0] != n or se.shape[1] != k / group)
                return error.UnexpectedDFlash2Tensor;
            if ((se.end - se.begin) != n * (k / group) or !isScalarF32Entry(ge))
                return error.UnexpectedDFlash2Tensor;
            nvfp4_count += 1;
        } else if (isDFlash2QuantLinearName(key) and e.dtype == .bf16) {
            bf16_count += 1;
        }
    }
    return .{
        .nvfp4_count = nvfp4_count,
        .bf16_linear_count = bf16_count,
        .any_nvfp4 = nvfp4_count > 0,
        .all_quant_linears_nvfp4 = nvfp4_count > 0 and bf16_count == 0,
    };
}

/// Selects DFlash2 linear bit width (4, 8, or null BF16); NVFP4 drafters default to 4-bit unless Q4=0 or Q8=1.
pub fn selectDFlash2Bits(is_nvfp4: bool, q4_env: ?u32, q8_env: ?u32) ?u8 {
    if (q4_env) |v| if (v != 0) return 4;
    if (q8_env) |v| if (v != 0) return 8;
    if (is_nvfp4) {
        if (q4_env) |v| if (v == 0) return null;
        return 4;
    }
    return null;
}
