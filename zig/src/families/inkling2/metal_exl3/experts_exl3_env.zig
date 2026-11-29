//! EXL3 expert checkpoint loaders, environment switches and Metal kernel source builders.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const exl3 = @import("../../../core/exl3_projection.zig");
const exl3_load = @import("core").exl3_load;
const stage_prof = @import("stage_prof.zig");
const config = @import("../config.zig");
const plan = @import("experts_plan.zig");
const load_sort_mod = @import("experts_exl3_load_sort.zig");
pub const decode_w4_mod = @import("experts_exl3_decode_w4.zig");
pub const cb_w7_mod = @import("experts_exl3_cb_w7.zig");
pub const small_m_mod = @import("experts_exl3_small_m.zig");
const CombineOverride = base.CombineOverride;
pub const View = exl3.View;
const base = @import("experts_exl3.zig");
const Store = base.Store;
const max_width = base.max_width;
const max_experts = base.max_experts;
const max_topk = base.max_topk;
const max_halves = base.max_halves;
const epi_fast_max_pairs = base.epi_fast_max_pairs;
const default_group_cap = base.default_group_cap;

/// One admitted projection's parts: the fp16 scales, or the packed sign words; the bias is optional.
pub const Scales = enum { f16, words };

/// A group's tensors checked against the config's K,N: trellis [K/16,N/16,8*halves] i16, scales, marker, bias.
pub fn matrix(cp: *const ck.Checkpoint, a: std.mem.Allocator, layer: usize, expert: usize, proj: []const u8, k: usize, n: usize) !exl3.Matrix {
    var buf: [192]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, "model.llm.layers.{d}.mlp.experts.{d}.{s}", .{ layer, expert, proj });
    var tb: [208]u8 = undefined;
    const trellis = try cp.get(try std.fmt.bufPrint(&tb, "{s}.trellis", .{prefix}));
    if (trellis.dtype != .i16 or trellis.rank != 3 or trellis.shape[0] * 16 != k or
        trellis.shape[1] * 16 != n or trellis.shape[2] % 8 != 0) return error.ExpertFormat;
    const halves = trellis.shape[2] / 8;
    if (halves < 2 or halves > 16) return error.ExpertFormat;
    const su = try scale(cp, prefix, "suh", "su", k);
    const sv = try scale(cp, prefix, "svh", "sv", n);
    if (su == null or sv == null or su.?.kind != sv.?.kind) return error.ExpertFormat; // one fp16, one packed: a half-written group
    var bias: ?View = null;
    var bb: [208]u8 = undefined;
    const bias_name = try std.fmt.bufPrint(&bb, "{s}.bias", .{prefix});
    if (cp.has(bias_name)) {
        const t = try cp.get(bias_name);
        if (t.dtype != .f16 or t.rank != 1 or t.shape[0] != n or t.bytes != n * 2) return error.ExpertFormat;
        bias = .{ .buffer = t.buffer, .offset = t.offset };
    }
    return .{
        .trellis = .{ .buffer = trellis.buffer, .offset = trellis.offset },
        .suh = su.?.tensor,
        .svh = sv.?.tensor,
        .bias = bias,
        .k = k,
        .n = n,
        .width = .{ .halves = @intCast(halves) },
        .codebook = try codebook(cp, a, prefix),
        .suh_format = if (su.?.kind == .f16) .f16 else .packed_signs,
        .svh_format = if (sv.?.kind == .f16) .f16 else .packed_signs,
    };
}

pub const Part = struct { tensor: View, kind: Scales };

/// The fp16 scale name, or the packed sign words; a missing pair is refused.
pub fn scale(cp: *const ck.Checkpoint, prefix: []const u8, f16_name: []const u8, words_name: []const u8, len: usize) !?Part {
    var buf: [224]u8 = undefined;
    const full = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, f16_name });
    if (!cp.has(full)) {
        const words = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, words_name });
        if (!cp.has(words)) return null;
        const t = try cp.get(words);
        if (t.dtype != .i16 or t.rank != 1 or t.shape[0] != len / 16 or t.bytes != len / 8) return error.ExpertFormat;
        return .{ .tensor = .{ .buffer = t.buffer, .offset = t.offset }, .kind = .words };
    }
    const t = try cp.get(full);
    if (t.dtype != .f16 or t.rank != 1 or t.shape[0] != len or t.bytes != len * 2) return error.ExpertFormat;
    return .{ .tensor = .{ .buffer = t.buffer, .offset = t.offset }, .kind = .f16 };
}

/// format.py's markers: a scalar int32 per codebook; absent both, the inst3 default applies.
pub fn codebook(cp: *const ck.Checkpoint, a: std.mem.Allocator, prefix: []const u8) !exl3.format.Codebook {
    var found: ?exl3.format.Codebook = null;
    for (exl3_load.markers) |m| {
        const name = try std.mem.concat(a, u8, &.{ prefix, ".", m.name });
        if (!cp.has(name)) continue;
        if (found != null) return error.ExpertFormat; // both markers: not a loadable group
        const t = try cp.get(name);
        if (t.dtype != .i32 or t.bytes != 4) return error.ExpertFormat;
        if (std.mem.readInt(u32, t.host(u8)[0..4], .little) != m.value) return error.ExpertFormat;
        found = switch (m.codebook) {
            .inst3 => .inst3,
            .mcg => .mcg,
            .mul1 => .mul1,
        };
    }
    return found orelse .inst3;
}

pub fn collect(bufs: *std.ArrayList(mtl.Buffer), b: mtl.Buffer, gpa: std.mem.Allocator) !void {
    for (bufs.items) |seen| if (seen.id == b.id) return;
    try bufs.append(gpa, b);
}

pub fn reserve(cursor: *usize, bytes: usize) usize {
    const off = cursor.*;
    cursor.* = std.mem.alignForward(usize, off + bytes, ck.alignment);
    return off;
}

pub fn plane(s: *const Store, at: usize) View {
    return .{ .buffer = s.scratch, .offset = at };
}

pub fn checkView(v: View, n: usize, alignment: usize) !void {
    const bytes = v.buffer.length();
    if (v.offset % alignment != 0 or v.offset > bytes or n > bytes - v.offset) return error.ExpertBuffer;
}

pub fn overlap(a: View, an: usize, b: View, bn: usize) bool {
    return a.buffer.id == b.buffer.id and a.offset < b.offset + bn and b.offset < a.offset + an;
}

pub fn bind(e: mtl.ComputeEncoder, views: []const View) void {
    for (views, 0..) |v, i| e.setBuffer(v.buffer, v.offset, i);
}

/// TF_EXL3_EPI=0 keeps the unfused rotate_out -> SwiGLU/combine chain for a same-binary A/B.
pub fn fusedEpilogues() bool {
    return @import("sys").environment.read(bool, "TF_EXL3_EPI", true) catch true;
}

/// TF_EXL3_DISP=1 logs this encode's dispatch/barrier totals (the bubble-reduction metric).
pub fn traceDispatches() bool {
    return @import("sys").environment.read(bool, "TF_EXL3_DISP", false) catch false;
}

/// TF_EXL3_ROT_HOIST=1.
pub fn rotHoist() bool {
    return @import("sys").environment.read(bool, "TF_EXL3_ROT_HOIST", false) catch false;
}

/// TF_EXL3_GU_PAR=1 (with TF_EXL3_ROT_HOIST=1): the gate and up matmuls share one barrier group.
pub fn guPar() bool {
    return @import("sys").environment.read(bool, "TF_EXL3_GU_PAR", false) catch false;
}

/// TF_INK_K2_FAST=1 compiles the units kernels with the halves-4 (2-bit) fast decode.
pub fn k2Fast() bool {
    return @import("sys").environment.read(bool, "TF_INK_K2_FAST", false) catch false;
}

/// The units source with the halves-4 fast decode compiled in. Off, the Store compiles `source` itself.
pub fn k2FastSource(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
    return fastSource(gpa, true, false, false, false, 0, false, false, false, false, false, false, false, false, false, false, false, false, source);
}

/// The units source with TF_INK_EXL3_PREFILL_ONCE compiled in for wide prefill launches over 256 rows.
pub fn prefillOnceSource(gpa: std.mem.Allocator, k2: bool, k3: bool, k4: bool, k6: bool, halves: u8, prefetch: bool, source: []const u8) ![]u8 {
    return fastSource(gpa, k2, k3, k4, k6, halves, prefetch, true, false, false, false, false, false, false, false, false, false, false, source);
}

/// The units source with TF_INK_EXL3_PREFILL_V2 compiled in for wide 64-column prefill launches over 256 rows.
pub fn prefillV2Source(gpa: std.mem.Allocator, halves: u8, const_cb: bool, source: []const u8) ![]u8 {
    return plan.prefillV2Source(gpa, halves, const_cb, source);
}

/// The units source with TF_INK_EXL3_PREFILL_W3 compiled in for split-M 8KB-TG prefill launches over 256 rows.
pub fn prefillW3Source(gpa: std.mem.Allocator, halves: u8, const_cb: bool, source: []const u8) ![]u8 {
    return plan.prefillW3Source(gpa, halves, const_cb, source);
}

/// The units source with TF_INK_EXL3_PREFILL_W6 compiled in for trellis-prefetched 8KB-TG prefill over 256 rows.
pub fn prefillW6Source(gpa: std.mem.Allocator, halves: u8, const_cb: bool, source: []const u8) ![]u8 {
    return plan.prefillW6Source(gpa, halves, const_cb, source);
}

/// A layer's shared gate and up input scales, when every expert stores the same bytes.
pub const SharedSu = struct { gate: View, up: View, signs: bool };

pub fn sameBytes(a: View, b: View, n: usize) bool {
    const pa: [*]const u8 = @ptrCast(a.buffer.contents() + a.offset);
    const pb: [*]const u8 = @ptrCast(b.buffer.contents() + b.offset);
    return std.mem.eql(u8, pa[0..n], pb[0..n]);
}

/// TF_INK_K3_FAST=1 compiles the units kernels with the halves-6 (3-bit) fast decode.
pub fn k3Fast() bool {
    return @import("sys").environment.read(bool, "TF_INK_K3_FAST", false) catch false;
}

/// TF_INK_K4_FAST=1 (with TF_INK_UNITS_PER_HALVES=1) compiles the halves-8 (4-bit) fast decode into the halves-8
pub fn k4Fast() bool {
    return @import("sys").environment.read(bool, "TF_INK_K4_FAST", false) catch false;
}

/// TF_INK_K6_FAST=1 (with TF_INK_UNITS_PER_HALVES=1) compiles the halves-6 (3-bit) constant-shift decode into the
pub fn k6Fast() bool {
    return @import("sys").environment.read(bool, "TF_INK_K6_FAST", false) catch false;
}

/// TF_INK_UNITS_PER_HALVES=1.
pub fn unitsPerHalves() bool {
    return @import("sys").environment.read(bool, "TF_INK_UNITS_PER_HALVES", false) catch false;
}

/// TF_INK_PAR_REDUCE=1 compiles the units kernels' K reduction across all eight simdgroups (bit-identical sums).
pub fn parReduce() bool {
    return @import("sys").environment.read(bool, "TF_INK_PAR_REDUCE", false) catch false;
}

/// The units source with the chosen fast decodes compiled in and, for `halves` != 0, the format fixed at that many
pub fn fastSource(gpa: std.mem.Allocator, k2: bool, k3: bool, k4: bool, k6: bool, halves: u8, prefetch: bool, prefill_once: bool, prefill_v2: bool, prefill_w3: bool, v2: bool, shift32: bool, fuse_swiglu_rot: bool, epi_fast: bool, prefill_epi_fast: bool, epi_zero: bool, v3: bool, small_m: bool, source: []const u8) ![]u8 {
    var buf: [48]u8 = undefined;
    return std.fmt.allocPrint(gpa, "{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}{s}", .{
        if (parReduce()) "#define TF_INK_PAR_REDUCE 1\n" else "",
        if (k2) "#define TF_INK_K2_FAST 1\n" else "",
        if (k3) "#define TF_INK_K3_FAST 1\n" else "",
        if (k4) "#define TF_INK_K4_FAST 1\n" else "",
        if (k6) "#define TF_INK_K6_FAST 1\n" else "",
        if (halves != 0) try std.fmt.bufPrint(&buf, "#define TF_INK_UNITS_HALVES {d}u\n", .{halves}) else "",
        if (prefetch) "#define TF_INK_UNITS_PREFETCH 1\n" else "",
        if (prefill_once) "#define TF_INK_EXL3_PREFILL_ONCE 1\n" else "",
        if (prefill_v2) "#define TF_INK_EXL3_PREFILL_V2 1\n" else "",
        if (prefill_w3) "#define TF_INK_EXL3_PREFILL_W3 1\n" else "",
        if (v2) "#define TF_INK_UNITS_V2 1\n" else "",
        if (shift32) "#define TF_INK_EXL3_SHIFT32 1\n" else "",
        if (fuse_swiglu_rot) "#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1\n" else "",
        if (epi_fast) "#define TF_INK_EXL3_EPI_FAST 1\n" else "",
        if (prefill_epi_fast) "#define TF_INK_EXL3_PREFILL_EPI_FAST 1\n" else "",
        if (epi_zero) "#define TF_INK_EXL3_EPI_ZERO 1\n" else "",
        if (v3) "#define TF_INK_UNITS_V3 1\n" else "",
        if (small_m) "#define TF_INK_EXL3_DECODE_SMALL_M 1\n" else "",
        source,
    });
}

/// TF_INK_UNITS_PREFETCH=1 (with TF_INK_UNITS_PER_HALVES=1): K2/K4/K6 per-format loops load step b + 1 early.
pub fn unitsPrefetch() !bool {
    return @import("sys").environment.read(bool, "TF_INK_UNITS_PREFETCH", false);
}

/// TF_INK_EXL3_PREFILL_ONCE=1 (#201): decode-once prefill units kernels for launches over 256 rows.
pub fn prefillOnce() !bool {
    return try @import("sys").environment.read(u32, "TF_INK_EXL3_PREFILL_ONCE", 0) != 0;
}

/// TF_INK_EXL3_PREFILL_V2=1: 64-column double-buffered EXL3 prefill kernel for launches over 256 rows.
pub fn prefillV2() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_PREFILL_V2", false);
}

/// TF_INK_EXL3_PREFILL_W3=1: split-M 8KB-TG lean NAX EXL3 prefill kernel for launches over 256 rows.
pub fn prefillW3() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_PREFILL_W3", false);
}

pub fn prefillEpiFast() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_PREFILL_EPI_FAST", false);
}

pub fn prefillGroupPar() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_PREFILL_GROUP_PAR", false);
}

pub fn prefillW6() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_PREFILL_W6", false);
}

/// TF_INK_EXL3_ROT_ROW=1: row-indexed hoisted gate/up rotate-in (8x smaller L2-hot X plane).
pub fn rotRow() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_ROT_ROW", false);
}

/// TF_INK_UNITS_V2=1: lean 16-row-band decode/verify units kernel with 8KB reduction and hoisted lane/trellis math.
pub fn unitsV2() !bool {
    return @import("sys").environment.read(bool, "TF_INK_UNITS_V2", false);
}

/// TF_INK_EXL3_SHIFT32=1: pure 32-bit funnel trellis extract in K2/K4/K6 fast decodes (same 16-bit states).
pub fn exl3Shift32() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_SHIFT32", false);
}

/// TF_INK_EXL3_FUSE_SWIGLU_ROT=1: fuse down rotate_in into tf_exl3_units_swiglu (bit-exact down input).
pub fn fuseSwigluRot() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_FUSE_SWIGLU_ROT", false);
}

/// TF_INK_EXL3_EPI_FAST=1: 4-SG zero-TG swiglu_rot, 100%-active combine, fused group+compact and overlapped gate/up.
pub fn epiFast() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_EPI_FAST", false);
}

/// TF_INK_EXL3_EPI_ZERO=1: 0-B TG 0-barrier 1-SG swiglu_rot and combine epilogues for decode/verify.
pub fn epiZero() !bool {
    return @import("sys").environment.read(bool, "TF_INK_EXL3_EPI_ZERO", false);
}

/// TF_INK_UNITS_V3: 0=off, 1=8KB-TG M=8 0-ULP.
pub fn unitsV3() !u32 {
    return if (try @import("sys").environment.read(bool, "TF_INK_UNITS_V3", false)) 1 else 0;
}

/// TF_INK_UNITS_V3_GU=1: single-launch tg.z=2 fused gate+up dispatch for EXL3 V3.
pub fn unitsV3Gu() !bool {
    return @import("sys").environment.read(bool, "TF_INK_UNITS_V3_GU", false);
}

pub fn v3Threads(mode: u32) usize {
    return switch (mode) {
        1 => 256,
        else => 256,
    };
}

pub fn v3KernelName(mode: u32) ?[:0]const u8 {
    return switch (mode) {
        1 => "tf_exl3_units_v3_8kb",
        else => null,
    };
}

pub fn v3GuKernelName(mode: u32) ?[:0]const u8 {
    return switch (mode) {
        1 => "tf_exl3_units_v3_gu_8kb",
        else => null,
    };
}

pub fn monoMs() u64 {
    if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(ts.nsec)) / 1_000_000;
}

/// The gate/up and down units kernels compiled for one expert format.
pub const Format = struct { gu: mtl.Pipeline, down: mtl.Pipeline, v2: ?mtl.Pipeline = null, v3: ?mtl.Pipeline = null, v3_gu: ?mtl.Pipeline = null, small_m: small_m_mod.Set = .{} };

pub fn loadPrefillV2(d: mtl.Device, source: []const u8) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_v2", false);
    errdefer p.deinit();
    if (p.maxThreads() < 256) return error.ExpertLaunchLimit;
    return p;
}

pub const W3Gen = struct { kernel: mtl.Pipeline, compact: mtl.Pipeline };

pub fn loadPrefillW3Gen(d: mtl.Device, source: []const u8) !W3Gen {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const kernel = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_w3", false);
    errdefer kernel.deinit();
    const compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact_w3", false);
    errdefer compact.deinit();
    if (kernel.maxThreads() < 256 or compact.maxThreads() < 32) return error.ExpertLaunchLimit;
    return .{ .kernel = kernel, .compact = compact };
}

pub fn loadPrefillW3(d: mtl.Device, source: []const u8) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_w3", false);
    errdefer p.deinit();
    if (p.maxThreads() < 256) return error.ExpertLaunchLimit;
    return p;
}

pub fn loadPrefillW6Gen(d: mtl.Device, source: []const u8) !W3Gen {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const kernel = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_w6", false);
    errdefer kernel.deinit();
    const compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact_w6", false);
    errdefer compact.deinit();
    if (kernel.maxThreads() < 256 or compact.maxThreads() < 32) return error.ExpertLaunchLimit;
    return .{ .kernel = kernel, .compact = compact };
}

pub fn loadPrefillW6(d: mtl.Device, source: []const u8) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const p = try mtl.Pipeline.init(d, lib, "tf_exl3_prefill_w6", false);
    errdefer p.deinit();
    if (p.maxThreads() < 256) return error.ExpertLaunchLimit;
    return p;
}

pub fn loadFormat(d: mtl.Device, source: []const u8, v3_mode: u32, v3_gu_on: bool, small_m_on: bool) !Format {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const gu = try mtl.Pipeline.init(d, lib, "tf_exl3_gu_units", false);
    errdefer gu.deinit();
    const down = try mtl.Pipeline.init(d, lib, "tf_exl3_down_units", false);
    errdefer down.deinit();
    if (gu.maxThreads() < 256 or down.maxThreads() < 256) return error.ExpertLaunchLimit;
    var v2: ?mtl.Pipeline = null;
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_v2", false) catch null) |p| {
        if (p.maxThreads() >= 256) v2 = p else p.deinit();
    }
    var v3: ?mtl.Pipeline = null;
    var v3_gu: ?mtl.Pipeline = null;
    if (v3KernelName(v3_mode)) |name| {
        if (mtl.Pipeline.init(d, lib, name, false) catch null) |p| {
            if (p.maxThreads() >= v3Threads(v3_mode)) v3 = p else p.deinit();
        }
    }
    if (v3_gu_on) if (v3GuKernelName(v3_mode)) |name| {
        if (mtl.Pipeline.init(d, lib, name, false) catch null) |p| {
            if (p.maxThreads() >= v3Threads(v3_mode)) v3_gu = p else p.deinit();
        }
    };
    const sm = if (small_m_on) small_m_mod.Set.load(d, lib, v3_gu_on) else small_m_mod.Set{};
    return .{ .gu = gu, .down = down, .v2 = v2, .v3 = v3, .v3_gu = v3_gu, .small_m = sm };
}
