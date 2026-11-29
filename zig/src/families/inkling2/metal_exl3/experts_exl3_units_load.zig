//! EXL3 units pipeline bundle, routing group handles and Metal library loader.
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
const env_mod = @import("experts_exl3_env.zig");
const max_halves = base.max_halves;
const default_group_cap = base.default_group_cap;
const v3Threads = env_mod.v3Threads;
const Format = env_mod.Format;
const W3Gen = env_mod.W3Gen;
const loadFormat = env_mod.loadFormat;
const loadPrefillV2 = env_mod.loadPrefillV2;
const loadPrefillW3Gen = env_mod.loadPrefillW3Gen;
const loadPrefillW3 = env_mod.loadPrefillW3;
const loadPrefillW6Gen = env_mod.loadPrefillW6Gen;
const loadPrefillW6 = env_mod.loadPrefillW6;
const fastSource = env_mod.fastSource;
const prefillW6Source = env_mod.prefillW6Source;
const k2Fast = env_mod.k2Fast;
const k3Fast = env_mod.k3Fast;
const k4Fast = env_mod.k4Fast;
const k6Fast = env_mod.k6Fast;
const unitsPerHalves = env_mod.unitsPerHalves;
const parReduce = env_mod.parReduce;
const unitsPrefetch = env_mod.unitsPrefetch;
const prefillOnce = env_mod.prefillOnce;
const prefillV2 = env_mod.prefillV2;
const prefillW3 = env_mod.prefillW3;
const prefillW6 = env_mod.prefillW6;
const v3KernelName = env_mod.v3KernelName;
const v3GuKernelName = env_mod.v3GuKernelName;

/// The tensor-unit grouped path's device state.
pub const Units = struct {
    gu: mtl.Pipeline,
    down: mtl.Pipeline,
    compact: mtl.Pipeline,
    /// Fused epilogues (rotate_out folded into SwiGLU/combine).
    swiglu_epi: ?mtl.Pipeline = null,
    swiglu_rot_epi: ?mtl.Pipeline = null,
    swiglu_rot_fast: ?mtl.Pipeline = null,
    swiglu_rot_zero: ?mtl.Pipeline = null,
    combine_epi: ?mtl.Pipeline = null,
    combine_fast: ?mtl.Pipeline = null,
    combine_zero: ?mtl.Pipeline = null,
    group_compact_fast: ?mtl.Pipeline = null,
    v2: ?mtl.Pipeline = null,
    v3: ?mtl.Pipeline = null,
    v3_gu: ?mtl.Pipeline = null,
    small_m: small_m_mod.Set = .{},
    /// By halves: the kernels compiled for that format alone (TF_INK_UNITS_PER_HALVES).
    per_halves: [max_halves + 1]?Format = @splat(null),
    /// Decode-once general units kernels for prefill launches over 256 rows (TF_INK_EXL3_PREFILL_ONCE).
    prefill: ?Format = null,
    /// By halves: decode-once units kernels for prefill launches over 256 rows.
    prefill_halves: [max_halves + 1]?Format = @splat(null),
    /// 64-column double-buffered EXL3 prefill kernel for launches over 256 rows (TF_INK_EXL3_PREFILL_V2).
    prefill_v2: ?mtl.Pipeline = null,
    /// By halves: specialized 64-column EXL3 prefill kernels over 256 rows.
    prefill_v2_halves: [max_halves + 1]?mtl.Pipeline = @splat(null),
    /// Wave 3 split-M work-tile compact + general prefill kernel over 256 rows (TF_INK_EXL3_PREFILL_W3).
    compact_w3: ?mtl.Pipeline = null,
    prefill_w3: ?mtl.Pipeline = null,
    /// By halves: specialized Wave 3 EXL3 prefill kernels over 256 rows.
    prefill_w3_halves: [max_halves + 1]?mtl.Pipeline = @splat(null),
    swiglu_rot_pfast: ?mtl.Pipeline = null,
    combine_pfast: ?mtl.Pipeline = null,
    compact_w6: ?mtl.Pipeline = null,
    prefill_w6: ?mtl.Pipeline = null,
    prefill_w6_halves: [max_halves + 1]?mtl.Pipeline = @splat(null),
    group_par: bool = false,
    meta_w3: ?mtl.Buffer = null,
    load_sort: ?load_sort_mod.Pipelines = null,
    decode_w4: ?decode_w4_mod.Pipelines = null,
    group_w7: ?cb_w7_mod.GroupW7 = null,
    default_threads: usize = 256,
    group_cap: u32 = default_group_cap,
    groups: mtl.Buffer,
    meta: mtl.Buffer,

    pub fn deinit(u: *Units) void {
        if (u.group_w7) |*gw| gw.deinit();
        if (u.decode_w4) |*dw| dw.deinit();
        if (u.load_sort) |*ls| ls.deinit();
        if (u.meta_w3) |b| b.deinit();
        for (u.prefill_w6_halves) |p| if (p) |v| v.deinit();
        if (u.prefill_w6) |p| p.deinit();
        if (u.compact_w6) |p| p.deinit();
        if (u.combine_pfast) |p| p.deinit();
        if (u.swiglu_rot_pfast) |p| p.deinit();
        for (u.prefill_w3_halves) |p| if (p) |v| v.deinit();
        if (u.prefill_w3) |p| p.deinit();
        if (u.compact_w3) |p| p.deinit();
        for (u.prefill_v2_halves) |p| if (p) |v| v.deinit();
        if (u.prefill_v2) |p| p.deinit();
        for (u.prefill_halves) |f| if (f) |v| {
            v.gu.deinit();
            v.down.deinit();
        };
        if (u.prefill) |v| {
            v.gu.deinit();
            v.down.deinit();
        }
        for (&u.per_halves) |*f| if (f.*) |*v| {
            v.gu.deinit();
            v.down.deinit();
            if (v.v2) |p| p.deinit();
            if (v.v3) |p| p.deinit();
            if (v.v3_gu) |p| p.deinit();
            v.small_m.deinit();
        };
        u.small_m.deinit();
        if (u.v3_gu) |*p| p.deinit();
        if (u.v3) |*p| p.deinit();
        if (u.v2) |*p| p.deinit();
        if (u.swiglu_epi) |*p| p.deinit();
        if (u.group_compact_fast) |*p| p.deinit();
        if (u.combine_zero) |*p| p.deinit();
        if (u.swiglu_rot_zero) |*p| p.deinit();
        if (u.combine_fast) |*p| p.deinit();
        if (u.swiglu_rot_fast) |*p| p.deinit();
        if (u.swiglu_rot_epi) |*p| p.deinit();
        if (u.combine_epi) |*p| p.deinit();
        u.gu.deinit();
        u.down.deinit();
        u.compact.deinit();
        u.groups.deinit();
        u.meta.deinit();
    }
};

/// Views into a Store's group plan for the shared tf_ink2_group kernels and encodeUnitsIndexed.
pub const Groups = struct {
    counts: View,
    members: View,
    cap: u32 = default_group_cap,
    compacted: bool = false,
    w3_compacted: bool = false,
    rotated_gu: bool = false,
};

/// The tensor-unit pipelines plus the group-plan and compact-meta buffers, all shared so the group kernels can write
pub const UnitsFlags = struct { v2: bool = false, v3: u32 = 0, v3_gu: bool = false, small_m: bool = false, cb_batch: bool = false, fuse_swiglu_rot: bool = false, epi_fast: bool = false, prefill_epi_fast: bool = false, epi_zero: bool = false };

pub fn loadUnits(d: mtl.Device, source: []const u8, experts_n: u32, cap: u32, fl: UnitsFlags) !Units {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var u: Units = undefined;
    u.swiglu_epi = null;
    u.swiglu_rot_epi = null;
    u.swiglu_rot_fast = null;
    u.swiglu_rot_zero = null;
    u.combine_epi = null;
    u.combine_fast = null;
    u.combine_zero = null;
    u.group_compact_fast = null;
    u.v2 = null;
    u.v3 = null;
    u.v3_gu = null;
    u.small_m = .{};
    u.per_halves = @splat(null);
    u.prefill = null;
    u.prefill_halves = @splat(null);
    u.prefill_v2 = null;
    u.prefill_v2_halves = @splat(null);
    u.compact_w3 = null;
    u.prefill_w3 = null;
    u.prefill_w3_halves = @splat(null);
    u.swiglu_rot_pfast = null;
    u.combine_pfast = null;
    u.compact_w6 = null;
    u.prefill_w6 = null;
    u.prefill_w6_halves = @splat(null);
    u.group_par = false;
    u.meta_w3 = null;
    u.load_sort = null;
    u.decode_w4 = null;
    u.group_w7 = null;
    u.default_threads = 256;
    u.group_cap = cap;
    u.gu = try mtl.Pipeline.init(d, lib, "tf_exl3_gu_units", false);
    errdefer u.gu.deinit();
    u.down = try mtl.Pipeline.init(d, lib, "tf_exl3_down_units", false);
    errdefer u.down.deinit();
    u.compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact", false);
    errdefer u.compact.deinit();
    if (u.gu.maxThreads() < 256 or u.down.maxThreads() < 256 or u.compact.maxThreads() < 32)
        return error.ExpertLaunchLimit;
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu", false) catch null) |p| {
        if (p.maxThreads() >= 64) u.swiglu_epi = p else p.deinit();
    }
    if (fl.fuse_swiglu_rot) if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot", false) catch null) |p| {
        if (p.maxThreads() >= 64) u.swiglu_rot_epi = p else p.deinit();
    };
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine", false) catch null) |p| {
        if (p.maxThreads() >= 256) u.combine_epi = p else p.deinit();
    }
    if (fl.epi_fast) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_fast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.swiglu_rot_fast = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_fast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.combine_fast = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_group_compact_fast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.group_compact_fast = p else p.deinit();
        }
    }
    if (fl.epi_zero) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_zero", false) catch null) |p| {
            if (p.maxThreads() >= 32) u.swiglu_rot_zero = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_zero", false) catch null) |p| {
            if (p.maxThreads() >= 32) u.combine_zero = p else p.deinit();
        }
    }
    if (fl.v2) if (mtl.Pipeline.init(d, lib, "tf_exl3_units_v2", false) catch null) |p| {
        if (p.maxThreads() >= 256) u.v2 = p else p.deinit();
    };
    if (v3KernelName(fl.v3)) |name| {
        if (mtl.Pipeline.init(d, lib, name, false) catch null) |p| {
            if (p.maxThreads() >= v3Threads(fl.v3)) u.v3 = p else p.deinit();
        }
    }
    if (fl.v3_gu) if (v3GuKernelName(fl.v3)) |name| {
        if (mtl.Pipeline.init(d, lib, name, false) catch null) |p| {
            if (p.maxThreads() >= v3Threads(fl.v3)) u.v3_gu = p else p.deinit();
        }
    };
    if (fl.small_m) u.small_m = small_m_mod.Set.load(d, lib, fl.v3_gu);
    if (fl.prefill_epi_fast) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_pfast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.swiglu_rot_pfast = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_pfast", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.combine_pfast = p else p.deinit();
        }
    }
    u.decode_w4 = try decode_w4_mod.Pipelines.loadOptional(d);
    errdefer if (u.decode_w4) |*dw| dw.deinit();
    if (fl.cb_batch) {
        u.group_w7 = try cb_w7_mod.GroupW7.load(d);
        std.log.info("exl3 units: TF_INK_DECODE_CB_BATCH O(1) simd_match 4KB-TG group+compact enabled (rows<=64, 0-ULP)", .{});
    }
    errdefer if (u.group_w7) |*gw| gw.deinit();
    const groups_bytes = (@as(usize, experts_n) + @as(usize, experts_n) * @as(usize, cap)) * @sizeOf(u32);
    u.groups = try d.buffer(groups_bytes, mtl.ResourceOptions.shared);
    errdefer u.groups.deinit();
    u.meta = try d.buffer(exl3.units_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer u.meta.deinit();
    return u;
}

/// Pre-M5 Metal 3 simdgroup_matrix EXL3 grouped pipelines (M1-M4, applegpu family 7+): 128 threads, 6.27 KB TG.
pub fn loadPreM5Units(d: mtl.Device, source: []const u8, experts_n: u32, cap: u32, fl: UnitsFlags) !Units {
    const lib = try mtl.Library.fromSource(d, source, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var u: Units = undefined;
    u.swiglu_epi = null;
    u.swiglu_rot_epi = null;
    u.swiglu_rot_fast = null;
    u.swiglu_rot_zero = null;
    u.combine_epi = null;
    u.combine_fast = null;
    u.combine_zero = null;
    u.group_compact_fast = null;
    u.v2 = null;
    u.v3 = null;
    u.v3_gu = null;
    u.small_m = .{};
    u.per_halves = @splat(null);
    u.prefill = null;
    u.prefill_halves = @splat(null);
    u.prefill_v2 = null;
    u.prefill_v2_halves = @splat(null);
    u.compact_w3 = null;
    u.prefill_w3 = null;
    u.prefill_w3_halves = @splat(null);
    u.swiglu_rot_pfast = null;
    u.combine_pfast = null;
    u.compact_w6 = null;
    u.prefill_w6 = null;
    u.prefill_w6_halves = @splat(null);
    u.group_par = false;
    u.meta_w3 = null;
    u.load_sort = null;
    u.decode_w4 = null;
    u.group_w7 = null;
    u.default_threads = 128;
    u.group_cap = cap;
    u.gu = try mtl.Pipeline.init(d, lib, "tf_exl3_pre_m5_matmul", false);
    errdefer u.gu.deinit();
    u.down = try mtl.Pipeline.init(d, lib, "tf_exl3_pre_m5_matmul", false);
    errdefer u.down.deinit();
    u.compact = try mtl.Pipeline.init(d, lib, "tf_exl3_units_compact", false);
    errdefer u.compact.deinit();
    if (u.gu.maxThreads() < 128 or u.down.maxThreads() < 128 or u.compact.maxThreads() < 32 or
        u.gu.simdWidth() != 32 or u.compact.simdWidth() != 32) return error.ExpertLaunchLimit;
    if (fl.v3_gu) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_pre_m5_gu", false) catch null) |p| {
            if (p.maxThreads() >= 128) u.v3_gu = p else p.deinit();
        }
    }
    errdefer if (u.v3_gu) |*p| p.deinit();
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu", false) catch null) |p| {
        if (p.maxThreads() >= 64) u.swiglu_epi = p else p.deinit();
    }
    errdefer if (u.swiglu_epi) |*p| p.deinit();
    if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine", false) catch null) |p| {
        if (p.maxThreads() >= 256) u.combine_epi = p else p.deinit();
    }
    errdefer if (u.combine_epi) |*p| p.deinit();
    if (fl.fuse_swiglu_rot) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot", false) catch null) |p| {
            if (p.maxThreads() >= 64) u.swiglu_rot_epi = p else p.deinit();
        }
    }
    errdefer if (u.swiglu_rot_epi) |*p| p.deinit();
    if (fl.epi_zero) {
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_swiglu_rot_zero", false) catch null) |p| {
            if (p.maxThreads() >= 32) u.swiglu_rot_zero = p else p.deinit();
        }
        if (mtl.Pipeline.init(d, lib, "tf_exl3_units_combine_zero", false) catch null) |p| {
            if (p.maxThreads() >= 32) u.combine_zero = p else p.deinit();
        }
    }
    errdefer if (u.swiglu_rot_zero) |*p| p.deinit();
    errdefer if (u.combine_zero) |*p| p.deinit();
    u.decode_w4 = try decode_w4_mod.Pipelines.loadOptional(d);
    errdefer if (u.decode_w4) |*dw| dw.deinit();
    if (fl.cb_batch) {
        u.group_w7 = try cb_w7_mod.GroupW7.load(d);
        std.log.info("exl3 pre-M5: TF_INK_DECODE_CB_BATCH O(1) simd_match 4KB-TG group+compact enabled (rows<=64, 0-ULP)", .{});
    }
    errdefer if (u.group_w7) |*gw| gw.deinit();
    const groups_bytes = (@as(usize, experts_n) + @as(usize, experts_n) * @as(usize, cap)) * @sizeOf(u32);
    u.groups = try d.buffer(groups_bytes, mtl.ResourceOptions.shared);
    errdefer u.groups.deinit();
    u.meta = try d.buffer(exl3.units_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer u.meta.deinit();
    return u;
}
