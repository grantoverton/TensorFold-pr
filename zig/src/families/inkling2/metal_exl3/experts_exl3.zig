//! Decode resident EXL3 expert packs through the shared trellis projections; own only descriptors and BF16 scratch.
pub const std = @import("std");
pub const mtl = @import("metal");
pub const src = @import("inkling2_exl3_metal");
pub const ck = @import("../../../core/checkpoint_metal.zig");
pub const exl3 = @import("../../../core/exl3_projection.zig");
pub const exl3_load = @import("core").exl3_load;
pub const stage_prof = @import("stage_prof.zig");
pub const config = @import("../config.zig");
pub const plan = @import("experts_plan.zig");
pub const load_sort_mod = @import("experts_exl3_load_sort.zig");
pub const decode_w4_mod = @import("experts_exl3_decode_w4.zig");
pub const cb_w7_mod = @import("experts_exl3_cb_w7.zig");
pub const small_m_mod = @import("experts_exl3_small_m.zig");
pub const CombineOverride = struct { pipeline: mtl.Pipeline, threads: usize };
pub const View = exl3.View;

pub const combine_threads = 256;
pub const max_width = 2304;
pub const max_experts = 128;
pub const max_topk = 8;
pub const proj_names = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
pub const default_group_cap: u32 = 512;
/// Short chunks at or below this row count stay on the existing units kernels when TF_INK_EXL3_PREFILL_ONCE=1.
pub const prefill_once_below: u32 = 256;
/// matrix() admits 2 to 16 halves.
pub const max_halves = 16;

pub const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };
pub const SwigluArgs = extern struct { pairs: u32, inter: u32, gate_cap: f32, up_cap: f32 };
pub const CompactArgs = extern struct { experts: u32, gu_tiles: u32, down_tiles: u32 };
pub const GroupCompactArgs = extern struct { pairs: u32, cap: u32, experts: u32, gu_tiles: u32, down_tiles: u32, pad: u32 = 0 };
pub const epi_fast_max_pairs: u32 = 512;

comptime {
    std.debug.assert(@sizeOf(CombineArgs) == 16 and @sizeOf(SwigluArgs) == 16 and @sizeOf(CompactArgs) == 12 and @sizeOf(GroupCompactArgs) == 24);
}

pub const LoadOptions = struct {
    /// Contract controls compile substitutions through the same Store and dispatches.
    source: []const u8 = src.experts_exl3,
    /// The tensor-unit source; null takes the production experts_exl3_units assembly.
    units_source: ?[]const u8 = null,
    /// Device probes read the BF16 intermediates; inference keeps them device-private.
    shared_scratch: bool = false,
    /// The rotate hoist for this Store; null reads TF_EXL3_ROT_HOIST (device tests pin it per Store).
    rot_hoist: ?bool = null,
    /// Gate and up side by side for this Store; null reads TF_EXL3_GU_PAR.
    gu_par: ?bool = null,
    /// The halves-4 fast decode for this Store; null reads TF_INK_K2_FAST.
    k2_fast: ?bool = null,
    /// The halves-6 fast decode for this Store; null reads TF_INK_K3_FAST.
    k3_fast: ?bool = null,
    /// The halves-8 fast decode in this Store's halves-8 per-format kernels; null reads TF_INK_K4_FAST.
    k4_fast: ?bool = null,
    /// The halves-6 constant-shift decode in this Store's halves-6 per-format kernels; null reads TF_INK_K6_FAST.
    k6_fast: ?bool = null,
    /// Units kernels compiled per expert format for this Store; null reads TF_INK_UNITS_PER_HALVES.
    units_per_halves: ?bool = null,
    /// One-step raw-word prefetch in the K2/K4/K6 per-format loops; null reads TF_INK_UNITS_PREFETCH.
    units_prefetch: ?bool = null,
    /// Decode-once EXL3 prefill units kernels for launches over 256 rows; null reads TF_INK_EXL3_PREFILL_ONCE.
    prefill_once: ?bool = null,
    /// 64-column double-buffered EXL3 prefill kernel over 256 rows; null reads TF_INK_EXL3_PREFILL_V2.
    prefill_v2: ?bool = null,
    /// Wave 3 split-M 8KB-TG EXL3 prefill kernel over 256 rows; null reads TF_INK_EXL3_PREFILL_W3.
    prefill_w3: ?bool = null,
    /// Zero-TG 4-SG EXL3 epilogues over 16 rows; null reads TF_INK_EXL3_PREFILL_EPI_FAST.
    prefill_epi_fast: ?bool = null,
    /// Wave 6 trellis-prefetched unrolled 8KB-TG 0-ULP EXL3 prefill kernel; null reads TF_INK_EXL3_PREFILL_W6.
    prefill_w6: ?bool = null,
    /// Row-indexed hoisted gate/up rotate-in (8x smaller L2-hot X); null reads TF_INK_EXL3_ROT_ROW.
    rot_row: ?bool = null,
    /// Lean 16-row-band EXL3 units kernel (8KB reduction, hoisted math, direct MMA); null reads TF_INK_UNITS_V2.
    units_v2: ?bool = null,
    /// Pure 32-bit funnel trellis extract in K2/K4/K6 fast decodes; null reads TF_INK_EXL3_SHIFT32.
    exl3_shift32: ?bool = null,
    /// Fuse down rotate_in into tf_exl3_units_swiglu epilogue; null reads TF_INK_EXL3_FUSE_SWIGLU_ROT.
    fuse_swiglu_rot: ?bool = null,
    /// Fast decode/verify EXL3 epilogues, fused group+compact and overlapped gate/up; null reads TF_INK_EXL3_EPI_FAST.
    epi_fast: ?bool = null,
    epi_zero: ?bool = null,
    /// Wave 8 32-TG parallel expert group + natural-order compact; null reads TF_INK_EXL3_PREFILL_GROUP_PAR.
    prefill_group_par: ?bool = null,
    /// EXL3 units V3 mode (0=off, 1=8KB-TG 0-ULP); null reads TF_INK_UNITS_V3.
    units_v3: ?u32 = null,
    /// Single-launch tg.z=2 fused gate+up dispatch for EXL3 V3; null reads TF_INK_UNITS_V3_GU.
    units_v3_gu: ?bool = null,
    decode_cb_batch: ?bool = null,
    /// Compact-TG single-band V3 EXL3 kernels at rows <= 8; null reads TF_INK_EXL3_DECODE_SMALL_M.
    small_m: ?bool = null,
};

const env_mod = @import("experts_exl3_env.zig");
const uload = @import("experts_exl3_units_load.zig");
const loader = @import("experts_exl3_load.zig");
const enc_mod = @import("experts_exl3_encode.zig");
pub const k2FastSource = env_mod.k2FastSource;
pub const prefillOnceSource = env_mod.prefillOnceSource;
pub const prefillV2Source = env_mod.prefillV2Source;
pub const prefillW3Source = env_mod.prefillW3Source;
pub const prefillW6Source = env_mod.prefillW6Source;
pub const Groups = uload.Groups;
pub const Units = uload.Units;
pub const Format = env_mod.Format;
pub const SharedSu = env_mod.SharedSu;
const plane = env_mod.plane;
const bind = env_mod.bind;
const checkView = env_mod.checkView;
const v3Threads = env_mod.v3Threads;

pub const Store = struct {
    allocator: std.mem.Allocator,
    descriptors: mtl.Buffer,
    proj: exl3.Pipelines,
    combine: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    scratch: mtl.Buffer,
    /// Byte offsets of the gate, up, activation and down BF16 planes, then the projection scratch.
    planes: [5]usize,
    /// Every shard buffer the descriptors can name; encode marks them for indirect access.
    weight_bufs: []mtl.Buffer,
    /// Tensor-unit pipelines and grouping buffers; present exactly when the device has tensor units.
    units: ?Units = null,
    /// Fused epilogue launches (TF_EXL3_EPI=0 keeps the unfused rotate_out + swiglu/combine chain).
    fused_epi: bool,
    /// Per layer: the shared gate/up input scales when TF_EXL3_ROT_HOIST is on and the layer qualifies.
    hoist: []?SharedSu,
    /// Per (layer, projection): the halves every one of its experts stores, or 0 when they differ.
    formats: []u8,
    /// Byte offset of up's own rotated-input plane (hoisted rotations write gate's and up's side by side).
    up_x: usize,
    /// Byte offset of down's rotated-input plane written by fused SwiGLU + rotate_in (planes[4] when inter <= hidden).
    down_x: usize,
    fuse_swiglu_rot: bool,
    epi_fast: bool = false,
    epi_zero: bool = false,
    units_v3: u32 = 0,
    units_v3_gu: bool = false,
    /// True when TF_INK_EXL3_ROT_ROW writes one rotated row per token instead of per route pair.
    rot_row: bool = false,
    gu_par: bool,
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    max_rows: u32,
    layers: usize,
    gate_cap: f32,
    up_cap: f32,

    pub const load = loader.load;
    pub const loadWith = loader.loadWith;
    pub fn expertsAt(s: *const Store, layer: usize, proj: usize) exl3.Experts {
        const index = (layer * 3 + proj) * @as(usize, s.experts);
        return .{
            .descriptors = .{ .buffer = s.descriptors, .offset = index * @sizeOf(exl3.ExpertDescriptor) },
            .count = @intCast(s.experts),
            .k = @intCast(if (proj == 2) s.inter else s.hidden),
            .n = @intCast(if (proj == 2) s.hidden else s.inter),
        };
    }

    /// The halves every expert of this layer's projection (0 gate, 1 up, 2 down) stores, or null when they differ.
    pub fn unitsFormat(s: *const Store, layer: usize, proj: usize) ?u8 {
        const h = s.formats[layer * 3 + proj];
        return if (h == 0) null else h;
    }

    /// True when this launch takes the Wave 6 trellis-prefetched 0-ULP TF_INK_EXL3_PREFILL_W6 pipeline.
    pub fn usesPrefillW6(s: *const Store, rows: u32) bool {
        return rows > prefill_once_below and s.units != null and s.units.?.prefill_w6 != null and s.units.?.compact_w6 != null and s.units.?.meta_w3 != null;
    }

    /// True when this launch takes the Wave 3 split-M TF_INK_EXL3_PREFILL_W3 pipeline.
    pub fn usesPrefillW3(s: *const Store, rows: u32) bool {
        return !s.usesPrefillW6(rows) and rows > prefill_once_below and s.units != null and s.units.?.prefill_w3 != null and s.units.?.compact_w3 != null and s.units.?.meta_w3 != null;
    }

    /// True when this launch takes the 64-column TF_INK_EXL3_PREFILL_V2 pipeline.
    pub fn usesPrefillV2(s: *const Store, rows: u32) bool {
        return !s.usesPrefillW6(rows) and !s.usesPrefillW3(rows) and rows > prefill_once_below and s.units != null and s.units.?.prefill_v2 != null;
    }

    /// Declares all indirect EXL3 weight shard buffers once per compute encoder.
    pub fn declareWeightResources(s: *const Store, e: mtl.ComputeEncoder) void {
        for (s.weight_bufs) |b| e.useResource(b, mtl.ResourceUsage.read);
    }

    const UnitsDispatch = struct { pipeline: mtl.Pipeline, threads: usize = 256 };

    /// The units kernel and matching threadgroup width for this layer's projection.
    pub fn unitsDispatch(s: *const Store, layer: usize, proj: usize, rows: u32) UnitsDispatch {
        const u = &s.units.?;
        const h = s.formats[layer * 3 + proj];
        if (rows > prefill_once_below) {
            if (u.prefill_w6_halves[h]) |p| return .{ .pipeline = p };
            if (u.prefill_w6) |p| return .{ .pipeline = p };
            if (u.prefill_w3_halves[h]) |p| return .{ .pipeline = p };
            if (u.prefill_w3) |p| return .{ .pipeline = p };
            if (u.prefill_v2_halves[h]) |p| return .{ .pipeline = p };
            if (u.prefill_v2) |p| return .{ .pipeline = p };
            if (u.prefill_halves[h]) |f| return .{ .pipeline = if (proj == 2) f.down else f.gu };
            if (u.prefill) |f| return .{ .pipeline = if (proj == 2) f.down else f.gu };
        }
        if (u.per_halves[h]) |f| {
            if (rows <= 64) {
                if (f.small_m.pick(rows)) |p| return .{ .pipeline = p, .threads = small_m_mod.threads };
                if (f.v3) |p| return .{ .pipeline = p, .threads = if (u.default_threads < 256) u.default_threads else v3Threads(s.units_v3) };
                if (f.v2) |p| return .{ .pipeline = p };
            }
            return .{ .pipeline = if (proj == 2) f.down else f.gu };
        }
        if (rows <= 64) {
            if (u.small_m.pick(rows)) |p| return .{ .pipeline = p, .threads = small_m_mod.threads };
            if (u.v3) |p| return .{ .pipeline = p, .threads = if (u.default_threads < 256) u.default_threads else v3Threads(s.units_v3) };
            if (u.v2) |p| return .{ .pipeline = p };
        }
        return .{ .pipeline = if (proj == 2) u.down else u.gu, .threads = u.default_threads };
    }

    /// Single-launch tg.z=2 fused gate+up pipeline when both projections share format and V3 GU is enabled.
    pub fn unitsV3GuPipeline(s: *const Store, layer: usize, rows: u32) ?UnitsDispatch {
        const u = &s.units.?;
        const hg = s.formats[layer * 3 + 0];
        const hu = s.formats[layer * 3 + 1];
        if (hg != hu) return null;
        if (u.per_halves[hg]) |f| {
            if (f.small_m.pickGu(rows)) |p| return .{ .pipeline = p, .threads = small_m_mod.threads };
            if (f.v3_gu) |p| return .{ .pipeline = p, .threads = if (u.default_threads < 256) u.default_threads else v3Threads(s.units_v3) };
        }
        if (u.small_m.pickGu(rows)) |p| return .{ .pipeline = p, .threads = small_m_mod.threads };
        if (u.v3_gu) |p| return .{ .pipeline = p, .threads = if (u.default_threads < 256) u.default_threads else v3Threads(s.units_v3) };
        return null;
    }

    /// The group plan's count/member views; null exactly when wantsUnits can never be true.
    pub fn groups(s: *const Store) ?Groups {
        const u = s.units orelse return null;
        return .{
            .counts = .{ .buffer = u.groups, .offset = 0 },
            .members = .{ .buffer = u.groups, .offset = @as(usize, s.experts) * @sizeOf(u32) },
            .cap = u.group_cap,
        };
    }

    pub fn unitsMeta(s: *const Store) ?View {
        const u = s.units orelse return null;
        return .{ .buffer = u.meta, .offset = 0 };
    }

    pub const SharedRot = struct { su_g: View, su_u: View, rot_g: View, rot_u: View, signs: bool };
    pub fn sharedRotRow(s: *const Store, layer: usize, rows: u32) ?SharedRot {
        if (!s.rot_row or !s.hoists(layer, rows)) return null;
        const h = s.hoist[layer].?;
        return .{ .su_g = h.gate, .su_u = h.up, .rot_g = plane(s, s.planes[4]), .rot_u = plane(s, s.up_x), .signs = h.signs };
    }
    pub fn hasGroupCompactW7(s: *const Store, rows: u32, pairs: u32) bool {
        const u = s.units orelse return false;
        return u.group_w7 != null and cb_w7_mod.GroupW7.canUse(rows, pairs, s.experts);
    }
    pub fn encodeGroupCompactW7(s: *const Store, e: mtl.ComputeEncoder, ids: View, g: Groups, pairs: u32) void {
        const u = &s.units.?;
        u.group_w7.?.encode(
            e,
            .{ .buf = ids.buffer, .off = ids.offset },
            .{ .buf = g.counts.buffer, .off = g.counts.offset },
            .{ .buf = g.members.buffer, .off = g.members.offset },
            u.meta,
            pairs,
            g.cap,
            s.experts,
            s.inter / 32,
            s.hidden / 32,
        );
    }
    pub fn hasGroupCompact1Tg(s: *const Store, rows: u32, pairs: u32) bool {
        const u = s.units orelse return false;
        const dw = &(u.decode_w4 orelse return false);
        return dw.canGroupCompact1Tg(rows, pairs, s.experts);
    }
    pub fn encodeGroupCompact1Tg(s: *const Store, e: mtl.ComputeEncoder, ids: View, g: Groups, pairs: u32) void {
        const u = &s.units.?;
        u.decode_w4.?.encodeGroupCompact1Tg(
            e,
            .{ .buf = ids.buffer, .off = ids.offset },
            .{ .buf = g.counts.buffer, .off = g.counts.offset },
            .{ .buf = g.members.buffer, .off = g.members.offset },
            u.meta,
            pairs,
            g.cap,
            s.experts,
            s.inter / 32,
            s.hidden / 32,
        );
    }
    pub fn hasCombineMlpPost(s: *const Store, rows: u32) bool {
        if (!s.fused_epi) return false;
        const u = s.units orelse return false;
        const dw = &(u.decode_w4 orelse return false);
        return dw.canCombineMlpPost(rows);
    }
    pub fn hasGroupCompactFast(s: *const Store, pairs: u32) bool {
        const u = s.units orelse return false;
        return s.epi_fast and u.group_compact_fast != null and pairs > 0 and pairs <= epi_fast_max_pairs and s.experts <= max_experts;
    }
    pub fn hasGroupPar(s: *const Store, rows: u32, pairs: u32) bool {
        const u = s.units orelse return false;
        return (s.usesPrefillW6(rows) or s.usesPrefillW3(rows)) and u.group_par and u.load_sort != null and load_sort_mod.canUse(pairs, s.experts);
    }
    pub fn encodeGroupPar(s: *const Store, e: mtl.ComputeEncoder, ids: View, g: Groups, pairs: u32, rows: u32) void {
        _ = rows;
        const u = &s.units.?;
        u.load_sort.?.encodeGroupParCompact(e, .{ .buf = ids.buffer, .off = ids.offset }, .{ .buf = g.counts.buffer, .off = g.counts.offset }, .{ .buf = g.members.buffer, .off = g.members.offset }, u.meta_w3.?, pairs, s.experts, g.cap, s.inter / 32, s.hidden / 32, 7);
    }
    pub fn hasLoadSort(s: *const Store, rows: u32, pairs: u32) bool {
        const u = s.units orelse return false;
        return s.usesPrefillW3(rows) and !u.group_par and u.load_sort != null and load_sort_mod.canUse(pairs, s.experts);
    }
    pub fn encodeLoadSort(s: *const Store, e: mtl.ComputeEncoder, ids: View, g: Groups, pairs: u32) void {
        const u = &s.units.?;
        u.load_sort.?.encodeGroupSortCompact(e, .{ .buf = ids.buffer, .off = ids.offset }, .{ .buf = g.counts.buffer, .off = g.counts.offset }, .{ .buf = g.members.buffer, .off = g.members.offset }, u.meta_w3.?, pairs, s.experts, g.cap, s.inter / 32, s.hidden / 32);
    }

    /// Single-launch fused group + EXL3 compact (no trailing barrier so caller can overlap gate/up rotations).
    pub fn encodeGroupCompactFast(s: *const Store, e: mtl.ComputeEncoder, ids: View, g: Groups, pairs: u32) void {
        const u = &s.units.?;
        e.setPipeline(u.group_compact_fast.?);
        e.setBuffer(ids.buffer, ids.offset, 0);
        e.setBuffer(g.counts.buffer, g.counts.offset, 1);
        e.setBuffer(g.members.buffer, g.members.offset, 2);
        e.setBuffer(u.meta, 0, 3);
        e.setValue(GroupCompactArgs{
            .pairs = pairs,
            .cap = g.cap,
            .experts = s.experts,
            .gu_tiles = s.inter / 32,
            .down_tiles = s.hidden / 32,
        }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// Launches indexed gate and up rotate_in concurrently alongside group+compact when unhoisted and <= 512 pairs.
    pub fn encodeParGateUpRotates(s: *const Store, e: mtl.ComputeEncoder, layer: usize, x: View, ids: View, rows: u32) !bool {
        const pairs = std.math.mul(u32, rows, s.topk) catch return false;
        if (!s.epi_fast or !s.fused_epi or s.up_x == 0 or pairs == 0 or pairs > epi_fast_max_pairs) return false;
        if (s.hoists(layer, rows)) return false;
        const u = s.units orelse return false;
        if (u.swiglu_epi == null) return false;
        const g_exp = s.expertsAt(layer, 0);
        const u_exp = s.expertsAt(layer, 1);
        if (!exl3.descriptorsAligned4(g_exp) or !exl3.descriptorsAligned4(u_exp)) return false;
        s.declareWeightResources(e);
        try exl3.encodeRotateIndexed(&s.proj, e, g_exp, x, ids, plane(s, s.planes[4]), pairs, s.topk, s.hidden);
        try exl3.encodeRotateIndexed(&s.proj, e, u_exp, x, ids, plane(s, s.up_x), pairs, s.topk, s.hidden);
        return true;
    }

    /// Whether encode should take the tensor-unit grouped path at this row count.
    pub fn wantsUnits(s: *const Store, rows: u32) bool {
        const u = s.units orelse return false;
        const pairs = std.math.mul(u32, rows, s.topk) catch return false;
        return pairs != 0 and rows <= u.group_cap and pairs <= plan.max_group_pairs and s.experts <= plan.max_group_experts;
    }

    pub fn scratchBytes(s: *const Store) u64 {
        return s.scratch.length();
    }

    pub fn deinit(s: *Store) void {
        if (s.units) |*u| u.deinit();
        s.scratch.deinit();
        s.descriptors.deinit();
        s.swiglu.deinit();
        s.combine.deinit();
        s.proj.deinit();
        s.allocator.free(s.hoist);
        s.allocator.free(s.formats);
        s.allocator.free(s.weight_bufs);
    }

    /// Whether this layer's gate and up rotate-ins are hoisted at this row count.
    pub fn hoists(s: *const Store, layer: usize, rows: u32) bool {
        if (layer >= s.layers or s.hoist[layer] == null or rows == 0 or rows > s.max_rows or !s.wantsUnits(rows)) return false;
        return exl3.descriptorsAligned4(s.expertsAt(layer, 0)) and exl3.descriptorsAligned4(s.expertsAt(layer, 1));
    }

    /// The hoisted gate and up rotate-ins, for the caller's router barrier group: they read only the normed rows.
    pub fn encodeRotates(s: *const Store, e: mtl.ComputeEncoder, layer: usize, x: View, rows: u32) !bool {
        if (!s.hoists(layer, rows)) return false;
        const h = s.hoist[layer].?;
        const rot_rows: usize = if (s.rot_row) rows else @as(usize, rows) * s.topk;
        const rot_rep: usize = if (s.rot_row) 1 else s.topk;
        try exl3.encodeRotateShared(&s.proj, e, h.gate, h.signs, x, plane(s, s.planes[4]), s.hidden, rot_rows, rot_rep, s.hidden);
        try exl3.encodeRotateShared(&s.proj, e, h.up, h.signs, x, plane(s, s.up_x), s.hidden, rot_rows, rot_rep, s.hidden);
        return true;
    }

    pub const encode = enc_mod.encode;
    pub const encodeWithPost = enc_mod.encodeWithPost;
    pub const run = enc_mod.run;
};

comptime {
    if (exl3.units_w3_gu_arg_word != plan.w3_gu_arg_word or exl3.units_w3_down_arg_word != plan.w3_down_arg_word or
        exl3.units_w3_work_word != plan.w3_work_word or exl3.units_w3_meta_words != plan.w3_meta_words)
        @compileError("Wave 3 EXL3 meta ABI drift");
}

test "inkling2 exl3 store geometry mirrors the packed store's limits" {
    try std.testing.expect(@sizeOf(CombineArgs) == 16);
    try std.testing.expect(@sizeOf(SwigluArgs) == 16);
    try std.testing.expectEqual(@as(usize, 3), proj_names.len);
}
