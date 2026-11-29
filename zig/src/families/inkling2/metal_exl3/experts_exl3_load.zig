//! EXL3 routed expert store initialization and checkpoint descriptor packing.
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
const uload = @import("experts_exl3_units_load.zig");
const Store = base.Store;
const LoadOptions = base.LoadOptions;
const max_width = base.max_width;
const max_experts = base.max_experts;
const max_topk = base.max_topk;
const max_halves = base.max_halves;
const proj_names = base.proj_names;
const default_group_cap = base.default_group_cap;
const epi_fast_max_pairs = base.epi_fast_max_pairs;
const prefill_once_below = base.prefill_once_below;
const combine_threads = base.combine_threads;
const Units = uload.Units;
const UnitsFlags = uload.UnitsFlags;
const loadUnits = uload.loadUnits;
const loadPreM5Units = uload.loadPreM5Units;
const matrix = env_mod.matrix;
const collect = env_mod.collect;
const reserve = env_mod.reserve;
const plane = env_mod.plane;
const fusedEpilogues = env_mod.fusedEpilogues;
const traceDispatches = env_mod.traceDispatches;
const rotHoist = env_mod.rotHoist;
const guPar = env_mod.guPar;
const rotRow = env_mod.rotRow;
const sameBytes = env_mod.sameBytes;
const SharedSu = env_mod.SharedSu;
const unitsV2 = env_mod.unitsV2;
const unitsV3 = env_mod.unitsV3;
const unitsV3Gu = env_mod.unitsV3Gu;
const exl3Shift32 = env_mod.exl3Shift32;
const fuseSwigluRot = env_mod.fuseSwigluRot;
const epiFast = env_mod.epiFast;
const prefillEpiFast = env_mod.prefillEpiFast;
const epiZero = env_mod.epiZero;
const monoMs = env_mod.monoMs;
const fastSource = env_mod.fastSource;
const prefillW6Source = env_mod.prefillW6Source;
const loadFormat = env_mod.loadFormat;
const loadPrefillV2 = env_mod.loadPrefillV2;
const loadPrefillW3Gen = env_mod.loadPrefillW3Gen;
const loadPrefillW3 = env_mod.loadPrefillW3;
const loadPrefillW6Gen = env_mod.loadPrefillW6Gen;
const loadPrefillW6 = env_mod.loadPrefillW6;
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
const prefillGroupPar = env_mod.prefillGroupPar;

pub fn load(gpa: std.mem.Allocator, device: mtl.Device, cp: *const ck.Checkpoint, c: *const config.Config, max_rows: u32) !Store {
    return loadWith(gpa, device, cp, c, max_rows, .{});
}

pub fn loadWith(gpa: std.mem.Allocator, d: mtl.Device, cp: *const ck.Checkpoint, c: *const config.Config, max_rows: u32, options: LoadOptions) !Store {
    const t = &c.text;
    if (t.layers == 0 or t.layers > config.max_layers or max_rows == 0 or
        t.hidden == 0 or t.hidden > max_width or t.hidden % 128 != 0 or
        t.expert_inter == 0 or t.expert_inter > max_width or t.expert_inter % 128 != 0 or
        t.experts == 0 or t.experts > max_experts or t.topk == 0 or t.topk > @min(t.experts, max_topk) or
        !std.math.isFinite(t.gate_cap) or t.gate_cap < 0 or !std.math.isFinite(t.up_cap) or t.up_cap < 0)
        return error.ExpertGeometry;
    const pairs = try std.math.mul(u32, max_rows, t.topk);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const count = t.layers * 3 * t.experts;
    const descriptors = try d.buffer(count * @sizeOf(exl3.ExpertDescriptor), mtl.ResourceOptions.shared);
    errdefer descriptors.deinit();
    var bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer bufs.deinit(gpa);
    const table = descriptors.slice(exl3.ExpertDescriptor, count);
    var written: usize = 0;
    const hoist = try gpa.alloc(?SharedSu, t.layers);
    errdefer gpa.free(hoist);
    const formats = try gpa.alloc(u8, t.layers * 3);
    errdefer gpa.free(formats);
    const want_hoist = options.rot_hoist orelse rotHoist();
    const want_rot_row = options.rot_row orelse try rotRow();
    var hoisted_layers: usize = 0;
    for (0..t.layers) |i| {
        var shared: [2]?View = .{ null, null };
        var shared_ok = want_hoist;
        var shared_signs = false;
        for (proj_names, 0..) |pname, p| {
            const k: usize = if (p == 2) t.expert_inter else t.hidden;
            const n: usize = if (p == 2) t.hidden else t.expert_inter;
            for (0..t.experts) |e| {
                const m = try matrix(cp, a, i, e, pname, k, n);
                if (p < 2 and shared_ok) {
                    const signs = m.suh_format == .packed_signs;
                    const bytes = k * 2 / (if (signs) @as(usize, 16) else 1);
                    if (shared[p]) |first| {
                        if (signs != shared_signs or !sameBytes(first, m.suh, bytes)) shared_ok = false;
                    } else if (p == 1 and signs != shared_signs) {
                        shared_ok = false;
                    } else {
                        shared[p] = m.suh;
                        shared_signs = signs;
                    }
                }
                table[written] = try exl3.descriptor(m);
                const halves: u8 = @intCast(table[written].halves);
                if (e == 0) formats[i * 3 + p] = halves else if (formats[i * 3 + p] != halves) {
                    formats[i * 3 + p] = 0;
                }
                written += 1;
                try collect(&bufs, m.trellis.buffer, gpa);
                try collect(&bufs, m.suh.buffer, gpa);
                try collect(&bufs, m.svh.buffer, gpa);
                if (m.bias) |b| try collect(&bufs, b.buffer, gpa);
            }
        }
        hoist[i] = if (shared_ok and shared[0] != null and shared[1] != null) .{ .gate = shared[0].?, .up = shared[1].?, .signs = shared_signs } else null;
        if (hoist[i] != null) hoisted_layers += 1;
    }
    std.debug.assert(written == count);
    if (want_hoist) std.log.info("exl3 rotate hoist: {d} of {d} layers share their gate and up input scales", .{ hoisted_layers, t.layers });
    var proj = try exl3.Pipelines.load(d);
    errdefer proj.deinit();
    const want_fuse_swiglu_rot = options.fuse_swiglu_rot orelse try fuseSwigluRot();
    const want_epi_fast = options.epi_fast orelse try epiFast();
    const want_epi_zero = options.epi_zero orelse try epiZero();
    const want_v3 = options.units_v3 orelse try unitsV3();
    const want_v3_gu = options.units_v3_gu orelse try unitsV3Gu();
    const want_cb_batch = options.decode_cb_batch orelse try cb_w7_mod.cbBatchEnabled();
    const want_small_m = options.small_m orelse try small_m_mod.enabled();
    var units: ?Units = null;
    errdefer if (units) |*u| u.deinit();
    if (d.tensorUnits()) {
        var units_source: []const u8 = options.units_source orelse src.experts_exl3_units;
        // TF_INK_UNITS_CONST_CB=1: a one-codebook pack computes values in registers, no LUT gather.
        var prefixed: ?[]u8 = null;
        defer if (prefixed) |p| gpa.free(p);
        if (try @import("sys").environment.read(u32, "TF_INK_UNITS_CONST_CB", 0) != 0) {
            const first = table[0].codebook;
            const same = for (table) |x| {
                if (x.codebook != first) break false;
            } else true;
            if (same and first < 3) {
                prefixed = try std.fmt.allocPrint(gpa, "#define TF_INK_UNITS_CODEBOOK {d}u\n{s}", .{ first, units_source });
                units_source = prefixed.?;
                std.log.info("exl3 units: TF_INK_UNITS_CONST_CB codebook {d} computed in registers", .{first});
            } else std.log.info("exl3 units: TF_INK_UNITS_CONST_CB needs one codebook across the pack; the LUT stays", .{});
        }
        const cap: u32 = @min(@max(max_rows, default_group_cap), plan.group_cap);
        const k2 = options.k2_fast orelse k2Fast();
        const k3 = options.k3_fast orelse k3Fast();
        const v2 = options.units_v2 orelse try unitsV2();
        const shift32 = options.exl3_shift32 orelse try exl3Shift32();
        const want_prefill_epi_fast = options.prefill_epi_fast orelse try prefillEpiFast();
        const uflags = UnitsFlags{ .v2 = v2, .v3 = want_v3, .v3_gu = want_v3_gu, .small_m = want_small_m, .cb_batch = want_cb_batch, .fuse_swiglu_rot = want_fuse_swiglu_rot, .epi_fast = want_epi_fast, .prefill_epi_fast = want_prefill_epi_fast, .epi_zero = want_epi_zero };
        if (k2 or k3 or v2 or want_v3 != 0 or want_small_m or shift32 or want_fuse_swiglu_rot or want_epi_fast or want_prefill_epi_fast or want_epi_zero) {
            // The prefixed copy lives only until the library has compiled.
            const fast = try fastSource(gpa, k2, k3, false, false, 0, false, false, false, false, v2, shift32, want_fuse_swiglu_rot, want_epi_fast, want_prefill_epi_fast, want_epi_zero, want_v3 != 0, want_small_m, units_source);
            defer gpa.free(fast);
            if (k2) std.log.info("exl3 units: TF_INK_K2_FAST halves-4 fast decode compiled in", .{});
            if (k3) std.log.info("exl3 units: TF_INK_K3_FAST halves-6 fast decode compiled in", .{});
            if (v2) std.log.info("exl3 units: TF_INK_UNITS_V2 lean 16-row-band decode/verify kernel compiled in", .{});
            if (want_v3 != 0) std.log.info("exl3 units: TF_INK_UNITS_V3={d} (v3_gu={}) M=8 fast-path decode/verify kernel compiled in", .{ want_v3, want_v3_gu });
            if (want_small_m) std.log.info("exl3 units: TF_INK_EXL3_DECODE_SMALL_M compact-TG 1KB-8KB single-band V3 kernels compiled in (rows<=8)", .{});
            if (shift32) std.log.info("exl3 units: TF_INK_EXL3_SHIFT32 32-bit funnel trellis extract compiled in", .{});
            if (want_fuse_swiglu_rot) std.log.info("exl3 units: TF_INK_EXL3_FUSE_SWIGLU_ROT fused SwiGLU + down rotate_in compiled in", .{});
            if (want_epi_fast) std.log.info("exl3 units: TF_INK_EXL3_EPI_FAST fast epilogues, group+compact and parallel gate/up compiled in", .{});
            if (want_epi_zero) std.log.info("exl3 units: TF_INK_EXL3_EPI_ZERO zero-TG 1-SG swiglu_rot + combine compiled in", .{});
            if (want_prefill_epi_fast) std.log.info("exl3 units: TF_INK_EXL3_PREFILL_EPI_FAST zero-TG 4-SG swiglu_rot + combine compiled in", .{});
            units = try loadUnits(d, fast, t.experts, cap, uflags);
        } else units = try loadUnits(d, units_source, t.experts, cap, uflags);
        const k4 = options.k4_fast orelse k4Fast();
        const k6 = options.k6_fast orelse k6Fast();
        const prefetch = options.units_prefetch orelse try unitsPrefetch();
        const want_once = options.prefill_once orelse try prefillOnce();
        const want_pv2 = options.prefill_v2 orelse try prefillV2();
        const want_w3 = options.prefill_w3 orelse try prefillW3();
        const want_w6 = options.prefill_w6 orelse try prefillW6();
        const want_group_par = options.prefill_group_par orelse try prefillGroupPar();
        if (want_rot_row and want_hoist) std.log.info("exl3 units: TF_INK_EXL3_ROT_ROW row-indexed hoisted gate/up rotate-in enabled", .{});
        if (want_once) {
            const once_gen = try fastSource(gpa, k2, k3, false, false, 0, false, true, false, false, false, shift32, false, false, false, false, false, false, units_source);
            defer gpa.free(once_gen);
            units.?.prefill = try loadFormat(d, once_gen, 0, false, false);
            std.log.info("exl3 units: TF_INK_EXL3_PREFILL_ONCE decode-once kernels compiled for launches over {d} rows", .{prefill_once_below});
        }
        if (want_pv2) {
            const pv2_gen = try fastSource(gpa, false, false, false, false, 0, false, false, true, false, false, false, false, false, false, false, false, false, units_source);
            defer gpa.free(pv2_gen);
            units.?.prefill_v2 = try loadPrefillV2(d, pv2_gen);
            std.log.info("exl3 units: TF_INK_EXL3_PREFILL_V2 64-col double-buffered kernel compiled for launches over {d} rows", .{prefill_once_below});
        }
        if (want_w3) {
            const w3_gen = try fastSource(gpa, false, false, false, false, 0, false, false, false, true, false, false, false, false, false, false, false, false, units_source);
            defer gpa.free(w3_gen);
            const gen = try loadPrefillW3Gen(d, w3_gen);
            units.?.prefill_w3 = gen.kernel;
            units.?.compact_w3 = gen.compact;
            units.?.meta_w3 = try d.buffer(exl3.units_w3_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
            std.log.info("exl3 units: TF_INK_EXL3_PREFILL_W3 split-M 8KB-TG NAX kernel compiled for launches over {d} rows", .{prefill_once_below});
        }
        const want_load_sort = try @import("sys").environment.read(bool, "TF_INK_EXL3_PREFILL_LOAD_SORT", false);
        if ((want_group_par and (want_w6 or want_w3)) or (want_load_sort and want_w3)) {
            units.?.load_sort = try load_sort_mod.Pipelines.load(d);
            units.?.group_par = want_group_par;
            if (want_group_par) {
                std.log.info("exl3 units: TF_INK_EXL3_PREFILL_GROUP_PAR enabled (32-TG parallel group + natural-order compact)", .{});
            } else {
                std.log.info("exl3 units: TF_INK_EXL3_PREFILL_LOAD_SORT enabled (32-TG parallel group + LPT load-sorted W3 compact)", .{});
            }
        }
        if (want_w6) {
            const w6_gen = try plan.prefillW6Source(gpa, 0, false, units_source);
            defer gpa.free(w6_gen);
            const gen = try loadPrefillW6Gen(d, w6_gen);
            units.?.prefill_w6 = gen.kernel;
            units.?.compact_w6 = gen.compact;
            if (units.?.meta_w3 == null) units.?.meta_w3 = try d.buffer(exl3.units_w3_meta_words * @sizeOf(u32), mtl.ResourceOptions.shared);
            std.log.info("exl3 units: TF_INK_EXL3_PREFILL_W6 trellis-prefetched unrolled 8KB-TG 0-ULP NAX kernel compiled over {d} rows", .{prefill_once_below});
        }
        if (options.units_per_halves orelse unitsPerHalves()) {
            const u = &units.?;
            const t0 = monoMs();
            var made: usize = 0;
            var mixed: usize = 0;
            for (formats) |h| {
                if (h == 0) mixed += 1;
                if (h == 0 or u.per_halves[h] != null) continue;
                const pf = prefetch and ((k2 and h == 4) or (k6 and h == 6) or (k4 and h == 8));
                if (pf) std.log.info("exl3 units: TF_INK_UNITS_PREFETCH one-step raw-word prefetch in the halves-{d} kernels", .{h});
                const one = try fastSource(gpa, k2 and h == 4, k3 and h == 6, k4 and h == 8, k6 and h == 6, h, pf, false, false, false, v2, shift32, false, false, false, false, want_v3 != 0, want_small_m, units_source);
                if (k4 and h == 8) std.log.info("exl3 units: TF_INK_K4_FAST halves-8 fast decode compiled into the halves-8 kernels", .{});
                if (k6 and h == 6) std.log.info("exl3 units: TF_INK_K6_FAST halves-6 constant-shift decode compiled into the halves-6 kernels", .{});
                defer gpa.free(one);
                u.per_halves[h] = try loadFormat(d, one, want_v3, want_v3_gu, want_small_m);
                if (want_once) {
                    const once_h = try fastSource(gpa, k2 and h == 4, k3 and h == 6, k4 and h == 8, k6 and h == 6, h, pf, true, false, false, false, shift32, false, false, false, false, false, false, units_source);
                    defer gpa.free(once_h);
                    u.prefill_halves[h] = try loadFormat(d, once_h, 0, false, false);
                }
                if (want_pv2) {
                    const pv2_h = try fastSource(gpa, false, false, false, false, h, false, false, true, false, false, false, false, false, false, false, false, false, units_source);
                    defer gpa.free(pv2_h);
                    u.prefill_v2_halves[h] = try loadPrefillV2(d, pv2_h);
                }
                if (want_w3) {
                    const w3_h = try fastSource(gpa, false, false, false, false, h, false, false, false, true, false, false, false, false, false, false, false, false, units_source);
                    defer gpa.free(w3_h);
                    u.prefill_w3_halves[h] = try loadPrefillW3(d, w3_h);
                }
                if (want_w6) {
                    const w6_h = try plan.prefillW6Source(gpa, h, false, units_source);
                    defer gpa.free(w6_h);
                    u.prefill_w6_halves[h] = try loadPrefillW6(d, w6_h);
                }
                made += 1;
            }
            std.log.info("exl3 units: TF_INK_UNITS_PER_HALVES compiled kernels for {d} expert formats in {d} ms; {d} of {d} launches mix formats and keep the general kernels", .{ made, monoMs() - t0, mixed, formats.len });
        } else {
            if (k4) std.log.info("exl3 units: TF_INK_K4_FAST needs TF_INK_UNITS_PER_HALVES=1; the halves-8 fast decode is not compiled", .{});
            if (k6) std.log.info("exl3 units: TF_INK_K6_FAST needs TF_INK_UNITS_PER_HALVES=1; the halves-6 constant-shift decode is not compiled", .{});
            if (prefetch) std.log.info("exl3 units: TF_INK_UNITS_PREFETCH needs TF_INK_UNITS_PER_HALVES=1; the prefetch loops are not compiled", .{});
        }
    } else if (options.units_source == null) {
        var hdr = std.ArrayList(u8).empty;
        defer hdr.deinit(gpa);
        var const_cb = false;
        if (try @import("sys").environment.read(u32, "TF_INK_UNITS_CONST_CB", 0) != 0) {
            const first = table[0].codebook;
            const same = for (table) |x| {
                if (x.codebook != first) break false;
            } else true;
            if (same and first < 3) {
                var cb_buf: [64]u8 = undefined;
                try hdr.appendSlice(gpa, try std.fmt.bufPrint(&cb_buf, "#define TF_INK_UNITS_CODEBOOK {d}u\n", .{first}));
                const_cb = true;
            }
        }
        const pm5_epi_zero = true;
        const pm5_v3_gu = true;
        if (want_fuse_swiglu_rot) try hdr.appendSlice(gpa, "#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1\n");
        if (pm5_epi_zero) try hdr.appendSlice(gpa, "#define TF_INK_EXL3_EPI_ZERO 1\n");
        try hdr.appendSlice(gpa, src.experts_exl3_pre_m5);
        const cap: u32 = @min(@max(max_rows, default_group_cap), plan.group_cap);
        const pm5_flags = UnitsFlags{
            .v3_gu = pm5_v3_gu,
            .cb_batch = want_cb_batch,
            .fuse_swiglu_rot = want_fuse_swiglu_rot,
            .epi_zero = pm5_epi_zero,
        };
        units = try loadPreM5Units(d, hdr.items, t.experts, cap, pm5_flags);
        std.log.info("exl3 pre-M5: Metal 3 simdgroup_matrix grouped EXL3 active (128 thr, 6.2KB TG, const_cb={}, v3_gu={}, epi_zero={})", .{ const_cb, units.?.v3_gu != null, units.?.swiglu_rot_zero != null });
    }
    var compile = mtl.CompileOptions.mlx();
    compile.math_functions = .precise;
    const lib = try mtl.Library.fromSource(d, options.source, compile);
    defer lib.deinit();
    const combine = try mtl.Pipeline.init(d, lib, "inkling2_exp_combine", false);
    errdefer combine.deinit();
    const swiglu = try mtl.Pipeline.init(d, lib, "inkling2_exp_swiglu", false);
    errdefer swiglu.deinit();
    if (combine.maxThreads() < combine_threads or combine.simdWidth() != 32 or swiglu.maxThreads() < combine_threads)
        return error.ExpertLaunchLimit;
    const inter: usize = t.expert_inter;
    const hidden: usize = t.hidden;
    var cursor: usize = 0;
    const gate_y = reserve(&cursor, @as(usize, pairs) * inter * 2);
    const up_y = reserve(&cursor, @as(usize, pairs) * inter * 2);
    const act = reserve(&cursor, @as(usize, pairs) * inter * 2);
    const down_y = reserve(&cursor, @as(usize, pairs) * hidden * 2);
    // The fused gate/up epilogue needs a second gu sums plane so up's sums don't clobber gate's.
    const exl3_need = @max(try exl3.scratchBytes(hidden, inter, pairs) + @as(usize, pairs) * inter * 4, try exl3.scratchBytes(inter, hidden, pairs));
    const exl3_off = reserve(&cursor, exl3_need);
    // Separate up rotate-in plane for hoisted or TF_INK_EXL3_EPI_FAST overlapped gate/up passes.
    const up_x_pairs: usize = if (want_hoist) pairs else if (want_epi_fast) @min(pairs, epi_fast_max_pairs) else 0;
    const up_x = if (up_x_pairs > 0) reserve(&cursor, (up_x_pairs * hidden * 2 + 15) & ~@as(usize, 15)) else 0;
    // When inter <= hidden, fused down_x reuses exl3_off ahead of sums_g; wider inter gets a disjoint plane.
    const down_x = if (want_fuse_swiglu_rot and inter > hidden) reserve(&cursor, (@as(usize, pairs) * inter * 2 + 15) & ~@as(usize, 15)) else exl3_off;
    if (cursor > d.maxBufferLength()) return error.ExpertScratchTooLarge;
    const scratch = try d.buffer(cursor, if (options.shared_scratch) mtl.ResourceOptions.shared else mtl.ResourceOptions.private);
    errdefer scratch.deinit();
    const weight_bufs = try bufs.toOwnedSlice(gpa);
    errdefer gpa.free(weight_bufs);
    const fused_epi = fusedEpilogues();
    return .{
        .allocator = gpa,
        .descriptors = descriptors,
        .proj = proj,
        .combine = combine,
        .swiglu = swiglu,
        .scratch = scratch,
        .planes = .{ gate_y, up_y, act, down_y, exl3_off },
        .weight_bufs = weight_bufs,
        .units = units,
        .fused_epi = fused_epi,
        .hoist = hoist,
        .formats = formats,
        .up_x = up_x,
        .down_x = down_x,
        .fuse_swiglu_rot = want_fuse_swiglu_rot,
        .epi_fast = want_epi_fast,
        .epi_zero = if (!d.tensorUnits() and units != null and units.?.swiglu_rot_zero != null) true else want_epi_zero,
        .units_v3 = if (!d.tensorUnits() and units != null and units.?.v3_gu != null) 2 else want_v3,
        .units_v3_gu = if (!d.tensorUnits() and units != null and units.?.v3_gu != null) true else want_v3_gu,
        .rot_row = want_rot_row,
        .gu_par = options.gu_par orelse guPar(),
        .hidden = t.hidden,
        .inter = t.expert_inter,
        .experts = t.experts,
        .topk = t.topk,
        .max_rows = max_rows,
        .layers = t.layers,
        .gate_cap = t.gate_cap,
        .up_cap = t.up_cap,
    };
}
