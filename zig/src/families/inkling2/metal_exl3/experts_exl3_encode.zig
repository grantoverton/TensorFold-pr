//! EXL3 routed expert Metal dispatch encoding for decode, verify and prefill paths.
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
const Groups = uload.Groups;
const CombineArgs = base.CombineArgs;
const SwigluArgs = base.SwigluArgs;
const CompactArgs = base.CompactArgs;
const GroupCompactArgs = base.GroupCompactArgs;
const combine_threads = base.combine_threads;
const max_width = base.max_width;
const max_experts = base.max_experts;
const max_topk = base.max_topk;
const epi_fast_max_pairs = base.epi_fast_max_pairs;
const prefill_once_below = base.prefill_once_below;
const plane = env_mod.plane;
const checkView = env_mod.checkView;
const overlap = env_mod.overlap;
const bind = env_mod.bind;
const v3Threads = env_mod.v3Threads;
const traceDispatches = env_mod.traceDispatches;

/// Encode BF16 projections for active IDs, weighted by FP32 route scores, without submitting.
pub fn encode(s: *const Store, st: *stage_prof.Stages, physical_layer: u32, x: View, ids: View, weights: View, out: View, rows: u32, group_plan: ?Groups) !void {
    _ = try s.encodeWithPost(st, physical_layer, x, ids, weights, out, rows, group_plan, null, null);
}
pub fn encodeWithPost(
    s: *const Store,
    st: *stage_prof.Stages,
    physical_layer: u32,
    x: View,
    ids: View,
    weights: View,
    out: View,
    rows: u32,
    group_plan: ?Groups,
    mlp_post: ?decode_w4_mod.CombineMlpPost,
    combine_override: ?CombineOverride,
) !bool {
    var e = st.enc();
    if (rows == 0 or rows > s.max_rows or @as(usize, physical_layer) >= s.layers) return error.ExpertDispatch;
    const pairs = rows * s.topk;
    const row_bytes = @as(usize, rows) * s.hidden * @sizeOf(u16);
    const route_bytes = @as(usize, pairs) * @sizeOf(u32);
    try checkView(x, row_bytes, 2);
    try checkView(out, row_bytes, 2);
    try checkView(ids, route_bytes, 4);
    try checkView(weights, route_bytes, 4);
    if (overlap(out, row_bytes, x, row_bytes) or overlap(out, row_bytes, ids, route_bytes) or
        overlap(out, row_bytes, weights, route_bytes)) return error.ExpertAliasing;
    // The descriptors reach their weights through GPU addresses: mark every shard they can name.
    if (!st.weights_declared) s.declareWeightResources(e);
    const layer = @as(usize, physical_layer);
    const gy = plane(s, s.planes[0]);
    const uy = plane(s, s.planes[1]);
    const ay = plane(s, s.planes[2]);
    const dy = plane(s, s.planes[3]);
    const sc = plane(s, s.planes[4]);
    var gu_units: ?exl3.UnitsLaunch = null;
    var down_units: ?exl3.UnitsLaunch = null;
    var gate_units = false;
    var up_units = false;
    var down_take_units = false;
    var swiglu_epi: ?mtl.Pipeline = null;
    var swiglu_rot_epi: ?mtl.Pipeline = null;
    var swiglu_rot_is_fast = false;
    var swiglu_rot_is_zero = false;
    var combine_epi: ?mtl.Pipeline = null;
    var combine_is_fast = false;
    var combine_is_zero = false;
    var rotated_gu = false;
    if (group_plan) |g| {
        if (s.units) |*u| {
            if (pairs <= plan.max_group_pairs) {
                const use_w6 = s.usesPrefillW6(rows);
                const use_w3 = s.usesPrefillW3(rows);
                const use_work = use_w6 or use_w3;
                const meta_buf = if (use_work) u.meta_w3.? else u.meta;
                const gu_arg: u32 = if (use_work) exl3.units_w3_gu_arg_word else exl3.units_gu_arg_word;
                const down_arg: u32 = if (use_work) exl3.units_w3_down_arg_word else exl3.units_down_arg_word;
                const act_word: u32 = if (use_work) exl3.units_w3_work_word else exl3.units_active_word;
                if (!g.compacted or (use_work and !g.w3_compacted)) {
                    e.setPipeline(if (use_w6) u.compact_w6.? else if (use_w3) u.compact_w3.? else u.compact);
                    e.setBuffer(g.counts.buffer, g.counts.offset, 0);
                    e.setBuffer(meta_buf, 0, 1);
                    const tile_w: u32 = if (s.usesPrefillV2(rows)) 64 else 32;
                    e.setValue(CompactArgs{ .experts = s.experts, .gu_tiles = s.inter / tile_w, .down_tiles = s.hidden / tile_w }, 2);
                    e.dispatchThreads(mtl.Size.of(32, 1, 1), mtl.Size.of(32, 1, 1));
                    e.barrier();
                    e = try st.boundary(.x_compact);
                }
                if (st.split) st.active += meta_buf.slice(u32, if (use_work) exl3.units_w3_meta_words else exl3.units_meta_words)[gu_arg + 1];
                gate_units = exl3.descriptorsAligned4(s.expertsAt(layer, 0));
                up_units = exl3.descriptorsAligned4(s.expertsAt(layer, 1));
                down_take_units = exl3.descriptorsAligned4(s.expertsAt(layer, 2));
                rotated_gu = g.rotated_gu;
                if (s.fused_epi) {
                    swiglu_epi = u.swiglu_epi;
                    if (s.fuse_swiglu_rot) {
                        if (s.epi_zero and u.swiglu_rot_zero != null) {
                            swiglu_rot_epi = u.swiglu_rot_zero;
                            swiglu_rot_is_zero = true;
                        } else if (s.epi_fast and u.swiglu_rot_fast != null) {
                            swiglu_rot_epi = u.swiglu_rot_fast;
                            swiglu_rot_is_fast = true;
                        } else swiglu_rot_epi = u.swiglu_rot_epi;
                    }
                    if (s.epi_zero and u.combine_zero != null) {
                        combine_epi = u.combine_zero;
                        combine_is_zero = true;
                    } else if (s.epi_fast and u.combine_fast != null) {
                        combine_epi = u.combine_fast;
                        combine_is_fast = true;
                    } else combine_epi = u.combine_epi;
                }
                if (gate_units or up_units) {
                    gu_units = .{ .pipeline = u.gu, .counts = g.counts, .members = g.members, .meta = meta_buf, .arg_word = gu_arg, .active_word = act_word, .cap = g.cap, .experts = s.experts };
                }
                if (down_take_units) {
                    down_units = .{ .pipeline = u.down, .counts = g.counts, .members = g.members, .meta = meta_buf, .arg_word = down_arg, .active_word = act_word, .cap = g.cap, .experts = s.experts };
                }
            }
        }
    }
    // A fused epilogue consumes the fp32 sums planes its skipped rotate_outs left live, so it needs every
    const hoisted = gate_units and up_units and s.hoists(layer, rows);
    const fused_gu = gate_units and up_units and swiglu_epi != null;
    const fused_swiglu_rot = fused_gu and down_take_units and swiglu_rot_epi != null;
    const fused_down = down_take_units and combine_epi != null;
    const pre_rot = !hoisted and rotated_gu and gate_units and up_units and fused_gu and s.up_x != 0 and pairs <= epi_fast_max_pairs;
    const par = (hoisted and fused_gu and s.gu_par) or (pre_rot and !st.split);
    const gate_rows: exl3.Rows = .{
        .count = @intCast(pairs),
        .x_stride = @intCast(s.hidden),
        .y_stride = @intCast(s.inter),
        .output = .bf16,
        .routes = .{ .ids = ids, .repeat = @intCast(s.topk) },
    };
    const v3_gu_pipe = if (s.units_v3_gu and s.units_v3 != 0 and rows <= 64 and gate_units and up_units and (hoisted or pre_rot) and fused_gu and gu_units != null and gu_units.?.active_word == exl3.units_active_word) s.unitsV3GuPipeline(layer, rows) else null;
    if (v3_gu_pipe) |gu_disp| {
        const gu_pipe = gu_disp.pipeline;
        const ul = gu_units.?;
        const x_div: u32 = if (hoisted and s.rot_row) s.topk else 1;
        const sums_off = s.planes[4] + ((@as(usize, pairs) * s.hidden * 2 + 15) & ~@as(usize, 15));
        const UnitsArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };
        e.setPipeline(gu_pipe);
        bind(e, &.{ sc, plane(s, s.up_x), .{ .buffer = s.proj.lut }, s.expertsAt(layer, 0).descriptors, s.expertsAt(layer, 1).descriptors, ul.counts, ul.members });
        e.setBuffer(ul.meta, @as(usize, ul.active_word) * @sizeOf(u32), 7);
        e.setBuffer(s.scratch, sums_off, 8);
        e.setBuffer(s.scratch, sums_off + @as(usize, pairs) * s.inter * 4, 9);
        e.setValue(UnitsArgs{ .k = s.hidden, .n = s.inter, .cap = ul.cap, .experts = ul.experts | (if (x_div > 1) (x_div << 16) else 0) }, 10);
        e.dispatchIndirect(ul.meta, @as(usize, exl3.units_gu2_arg_word) * @sizeOf(u32), .{ .width = gu_disp.threads });
        e.barrier();
    } else {
        if (gate_units) {
            var ul = gu_units.?;
            const disp = s.unitsDispatch(layer, 0, rows);
            ul.pipeline = disp.pipeline;
            ul.threads = disp.threads;
            ul.rotate_out = !fused_gu;
            ul.rotate_in = !(hoisted or pre_rot);
            ul.barriers = !par;
            if (hoisted and s.rot_row) ul.x_row_div = s.topk;
            try exl3.encodeUnitsIndexed(&s.proj, e, s.expertsAt(layer, 0), x, gy, sc, gate_rows, ul);
        } else try exl3.encodeIndexed(&s.proj, e, s.expertsAt(layer, 0), x, gy, sc, gate_rows);
        if (!par) {
            e = try st.boundary(.x_gate);
        }
        if (up_units) {
            var ul = gu_units.?;
            const disp = s.unitsDispatch(layer, 1, rows);
            ul.pipeline = disp.pipeline;
            ul.threads = disp.threads;
            ul.rotate_out = !fused_gu;
            if (fused_gu) ul.sums_shift = @as(usize, pairs) * s.inter * 4;
            if (hoisted or pre_rot) {
                ul.rotate_in = false;
                ul.x_shift = s.up_x - s.planes[4];
                if (hoisted and s.rot_row) ul.x_row_div = s.topk;
            }
            try exl3.encodeUnitsIndexed(&s.proj, e, s.expertsAt(layer, 1), x, uy, sc, gate_rows, ul);
        } else try exl3.encodeIndexed(&s.proj, e, s.expertsAt(layer, 1), x, uy, sc, gate_rows);
    }
    e = try st.boundary(.x_up);
    if (fused_swiglu_rot) {
        // rotate_out(gate/up) + SwiGLU + rotate_in(down) in one launch, writing rotated half directly to down_x.
        const sums_off = s.planes[4] + ((@as(usize, pairs) * s.hidden * 2 + 15) & ~@as(usize, 15));
        const sums_g = plane(s, sums_off);
        const sums_u = plane(s, sums_off + @as(usize, pairs) * s.inter * 4);
        const down_x = plane(s, s.down_x);
        const pfast_sr = if (rows > 64 and s.units != null) s.units.?.swiglu_rot_pfast else null;
        e.setPipeline(pfast_sr orelse swiglu_rot_epi.?);
        bind(e, &.{ sums_g, sums_u, s.expertsAt(layer, 0).descriptors, s.expertsAt(layer, 1).descriptors, s.expertsAt(layer, 2).descriptors, ids, down_x });
        e.setValue(SwigluArgs{ .pairs = pairs, .inter = s.inter, .gate_cap = s.gate_cap, .up_cap = s.up_cap }, 7);
        if (pfast_sr != null or swiglu_rot_is_fast) {
            e.dispatchGroups(mtl.Size.of(s.inter / 128, (pairs + 3) / 4, 1), mtl.Size.of(128, 1, 1));
        } else if (swiglu_rot_is_zero) {
            e.dispatchGroups(mtl.Size.of(s.inter / 128, pairs, 1), mtl.Size.of(32, 1, 1));
        } else {
            e.dispatchGroups(mtl.Size.of(s.inter / 128, pairs, 1), mtl.Size.of(64, 1, 1));
        }
    } else if (fused_gu) {
        // rotate_out(gate) + rotate_out(up) + SwiGLU in one launch over the two sums planes.
        const sums_off = s.planes[4] + ((@as(usize, pairs) * s.hidden * 2 + 15) & ~@as(usize, 15));
        const sums_g = plane(s, sums_off);
        const sums_u = plane(s, sums_off + @as(usize, pairs) * s.inter * 4);
        e.setPipeline(swiglu_epi.?);
        bind(e, &.{ sums_g, sums_u, s.expertsAt(layer, 0).descriptors, s.expertsAt(layer, 1).descriptors, ids, ay });
        e.setValue(SwigluArgs{ .pairs = pairs, .inter = s.inter, .gate_cap = s.gate_cap, .up_cap = s.up_cap }, 6);
        e.dispatchGroups(mtl.Size.of(s.inter / 128, pairs, 1), mtl.Size.of(64, 1, 1));
    } else {
        e.setPipeline(s.swiglu);
        bind(e, &.{ gy, uy, ay });
        e.setValue(SwigluArgs{ .pairs = pairs, .inter = s.inter, .gate_cap = s.gate_cap, .up_cap = s.up_cap }, 3);
        e.dispatchThreads(mtl.Size.of(std.math.mul(u32, pairs, s.inter) catch return error.ExpertDispatch, 1, 1), mtl.Size.of(combine_threads, 1, 1));
    }
    e.barrier();
    e = try st.boundary(.x_swiglu);
    const down_rows: exl3.Rows = .{
        .count = @intCast(pairs),
        .x_stride = @intCast(s.inter),
        .y_stride = @intCast(s.hidden),
        .output = .bf16,
        .routes = .{ .ids = ids, .repeat = 1 },
    };
    if (down_take_units) {
        var ul = down_units.?;
        const disp = s.unitsDispatch(layer, 2, rows);
        ul.pipeline = disp.pipeline;
        ul.threads = disp.threads;
        ul.rotate_out = !fused_down;
        if (fused_swiglu_rot) {
            ul.rotate_in = false;
            ul.x_shift = s.down_x - s.planes[4];
        }
        try exl3.encodeUnitsIndexed(&s.proj, e, s.expertsAt(layer, 2), ay, dy, sc, down_rows, ul);
    } else try exl3.encodeIndexed(&s.proj, e, s.expertsAt(layer, 2), ay, dy, sc, down_rows);
    e = try st.boundary(.x_down);
    var post_done = false;
    if (fused_down) {
        const sums_off = s.planes[4] + ((@as(usize, pairs) * s.inter * 2 + 15) & ~@as(usize, 15));
        const sums_d = plane(s, sums_off);
        const pfast_cb = if (rows > 64 and s.units != null) s.units.?.combine_pfast else null;
        if (mlp_post) |post| if (pfast_cb == null and rows <= decode_w4_mod.max_rows) {
            if (s.units) |*u| if (u.decode_w4) |*dw| if (dw.canCombineMlpPost(rows)) {
                if (st.split) for (s.weight_bufs) |b| e.useResource(b, mtl.ResourceUsage.read);
                const desc = s.expertsAt(layer, 2).descriptors;
                dw.encodeCombineMlpPost(
                    e,
                    .{ .buf = sums_d.buffer, .off = sums_d.offset },
                    .{ .buf = desc.buffer, .off = desc.offset },
                    .{ .buf = ids.buffer, .off = ids.offset },
                    .{ .buf = weights.buffer, .off = weights.offset },
                    post,
                    s.topk,
                    s.hidden,
                    s.experts,
                );
                post_done = true;
            };
        };
        if (!post_done) {
            const use_ov = (pfast_cb == null and combine_override != null);
            e.setPipeline(if (use_ov) combine_override.?.pipeline else (pfast_cb orelse combine_epi.?));
            bind(e, &.{ sums_d, s.expertsAt(layer, 2).descriptors, ids, weights, out });
            e.setValue(CombineArgs{ .rows = rows, .topk = s.topk, .hidden = s.hidden, .experts = s.experts }, 5);
            if (use_ov) {
                e.dispatchGroups(mtl.Size.of(s.hidden / 128, rows, 1), mtl.Size.of(combine_override.?.threads, 1, 1));
            } else if (pfast_cb != null) {
                e.dispatchGroups(mtl.Size.of(s.hidden / 128, (rows + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            } else if (combine_is_zero) {
                e.dispatchGroups(mtl.Size.of(s.hidden / 128, rows, 1), mtl.Size.of(32, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(s.hidden / 128, rows, 1), mtl.Size.of(if (combine_is_fast) 128 else 256, 1, 1));
            }
        }
    } else {
        e.setPipeline(s.combine);
        bind(e, &.{ dy, ids, weights, out });
        e.setValue(CombineArgs{ .rows = rows, .topk = s.topk, .hidden = s.hidden, .experts = s.experts }, 4);
        e.dispatchThreads(mtl.Size.of(s.hidden, rows, 1), mtl.Size.of(combine_threads, 1, 1));
    }
    e = try st.boundary(.x_combine);
    if (traceDispatches()) {
        // compact(1) + per-projection (rot_in + matmul [+ rotate_out]) + the consumer(1).
        const compact_d: u32 = @intFromBool(group_plan != null and s.units != null and pairs <= plan.max_group_pairs);
        const g_d: u32 = if (gate_units) 2 + @as(u32, @intFromBool(!fused_gu)) else 3;
        const u_d: u32 = if (up_units) 2 + @as(u32, @intFromBool(!fused_gu)) else 3;
        const d_d: u32 = if (down_take_units) (if (fused_swiglu_rot) @as(u32, 1) else 2) + @as(u32, @intFromBool(!fused_down)) else 3;
        const disp = compact_d + g_d + u_d + 1 + d_d + 1;
        std.log.info("exl3 encode: rows={d} pairs={d} dispatches={d} fused_gu={} fused_swiglu_rot={} fused_down={} units={},{},{}", .{ rows, pairs, disp, fused_gu, fused_swiglu_rot, fused_down, gate_units, up_units, down_take_units });
    }
    return post_done;
}

/// Synchronous only for isolated device tests. Inference encodes into the existing serial encoder.
pub fn run(s: *const Store, queue: mtl.Queue, layer: u32, x: View, ids: View, weights: View, out: View, rows: u32, group_plan: ?Groups) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    var st2: stage_prof.Stages = .{ .queue = queue, .split = false, .cb = cb, .e = e };
    // A hoisted layer reads rotate-ins encode does not write; a serial encoder orders them first.
    _ = s.encodeRotates(e, layer, x, rows) catch |err| {
        e.end();
        return err;
    };
    s.encode(&st2, layer, x, ids, weights, out, rows, group_plan) catch |err| {
        e.end();
        return err;
    };
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2 exl3 expert store: {s}", .{msg});
        return error.GpuFailed;
    }
}
