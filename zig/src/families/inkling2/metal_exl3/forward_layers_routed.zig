//! Routed MoE expert and post-attention/MLP dispatch helpers for Inkling 2 Metal EXL3.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const forward_attend = @import("forward_attend.zig");
const glue = @import("glue.zig");
const glue_wide = @import("glue_wide.zig");
const experts = @import("experts.zig");
const exl3x = @import("experts_exl3.zig");
const loop = @import("loop.zig");
const dense_fuse = @import("dense_fuse.zig");
const dense_units = @import("dense_units.zig");
const mv = @import("mv.zig");
const mv_mma = @import("mv_mma.zig");
const state = @import("state.zig");
const conv = @import("forward_conv.zig");
const model_file = @import("model.zig");
const small_fuse = @import("small_fuse.zig");
const prefill_one_tg = @import("prefill_one_tg.zig");
const prefill_conv_res_fuse = @import("prefill_conv_res_fuse.zig");
const pfc = @import("prefill_conv_fast.zig");
const decode_gnr = @import("decode_gate_norm_router.zig");
const decode_loop_w8 = @import("decode_loop_w8.zig");
const decode_aux_w9 = @import("decode_aux_w9.zig");
const decode_tree_conv_w10 = @import("decode_tree_conv_w10.zig");
const decode_gnr_w10 = @import("decode_gnr_w10.zig");
const decode_prep_w10 = @import("decode_prep_w10.zig");
const exl3_w4 = exl3x.decode_w4_mod;
const Model = model_file.Model;
pub const Ref = state.Ref;
pub const Segment = conv.Segment;
pub const Meta = conv.Meta;
pub const declareConvResources = conv.declareConvResources;
pub const prepareConvTables = conv.prepareConvTables;
pub const commitHistories = conv.commitHistories;
pub const hasTree = conv.hasTree;
pub const populateTreeSegs = conv.populateTreeSegs;
pub const commitTreeHistories = conv.commitTreeHistories;
pub const commitTreeKv = conv.commitTreeKv;
const RArgs = extern struct { count: u32, boundary: u32 = 0 };
const NormArgs = extern struct { rows: u32, width: u32, heads: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 };
const base = @import("forward_layers.zig");
const Stages = base.Stages;
const df = base.df;
const r = base.r;
const at = base.at;
const row = base.row;
const x = base.x;
const xv = base.xv;
const l = base.l;
const arRow = base.arRow;
const messageRow = base.messageRow;
const runtime = base.runtime;
const copyBf16 = base.copyBf16;
const captureTap = base.captureTap;
const widen = base.widen;
const norm = base.norm;
const dense = base.dense;
const arMix = base.arMix;
const arMixNorm = base.arMixNorm;
const gatesEachNorm = base.gatesEachNorm;
const residual = base.residual;
const bankAndReset = base.bankAndReset;
const lw8Ref = base.lw8Ref;
const gnrRot = base.gnrRot;

/// The combine's output is written by the last launch: the caller's barrier follows.
pub fn routedExperts(m: *const Model, st: *Stages, s: *state.Scratch, layer: usize, rows: usize, row0: usize, pregrouped: ?exl3x.Groups) !void {
    _ = try routedExpertsWithPost(m, st, s, layer, rows, row0, pregrouped, null);
}

pub fn routedExpertsWithPost(
    m: *const Model,
    st: *Stages,
    s: *state.Scratch,
    layer: usize,
    rows: usize,
    row0: usize,
    pregrouped: ?exl3x.Groups,
    mlp_post: ?exl3_w4.CombineMlpPost,
) !bool {
    var e = st.enc();
    const take_units = if (m.exl3) |*xs| xs.wantsUnits(@intCast(rows)) else false;
    if (!take_units) st.nounits += 1;
    if (m.exl3) |*xs| {
        st.pairs += @as(u64, rows) * xs.topk;
        var groups: ?exl3x.Groups = pregrouped;
        if (take_units and groups == null) {
            const g = xs.groups() orelse return error.ExpertDispatch;
            const pairs = std.math.mul(u32, @intCast(rows), xs.topk) catch return error.ExpertDispatch;
            if (m.fuse_flags.router and pairs <= small_fuse.max_group_pairs) {
                if (xs.unitsMeta()) |meta_v| {
                    small_fuse.groupCompact(
                        &m.small_fuse.?,
                        e,
                        at(s.route_ids, row0 * xs.topk * 4),
                        .{ .buf = g.counts.buffer, .off = g.counts.offset },
                        .{ .buf = g.members.buffer, .off = g.members.offset },
                        .{ .buf = meta_v.buffer, .off = meta_v.offset },
                        pairs,
                        g.cap,
                        xs.experts,
                        xs.inter / 32,
                        xs.hidden / 32,
                    );
                    e.barrier();
                    e = try st.boundary(.x_group);
                    groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true };
                }
            }
            if (groups == null and xs.hasGroupCompactW7(@intCast(rows), pairs)) {
                const r_ids = xv(at(s.route_ids, row0 * xs.topk * 4));
                xs.encodeGroupCompactW7(e, r_ids, g, pairs);
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true };
            }
            if (groups == null and rows <= exl3_w4.max_rows and xs.hasGroupCompact1Tg(@intCast(rows), pairs)) {
                const r_ids = xv(at(s.route_ids, row0 * xs.topk * 4));
                xs.encodeGroupCompact1Tg(e, r_ids, g, pairs);
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true };
            }
            if (groups == null and xs.hasGroupCompactFast(pairs)) {
                const r_ids = xv(at(s.route_ids, row0 * xs.topk * 4));
                xs.encodeGroupCompactFast(e, r_ids, g, pairs);
                const par_rot = try xs.encodeParGateUpRotates(e, layer, xv(at(s.mlp_normed, row0 * state.hidden * 2)), r_ids, @intCast(rows));
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true, .rotated_gu = par_rot };
            }
            if (groups == null and xs.hasGroupPar(@intCast(rows), pairs)) {
                xs.encodeGroupPar(e, xv(at(s.route_ids, row0 * xs.topk * 4)), g, pairs, @intCast(rows));
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true, .w3_compacted = true };
            }
            if (groups == null and xs.hasLoadSort(@intCast(rows), pairs)) {
                xs.encodeLoadSort(e, xv(at(s.route_ids, row0 * xs.topk * 4)), g, pairs);
                e.barrier();
                e = try st.boundary(.x_group);
                groups = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true, .w3_compacted = true };
            }
            if (groups == null) {
                try experts.groupPairs(&m.experts, e, x(at(s.route_ids, row0 * xs.topk * 4)), .{ .buf = g.counts.buffer, .off = g.counts.offset }, .{ .buf = g.members.buffer, .off = g.members.offset }, g.cap, pairs, xs.experts);
                e.barrier();
                e = try st.boundary(.x_group);
                groups = g;
            }
        }
        const comb_ov: ?exl3x.CombineOverride = if (m.decode_aux_w9) |*aw9| if (rows <= decode_aux_w9.max_rows) blk: {
            const o = aw9.combineFor(@intCast(rows));
            break :blk .{ .pipeline = o.pipeline, .threads = o.threads };
        } else null else null;
        return try xs.encodeWithPost(
            st,
            @intCast(layer),
            xv(at(s.mlp_normed, row0 * state.hidden * 2)),
            xv(at(s.route_ids, row0 * xs.topk * 4)),
            xv(at(s.route_weights, row0 * xs.topk * 4)),
            xv(at(s.mlp_out, row0 * state.hidden * 2)),
            @intCast(rows),
            groups,
            mlp_post,
            comb_ov,
        );
    }
    std.debug.assert(row0 == 0);
    const w = &m.weights.layers[layer];
    const precision: experts.Format = switch (m.weight_plan.at(@intCast(layer)).precision) {
        .nvfp4 => .nvfp4,
        .mxfp8 => .mxfp8,
        .exl3, .tfq3, .tfq5 => unreachable, // an EXL3 layer always has the store; mixed packs are refused at load
    };
    const gu_call = experts.Call{ .rows = @intCast(rows), .k = state.hidden, .n = state.intermediate, .format = precision };
    const down_call = experts.Call{ .rows = @intCast(rows), .k = state.intermediate, .n = state.hidden, .format = precision };
    if (m.experts.units != null) {
        // On the tensor units a row's sums are the same at every width, so every chunk and window takes this path.
        try experts.group(&m.experts, e, x(at(s.route_ids, 0)), gu_call);
        e.barrier();
        if (precision == .nvfp4) {
            try experts.units(&m.experts, e, false, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), .{ .amax = x(r(w.gu.?.amax.?)), .denominator = x(r(w.gu.?.denominator.?)) }, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.units(&m.experts, e, true, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), .{ .amax = x(r(w.down.?.amax.?)), .denominator = x(r(w.down.?.denominator.?)) }, x(at(s.down, 0)), down_call);
        } else {
            try experts.units(&m.experts, e, false, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), null, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.units(&m.experts, e, true, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), null, x(at(s.down, 0)), down_call);
        }
        e.barrier();
        try experts.combine(&m.experts, e, x(at(s.down, 0)), x(at(s.route_ids, 0)), x(at(s.route_weights, 0)), x(at(s.mlp_out, 0)), down_call);
        return false;
    }
    if (rows >= experts.grouped_rows) {
        try experts.group(&m.experts, e, x(at(s.route_ids, 0)), gu_call);
        e.barrier();
        if (precision == .nvfp4) {
            try experts.guGrouped(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), .{ .amax = x(r(w.gu.?.amax.?)), .denominator = x(r(w.gu.?.denominator.?)) }, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.downGrouped(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), .{ .amax = x(r(w.down.?.amax.?)), .denominator = x(r(w.down.?.denominator.?)) }, x(at(s.down, 0)), down_call);
            e.barrier();
        } else {
            try experts.guGrouped(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), null, x(at(s.gu, 0)), gu_call);
            e.barrier();
            try experts.downGrouped(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), null, x(at(s.down, 0)), down_call);
            e.barrier();
        }
        try experts.combine(&m.experts, e, x(at(s.down, 0)), x(at(s.route_ids, 0)), x(at(s.route_weights, 0)), x(at(s.mlp_out, 0)), down_call);
        return false;
    }
    if (precision == .nvfp4) {
        try experts.gu(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), .{ .amax = x(r(w.gu.?.amax.?)), .denominator = x(r(w.gu.?.denominator.?)) }, x(at(s.route_ids, 0)), x(at(s.gu, 0)), gu_call);
        e.barrier();
    } else {
        try experts.gu(&m.experts, e, x(at(s.mlp_normed, 0)), x(r(w.gu.?.weight)), x(r(w.gu.?.scale)), null, x(at(s.route_ids, 0)), x(at(s.gu, 0)), gu_call);
        e.barrier();
    }
    switch (precision) {
        .nvfp4 => try experts.nvfp4Down(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), x(r(w.down.?.amax.?)), x(r(w.down.?.denominator.?)), x(at(s.route_ids, 0)), x(at(s.down, 0)), down_call),
        .mxfp8 => try experts.mxfp8Down(&m.experts, e, x(at(s.gu, 0)), x(r(w.down.?.weight)), x(r(w.down.?.scale)), x(at(s.route_ids, 0)), x(at(s.down, 0)), down_call),
    }
    e.barrier();
    try experts.combine(&m.experts, e, x(at(s.down, 0)), x(at(s.route_ids, 0)), x(at(s.route_weights, 0)), x(at(s.mlp_out, 0)), down_call);
    return false;
}

/// A visit from the router on: routed experts, the MLP convolution and the new p. Ends with a barrier.
pub fn routedHalf(
    m: *const Model,
    st: *Stages,
    s: *state.Scratch,
    v: *const layer_plan.Visit,
    segments: []const Segment,
    meta: ?Ref,
    rows: usize,
    router_done: bool,
    rot_done: bool,
) !void {
    var e = st.enc();
    const w = &m.weights.layers[v.layer];
    var pregrouped: ?exl3x.Groups = null;
    if (!router_done) {
        if (m.fuse_flags.router and rows <= small_fuse.max_rows) {
            const sf = &m.small_fuse.?;
            if (rows == 1) if (m.exl3) |*xs| if (xs.wantsUnits(1)) if (xs.groups()) |g| if (xs.unitsMeta()) |meta_v| {
                small_fuse.routerGroupCompact1(
                    sf,
                    e,
                    at(s.mlp_normed, 0),
                    r(w.router_weight),
                    r(w.router_bias),
                    at(s.route_ids, 0),
                    at(s.route_weights, 0),
                    .{ .buf = g.counts.buffer, .off = g.counts.offset },
                    .{ .buf = g.members.buffer, .off = g.members.offset },
                    .{ .buf = meta_v.buffer, .off = meta_v.offset },
                    g.cap,
                    xs.inter / 32,
                    xs.hidden / 32,
                );
                pregrouped = .{ .counts = g.counts, .members = g.members, .cap = g.cap, .compacted = true };
            };
            if (pregrouped == null) {
                small_fuse.routerFused(sf, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
            }
        } else if (m.one_tg != null and rows >= 16) {
            prefill_one_tg.routerScoresWide16(&m.one_tg.?, e, at(s.mlp_normed, 0), r(w.router_weight), at(s.route_scores, 0), @intCast(rows));
            e.barrier();
            glue.routerPick(&m.glue, e, at(s.route_scores, 0), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        } else if (m.router_wide) {
            glue.routerWide(&m.glue, e, at(s.mlp_normed, 0), r(w.router_weight), at(s.route_scores, 0), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        } else {
            glue.router(&m.glue, e, at(s.mlp_normed, 0), r(w.router_weight), r(w.router_bias), at(s.route_ids, 0), at(s.route_weights, 0), @intCast(rows));
        }
    }
    if (!rot_done) {
        if (m.exl3) |*xs| _ = try xs.encodeRotates(e, v.layer, xv(at(s.mlp_normed, 0)), @intCast(rows));
    }
    if (!router_done or !rot_done) {
        e.barrier();
        e = try st.boundary(.router);
    }
    var post_opt: ?exl3_w4.CombineMlpPost = null;
    var res_bufs: [state.max_segments * 2 + 1]mtl.Buffer = undefined;
    if (!conv.hasTree(segments) and rows <= exl3_w4.max_rows and (segments.len > 1 or segments[0].rows <= state.window_rows) and !conv.ordered(segments)) {
        if (m.exl3) |*xs| if (xs.hasCombineMlpPost(@intCast(rows))) {
            var max_seg_rows: u32 = 0;
            var n_res: usize = 0;
            res_bufs[n_res] = s.conv_stage;
            n_res += 1;
            for (segments) |seg| {
                max_seg_rows = @max(max_seg_rows, @as(u32, @intCast(seg.rows)));
                res_bufs[n_res] = seg.cache.conv;
                n_res += 1;
                res_bufs[n_res] = seg.cache.taps;
                n_res += 1;
            }
            const segs_ref = conv.convSegsRef(s, meta, v.cache_slot, 2);
            post_opt = .{
                .conv_segs = segs_ref,
                .conv_weight = r(w.mlp_conv),
                .partial = at(s.partial, 0),
                .p_out = at(s.p, 0),
                .raw_base = s.mlp_out.gpuAddress(),
                .n_segs = @intCast(segments.len),
                .max_seg_rows = max_seg_rows,
                .res_bufs = res_bufs[0..n_res],
            };
        };
    }
    const post_done = try routedExpertsWithPost(m, st, s, v.layer, rows, 0, pregrouped, post_opt);
    e = st.enc();
    if (post_done) {
        e.barrier();
        if (!(st.split and m.exl3 != null)) e = try st.boundary(.experts);
        return;
    }
    if (!(st.split and m.exl3 != null)) {
        e.barrier();
        e = try st.boundary(.experts);
    }
    if (m.fuse_flags.mlp_post or (conv.hasTree(segments) and m.tree_conv_fuse_w10 != null) or (m.prefill_conv_fast_on and segments.len == 1 and rows > state.window_rows and segments[0].cache.pending == null)) {
        conv.postConvMlpPartial(m, e, s, segments, meta, v.cache_slot, at(s.mlp_out, 0), w.mlp_conv, at(s.partial, 0), at(s.p, 0));
    } else {
        conv.postConv(m, e, s, segments, meta, v.cache_slot, 3, at(s.mlp_out, 0), w.mlp_conv, at(s.mlp_conv, 0));
        runtime(m, e, .mlp_partial, &.{ at(s.partial, 0), at(s.mlp_conv, 0), at(s.p, 0) }, rows * state.hidden, 0);
        e.barrier();
    }
}
