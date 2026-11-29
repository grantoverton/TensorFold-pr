//! Layer visit, tail visit and mixed-pass visit orchestration for Inkling 2 Metal EXL3.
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
const routed_mod = @import("forward_layers_routed.zig");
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
const prepareAttentionInputs = base.prepareAttentionInputs;
const outProj = base.outProj;
const attnOutAndPartial = base.attnOutAndPartial;
const projections = base.projections;
const lw8Ref = base.lw8Ref;
const gnrRot = base.gnrRot;
const routedExperts = routed_mod.routedExperts;
const routedExpertsWithPost = routed_mod.routedExpertsWithPost;
const routedHalf = routed_mod.routedHalf;

/// The last visit's launches after attention when only the last row's p and the conv states are read afterwards.
fn visitTail(m: *const Model, st: *Stages, s: *state.Scratch, v: *const layer_plan.Visit, cache: *state.Cache, rows: usize) !void {
    std.debug.assert(rows >= 7 and cache.pending == null);
    var e = st.enc();
    const lp = m.weight_plan.at(v.layer);
    const w = &m.weights.layers[v.layer];
    const h = state.hidden;
    const r7 = rows - 7;
    const r4 = rows - 4;
    const r3 = rows - 3;
    const r1 = rows - 1;
    const scratch = at(s.conv_stage, 0);
    outProj(m, e, v.layer, at(s.att, r7 * state.query_width * 2), at(s.attn_dense, r7 * h * 2), 7);
    e.barrier();
    // The history takes the last three raw rows; the conv reads its taps straight from the raw rows.
    const ha = cache.history(v.cache_slot, 2);
    conv.stageConv(m, e, ha, at(s.attn_dense, r3 * h * 2), scratch, ha, at(s.attn_dense, r3 * h * 2), scratch, 3, h, true, 1);
    glue.convStatic(&m.glue, e, at(s.attn_dense, r7 * h * 2), r(w.attn_conv), at(s.attn_conv, r4 * h * 2), 4, h);
    e.barrier();
    runtime(m, e, .attention_partial, &.{ at(s.p, r4 * h * 2), at(s.attn_conv, r4 * h * 2), at(s.blocks, r4 * state.block_slots * h * 2), at(s.partial, r4 * h * 4) }, 4 * h, if (lp.boundary) lp.blocks_in + 1 else 0);
    e.barrier();
    if (!v.hasMessages() and m.fuse_ungated_norm) {
        glue.arNormReg(&m.glue, e, at(s.blocks, r4 * state.block_slots * h * 2), at(s.partial, r4 * h * 4), r(m.weights.mlp_queries[v.layer]), .{ r(w.mlp_norm), r(w.mlp_norm), r(w.mlp_norm) }, .{ at(s.mlp_normed, r4 * h * 2), at(s.mlp_normed, r4 * h * 2), at(s.mlp_normed, r4 * h * 2) }, @intCast(lp.mlp_sources), 1, 4);
        e.barrier();
    } else {
        glue.arRows(&m.glue, e, at(s.blocks, r4 * state.block_slots * h * 2), at(s.partial, r4 * h * 4), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, r4 * h * 4), @intCast(lp.mlp_sources), 1, 4);
        e.barrier();
        if (v.hasMessages()) {
            const c = w.controllers.?[3];
            const core = v.layer - 6;
            loop.gatesStrided(&m.loop, e, l(at(s.mlp_ar, r4 * h * 4)), l(messageRow(s, core, 3, r4)), l(r(c.down)), l(r(c.forget)), l(r(c.gain)), l(at(s.mlp_gated, r4 * h * 4)), 4, state.message_entries * state.hidden);
            e.barrier();
            norm(m, e, at(s.mlp_gated, r4 * h * 4), w.mlp_norm, at(s.mlp_normed, r4 * h * 2), 4);
        } else norm(m, e, at(s.mlp_ar, r4 * h * 4), w.mlp_norm, at(s.mlp_normed, r4 * h * 2), 4);
        e.barrier();
    }
    const topk = m.exl3.?.topk;
    glue.router(&m.glue, e, at(s.mlp_normed, r4 * h * 2), r(w.router_weight), r(w.router_bias), at(s.route_ids, r4 * topk * 4), at(s.route_weights, r4 * topk * 4), 4);
    // The hoisted gate/up rotate-ins of the four rows the experts run on (TF_EXL3_ROT_HOIST), as visit does for the
    if (m.exl3) |*xs| _ = try xs.encodeRotates(e, v.layer, xv(at(s.mlp_normed, r4 * h * 2)), 4);
    e.barrier();
    try routedExperts(m, st, s, v.layer, 4, r4, null);
    e = st.enc();
    e.barrier();
    const hm = cache.history(v.cache_slot, 3);
    conv.stageConv(m, e, hm, at(s.mlp_out, r3 * h * 2), scratch, hm, at(s.mlp_out, r3 * h * 2), scratch, 3, h, true, 1);
    glue.convStatic(&m.glue, e, at(s.mlp_out, r4 * h * 2), r(w.mlp_conv), at(s.mlp_conv, r1 * h * 2), 1, h);
    e.barrier();
    runtime(m, e, .mlp_partial, &.{ at(s.partial, r1 * h * 4), at(s.mlp_conv, r1 * h * 2), at(s.p, r1 * h * 2) }, h, 0);
    e.barrier();
}

pub const stage_prof = @import("stage_prof.zig");
pub const Stage = stage_prof.Stage;
const Stages = base.Stages;

/// A visit's launches in dependency order; a barrier follows every step a later launch reads.
pub fn visit(m: *const Model, st: *Stages, s: *state.Scratch, v: *const layer_plan.Visit, segments: []const Segment, rows: usize, taps: ?state.Ref, meta: ?Ref, tail: bool) !void {
    var e = st.enc();
    const lp = m.weight_plan.at(v.layer);
    const gated = v.hasMessages();
    if (taps) |to| {
        const channel: ?usize = for (m.tap_cache_slots, 0..) |slot, ch| {
            if (v.cache_slot == slot) break ch;
        } else null;
        if (channel) |ch| captureTap(m, e, at(s.p, 0), to, rows, ch);
    }
    if (v.pass > 1 and v.layer == 6) bankAndReset(m, e, s, rows);
    const w = &m.weights.layers[v.layer];
    prepareAttentionInputs(m, e, s, v, rows);
    e = try st.boundary(.prep);
    const knorm = if (gated or lp.kind == .global) at(s.k_norm, 0) else at(s.q_norm, 0);
    const vnorm = if (gated or lp.kind == .global) at(s.v_norm, 0) else at(s.q_norm, 0);
    try projections(m, e, s, w, knorm, vnorm, rows);
    e.barrier();
    e = try st.boundary(.proj);
    if (st.split and (segments.len > 1 or rows <= state.window_rows)) conv.declareConvResources(e, s, segments);
    _ = try forward_attend.attendSegments(m, e, s, v, segments, meta);
    e = try st.boundary(.attend);
    if (tail) return visitTail(m, st, s, v, segments[0].cache, rows);
    const wide_conv_res = m.conv_res_fuse != null and segments.len == 1 and rows > state.window_rows and segments[0].cache.pending == null and (gated or m.fuse_ungated_norm);
    const fused_partial_ar_norm = if (wide_conv_res) blk: {
        outProj(m, e, v.layer, at(s.att, 0), at(s.attn_dense, 0), rows);
        e.barrier();
        break :blk false;
    } else attnOutAndPartial(m, st, e, s, v, segments, meta, rows, !gated and m.fuse_ungated_norm);
    e = try st.boundary(.attn_out);
    var gnr_router_done = false;
    var gnr_rot_done = false;
    if (wide_conv_res and !gated) {
        const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
        const h2 = segments[0].cache.history(v.cache_slot, 2);
        prefill_conv_res_fuse.attnPartialArNorm(&m.conv_res_fuse.?, e, h2, at(s.attn_dense, 0), r(w.attn_conv), at(s.p, 0), at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), @intCast(lp.mlp_sources), boundary);
        e.barrier();
        pfc.commitConvHist(&m.prefill_conv_fast.?, e, h2, at(s.attn_dense, 0), h2, at(s.attn_dense, 0), @intCast(rows), state.hidden, 1);
        if (st.split) e.barrier();
        e = try st.boundary(.residual);
    } else if (fused_partial_ar_norm) {
        const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
        glue.attnPartialArNorm(&m.glue, e, at(s.p, 0), at(s.attn_conv, 0), at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), r(w.mlp_norm), at(s.mlp_normed, 0), @intCast(rows), @intCast(lp.mlp_sources), boundary);
        e.barrier();
        e = try st.boundary(.residual);
    } else if (!gated and m.decode_aux_w9 != null and rows <= decode_aux_w9.max_rows) {
        const rot = gnrRot(m, v.layer, rows);
        m.decode_aux_w9.?.encodeArNormRouter(
            e,
            at(s.blocks, 0),
            at(s.partial, 0),
            r(m.weights.mlp_queries[v.layer]),
            r(w.mlp_norm),
            r(w.router_weight),
            r(w.router_bias),
            at(s.mlp_normed, 0),
            at(s.route_ids, 0),
            at(s.route_weights, 0),
            rot,
            @intCast(lp.mlp_sources),
            @intCast(rows),
        );
        e.barrier();
        e = try st.boundary(.router);
        gnr_router_done = true;
        gnr_rot_done = rot != null;
    } else if (!gated and m.decode_gnr != null and rows <= decode_gnr.max_rows) {
        const rot = gnrRot(m, v.layer, rows);
        m.decode_gnr.?.encodeArNormRouter(
            e,
            at(s.blocks, 0),
            at(s.partial, 0),
            r(m.weights.mlp_queries[v.layer]),
            r(w.mlp_norm),
            r(w.router_weight),
            r(w.router_bias),
            at(s.mlp_normed, 0),
            at(s.route_ids, 0),
            at(s.route_weights, 0),
            rot,
            @intCast(lp.mlp_sources),
            @intCast(rows),
        );
        e.barrier();
        e = try st.boundary(.router);
        gnr_router_done = true;
        gnr_rot_done = rot != null;
    } else if (!gated and m.fuse_ungated_norm) {
        glue.arNormReg(&m.glue, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), .{ r(w.mlp_norm), r(w.mlp_norm), r(w.mlp_norm) }, .{ at(s.mlp_normed, 0), at(s.mlp_normed, 0), at(s.mlp_normed, 0) }, @intCast(lp.mlp_sources), 1, @intCast(rows));
        e.barrier();
        e = try st.boundary(.residual);
    } else if (!gated and m.fuse_flags.ar_norm and rows <= small_fuse.max_rows) {
        arMixNorm(m, e, at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), .{ r(w.mlp_norm), r(w.mlp_norm), r(w.mlp_norm) }, .{ at(s.mlp_normed, 0), at(s.mlp_normed, 0), at(s.mlp_normed, 0) }, @intCast(lp.mlp_sources), 1, @intCast(rows), false);
        e.barrier();
        e = try st.boundary(.residual);
    } else if (gated and !wide_conv_res and m.decode_gnr_w10 != null and rows <= decode_gnr_w10.max_rows) {
        const c = w.controllers.?[3];
        const core = v.layer - 6;
        const m_ref = messageRow(s, core, 3, 0);
        const m_stride: u32 = state.message_entries * state.hidden;
        m.decode_gnr_w10.?.encodeGatedMlpArGates(
            &m.loop,
            e,
            at(s.blocks, 0),
            at(s.partial, 0),
            r(m.weights.mlp_queries[v.layer]),
            m_ref,
            at(s.mlp_ar, 0),
            @intCast(lp.mlp_sources),
            @intCast(rows),
            m_stride,
        );
        e.barrier();
        e = try st.boundary(.residual);
        const rot = gnrRot(m, v.layer, rows);
        m.decode_gnr_w10.?.encodeGatedLoopNormRouter(
            &m.loop,
            e,
            at(s.mlp_ar, 0),
            m_ref,
            r(c.down),
            r(c.forget),
            r(c.gain),
            at(s.mlp_gated, 0),
            r(w.mlp_norm),
            r(w.router_weight),
            r(w.router_bias),
            at(s.mlp_normed, 0),
            at(s.route_scores, 0),
            at(s.route_ids, 0),
            at(s.route_weights, 0),
            rot,
            @intCast(rows),
            m_stride,
        );
        e.barrier();
        _ = try st.boundary(.gate_norm);
        gnr_router_done = true;
        gnr_rot_done = rot != null;
    } else {
        if (wide_conv_res) {
            const boundary: u32 = if (lp.boundary) lp.blocks_in + 1 else 0;
            const h2 = segments[0].cache.history(v.cache_slot, 2);
            prefill_conv_res_fuse.attnPartialAr(&m.conv_res_fuse.?, e, h2, at(s.attn_dense, 0), r(w.attn_conv), at(s.p, 0), at(s.blocks, 0), at(s.partial, 0), r(m.weights.mlp_queries[v.layer]), at(s.mlp_ar, 0), @intCast(rows), @intCast(lp.mlp_sources), boundary);
            e.barrier();
            pfc.commitConvHist(&m.prefill_conv_fast.?, e, h2, at(s.attn_dense, 0), h2, at(s.attn_dense, 0), @intCast(rows), state.hidden, 1);
            if (st.split) e.barrier();
        } else {
            residual(m, e, s, m.weights.mlp_queries[v.layer], lp.mlp_sources, rows);
            e.barrier();
        }
        e = try st.boundary(.residual);
        if (gated) {
            const c = w.controllers.?[3];
            const core = v.layer - 6;
            const role0: [1]loop.Gate = .{.{ .h = l(at(s.mlp_ar, 0)), .m = l(messageRow(s, core, 3, 0)), .down = l(r(c.down)), .forget = l(r(c.forget)), .gain = l(r(c.gain)), .out = l(at(s.mlp_gated, 0)) }};
            if (m.decode_loop_w8 != null and rows <= decode_loop_w8.max_rows and m.decode_gnr != null and rows <= decode_gnr.max_rows) {
                const g = role0[0];
                const items = [1]decode_loop_w8.RoleItem{.{ .h = .{ .buf = g.h.buf, .off = g.h.off }, .m = .{ .buf = g.m.buf, .off = g.m.off }, .down = .{ .buf = g.down.buf, .off = g.down.off }, .forget = .{ .buf = g.forget.buf, .off = g.forget.off }, .gain = .{ .buf = g.gain.buf, .off = g.gain.off }, .gated = .{ .buf = g.out.buf, .off = g.out.off }, .norm_w = lw8Ref(r(w.mlp_norm)), .out = lw8Ref(at(s.mlp_normed, 0)) }};
                m.decode_loop_w8.?.encodeLoopGates(&m.loop, e, &items, @intCast(rows), state.message_entries * state.hidden);
                e.barrier();
                const rot = gnrRot(m, v.layer, rows);
                m.decode_gnr.?.encodeNormRouter(
                    e,
                    at(s.mlp_gated, 0),
                    r(w.mlp_norm),
                    r(w.router_weight),
                    r(w.router_bias),
                    at(s.mlp_normed, 0),
                    at(s.route_ids, 0),
                    at(s.route_weights, 0),
                    rot,
                    @intCast(rows),
                );
                gnr_router_done = true;
                gnr_rot_done = rot != null;
            } else if (m.decode_loop_w8 != null and rows <= decode_loop_w8.max_rows) {
                const g = role0[0];
                const items = [1]decode_loop_w8.RoleItem{.{ .h = .{ .buf = g.h.buf, .off = g.h.off }, .m = .{ .buf = g.m.buf, .off = g.m.off }, .down = .{ .buf = g.down.buf, .off = g.down.off }, .forget = .{ .buf = g.forget.buf, .off = g.forget.off }, .gain = .{ .buf = g.gain.buf, .off = g.gain.off }, .gated = .{ .buf = g.out.buf, .off = g.out.off }, .norm_w = lw8Ref(r(w.mlp_norm)), .out = lw8Ref(at(s.mlp_normed, 0)) }};
                m.decode_loop_w8.?.encodeLoopRoles(&m.loop, e, &items, @intCast(rows), state.message_entries * state.hidden);
            } else if (m.fuse_flags.gate_norm and rows <= small_fuse.max_rows) {
                gatesEachNorm(m, e, &role0, &.{r(w.mlp_norm)}, &.{at(s.mlp_normed, 0)}, @intCast(rows), state.message_entries * state.hidden);
            } else {
                loop.gatesEach(&m.loop, e, &role0, @intCast(rows), state.message_entries * state.hidden);
                e.barrier();
                if (m.decode_gnr != null and rows <= decode_gnr.max_rows) {
                    const rot = gnrRot(m, v.layer, rows);
                    m.decode_gnr.?.encodeNormRouter(
                        e,
                        at(s.mlp_gated, 0),
                        r(w.mlp_norm),
                        r(w.router_weight),
                        r(w.router_bias),
                        at(s.mlp_normed, 0),
                        at(s.route_ids, 0),
                        at(s.route_weights, 0),
                        rot,
                        @intCast(rows),
                    );
                    gnr_router_done = true;
                    gnr_rot_done = rot != null;
                } else if (m.one_tg) |*ot| if (rows > state.batch_rows) {
                    const mg = at(s.mlp_gated, 0);
                    const mnw = r(w.mlp_norm);
                    const mo = at(s.mlp_normed, 0);
                    prefill_one_tg.normF32(ot, e, .{ mg, mg, mg }, .{ mnw, mnw, mnw }, .{ mo, mo, mo }, 1, @intCast(rows));
                } else norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows) else norm(m, e, at(s.mlp_gated, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
            }
        } else if (m.one_tg != null and rows > state.batch_rows) {
            const ma = at(s.mlp_ar, 0);
            const mnw = r(w.mlp_norm);
            const mo = at(s.mlp_normed, 0);
            prefill_one_tg.normF32(&m.one_tg.?, e, .{ ma, ma, ma }, .{ mnw, mnw, mnw }, .{ mo, mo, mo }, 1, @intCast(rows));
        } else norm(m, e, at(s.mlp_ar, 0), w.mlp_norm, at(s.mlp_normed, 0), rows);
        e.barrier();
        _ = try st.boundary(.gate_norm);
    }
    try routedHalf(m, st, s, v, segments, meta, rows, gnr_router_done, gnr_rot_done);
    e = st.enc();
    if (v.cache_slot == 5) copyBf16(m, e, at(s.p, 0), at(s.prelude, 0), rows * state.hidden);
    _ = try st.boundary(.mlp_out);
}

const Run = struct { i0: usize, n: usize, gated: bool };

fn passRuns(segments: []const Segment, out: *[state.batch_rows]Run) []const Run {
    var n: usize = 0;
    var first: usize = 0;
    for (segments) |seg| {
        const gated = seg.pass > 1;
        if (n > 0 and out[n - 1].gated == gated) {
            out[n - 1].n += seg.rows;
        } else {
            out[n] = .{ .i0 = first, .n = seg.rows, .gated = gated };
            n += 1;
        }
        first += seg.rows;
    }
    return out[0..n];
}

/// `bankAndReset` for rows i0 to i0 + n - 1 only. Ends with a barrier.
fn bankAndResetRows(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, first: usize, n: usize) void {
    const hb = first * state.hidden * 2;
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.bank_and_reset)]);
    e.setBuffer(s.blocks, first * state.block_slots * state.hidden * 2, 0);
    e.setBuffer(s.p, hb, 1);
    e.setBuffer(s.prelude, hb, 2);
    e.setBuffer(s.bank0, hb, 3);
    e.setBuffer(s.bank1, hb, 4);
    e.setValue(RArgs{ .count = @intCast(n), .boundary = 2 }, 5);
    e.dispatchThreads(mtl.Size.of(state.hidden / 4, n, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    loop.crossPassMessageAttention(&m.loop, e, l(at(s.bank0, hb)), l(at(s.bank1, hb)), l(r(m.weights.cross_queries)), l(r(m.weights.cross_kv_queries)), l(messageRow(s, 0, 0, first)), @intCast(n));
    e.barrier();
}

/// One core layer of a 2DSD tick.
pub fn visitMixed(m: *const Model, st: *Stages, s: *state.Scratch, layer: u32, segments: []const Segment) !void {
    var rows: usize = 0;
    for (segments) |seg| {
        std.debug.assert(seg.rows >= 1 and seg.pass >= 1);
        rows += seg.rows;
    }
    const v = m.weight_plan.visit(layer);
    std.debug.assert(v.layer == layer and v.pass == 1 and layer >= 6 and rows > 0 and rows <= state.batch_rows and segments.len <= state.max_segments);
    var e = st.enc();
    const lp = m.weight_plan.at(layer);
    const w = &m.weights.layers[layer];
    const core = layer - 6;
    const h = state.hidden;
    var run_buf: [state.batch_rows]Run = undefined;
    const runs = passRuns(segments, &run_buf);
    // the launches below share one scratch a kind (the messages' norms, the gates' intermediates): a run at a time
    if (layer == 6) for (runs) |run| if (run.gated) bankAndResetRows(m, e, s, run.i0, run.n);
    arMix(m, e, at(s.blocks, 0), at(s.p, 0), r(m.weights.attn_queries[layer - 1]), at(s.ar, 0), lp.attn_sources, @intCast(lp.attn_queries), @intCast(rows), true);
    e.barrier();
    const fuse_gn = m.fuse_flags.gate_norm and rows <= small_fuse.max_rows;
    const norm_weights = [3]ck.Tensor{ w.attn.q_norm, w.attn.k_norm, w.attn.v_norm };
    const normed = [3]mtl.Buffer{ s.q_norm, s.k_norm, s.v_norm };
    for (runs) |run| if (run.gated) {
        const controllers = w.controllers.?;
        var roles: [3]loop.Gate = undefined;
        for (&roles, 0..) |*g, role| {
            const c = controllers[role];
            const source_role = if (lp.kind == .local) 0 else role;
            g.* = .{ .h = l(arRow(s, source_role, rows, run.i0, false)), .m = l(messageRow(s, core, role, run.i0)), .down = l(r(c.down)), .forget = l(r(c.forget)), .gain = l(r(c.gain)), .out = l(arRow(s, role, rows, run.i0, true)) };
        }
        if (fuse_gn) {
            gatesEachNorm(m, e, &roles, &.{ r(norm_weights[0]), r(norm_weights[1]), r(norm_weights[2]) }, &.{ at(normed[0], run.i0 * h * 2), at(normed[1], run.i0 * h * 2), at(normed[2], run.i0 * h * 2) }, @intCast(run.n), state.message_entries * state.hidden);
        } else loop.gatesEach(&m.loop, e, &roles, @intCast(run.n), state.message_entries * state.hidden);
        e.barrier();
    };
    // Q, K and V inputs for every row: an ungated local row's three are one norm of one mix, as in `visit`
    for (runs) |run| if (!run.gated or !fuse_gn) for (0..3) |role| {
        const source_role = if (!run.gated and lp.kind == .local) 0 else role;
        norm(m, e, arRow(s, source_role, rows, run.i0, run.gated), norm_weights[role], at(normed[role], run.i0 * h * 2), run.n);
    };
    e.barrier();
    e = try st.boundary(.prep);
    try projections(m, e, s, w, at(s.k_norm, 0), at(s.v_norm, 0), rows);
    e.barrier();
    e = try st.boundary(.proj);
    if (st.split and (segments.len > 1 or rows <= state.window_rows)) conv.declareConvResources(e, s, segments);
    _ = try forward_attend.attendSegments(m, e, s, v, segments, null);
    e = try st.boundary(.attend);
    _ = attnOutAndPartial(m, st, e, s, v, segments, null, rows, false);
    e = try st.boundary(.attn_out);
    residual(m, e, s, m.weights.mlp_queries[layer], lp.mlp_sources, rows);
    e.barrier();
    e = try st.boundary(.residual);
    for (runs) |run| if (run.gated) {
        const c = w.controllers.?[3];
        const role0: [1]loop.Gate = .{.{ .h = l(at(s.mlp_ar, run.i0 * h * 4)), .m = l(messageRow(s, core, 3, run.i0)), .down = l(r(c.down)), .forget = l(r(c.forget)), .gain = l(r(c.gain)), .out = l(at(s.mlp_gated, run.i0 * h * 4)) }};
        if (fuse_gn) {
            gatesEachNorm(m, e, &role0, &.{r(w.mlp_norm)}, &.{at(s.mlp_normed, run.i0 * h * 2)}, @intCast(run.n), state.message_entries * state.hidden);
        } else loop.gatesEach(&m.loop, e, &role0, @intCast(run.n), state.message_entries * state.hidden);
        e.barrier();
    };
    for (runs) |run| if (!run.gated or !fuse_gn) norm(m, e, at(if (run.gated) s.mlp_gated else s.mlp_ar, run.i0 * h * 4), w.mlp_norm, at(s.mlp_normed, run.i0 * h * 2), run.n);
    e.barrier();
    _ = try st.boundary(.gate_norm);
    try routedHalf(m, st, s, v, segments, null, rows, false, false);
    _ = try st.boundary(.mlp_out);
}
