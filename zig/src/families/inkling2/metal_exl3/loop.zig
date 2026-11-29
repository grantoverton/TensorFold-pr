//! Inkling 2 Mini cross-pass messages and message gates: real Metal dispatches.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
pub const plan = @import("loop_plan.zig");

pub const hidden: u32 = plan.hidden;
pub const rank: u32 = plan.rank;
pub const message_entries: u32 = plan.message_entries;
pub const max_rows: u32 = 4096;
pub const default_rows: u32 = 512;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const RowsArgs = plan.RowsArgs;

/// Bytes of gate scratch a row: normalized [h | m] in BF16, then zeta's 64 BF16.
const gate_row_elems: u32 = 2 * hidden + rank;
const gate_row_bytes: usize = @as(usize, gate_row_elems) * 2;

pub const Pipelines = struct {
    messages_rms: mtl.Pipeline,
    messages: mtl.Pipeline,
    gates: mtl.Pipeline,
    zeta: mtl.Pipeline,
    blend: mtl.Pipeline,
    gates_vec4: ?mtl.Pipeline = null,
    blend_vec4: ?mtl.Pipeline = null,
    zeta_wide: ?mtl.Pipeline = null,
    blend_wide: ?mtl.Pipeline = null,
    zeta_wide16: ?mtl.Pipeline = null,
    blend_w7: ?mtl.Pipeline = null,
    rms_inv: mtl.Buffer,
    /// The gates' intermediates for up to `rows_cap` rows of each of `max_gates` tuples.
    scratch: mtl.Buffer,
    rows_cap: u32 = default_rows,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadFor(device, default_rows);
    }
    pub fn loadFor(device: mtl.Device, rows_cap: u32) !Pipelines {
        return loadForWith(device, rows_cap, false);
    }
    pub fn loadForWith(device: mtl.Device, rows_cap: u32, vec4: bool) !Pipelines {
        return loadSourceForOpts(device, sources.loop, rows_cap, vec4, false);
    }
    pub fn loadForOneTg(device: mtl.Device, rows_cap: u32, vec4: bool, gates_vec4_only: bool) !Pipelines {
        return loadSourceForOpts(device, sources.loop, rows_cap, vec4, gates_vec4_only);
    }
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceFor(device, text, default_rows);
    }
    pub fn loadSourceFor(device: mtl.Device, text: []const u8, rows_cap: u32) !Pipelines {
        return loadSourceForWith(device, text, rows_cap, false);
    }
    pub fn loadSourceForWith(device: mtl.Device, text: []const u8, rows_cap: u32, vec4: bool) !Pipelines {
        return loadSourceForOpts(device, text, rows_cap, vec4, false);
    }
    fn loadSourceForOpts(device: mtl.Device, text: []const u8, rows_cap: u32, vec4: bool, gates_vec4_only: bool) !Pipelines {
        std.debug.assert(rows_cap > 0 and rows_cap <= max_rows);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var messages_rms = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_rms", false);
        errdefer messages_rms.deinit();
        var messages = try mtl.Pipeline.init(device, lib, plan.Kind.messages.symbol(), false);
        errdefer messages.deinit();
        const gate_pipeline = try mtl.Pipeline.init(device, lib, plan.Kind.gates.symbol(), false);
        errdefer gate_pipeline.deinit();
        const zeta = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta", false);
        errdefer zeta.deinit();
        const blend = try mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend", false);
        errdefer blend.deinit();
        var gates_vec4: ?mtl.Pipeline = null;
        var blend_vec4: ?mtl.Pipeline = null;
        errdefer if (blend_vec4) |pipe| pipe.deinit();
        errdefer if (gates_vec4) |pipe| pipe.deinit();
        if (vec4 or gates_vec4_only) {
            const vlib = try mtl.Library.fromSource(device, sources.loop_vec4, mtl.CompileOptions.mlx());
            defer vlib.deinit();
            gates_vec4 = try mtl.Pipeline.init(device, vlib, "tf_inkling2_loop_gates_vec4", false);
            if (gates_vec4.?.maxThreads() < 256) return error.LoopThreads;
            if (vec4) {
                blend_vec4 = try mtl.Pipeline.init(device, vlib, "tf_inkling2_loop_blend_vec4", false);
                if (blend_vec4.?.maxThreads() < 256) return error.LoopThreads;
            }
        }
        var zeta_wide: ?mtl.Pipeline = null;
        var blend_wide: ?mtl.Pipeline = null;
        var zeta_wide16: ?mtl.Pipeline = null;
        var blend_w7: ?mtl.Pipeline = null;
        errdefer if (blend_w7) |pipe| pipe.deinit();
        errdefer if (zeta_wide16) |pipe| pipe.deinit();
        errdefer if (blend_wide) |pipe| pipe.deinit();
        errdefer if (zeta_wide) |pipe| pipe.deinit();
        if (try @import("sys").environment.read(bool, "TF_INK_PREFILL_LOOP_GEMM", false)) {
            zeta_wide = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta_wide", false) catch null;
            blend_wide = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_wide", false) catch null;
            if (zeta_wide != null and blend_wide != null) {
                std.log.info("inkling2_loop: TF_INK_PREFILL_LOOP_GEMM enabled (0B-TG wide zeta + 6KB-TG coalesced blend past 16 rows)", .{});
            }
        }
        if (try @import("sys").environment.read(bool, "TF_INK_PREFILL_LOOP_W7", false)) {
            zeta_wide16 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_zeta_wide16", false) catch null;
            blend_w7 = mtl.Pipeline.init(device, lib, "tf_inkling2_loop_blend_w7", false) catch null;
            if (zeta_wide16 != null and blend_w7 != null) {
                std.log.info("inkling2_loop: TF_INK_PREFILL_LOOP_W7 enabled (16-row 0B-TG zeta + bank-conflict-free 6.4KB-TG blend)", .{});
            }
        }
        const rms_inv = try device.buffer(@as(usize, rows_cap) * 2 * @sizeOf(f32), mtl.ResourceOptions.shared);
        errdefer rms_inv.deinit();
        const scratch = try device.buffer(max_gates * @as(usize, rows_cap) * gate_row_bytes, mtl.ResourceOptions.shared);
        return .{ .messages_rms = messages_rms, .messages = messages, .gates = gate_pipeline, .zeta = zeta, .blend = blend, .gates_vec4 = gates_vec4, .blend_vec4 = blend_vec4, .zeta_wide = zeta_wide, .blend_wide = blend_wide, .zeta_wide16 = zeta_wide16, .blend_w7 = blend_w7, .rms_inv = rms_inv, .scratch = scratch, .rows_cap = rows_cap };
    }
    pub fn deinit(p: *Pipelines) void {
        p.scratch.deinit();
        p.rms_inv.deinit();
        if (p.blend_w7) |pipe| pipe.deinit();
        if (p.zeta_wide16) |pipe| pipe.deinit();
        if (p.blend_wide) |pipe| pipe.deinit();
        if (p.zeta_wide) |pipe| pipe.deinit();
        if (p.blend_vec4) |pipe| pipe.deinit();
        if (p.gates_vec4) |pipe| pipe.deinit();
        p.blend.deinit();
        p.zeta.deinit();
        p.gates.deinit();
        p.messages.deinit();
        p.messages_rms.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}

/// Output layout is [token][12 core layers][q,k,v,mlp][H], all binary32.
pub fn crossPassMessageAttention(p: *const Pipelines, e: mtl.ComputeEncoder, bank0: Ref, bank1: Ref, q_mlp: Ref, kv: Ref, out: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= p.rows_cap);
    const args = GateArgs{ .rows = rows, .stride = hidden, .roles = 1, .scratch_stride = p.rows_cap * gate_row_elems };
    const inv_ref: Ref = .{ .buf = p.rms_inv };
    e.setPipeline(p.messages_rms);
    bind(e, &.{ bank0, bank1, inv_ref });
    e.setValue(args, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(p.messages);
    bind(e, &.{ bank0, bank1, q_mlp, kv, inv_ref, out });
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(rows * message_entries, 1, 1), mtl.Size.of(256, 1, 1));
}

const GateArgs = extern struct { rows: u32, stride: u32, roles: u32, scratch_stride: u32 };

/// One controller tuple; h, m and output are [token][H] binary32 tensors.
pub fn gates(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, m: Ref, down: Ref, forget: Ref, gain: Ref, out: Ref, rows: u32) void {
    gatesStrided(p, e, h, m, down, forget, gain, out, rows, hidden);
}

/// As gates, with row r's m at `m_stride` binary32 values from row r - 1's.
pub fn gatesStrided(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, m: Ref, down: Ref, forget: Ref, gain: Ref, out: Ref, rows: u32, m_stride: u32) void {
    gatesEach(p, e, &.{.{ .h = h, .m = m, .down = down, .forget = forget, .gain = gain, .out = out }}, rows, m_stride);
}

/// Controller tuples one call gates together: a visit's three attention roles.
pub const max_gates = 3;
pub const Gate = struct { h: Ref, m: Ref, down: Ref, forget: Ref, gain: Ref, out: Ref };

pub const ZetaState = struct { zeta: Ref, scratch_stride: u32 };

/// First two gate stages (unit-RMS normalize + down projection into zeta) ending with a barrier.
pub fn gatesPrepZeta(p: *const Pipelines, e: mtl.ComputeEncoder, items: []const Gate, rows: u32, m_stride: u32) ZetaState {
    std.debug.assert(rows > 0 and rows <= p.rows_cap and items.len > 0 and items.len <= max_gates);
    const roles: u32 = @intCast(items.len);
    const scratch_stride = p.rows_cap * gate_row_elems;
    const args = GateArgs{ .rows = rows, .stride = m_stride, .roles = roles, .scratch_stride = scratch_stride };
    const slot0 = items[0];
    const slot1 = if (items.len > 1) items[1] else slot0;
    const slot2 = if (items.len > 2) items[2] else slot0;
    const norm_ref = normalizedOf(p, 0);
    const zeta_ref = zetaOf(p, 0);
    e.setPipeline(if (rows > 64) (p.gates_vec4 orelse p.gates) else p.gates);
    bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, norm_ref });
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, roles), mtl.Size.of(256, 1, 1));
    e.barrier();
    if (rows > 64 and p.zeta_wide16 != null) {
        e.setPipeline(p.zeta_wide16.?);
        bind(e, &.{ norm_ref, slot0.down, slot1.down, slot2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank / 16, (rows + 15) / 16, roles), mtl.Size.of(256, 1, 1));
    } else if (rows > 64 and p.zeta_wide != null) {
        e.setPipeline(p.zeta_wide.?);
        bind(e, &.{ norm_ref, slot0.down, slot1.down, slot2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(1, (rows + 1) / 2, roles), mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(p.zeta);
        bind(e, &.{ norm_ref, slot0.down, slot1.down, slot2.down, zeta_ref });
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rank / 8, rows, roles), mtl.Size.of(256, 1, 1));
    }
    e.barrier();
    return .{ .zeta = zeta_ref, .scratch_stride = scratch_stride };
}

/// gatesStrided for up to `max_gates` roles fused along grid.z with barriers between steps; outputs must be distinct.
pub fn gatesEach(p: *const Pipelines, e: mtl.ComputeEncoder, items: []const Gate, rows: u32, m_stride: u32) void {
    const z = gatesPrepZeta(p, e, items, rows, m_stride);
    const roles: u32 = @intCast(items.len);
    const args = GateArgs{ .rows = rows, .stride = m_stride, .roles = roles, .scratch_stride = z.scratch_stride };
    const slot0 = items[0];
    const slot1 = if (items.len > 1) items[1] else slot0;
    const slot2 = if (items.len > 2) items[2] else slot0;
    if (rows > 64 and (p.blend_w7 != null or p.blend_wide != null)) {
        e.setPipeline(p.blend_w7 orelse p.blend_wide.?);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchGroups(mtl.Size.of(hidden / 16, (rows + 15) / 16, roles), mtl.Size.of(128, 1, 1));
    } else if (p.blend_vec4 != null) {
        e.setPipeline(p.blend_vec4.?);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchGroups(mtl.Size.of(rows, roles, 1), mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(p.blend);
        bind(e, &.{ slot0.h, slot1.h, slot2.h, slot0.m, slot1.m, slot2.m, z.zeta, slot0.forget, slot1.forget, slot2.forget, slot0.gain, slot1.gain, slot2.gain, slot0.out, slot1.out, slot2.out });
        e.setValue(args, 16);
        e.dispatchThreads(mtl.Size.of(hidden, rows, roles), mtl.Size.of(32, 1, 1));
    }
}

pub fn normalizedRef(p: *const Pipelines) Ref {
    return normalizedOf(p, 0);
}
pub fn zetaRef(p: *const Pipelines) Ref {
    return zetaOf(p, 0);
}
pub fn scratchStride(p: *const Pipelines) u32 {
    return p.rows_cap * gate_row_elems;
}

fn normalizedOf(p: *const Pipelines, tuple: usize) Ref {
    return .{ .buf = p.scratch, .off = tuple * @as(usize, p.rows_cap) * gate_row_bytes };
}
fn zetaOf(p: *const Pipelines, tuple: usize) Ref {
    return .{ .buf = p.scratch, .off = tuple * @as(usize, p.rows_cap) * gate_row_bytes + @as(usize, p.rows_cap) * 2 * hidden * 2 };
}
