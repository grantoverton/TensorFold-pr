//! Opt-in TF_INK_RESIDENCY_SET inventory and follow hook for Inkling 2 Mini weights, scratch, caches and drafters.
const std = @import("std");
const mtl = @import("metal");
const Resident = mtl.resident.Resident;

/// Parses INKLING2_LOAD_LIMIT_GB into a byte ceiling for Resident.holdUnder, or null when unset.
pub fn parseLoadLimit(text: ?[]const u8) error{BadLoadLimit}!?u64 {
    const value = std.mem.trim(u8, text orelse "", " \t");
    if (value.len == 0) return null;
    const gb = std.fmt.parseFloat(f64, value) catch return error.BadLoadLimit;
    if (!std.math.isFinite(gb) or gb <= 0) return error.BadLoadLimit;
    const bytes = gb * 1e9;
    const max_f: f64 = @floatFromInt(std.math.maxInt(u64));
    return if (bytes >= max_f) std.math.maxInt(u64) else @intFromFloat(bytes);
}

/// Holds static weights, scratch and drafter buffers in one residency set when TF_INK_RESIDENCY_SET=1.
pub fn hold(h: anytype, limit_text: ?[]const u8) !void {
    if (!try @import("sys").environment.read(bool, "TF_INK_RESIDENCY_SET", false)) return;
    const limit = try parseLoadLimit(limit_text);
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(h.gpa);
    const m = h.model;
    for (m.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
    if (m.exl3) |*xs| {
        try list.appendSlice(h.gpa, xs.weight_bufs);
        try list.append(h.gpa, xs.descriptors);
        try list.append(h.gpa, xs.scratch);
        if (xs.units) |u| try list.appendSlice(h.gpa, &.{ u.groups, u.meta });
    }
    if (m.fp8) |*f| if (f.raw) |b| try list.append(h.gpa, b);
    if (m.gpu_sample) |*gs| {
        try list.appendSlice(h.gpa, &.{ gs.shards, gs.cutoffs });
        if (gs.logits_priv) |b| try list.append(h.gpa, b);
    }
    if (m.ar_wide) |*aw| try list.append(h.gpa, aw.cells);
    try mtl.resident.fields.append(h.gpa, &list, &h.metal.scratch);
    try mtl.resident.fields.append(h.gpa, &list, &h.metal.prompt);
    try list.appendSlice(h.gpa, &.{ h.metal.tokens, h.metal.flight_meta });
    if (h.drafter) |dr| switch (dr) {
        .dflash2 => |df| {
            for (df.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
            try list.appendSlice(h.gpa, df.owned.items);
            try list.appendSlice(h.gpa, &df.s);
            if (df.short_map) |b| try list.append(h.gpa, b);
            if (df.q8) |*q| {
                try list.appendSlice(h.gpa, q.buffers.items);
                for (q.projections[0..q.shape_count]) |p| if (p.sums_buffer) |b| try list.append(h.gpa, b);
            }
            if (df.q8_head) |*qh| switch (qh.*) {
                .tensor => |t| {
                    try list.appendSlice(h.gpa, &.{ t.w, t.sb });
                    if (t.proj.sums_buffer) |b| try list.append(h.gpa, b);
                },
                .portable => |p| try list.appendSlice(h.gpa, &.{ p.w, p.scales, p.biases }),
            };
        },
        .dspark => |ds| {
            for (ds.weights.checkpoint.shards.items) |sh| try list.append(h.gpa, sh.buffer);
            try list.appendSlice(h.gpa, &.{ ds.weights.dflare, ds.weights.phi, ds.weights.beta });
            try mtl.resident.fields.append(h.gpa, &list, &ds.scratch);
            for (ds.more.items) |*sc| try mtl.resident.fields.append(h.gpa, &list, sc);
            try list.append(h.gpa, ds.chain_tokens);
            if (ds.chain_conf) |b| try list.append(h.gpa, b);
            if (ds.scores) |b| try list.append(h.gpa, b);
        },
    };
    h.resident = try Resident.holdUnder(h.gpa, h.io, m.device, m.queue, list.items, "inkling2_loop", limit);
    if (h.resident) |*r| {
        h.metal.setResident(r.follow());
        if (h.drafter) |dr| if (dr == .dflash2) dr.dflash2.setResident(r.follow());
        if (h.vision) |v| v.setResident(r.follow());
    }
    h.warm = if (h.resident) |*r| r.target() else .{ .queue = m.queue };
}

pub fn drop(h: anytype) void {
    if (h.vision) |v| v.setResident(null);
    if (h.drafter) |dr| if (dr == .dflash2) dr.dflash2.setResident(null);
    h.metal.setResident(null);
    if (h.resident) |*r| r.deinit();
    h.resident = null;
    h.warm = .{ .queue = h.model.queue };
}
