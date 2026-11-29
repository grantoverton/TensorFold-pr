//! Inkling 2 Mini Metal pipelines and encoders for bitwise-exact small-kernel fusions.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
pub const plan = @import("../small_fuse_plan.zig");
const Ref = @import("inkling2_metal_ref").Ref;

pub const Flags = plan.Flags;
pub const max_rows = plan.max_rows;
pub const max_group_pairs = plan.max_group_pairs;

pub const Pipelines = struct {
    stage_conv_mlp_partial: ?mtl.Pipeline = null,
    stage_conv_attn_partial: ?mtl.Pipeline = null,
    conv_static_mlp_partial: ?mtl.Pipeline = null,
    conv_static_attn_partial: ?mtl.Pipeline = null,
    ar_norm: ?mtl.Pipeline = null,
    ar_bf16_norm: ?mtl.Pipeline = null,
    ar_wide_mix_norm: ?mtl.Pipeline = null,
    ar_wide_mix_bf16_norm: ?mtl.Pipeline = null,
    loop_blend_norm: ?mtl.Pipeline = null,
    router_fused: ?mtl.Pipeline = null,
    router_group_compact_1: ?mtl.Pipeline = null,
    router_threads: u32 = 1024,
    group_compact: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, flags: Flags) !Pipelines {
        return loadSources(device, sources.small_fuse_post, sources.small_fuse_router, flags);
    }

    pub fn loadSources(device: mtl.Device, post_text: []const u8, router_text: []const u8, flags: Flags) !Pipelines {
        var out: Pipelines = .{};
        errdefer out.deinit();
        if (flags.wantsPostLib()) {
            const lib = try mtl.Library.fromSource(device, post_text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            if (flags.mlp_post) {
                out.stage_conv_mlp_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_stage_conv_mlp_partial", false);
                out.stage_conv_attn_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_stage_conv_attn_partial", false);
                out.conv_static_mlp_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_conv_static_mlp_partial", false);
                out.conv_static_attn_partial = try mtl.Pipeline.init(device, lib, "tf_ink2_conv_static_attn_partial", false);
            }
            if (flags.ar_norm) {
                out.ar_norm = try mtl.Pipeline.init(device, lib, "tf_ink2_ar_norm", false);
                out.ar_bf16_norm = try mtl.Pipeline.init(device, lib, "tf_ink2_ar_bf16_norm", false);
                out.ar_wide_mix_norm = try mtl.Pipeline.init(device, lib, "tf_ink2_ar_wide_mix_norm", false);
                out.ar_wide_mix_bf16_norm = try mtl.Pipeline.init(device, lib, "tf_ink2_ar_wide_mix_bf16_norm", false);
            }
            if (flags.gate_norm) {
                out.loop_blend_norm = try mtl.Pipeline.init(device, lib, "tf_ink2_loop_blend_norm", false);
            }
        }
        if (flags.wantsRouterLib()) {
            const lib = try mtl.Library.fromSource(device, router_text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const r1024 = try mtl.Pipeline.init(device, lib, "tf_ink2_router_fused", false);
            const rc1024 = mtl.Pipeline.init(device, lib, "tf_ink2_router_group_compact_1", false) catch |err| {
                r1024.deinit();
                return err;
            };
            if (r1024.maxThreads() >= 1024 and rc1024.maxThreads() >= 1024) {
                out.router_fused = r1024;
                out.router_group_compact_1 = rc1024;
                out.router_threads = 1024;
            } else {
                r1024.deinit();
                rc1024.deinit();
                out.router_fused = try mtl.Pipeline.init(device, lib, "tf_ink2_router_fused_512", false);
                out.router_group_compact_1 = try mtl.Pipeline.init(device, lib, "tf_ink2_router_group_compact_1_512", false);
                out.router_threads = 512;
            }
            out.group_compact = try mtl.Pipeline.init(device, lib, "tf_ink2_group_compact", false);
        }
        return out;
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (.{
            "stage_conv_mlp_partial", "stage_conv_attn_partial", "conv_static_mlp_partial", "conv_static_attn_partial",
            "ar_norm",                "ar_bf16_norm",            "ar_wide_mix_norm",        "ar_wide_mix_bf16_norm",
            "loop_blend_norm",        "router_fused",            "router_group_compact_1",  "group_compact",
        }) |name| {
            if (@field(p, name)) |pipe| pipe.deinit();
        }
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
}

pub fn stageConvMlpPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    weight: Ref,
    raw_base: Ref,
    partial: Ref,
    p_out: Ref,
    n_segs: usize,
    width: usize,
) void {
    e.setPipeline(p.stage_conv_mlp_partial.?);
    bind(e, &.{ segs, weight, partial, p_out });
    e.setValue(plan.PostConvSegsArgs{
        .raw_base = raw_base.buf.gpuAddress() + raw_base.off,
        .width = @intCast(width),
        .n_segs = @intCast(n_segs),
        .boundary = 0,
    }, 4);
    e.dispatchThreads(mtl.Size.of(width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvAttnPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    segs: Ref,
    weight: Ref,
    raw_base: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    n_segs: usize,
    width: usize,
    boundary: usize,
) void {
    e.setPipeline(p.stage_conv_attn_partial.?);
    bind(e, &.{ segs, weight, p_in, blocks, partial });
    e.setValue(plan.PostConvSegsArgs{
        .raw_base = raw_base.buf.gpuAddress() + raw_base.off,
        .width = @intCast(width),
        .n_segs = @intCast(n_segs),
        .boundary = @intCast(boundary),
    }, 5);
    e.dispatchThreads(mtl.Size.of(width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn convStaticMlpPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    taps: Ref,
    weight: Ref,
    partial: Ref,
    p_out: Ref,
    rows: u32,
    channels: u32,
) void {
    e.setPipeline(p.conv_static_mlp_partial.?);
    bind(e, &.{ taps, weight, partial, p_out });
    e.setValue(plan.PostConvStaticArgs{ .rows = rows, .channels = channels, .boundary = 0 }, 4);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn convStaticAttnPartial(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    taps: Ref,
    weight: Ref,
    p_in: Ref,
    blocks: Ref,
    partial: Ref,
    rows: u32,
    channels: u32,
    boundary: u32,
) void {
    e.setPipeline(p.conv_static_attn_partial.?);
    bind(e, &.{ taps, weight, p_in, blocks, partial });
    e.setValue(plan.PostConvStaticArgs{ .rows = rows, .channels = channels, .boundary = boundary }, 5);
    e.dispatchThreads(mtl.Size.of(channels, rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn arNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    blocks: Ref,
    partial: Ref,
    queries: Ref,
    nw: [3]Ref,
    out: [3]Ref,
    sources_: u32,
    n_queries: u32,
    rows: u32,
    bf16: bool,
) void {
    std.debug.assert(sources_ > 0 and sources_ <= 5 and n_queries > 0 and n_queries <= 3 and rows > 0 and rows <= max_rows);
    e.setPipeline(if (bf16) p.ar_bf16_norm.? else p.ar_norm.?);
    bind(e, &.{ blocks, partial, queries, nw[0], nw[1], nw[2], out[0], out[1], out[2] });
    e.setValue(plan.ArNormArgs{ .sources = sources_, .queries = n_queries, .rows = rows }, 9);
    e.dispatchGroups(mtl.Size.of(n_queries, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn arWideMixNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    blocks: Ref,
    partial: Ref,
    cells: Ref,
    nw: [3]Ref,
    out: [3]Ref,
    sources_: u32,
    n_queries: u32,
    rows: u32,
    bf16: bool,
) void {
    std.debug.assert(sources_ > 0 and sources_ <= 5 and n_queries > 0 and n_queries <= 3 and rows > 0 and rows <= max_rows);
    e.setPipeline(if (bf16) p.ar_wide_mix_bf16_norm.? else p.ar_wide_mix_norm.?);
    bind(e, &.{ blocks, partial, cells, nw[0], nw[1], nw[2], out[0], out[1], out[2] });
    e.setValue(plan.ArNormArgs{ .sources = sources_, .queries = n_queries, .rows = rows }, 9);
    e.dispatchGroups(mtl.Size.of(n_queries, rows, 1), mtl.Size.of(256, 1, 1));
}

pub const BlendRole = struct { h: Ref, m: Ref, forget: Ref, gain: Ref, nw: Ref, out: Ref };

pub fn blendNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    items: []const BlendRole,
    zeta: Ref,
    rows: u32,
    m_stride: u32,
    scratch_stride: u32,
) void {
    std.debug.assert(rows > 0 and rows <= max_rows and items.len > 0 and items.len <= 3);
    const s0 = items[0];
    const s1 = if (items.len > 1) items[1] else s0;
    const s2 = if (items.len > 2) items[2] else s0;
    e.setPipeline(p.loop_blend_norm.?);
    bind(e, &.{
        s0.h,      s1.h,      s2.h,      s0.m,    s1.m,    s2.m,    zeta,
        s0.forget, s1.forget, s2.forget, s0.gain, s1.gain, s2.gain, s0.nw,
        s1.nw,     s2.nw,     s0.out,    s1.out,  s2.out,
    });
    e.setValue(plan.LoopArgs{ .rows = rows, .stride = m_stride, .roles = @intCast(items.len), .scratch_stride = scratch_stride }, 19);
    e.dispatchGroups(mtl.Size.of(rows, @intCast(items.len), 1), mtl.Size.of(256, 1, 1));
}

pub fn routerFused(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, weight: Ref, bias: Ref, ids: Ref, weights: Ref, rows: u32) void {
    std.debug.assert(rows > 0 and rows <= max_rows);
    e.setPipeline(p.router_fused.?);
    bind(e, &.{ x, weight, bias, ids, weights });
    e.setValue(plan.RouteArgs{ .rows = rows }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(p.router_threads, 1, 1));
}

pub fn routerGroupCompact1(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    weight: Ref,
    bias: Ref,
    ids: Ref,
    weights: Ref,
    counts: Ref,
    members: Ref,
    meta: Ref,
    cap: u32,
    gu_tiles: u32,
    down_tiles: u32,
) void {
    std.debug.assert(cap > 0);
    e.setPipeline(p.router_group_compact_1.?);
    bind(e, &.{ x, weight, bias, ids, weights, counts, members, meta });
    e.setValue(plan.RouteCompactArgs{ .cap = cap, .gu_tiles = gu_tiles, .down_tiles = down_tiles }, 8);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(p.router_threads, 1, 1));
}

pub fn groupCompact(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    ids: Ref,
    counts: Ref,
    members: Ref,
    meta: Ref,
    pairs: u32,
    cap: u32,
    experts_n: u32,
    gu_tiles: u32,
    down_tiles: u32,
) void {
    std.debug.assert(pairs > 0 and pairs <= max_group_pairs and experts_n > 0 and experts_n <= plan.experts);
    e.setPipeline(p.group_compact.?);
    bind(e, &.{ ids, counts, members, meta });
    e.setValue(plan.GroupCompactArgs{
        .pairs = pairs,
        .cap = cap,
        .experts = experts_n,
        .gu_tiles = gu_tiles,
        .down_tiles = down_tiles,
    }, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
}
