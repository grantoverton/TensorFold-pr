//! Decode Wave 4 EXL3 pipelines: 1-TG 256-thr ballot group+compact and fused combine+mlp_post (rows <= 64).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ref_mod = @import("inkling2_metal_ref");

pub const View = ref_mod.Ref;
pub const max_rows: u32 = 64;
pub const max_pairs: u32 = 512;
pub const max_experts: u32 = 128;
pub const env_gc_1tg = "TF_INK_EXL3_GROUP_COMPACT_1TG";
pub const env_combine_post = "TF_INK_EXL3_COMBINE_MLP_POST";

pub const GroupCompactArgs = extern struct {
    pairs: u32,
    cap: u32,
    experts: u32,
    gu_tiles: u32,
    down_tiles: u32,
    pad: u32 = 0,
};

pub const CombinePostArgs = extern struct {
    raw_base: u64,
    topk: u32,
    hidden: u32,
    experts: u32,
    n_segs: u32,
};

comptime {
    if (@sizeOf(GroupCompactArgs) != 24 or @sizeOf(CombinePostArgs) != 24) @compileError("Exl3DecodeW4 ABI drift");
}

pub const CombineMlpPost = struct {
    conv_segs: View,
    conv_weight: View,
    partial: View,
    p_out: View,
    raw_base: u64,
    n_segs: u32,
    max_seg_rows: u32,
    res_bufs: []const mtl.Buffer = &.{},
};

pub const Pipelines = struct {
    lib: mtl.Library,
    gc_1tg: ?mtl.Pipeline = null,
    combine_post_r1: ?mtl.Pipeline = null,
    combine_post_2x8: ?mtl.Pipeline = null,

    pub fn loadOptional(device: mtl.Device) !?Pipelines {
        const want_gc = try @import("sys").environment.read(bool, "TF_INK_EXL3_GROUP_COMPACT_1TG", false);
        const want_cp = try @import("sys").environment.read(bool, "TF_INK_EXL3_COMBINE_MLP_POST", false);
        if (!want_gc and !want_cp) return null;
        const p = try load(device, want_gc, want_cp);
        if (want_gc) std.log.info("inkling2: EXL3 1-TG ballot group+compact enabled (2KB TG, rows<=64, 0-ULP; {s})", .{env_gc_1tg});
        if (want_cp) std.log.info("inkling2: EXL3 fused combine+mlp_post enabled (<=8KB TG, rows<=64, 0-ULP; {s})", .{env_combine_post});
        return p;
    }

    pub fn load(device: mtl.Device, want_gc: bool, want_cp: bool) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.experts_exl3_decode_w4, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        var gc_1tg: ?mtl.Pipeline = null;
        var combine_post_r1: ?mtl.Pipeline = null;
        var combine_post_2x8: ?mtl.Pipeline = null;
        errdefer if (gc_1tg) |p| p.deinit();
        errdefer if (combine_post_r1) |p| p.deinit();
        errdefer if (combine_post_2x8) |p| p.deinit();
        if (want_gc) {
            const p = try mtl.Pipeline.init(device, lib, "tf_exl3_group_compact_1tg", false);
            if (p.maxThreads() < 256) {
                p.deinit();
                return error.ExpertLaunchLimit;
            }
            gc_1tg = p;
        }
        if (want_cp) {
            const r1 = try mtl.Pipeline.init(device, lib, "tf_exl3_combine_mlp_post_r1", false);
            errdefer r1.deinit();
            const r2 = try mtl.Pipeline.init(device, lib, "tf_exl3_combine_mlp_post_2x8", false);
            errdefer r2.deinit();
            if (r1.maxThreads() < 256 or r2.maxThreads() < 512) return error.ExpertLaunchLimit;
            combine_post_r1 = r1;
            combine_post_2x8 = r2;
        }
        return .{ .lib = lib, .gc_1tg = gc_1tg, .combine_post_r1 = combine_post_r1, .combine_post_2x8 = combine_post_2x8 };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.combine_post_2x8) |pipe| pipe.deinit();
        if (p.combine_post_r1) |pipe| pipe.deinit();
        if (p.gc_1tg) |pipe| pipe.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    pub fn canGroupCompact1Tg(p: *const Pipelines, rows: u32, pairs: u32, experts: u32) bool {
        return p.gc_1tg != null and rows > 0 and rows <= max_rows and pairs > 0 and pairs <= max_pairs and experts > 0 and experts <= max_experts;
    }

    pub fn canCombineMlpPost(p: *const Pipelines, rows: u32) bool {
        return p.combine_post_r1 != null and p.combine_post_2x8 != null and rows > 0 and rows <= max_rows;
    }

    pub fn encodeGroupCompact1Tg(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        ids: View,
        counts: View,
        members: View,
        meta: mtl.Buffer,
        pairs: u32,
        cap: u32,
        experts: u32,
        gu_tiles: u32,
        down_tiles: u32,
    ) void {
        std.debug.assert(pairs > 0 and pairs <= max_pairs and experts > 0 and experts <= max_experts);
        e.setPipeline(p.gc_1tg.?);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(counts.buf, counts.off, 1);
        e.setBuffer(members.buf, members.off, 2);
        e.setBuffer(meta, 0, 3);
        e.setValue(GroupCompactArgs{
            .pairs = pairs,
            .cap = cap,
            .experts = experts,
            .gu_tiles = gu_tiles,
            .down_tiles = down_tiles,
        }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeCombineMlpPost(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        sums: View,
        desc: View,
        ids: View,
        weights: View,
        post: CombineMlpPost,
        topk: u32,
        hidden: u32,
        experts: u32,
    ) void {
        for (post.res_bufs) |b| e.useResource(b, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        const use_r1 = post.max_seg_rows == 1;
        e.setPipeline(if (use_r1) p.combine_post_r1.? else p.combine_post_2x8.?);
        const bufs = [_]View{ sums, desc, ids, weights, post.conv_segs, post.conv_weight, post.partial, post.p_out };
        for (bufs, 0..) |v, i| e.setBuffer(v.buf, v.off, i);
        e.setValue(CombinePostArgs{
            .raw_base = post.raw_base,
            .topk = topk,
            .hidden = hidden,
            .experts = experts,
            .n_segs = post.n_segs,
        }, 8);
        const threads: usize = if (use_r1) 256 else 512;
        e.dispatchGroups(mtl.Size.of(hidden / 128, post.n_segs, 1), mtl.Size.of(threads, 1, 1));
    }
};
