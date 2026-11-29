//! Wave 7 prompt attention + 1-lane-SFU merge pipelines (TF_INK_PREFILL_ATTN_W7, 0-ULP).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const planning = @import("attention_plan.zig");
const direct_mod = @import("attention_gqa3_direct.zig");

pub const Ref = direct_mod.Ref;
pub const Cache = direct_mod.Cache;
pub const RowMeta = direct_mod.RowMeta;
pub const max_merge_parts: u32 = 64;

pub const MergeW7Args = extern struct {
    heads: u32,
    window: u32,
    chunk: u32,
    c0: u32,
    chunks: u32,
    subs: u32,
    chunk_max: u32 = 0,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(MergeW7Args) != 32) @compileError("MergeW7Args ABI drift");
}

pub const Pipelines = struct {
    merge_lib: mtl.Library,
    merge_w7: mtl.Pipeline,
    prompt_lib: ?mtl.Library = null,
    sliding_w7: ?mtl.Pipeline = null,
    w4_sub_w7: ?mtl.Pipeline = null,

    pub fn loadOptional(device: mtl.Device) !?Pipelines {
        if (!try @import("sys").environment.read(bool, "TF_INK_PREFILL_ATTN_W7", false)) return null;
        const p = try load(device);
        std.log.info("inkling2: Wave 7 prompt attention enabled (1-lane-SFU 1KB-TG merge, tab4 sliding, keep!=1 skip; TF_INK_PREFILL_ATTN_W7)", .{});
        return p;
    }

    pub fn load(device: mtl.Device) !Pipelines {
        var merge_lib = try mtl.Library.fromSource(device, src.attention_merge_w7, mtl.CompileOptions.mlx());
        errdefer merge_lib.deinit();
        const merge_w7 = try mtl.Pipeline.init(device, merge_lib, "tf_ink2_merge_w7", false);
        errdefer merge_w7.deinit();
        var prompt_lib: ?mtl.Library = null;
        var sliding_w7: ?mtl.Pipeline = null;
        var w4_sub_w7: ?mtl.Pipeline = null;
        errdefer if (prompt_lib) |*lib| lib.deinit();
        errdefer if (sliding_w7) |p| p.deinit();
        errdefer if (w4_sub_w7) |p| p.deinit();
        if (device.tensorUnits()) {
            prompt_lib = try mtl.Library.fromSource(device, src.prompt_attention_w7, mtl.CompileOptions.mlx());
            sliding_w7 = try mtl.Pipeline.init(device, prompt_lib.?, "tf_ink2_attn_prompt_sliding_w7", false);
            w4_sub_w7 = try mtl.Pipeline.init(device, prompt_lib.?, "tf_ink2_attn_prompt_w4_sub_w7", false);
        }
        return .{
            .merge_lib = merge_lib,
            .merge_w7 = merge_w7,
            .prompt_lib = prompt_lib,
            .sliding_w7 = sliding_w7,
            .w4_sub_w7 = w4_sub_w7,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.w4_sub_w7) |pipe| pipe.deinit();
        if (p.sliding_w7) |pipe| pipe.deinit();
        if (p.prompt_lib) |*lib| lib.deinit();
        p.merge_w7.deinit();
        p.merge_lib.deinit();
        p.* = undefined;
    }

    pub fn canMerge(launch: planning.Launch, l: planning.Layer) bool {
        return launch.path == .prompt and launch.partials_rh <= max_merge_parts and (l.window == 0 or l.chunk > 0);
    }

    pub fn encodeMerge(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        launch: planning.Launch,
        meta: RowMeta,
        part_o: Ref,
        part_ml: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) void {
        const single_sliding = launch.path == .prompt and l.window > 0;
        e.setPipeline(p.merge_w7);
        for ([_]Ref{ part_o, part_ml, sink, gate, meta.pos, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(MergeW7Args{
            .heads = r.heads,
            .window = if (single_sliding) 0 else l.window,
            .chunk = if (single_sliding) r.last_pos + 1 else l.chunk,
            .c0 = 0,
            .chunks = launch.partials_rh,
            .subs = launch.subs,
            .chunk_max = 0,
        }, 6);
        e.dispatchGroups(mtl.Size.of(launch.merge_grid[0], 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
    }
};
