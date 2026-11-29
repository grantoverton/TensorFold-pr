//! Metal attention pipeline bundle and loader for Inkling 2 Mini.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const direct_mod = @import("attention_gqa3_direct.zig");
pub const planning = @import("attention_plan.zig");
const attention_rel = @import("attention_rel.zig");
const attn_w7 = @import("prefill_attn_w7.zig");
const gqa3_v2_mod = @import("attention_gqa3_v2.zig");
const gqa3_v2d_mod = @import("attention_gqa3_v2_direct.zig");
const attention_tree = @import("attention_tree.zig");

pub const Kernels = struct {
    scalar_lib: mtl.Library,
    prompt_lib: mtl.Library,
    prep: mtl.Pipeline,
    prep_slots: mtl.Pipeline,
    rel_table: mtl.Pipeline,
    decode: mtl.Pipeline,
    decode_slots: mtl.Pipeline,
    merge: mtl.Pipeline,
    prompt: mtl.Pipeline,
    prompt_sliding: mtl.Pipeline,
    units: bool,
    decode_chunk_max: u32 = 0,
    prefill_m5u: bool = false,
    prefill_w4: bool = false,
    prompt_m5u_lib: ?mtl.Library = null,
    prompt_m5u: ?mtl.Pipeline = null,
    prompt_m5u_single: ?mtl.Pipeline = null,
    prompt_sliding_m5u: ?mtl.Pipeline = null,
    prompt_w4_lib: ?mtl.Library = null,
    prompt_w4_sub: ?mtl.Pipeline = null,
    prompt_sliding_swa_skip: ?mtl.Pipeline = null,
    prep_fuse_lib: ?mtl.Library = null,
    rel_table_from_raw: ?mtl.Pipeline = null,
    static_kv_conv_prep: ?mtl.Pipeline = null,
    attn_gqa3: bool = false,
    gqa3_lib: ?mtl.Library = null,
    prep_batched: ?mtl.Pipeline = null,
    decode_gqa: ?mtl.Pipeline = null,
    decode_gqa_batched: ?mtl.Pipeline = null,
    gqa3_direct: ?direct_mod.Pipelines = null,
    rel_onfly: ?attention_rel.Pipelines = null,
    w7: ?attn_w7.Pipelines = null,
    gqa3_v2: ?gqa3_v2_mod.Pipelines = null,
    gqa3_v2d: ?gqa3_v2d_mod.Pipelines = null,
    tree: attention_tree.Pipelines,
    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Kernels {
        return initWith(a, device, false);
    }
    pub fn initWith(a: std.mem.Allocator, device: mtl.Device, load_prep_fuse: bool) !Kernels {
        var scalar_lib = try mtl.Library.fromSource(device, src.attention, mtl.CompileOptions.mlx());
        errdefer scalar_lib.deinit();
        const units = device.tensorUnits();
        const prompt_src = try a.dupe(u8, if (units) src.prompt_attention else src.prompt_attention_pre_m5);
        defer a.free(prompt_src);
        var prompt_lib = try mtl.Library.fromSource(device, prompt_src, mtl.CompileOptions.mlx());
        errdefer prompt_lib.deinit();
        var pipes: [8]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        const libs = [_]mtl.Library{ scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, prompt_lib, prompt_lib };
        const names = [_][]const u8{
            "tf_ink2_prep",  "tf_ink2_prep_slots",  "tf_ink2_rel_table",           "tf_ink2_attn_scalar", "tf_ink2_attn_slots",
            "tf_ink2_merge", "tf_ink2_attn_prompt", "tf_ink2_attn_prompt_sliding",
        };
        for (libs, names, &pipes) |lib, name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        const decode_chunk_max = try @import("sys").environment.read(u32, "TF_INK_DECODE_CHUNK_MAX", 0);
        if (decode_chunk_max > 0) std.log.info("inkling2: global decode/verify split-KV chunks capped at {d} for pos >= {d} (TF_INK_DECODE_CHUNK_MAX)", .{ decode_chunk_max, planning.decode_cap_pos });
        var prompt_m5u_lib: ?mtl.Library = null;
        var prompt_m5u: ?mtl.Pipeline = null;
        var prompt_m5u_single: ?mtl.Pipeline = null;
        var prompt_sliding_m5u: ?mtl.Pipeline = null;
        errdefer if (prompt_sliding_m5u) |pipe| pipe.deinit();
        errdefer if (prompt_m5u_single) |pipe| pipe.deinit();
        errdefer if (prompt_m5u) |pipe| pipe.deinit();
        errdefer if (prompt_m5u_lib) |*lib| lib.deinit();
        var prefill_m5u = false;
        if (try @import("sys").environment.read(bool, "TF_INK_PREFILL_ATTN_M5U", false)) {
            if (!units) {
                std.log.info("inkling2: TF_INK_PREFILL_ATTN_M5U needs M5 tensor units; prompt attention stays on the shipped kernel", .{});
            } else {
                prompt_m5u_lib = try mtl.Library.fromSource(device, src.prompt_attention_m5u, mtl.CompileOptions.mlx());
                prompt_m5u = try mtl.Pipeline.init(device, prompt_m5u_lib.?, "tf_ink2_attn_prompt_m5u", false);
                prompt_m5u_single = try mtl.Pipeline.init(device, prompt_m5u_lib.?, "tf_ink2_attn_prompt_m5u_single", false);
                prompt_sliding_m5u = try mtl.Pipeline.init(device, prompt_m5u_lib.?, "tf_ink2_attn_prompt_sliding_m5u", false);
                prefill_m5u = true;
                std.log.info("inkling2: prompt attention uses the zero-TG-memory 64-pair M5 tensor-unit kernels (TF_INK_PREFILL_ATTN_M5U)", .{});
            }
        }
        var prompt_w4_lib: ?mtl.Library = null;
        var prompt_w4_sub: ?mtl.Pipeline = null;
        var prompt_sliding_swa_skip: ?mtl.Pipeline = null;
        errdefer if (prompt_sliding_swa_skip) |pipe| pipe.deinit();
        errdefer if (prompt_w4_sub) |pipe| pipe.deinit();
        errdefer if (prompt_w4_lib) |*lib| lib.deinit();
        var prefill_w4 = false;
        const want_w4 = try @import("sys").environment.read(bool, "TF_INK_PREFILL_ATTN_W4", false);
        const want_swa = try @import("sys").environment.read(bool, "TF_INK_PREFILL_SKIP_SWA_KV", false);
        if ((want_w4 or want_swa) and units) {
            prompt_w4_lib = try mtl.Library.fromSource(device, src.prompt_attention_w4, mtl.CompileOptions.mlx());
            if (want_w4) {
                prompt_w4_sub = try mtl.Pipeline.init(device, prompt_w4_lib.?, "tf_ink2_attn_prompt_w4_sub", false);
                prefill_w4 = true;
                std.log.info("inkling2: global prompt attention uses Wave 4 sub-chunk M5U kernel at >=4096 keys (TF_INK_PREFILL_ATTN_W4)", .{});
            }
            if (want_swa) {
                prompt_sliding_swa_skip = try mtl.Pipeline.init(device, prompt_w4_lib.?, "tf_ink2_attn_prompt_sliding_swa_skip", false);
                std.log.info("inkling2: sliding prompt attention skips non-persistent KV writes via shared scratch (TF_INK_PREFILL_SKIP_SWA_KV)", .{});
            }
        }
        var prep_fuse_lib: ?mtl.Library = null;
        var rel_table_from_raw: ?mtl.Pipeline = null;
        var static_kv_conv_prep: ?mtl.Pipeline = null;
        errdefer if (static_kv_conv_prep) |pipe| pipe.deinit();
        errdefer if (rel_table_from_raw) |pipe| pipe.deinit();
        errdefer if (prep_fuse_lib) |*lib| lib.deinit();
        if (load_prep_fuse) {
            prep_fuse_lib = try mtl.Library.fromSource(device, src.attention_prep_fuse, mtl.CompileOptions.mlx());
            rel_table_from_raw = try mtl.Pipeline.init(device, prep_fuse_lib.?, "tf_ink2_rel_table_from_raw", false);
            static_kv_conv_prep = try mtl.Pipeline.init(device, prep_fuse_lib.?, "tf_ink2_static_kv_conv_prep", false);
        }
        var gqa3_v2 = try gqa3_v2_mod.Pipelines.loadOptional(device);
        errdefer if (gqa3_v2) |*v| v.deinit();
        var gqa3_v2d = try gqa3_v2d_mod.Pipelines.loadOptional(device);
        errdefer if (gqa3_v2d) |*v| v.deinit();
        const attn_gqa3 = (try @import("sys").environment.read(bool, "TF_INK_ATTN_GQA3", false)) or gqa3_v2 != null or gqa3_v2d != null;
        var gqa3_lib: ?mtl.Library = null;
        var prep_batched: ?mtl.Pipeline = null;
        var decode_gqa: ?mtl.Pipeline = null;
        var decode_gqa_batched: ?mtl.Pipeline = null;
        var gqa3_direct: ?direct_mod.Pipelines = null;
        errdefer if (gqa3_direct) |*gd| gd.deinit();
        errdefer if (decode_gqa_batched) |pipe| pipe.deinit();
        errdefer if (decode_gqa) |pipe| pipe.deinit();
        errdefer if (prep_batched) |pipe| pipe.deinit();
        errdefer if (gqa3_lib) |*lib| lib.deinit();
        if (attn_gqa3) {
            gqa3_lib = try mtl.Library.fromSource(device, src.attention_gqa3, mtl.CompileOptions.mlx());
            prep_batched = try mtl.Pipeline.init(device, gqa3_lib.?, "tf_ink2_prep_batched", false);
            decode_gqa = try mtl.Pipeline.init(device, gqa3_lib.?, "tf_ink2_attn_scalar_gqa", false);
            decode_gqa_batched = try mtl.Pipeline.init(device, gqa3_lib.?, "tf_ink2_attn_scalar_gqa_batched", false);
            if (prep_batched.?.maxThreads() < 32 or decode_gqa.?.maxThreads() < 32 or decode_gqa_batched.?.maxThreads() < 32) return error.AttentionThreads;
            std.log.info("inkling2: exact 0-TG GQA 3:1 decode KV reuse and multi-stream batched attention enabled (TF_INK_ATTN_GQA3)", .{});
            if (try @import("sys").environment.read(bool, "TF_INK_ATTN_GQA3_DIRECT", false)) {
                gqa3_direct = try direct_mod.Pipelines.load(device, src.attention_gqa3_direct);
                std.log.info("inkling2: single-pass 0-ULP direct GQA3 decode attention enabled (TF_INK_ATTN_GQA3_DIRECT)", .{});
            }
        }
        var rel_onfly = try attention_rel.Pipelines.load(device, units);
        errdefer if (rel_onfly) |*p| p.deinit();
        var w7 = try attn_w7.Pipelines.loadOptional(device);
        errdefer if (w7) |*p| p.deinit();
        var tree = try attention_tree.Pipelines.load(device);
        errdefer tree.deinit();
        return .{
            .scalar_lib = scalar_lib,
            .prompt_lib = prompt_lib,
            .prep = pipes[0],
            .prep_slots = pipes[1],
            .rel_table = pipes[2],
            .decode = pipes[3],
            .decode_slots = pipes[4],
            .merge = pipes[5],
            .prompt = pipes[6],
            .prompt_sliding = pipes[7],
            .units = units,
            .decode_chunk_max = decode_chunk_max,
            .prefill_m5u = prefill_m5u,
            .prefill_w4 = prefill_w4,
            .prompt_m5u_lib = prompt_m5u_lib,
            .prompt_m5u = prompt_m5u,
            .prompt_m5u_single = prompt_m5u_single,
            .prompt_sliding_m5u = prompt_sliding_m5u,
            .prompt_w4_lib = prompt_w4_lib,
            .prompt_w4_sub = prompt_w4_sub,
            .prompt_sliding_swa_skip = prompt_sliding_swa_skip,
            .prep_fuse_lib = prep_fuse_lib,
            .rel_table_from_raw = rel_table_from_raw,
            .static_kv_conv_prep = static_kv_conv_prep,
            .attn_gqa3 = attn_gqa3,
            .gqa3_lib = gqa3_lib,
            .prep_batched = prep_batched,
            .decode_gqa = decode_gqa,
            .decode_gqa_batched = decode_gqa_batched,
            .gqa3_direct = gqa3_direct,
            .rel_onfly = rel_onfly,
            .w7 = w7,
            .gqa3_v2 = gqa3_v2,
            .gqa3_v2d = gqa3_v2d,
            .tree = tree,
        };
    }
    pub fn attendOpts(k: *const Kernels) planning.AttendOpts {
        return .{ .decode_chunk_max = k.decode_chunk_max, .prefill_m5u = k.prefill_m5u or k.rel_onfly != null or (k.w7 != null and k.w7.?.sliding_w7 != null), .prefill_w4 = k.prefill_w4 or (k.w7 != null and k.w7.?.w4_sub_w7 != null), .gqa3 = k.attn_gqa3 };
    }
    pub fn hasRelOnfly(k: *const Kernels) bool {
        return k.rel_onfly != null;
    }
    pub fn deinit(k: *Kernels) void {
        k.tree.deinit();
        if (k.gqa3_direct) |*gd| gd.deinit();
        if (k.gqa3_v2d) |*v| v.deinit();
        if (k.gqa3_v2) |*v| v.deinit();
        if (k.w7) |*p| p.deinit();
        if (k.rel_onfly) |*p| p.deinit();
        if (k.decode_gqa_batched) |pipe| pipe.deinit();
        if (k.decode_gqa) |pipe| pipe.deinit();
        if (k.prep_batched) |pipe| pipe.deinit();
        if (k.gqa3_lib) |*lib| lib.deinit();
        if (k.static_kv_conv_prep) |pipe| pipe.deinit();
        if (k.rel_table_from_raw) |pipe| pipe.deinit();
        if (k.prep_fuse_lib) |*lib| lib.deinit();
        if (k.prompt_sliding_swa_skip) |pipe| pipe.deinit();
        if (k.prompt_w4_sub) |pipe| pipe.deinit();
        if (k.prompt_w4_lib) |*lib| lib.deinit();
        if (k.prompt_sliding_m5u) |pipe| pipe.deinit();
        if (k.prompt_m5u_single) |pipe| pipe.deinit();
        if (k.prompt_m5u) |pipe| pipe.deinit();
        if (k.prompt_m5u_lib) |*lib| lib.deinit();
        k.prompt_sliding.deinit();
        k.prompt.deinit();
        k.merge.deinit();
        k.decode_slots.deinit();
        k.decode.deinit();
        k.rel_table.deinit();
        k.prep_slots.deinit();
        k.prep.deinit();
        k.prompt_lib.deinit();
        k.scalar_lib.deinit();
        k.* = undefined;
    }
};
