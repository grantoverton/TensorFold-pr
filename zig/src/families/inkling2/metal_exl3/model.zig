//! Inkling 2 Mini's resident text model: validated checkpoint weights and every Metal pipeline.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const cfg = @import("../config.zig");
const layer_plan = @import("../plan.zig");
const ck = @import("../../../core/checkpoint_metal.zig");
const shards = @import("core").checkpoint_host;
const attention = @import("attention.zig");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const experts_exl3 = @import("experts_exl3.zig");
const state = @import("state.zig");
const loop = @import("loop.zig");
const dense_fuse = @import("dense_fuse.zig");
const dense_units = @import("dense_units.zig");
const glue_wide = @import("glue_wide.zig");
const fp8d = @import("../fp8_dense.zig");
const fp8_matmul = @import("fp8_matmul.zig");
const sample = @import("sample.zig");
const small_fuse = @import("small_fuse.zig");
const prefill_conv_fast = @import("prefill_conv_fast.zig");
const prefill_one_tg = @import("prefill_one_tg.zig");
const prefill_conv_res_fuse = @import("prefill_conv_res_fuse.zig");
const decode_gnr_mod = @import("decode_gate_norm_router.zig");
const decode_loop_w8_mod = @import("decode_loop_w8.zig");
const decode_aux_w9_mod = @import("decode_aux_w9.zig");
const decode_tree_conv_w10_mod = @import("decode_tree_conv_w10.zig");
const decode_gnr_w10_mod = @import("decode_gnr_w10.zig");
const decode_prep_w10_mod = @import("decode_prep_w10.zig");
const tree_ops = @import("tree_ops.zig");
const mv = @import("mv.zig");
const mv_mma = @import("mv_mma.zig");

const mw = @import("model_weights.zig");
pub const Tensor = mw.Tensor;
pub const DynamicConv = mw.DynamicConv;
pub const Conv = mw.Conv;
pub const Controller = mw.Controller;
pub const AttentionWeights = mw.AttentionWeights;
pub const ExpertMatrix = mw.ExpertMatrix;
pub const LayerWeights = mw.LayerWeights;
pub const Weights = mw.Weights;
pub const runtime_source = mw.runtime_source;
pub const RuntimeOp = mw.RuntimeOp;
pub const runtime_names = mw.runtime_names;
pub const admitConfig = mw.admitConfig;
const loadWeights = mw.loadWeights;

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    checkpoint: ck.Checkpoint,
    weights: Weights,
    weight_plan: layer_plan.Plan,
    attention: attention.Kernels,
    glue: glue.Pipelines,
    tree_ops: tree_ops.Pipelines,
    experts: experts.Pipelines,
    /// Present exactly when every layer's routed experts are EXL3 trellis groups.
    exl3: ?experts_exl3.Store = null,
    loop: loop.Pipelines,
    dense: mv.Pipelines,
    dense_fuse: dense_fuse.Pipelines,
    dense_mma: mv_mma.Pipelines,
    dense_units: ?dense_units.Pipelines,
    norm: mtl.Pipeline,
    runtime: [runtime_names.len]mtl.Pipeline,
    /// TF_INK_STAGE_MS: 1 splits small-pass command buffers by stage and logs per-stage GPU ms.
    stage_ms: bool = false,
    stage_ms_prefill: bool = false,
    /// TF_INK_ROUTER_WIDE: 1 splits the router into wide scores + pick launches.
    router_wide: bool = false,
    /// TF_INK_WIDE_AR: runs small-pass attention-residual mixes (<= glue_wide.max_rows) as two wide launches.
    ar_wide: ?glue_wide.Wide = null,
    /// TF_INK_PREFILL_TAIL: 1 runs a tapless prompt chunk's last visit after attention on trailing rows only.
    prefill_tail: bool = false,
    /// Small-kernel bitwise-exact fusion flags (TF_INK_FUSE_*), all default off.
    fuse_flags: small_fuse.Flags = .{},
    small_fuse: ?small_fuse.Pipelines = null,
    prefill_conv_fast_on: bool = false,
    prefill_rel_fast: bool = false,
    skip_swa_kv: bool = false,
    prefill_conv_fast: ?prefill_conv_fast.Pipelines = null,
    prefill_one_tg: bool = false,
    one_tg: ?prefill_one_tg.Pipelines = null,
    prefill_conv_res_fuse_on: bool = false,
    conv_res_fuse: ?prefill_conv_res_fuse.Pipelines = null,
    decode_gnr: ?decode_gnr_mod.Pipelines = null,
    decode_loop_w8: ?decode_loop_w8_mod.Pipelines = null,
    decode_aux_w9: ?decode_aux_w9_mod.Pipelines = null,
    tree_conv_fuse_w10: ?decode_tree_conv_w10_mod.Pipelines = null,
    decode_gnr_w10: ?decode_gnr_w10_mod.Pipelines = null,
    decode_prep_w10: ?decode_prep_w10_mod.Pipelines = null,
    decode_cb_batch: bool = false,
    /// TF_INK_TAIL_HASH (debug): 1 logs a hash of the conv states and logits after each prompt chunk.
    tail_hash: bool = false,
    /// TF_INK_SPLIT_CB, read at load: N > 0 commits a decode or verify pass's first N visits as its own command buffer.
    split_cb: u32 = 0,
    /// TF_INK_PREFILL_CHUNK_1024, read at load: prompt chunk width (512 default, 1024 when enabled).
    prompt_rows: usize = state.prompt_rows,
    /// TF_INK_PREFILL_NO_CUTS, read at load: 1 omits intra-pass CB cuts on wide prefill chunks.
    prefill_no_cuts: bool = false,
    /// TF_INK_FUSE_REL_PREP, read at load: 1 fuses rel_prep into rel_table and overlaps it with KV conv and Q prep.
    fuse_rel_prep: bool = false,
    /// TF_INK_FUSE_KV_CONV_PREP, read at load: 1 fuses static KV short-conv with KV cache and Q prep.
    fuse_kv_conv_prep: bool = false,
    /// TF_INK_UNRETAINED_CB, read at load: 1 uses unretained Metal command buffers for decode/verify/drafter passes.
    unretained_cb: bool = false,
    /// TF_INK_FUSE_UNGATED_NORM, read at load: 1 fuses layer-0 BF16 norm and register-cached ungated AR->Norm.
    fuse_ungated_norm: bool = false,
    /// TF_INK_LOOP_VEC4, read at load: 1 uses register-buffered loop_gates and bfloat4 256B-TG-zeta loop_blend.
    loop_vec4: bool = false,
    /// TF_INK_KV_CONV_PAIR, read at load: 1 pairs K and V dynamic and prefill static short convolutions.
    kv_conv_pair: bool = false,
    /// Native exact 128x128 / 1x128 OCP E4M3FN Block-FP8 dense & unembed pipelines (M1-M4 Metal 3 / M5+ NAX).
    fp8: ?fp8_matmul.Pipelines = null,
    /// TF_INK_GPU_SAMPLE, read at load: 1 enables on-GPU exact histogram sampling for eligible rows.
    gpu_sample: ?sample.State = null,
    /// Cache slots whose visit-entry rows fill feature taps 0..2 (the fourth tap is the normed hidden).
    tap_cache_slots: [3]u8 = .{ 5, 23, 41 },

    pub const LoadOptions = struct {
        /// --loops: core passes for a variable-loop checkpoint (null: its own num_passes).
        loops: ?u32 = null,
        /// Keep unembed resident for a drafter that reads it at runtime.
        keep_bf16_unembed: bool = false,
        /// Keep deferred shard descriptors open until `finishLoad` (for a drafter shortlist read).
        defer_close_shards: bool = false,
    };

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Model {
        return loadWith(gpa, io, dir, .{});
    }

    /// The model re-planned for `loops` core passes; its weights serve every count.
    pub fn setLoops(m: *Model, loops: u32) !void {
        const c = try cfg.withLoops(m.config, loops);
        try admitConfig(&c);
        var precisions: [24]layer_plan.Precision = undefined;
        for (&precisions, 0..) |*p, i| p.* = m.weight_plan.at(@intCast(i)).precision;
        const p = try layer_plan.build(&c.text, &precisions);
        if (p.n_visits != c.text.visitCount() or p.n_visits > state.max_visit_slots) return error.UnsupportedInkling2Loop;
        m.config = c;
        m.weight_plan = p;
    }

    pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, options: LoadOptions) !*Model {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.tap_cache_slots = .{ 5, 23, 41 };
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(1 << 24));
        defer gpa.free(text);
        var why: cfg.Why = .{};
        m.config = cfg.parse(gpa, text, &why) catch |err| {
            std.log.err("inkling2_loop: {s}", .{why.text()});
            return err;
        };
        if (options.loops) |loops| m.config = try cfg.withLoops(m.config, loops);
        try admitConfig(&m.config);
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        std.log.info("inkling2_loop: Metal device {s} (gen={d}, tensorUnits={})", .{ std.mem.span(m.device.name()), m.device.generation(), m.device.tensorUnits() });
        m.queue = try m.device.queue();
        m.stage_ms = envStageMs();
        m.stage_ms_prefill = try @import("sys").environment.read(bool, "TF_INK_STAGE_MS_PREFILL", false);
        m.router_wide = envRouterWide();
        m.prefill_tail = envOn("TF_INK_PREFILL_TAIL");
        m.tail_hash = envOn("TF_INK_TAIL_HASH");
        m.split_cb = try @import("sys").environment.read(u32, "TF_INK_SPLIT_CB", 0);
        const chunk_1024 = try @import("sys").environment.read(u32, "TF_INK_PREFILL_CHUNK_1024", 0) != 0;
        const chunk_2048 = try @import("sys").environment.read(u32, "TF_INK_PREFILL_CHUNK_2048", 0) != 0;
        const chunk_4096 = try @import("sys").environment.read(bool, "TF_INK_PREFILL_CHUNK_4096", false);
        m.prompt_rows = if (chunk_4096) state.mega_prompt_rows else if (chunk_2048) state.ultra_prompt_rows else if (chunk_1024) state.wide_prompt_rows else state.prompt_rows;
        m.prefill_no_cuts = try @import("sys").environment.read(u32, "TF_INK_PREFILL_NO_CUTS", 0) != 0;
        const env_mod = @import("sys").environment;
        m.fuse_flags = .{
            .mlp_post = try env_mod.read(bool, small_fuse.plan.env_mlp_post, false),
            .ar_norm = try env_mod.read(bool, small_fuse.plan.env_ar_norm, false),
            .gate_norm = try env_mod.read(bool, small_fuse.plan.env_gate_norm, false),
            .router = try env_mod.read(bool, small_fuse.plan.env_router, false),
        };
        m.small_fuse = null;
        m.fuse_rel_prep = try env_mod.read(bool, "TF_INK_FUSE_REL_PREP", false);
        m.fuse_kv_conv_prep = try env_mod.read(bool, "TF_INK_FUSE_KV_CONV_PREP", false);
        m.prefill_conv_fast_on = try env_mod.read(bool, "TF_INK_PREFILL_CONV_FAST", false);
        m.prefill_rel_fast = try env_mod.read(bool, "TF_INK_PREFILL_REL_FAST", false);
        m.skip_swa_kv = try env_mod.read(bool, "TF_INK_PREFILL_SKIP_SWA_KV", false);
        m.prefill_conv_fast = null;
        m.unretained_cb = try env_mod.read(bool, "TF_INK_UNRETAINED_CB", false);
        m.fuse_ungated_norm = try env_mod.read(bool, "TF_INK_FUSE_UNGATED_NORM", false);
        m.loop_vec4 = try env_mod.read(bool, "TF_INK_LOOP_VEC4", false);
        m.kv_conv_pair = try env_mod.read(bool, "TF_INK_KV_CONV_PAIR", false);
        m.prefill_one_tg = try env_mod.read(bool, "TF_INK_PREFILL_ONE_TG", false);
        m.one_tg = null;
        m.prefill_conv_res_fuse_on = try env_mod.read(bool, "TF_INK_PREFILL_CONV_RES_FUSE", false);
        m.conv_res_fuse = null;
        m.decode_gnr = null;
        m.decode_cb_batch = try env_mod.read(bool, "TF_INK_DECODE_CB_BATCH", false);
        if (chunk_4096) {
            std.log.info("inkling2_loop: TF_INK_PREFILL_CHUNK_4096 enabled (prompt_rows={d}, sliding_ring={d})", .{ m.prompt_rows, state.slidingRingFor(m.prompt_rows) });
        } else if (chunk_2048) {
            std.log.info("inkling2_loop: TF_INK_PREFILL_CHUNK_2048 enabled (prompt_rows={d}, sliding_ring={d})", .{ m.prompt_rows, state.slidingRingFor(m.prompt_rows) });
        } else if (chunk_1024) std.log.info("inkling2_loop: TF_INK_PREFILL_CHUNK_1024 enabled (prompt_rows={d}, sliding_ring={d})", .{ m.prompt_rows, state.slidingRingFor(m.prompt_rows) });
        if (m.prefill_conv_fast_on) std.log.info("inkling2_loop: TF_INK_PREFILL_CONV_FAST enabled (direct 2D prefill conv+partial, fused static KV conv+prep, 2D stage_conv)", .{});
        if (m.prefill_rel_fast) std.log.info("inkling2_loop: TF_INK_PREFILL_REL_FAST enabled (coalesced 8-row bfloat4 rel_table_from_raw)", .{});
        if (m.prefill_no_cuts) std.log.info("inkling2_loop: TF_INK_PREFILL_NO_CUTS enabled (single command buffer per wide prefill chunk)", .{});
        if (m.fuse_rel_prep) std.log.info("inkling2_loop: TF_INK_FUSE_REL_PREP enabled (fused rel_table from raw)", .{});
        if (m.fuse_kv_conv_prep) std.log.info("inkling2_loop: TF_INK_FUSE_KV_CONV_PREP enabled (fused static KV conv + prep)", .{});
        if (m.unretained_cb) std.log.info("inkling2_loop: TF_INK_UNRETAINED_CB enabled (unretained Metal command buffers)", .{});
        if (m.fuse_ungated_norm) std.log.info("inkling2_loop: TF_INK_FUSE_UNGATED_NORM enabled (layer-0 BF16 norm and register-cached ungated AR->Norm)", .{});
        if (m.loop_vec4) std.log.info("inkling2_loop: TF_INK_LOOP_VEC4 enabled (register-buffered loop_gates and bfloat4 TG-zeta loop_blend)", .{});
        if (m.kv_conv_pair) std.log.info("inkling2_loop: TF_INK_KV_CONV_PAIR enabled (paired K+V dynamic and prefill static short convolutions)", .{});
        if (m.prefill_one_tg) std.log.info("inkling2_loop: TF_INK_PREFILL_ONE_TG enabled (1-TG register-cached AR, 3-way F32 norm, gates_vec4, 16-row router)", .{});
        if (m.prefill_conv_res_fuse_on) std.log.info("inkling2_loop: TF_INK_PREFILL_CONV_RES_FUSE enabled (200B-TG fused direct attn conv+partial+AR(+norm) + overlapped conv hist)", .{});
        if (m.decode_cb_batch) std.log.info("inkling2_loop: TF_INK_DECODE_CB_BATCH enabled (unretained decode CBs, once-per-encoder EXL3 resource declaration, O(1) 4KB-TG group+compact, paired K+V conv)", .{});
        errdefer m.queue.deinit();

        m.exl3 = null;
        m.fp8 = null;
        m.gpu_sample = null;
        m.checkpoint = ck.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        const fmt = try fp8d.detectTargetFormat(gpa, files);
        for (files) |path| try m.checkpoint.addFileSplit(m.device, path, "", "model.llm.", null);

        var precisions: [24]layer_plan.Precision = undefined;
        var exl3_model = false;
        for (&precisions, 0..) |*p, i| {
            var namebuf: [128]u8 = undefined;
            const trellis = try std.fmt.bufPrint(&namebuf, "model.llm.layers.{d}.mlp.experts.0.gate_proj.trellis", .{i});
            p.* = if (m.checkpoint.has(trellis)) .exl3 else if (i < 20) .nvfp4 else .mxfp8;
            exl3_model = exl3_model or p.* == .exl3;
        }
        if (exl3_model) for (precisions) |p| if (p != .exl3) return error.MixedExpertFormat;
        m.weight_plan = try layer_plan.build(&m.config.text, &precisions);
        if (m.weight_plan.n_visits != m.config.text.visitCount() or m.weight_plan.n_visits > state.max_visit_slots) return error.UnsupportedInkling2Loop;
        m.weights = try loadWeights(&m.checkpoint, &m.config, &m.weight_plan, fmt);
        if (exl3_model) {
            m.exl3 = try experts_exl3.Store.load(gpa, m.device, &m.checkpoint, &m.config, @intCast(m.prompt_rows));
            errdefer if (m.exl3) |*xs| xs.deinit();
        }
        const want_gpu_sample = try @import("sys").environment.read(bool, sample.plan.env_name, false);
        if (fmt.fp8_attn or fmt.fp8_unembed) {
            m.fp8 = try fp8_matmul.Pipelines.load(m.device, want_gpu_sample and fmt.fp8_unembed);
            std.log.info(
                "inkling2_loop: native exact Block-FP8 enabled ({s}, attn={}, unembed={}, fp8_embed={})",
                .{ if (m.fp8.?.use_nax) "Metal 4 NAX" else "Metal 3 simdgroup_matrix", fmt.fp8_attn, fmt.fp8_unembed, fmt.fp8_embed },
            );
        }
        errdefer if (m.fp8) |*f| f.deinit();
        if (want_gpu_sample) m.gpu_sample = try sample.State.load(m.device, !fmt.fp8_unembed, m.config.text.unpadded_vocab);
        errdefer if (m.gpu_sample) |*gs| gs.deinit();

        m.attention = try attention.Kernels.initWith(gpa, m.device, m.fuse_rel_prep or m.fuse_kv_conv_prep);
        errdefer m.attention.deinit();
        m.glue = try glue.Pipelines.loadWith(m.device, .{ .fuse_ungated_norm = m.fuse_ungated_norm, .kv_conv_pair = m.kv_conv_pair or m.decode_cb_batch });
        errdefer m.glue.deinit();
        m.tree_ops = try tree_ops.Pipelines.load(m.device);
        errdefer m.tree_ops.deinit();
        m.ar_wide = if (glue_wide.enabled()) try glue_wide.Wide.load(m.device) else null;
        errdefer if (m.ar_wide) |*aw| aw.deinit();
        m.small_fuse = if (m.fuse_flags.any()) try small_fuse.Pipelines.load(m.device, m.fuse_flags) else null;
        errdefer if (m.small_fuse) |*sf| sf.deinit();
        m.prefill_conv_fast = if (m.prefill_conv_fast_on or m.prefill_rel_fast or m.skip_swa_kv or m.prefill_conv_res_fuse_on) try prefill_conv_fast.Pipelines.load(m.device) else null;
        errdefer if (m.prefill_conv_fast) |*p| p.deinit();
        m.one_tg = if (m.prefill_one_tg) try prefill_one_tg.Pipelines.load(m.device) else null;
        errdefer if (m.one_tg) |*p| p.deinit();
        m.conv_res_fuse = if (m.prefill_conv_res_fuse_on) try prefill_conv_res_fuse.Pipelines.load(m.device) else null;
        errdefer if (m.conv_res_fuse) |*p| p.deinit();
        m.decode_gnr = try decode_gnr_mod.Pipelines.loadOptional(m.device);
        errdefer if (m.decode_gnr) |*p| p.deinit();
        m.decode_loop_w8 = try decode_loop_w8_mod.Pipelines.loadOptional(m.device);
        errdefer if (m.decode_loop_w8) |*p| p.deinit();
        m.decode_aux_w9 = try decode_aux_w9_mod.Pipelines.loadOptional(m.device);
        errdefer if (m.decode_aux_w9) |*p| p.deinit();
        if (m.decode_aux_w9 != null) std.log.info("inkling2_loop: TF_INK_EXL3_AUX_W9 enabled (parallel-source AR+norm+router+rot, 8-SG/4-SG combine, single-read AR mix, 32-thr mlp_post)", .{});
        m.tree_conv_fuse_w10 = try decode_tree_conv_w10_mod.Pipelines.loadOptional(m.device);
        errdefer if (m.tree_conv_fuse_w10) |*p| p.deinit();
        if (m.tree_conv_fuse_w10 != null) std.log.info("inkling2_loop: TF_INK_TREE_CONV_FUSE_W10 enabled (32-thr tree post-conv)", .{});
        m.decode_gnr_w10 = try decode_gnr_w10_mod.Pipelines.loadOptional(m.device);
        errdefer if (m.decode_gnr_w10) |*p| p.deinit();
        if (m.decode_gnr_w10 != null) std.log.info("inkling2_loop: TF_INK_GNR_GATED_W10 enabled (high-grid gated norm + 8-row-reuse router + rot_gu)", .{});
        m.decode_prep_w10 = try decode_prep_w10_mod.Pipelines.loadOptional(m.device);
        errdefer if (m.decode_prep_w10) |*p| p.deinit();
        if (m.decode_prep_w10 != null) std.log.info("inkling2_loop: TF_INK_PREP_W10 enabled (high-grid Q=1/3 arMix, ungated arBf16Norm, layer0 norm, fused gated prep)", .{});
        m.experts = try experts.Pipelines.load(m.device);
        errdefer m.experts.deinit();
        m.loop = try loop.Pipelines.loadForOneTg(m.device, @intCast(m.prompt_rows), m.loop_vec4, m.prefill_one_tg);
        errdefer m.loop.deinit();
        {
            const lib = try mtl.Library.fromSource(m.device, sources.spark25_glue, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
            defer lib.deinit();
            m.norm = try mtl.Pipeline.init(m.device, lib, "sp_norm", false);
        }
        errdefer m.norm.deinit();
        m.dense = try mv.Pipelines.load(m.device);
        errdefer m.dense.deinit();
        m.dense_fuse = try dense_fuse.Pipelines.load(m.device);
        errdefer m.dense_fuse.deinit();
        m.dense_mma = try mv_mma.Pipelines.load(m.device);
        errdefer m.dense_mma.deinit();
        m.dense_units = if (m.device.tensorUnits()) try dense_units.Pipelines.load(m.device) else null;
        errdefer if (m.dense_units) |*du| du.deinit();
        {
            const lib = try mtl.Library.fromSource(m.device, runtime_source, mtl.CompileOptions.mlx());
            defer lib.deinit();
            var made: usize = 0;
            errdefer for (m.runtime[0..made]) |p| p.deinit();
            for (runtime_names, 0..) |name, i| {
                m.runtime[i] = try mtl.Pipeline.init(m.device, lib, name, false);
                made += 1;
            }
        }
        errdefer for (m.runtime) |p| p.deinit();
        return m;
    }

    /// Closes deferred shard descriptors once load-time consumers (such as a drafter shortlist) finish reading.
    pub fn finishLoad(m: *Model) void {
        m.checkpoint.closeFiles();
    }

    /// Command buffer for decode, verify or drafter passes (unretained when TF_INK_UNRETAINED_CB=1).
    pub fn commandBuffer(m: *const Model) mtl.CommandBuffer {
        return if (m.unretained_cb) m.queue.commandBufferUnretained() else m.queue.commandBuffer();
    }

    /// Sliding-window KV ring slot count sized for this model's prompt chunk width.
    pub fn slidingRing(m: *const Model) usize {
        return state.slidingRingFor(m.prompt_rows);
    }

    /// Resident Metal weight bytes: checkpoint shards plus any native FP8 raw logits buffer.
    pub fn residentBytes(m: *const Model) usize {
        var total = m.checkpoint.residentBytes();
        if (m.fp8) |*f| total += @intCast(f.ownedBytes());
        return total;
    }

    /// Block-FP8 scale descriptor for resident FP8 embed (128x128 or 1x128), or null when embed is BF16.
    pub fn embedScale(m: *const Model) ?glue.Fp8Scale {
        const sc = m.weights.embed_scale orelse return null;
        const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, m.weights.embed.shape[0], m.weights.embed.shape[1]) catch unreachable;
        return .{ .ref = .{ .buf = sc.buffer, .off = sc.offset }, .stride = @intCast(meta.kb), .dtype = fp8d.scaleDtypeId(sc.dtype) catch unreachable, .row_div = @intCast(meta.row_block) };
    }

    /// Copies BF16 unembed rows for sorted `ids` into `dst`, decoding resident Block-FP8 when needed.
    pub fn copyUnembedRows(m: *const Model, gpa: std.mem.Allocator, ids: []const u32, dst: []u16) !void {
        _ = gpa;
        const h: usize = m.config.text.hidden;
        if (m.weights.unembed_scale) |sc| {
            const total_rows = m.weights.unembed.shape[0];
            const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, total_rows, h) catch return error.UnexpectedInkling2Tensor;
            fp8d.decodeRowsBf16(m.weights.unembed.host(u8), ids, 0, h, sc.dtype, sc.host(u8), meta, dst);
            return;
        }
        const src = m.weights.unembed.host(u16);
        for (ids, 0..) |id, i| @memcpy(dst[i * h ..][0..h], src[@as(usize, id) * h ..][0..h]);
    }

    pub fn deinit(m: *Model) void {
        if (m.exl3) |*xs| xs.deinit();
        if (m.gpu_sample) |*gs| gs.deinit();
        if (m.fp8) |*f| f.deinit();
        for (m.runtime) |p| p.deinit();
        if (m.dense_units) |*du| du.deinit();
        m.dense_mma.deinit();
        m.dense_fuse.deinit();
        m.norm.deinit();
        m.dense.deinit();
        m.loop.deinit();
        m.experts.deinit();
        if (m.decode_prep_w10) |*p| p.deinit();
        if (m.decode_gnr_w10) |*p| p.deinit();
        if (m.tree_conv_fuse_w10) |*p| p.deinit();
        if (m.decode_aux_w9) |*p| p.deinit();
        if (m.decode_loop_w8) |*p| p.deinit();
        if (m.decode_gnr) |*p| p.deinit();
        if (m.conv_res_fuse) |*p| p.deinit();
        if (m.one_tg) |*p| p.deinit();
        if (m.prefill_conv_fast) |*p| p.deinit();
        if (m.small_fuse) |*sf| sf.deinit();
        if (m.ar_wide) |*aw| aw.deinit();
        m.tree_ops.deinit();
        m.glue.deinit();
        m.attention.deinit();
        m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};

/// TF_INK_STAGE_MS.
fn envOn(comptime name: [:0]const u8) bool {
    return @import("sys").environment.read(bool, name, false) catch false;
}

fn envStageMs() bool {
    return @import("sys").environment.read(bool, "TF_INK_STAGE_MS", false) catch false;
}

/// TF_INK_ROUTER_WIDE: set and not "0" runs the router as scores + pick launches.
fn envRouterWide() bool {
    return @import("sys").environment.read(bool, "TF_INK_ROUTER_WIDE", false) catch false;
}
