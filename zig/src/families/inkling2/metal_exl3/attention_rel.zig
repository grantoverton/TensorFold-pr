//! Wave 6 zero-TG on-the-fly relative-bias prompt attention pipelines and encoder dispatch (TF_INK_PREFILL_REL_ONFLY).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ap = @import("attention_plan.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Cache = struct { k: Ref, v: Ref };

pub const Pipelines = struct {
    lib: mtl.Library,
    prompt_m5u: mtl.Pipeline,
    prompt_m5u_single: mtl.Pipeline,
    prompt_sliding_m5u: mtl.Pipeline,
    prompt_w4_sub: mtl.Pipeline,

    pub fn load(device: mtl.Device, units: bool) !?Pipelines {
        const want = try @import("sys").environment.read(bool, "TF_INK_PREFILL_REL_ONFLY", false);
        if (!want) return null;
        if (!units) {
            std.log.info("inkling2: TF_INK_PREFILL_REL_ONFLY needs M5 tensor units; prompt attention keeps rel_table", .{});
            return null;
        }
        var lib = try mtl.Library.fromSource(device, src.prompt_attention_rel, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const prompt_m5u = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_m5u_rel", false);
        errdefer prompt_m5u.deinit();
        const prompt_m5u_single = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_m5u_single_rel", false);
        errdefer prompt_m5u_single.deinit();
        const prompt_sliding_m5u = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_sliding_m5u_rel", false);
        errdefer prompt_sliding_m5u.deinit();
        const prompt_w4_sub = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_w4_sub_rel", false);
        errdefer prompt_w4_sub.deinit();
        std.log.info("inkling2: prompt attention computes relative bias on the fly with bias-free far loop (TF_INK_PREFILL_REL_ONFLY)", .{});
        return .{
            .lib = lib,
            .prompt_m5u = prompt_m5u,
            .prompt_m5u_single = prompt_m5u_single,
            .prompt_sliding_m5u = prompt_sliding_m5u,
            .prompt_w4_sub = prompt_w4_sub,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.prompt_w4_sub.deinit();
        p.prompt_sliding_m5u.deinit();
        p.prompt_m5u_single.deinit();
        p.prompt_m5u.deinit();
        p.lib.deinit();
        p.* = undefined;
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}

pub fn promptSlidingLaunch(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    r: ap.Rows,
    l: ap.Layer,
    launch: ap.Launch,
    segs: Ref,
    q: Ref,
    kv: Cache,
    rel_prep: Ref,
    rel_proj: Ref,
    sink: Ref,
    gate: Ref,
    out: Ref,
) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, ap.head_dim));
    e.setPipeline(p.prompt_sliding_m5u);
    bind(e, &.{ q, kv.k, kv.v, rel_prep, rel_proj, segs, sink, gate, out });
    e.setValue(ap.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale }, 9);
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

pub fn promptGlobalPartialsLaunch(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    r: ap.Rows,
    l: ap.Layer,
    launch: ap.Launch,
    segs: Ref,
    q: Ref,
    kv: Cache,
    rel_prep: Ref,
    rel_proj: Ref,
    part_o: Ref,
    part_ml: Ref,
) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, ap.head_dim));
    const pipe = if (launch.w4_sub) p.prompt_w4_sub else if (l.chunk <= ap.global_sub) p.prompt_m5u_single else p.prompt_m5u;
    const arg_chunk = if (launch.w4_sub) ap.global_sub else l.chunk;
    e.setPipeline(pipe);
    bind(e, &.{ q, kv.k, kv.v, rel_prep, rel_proj, segs, part_o, part_ml });
    e.setValue(ap.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = arg_chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale }, 8);
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

pub fn encode(p: *const Pipelines, e: mtl.ComputeEncoder, r: ap.Rows, l: ap.Layer, launch: ap.Launch, segs: anytype, q: anytype, kv: anytype, rel_prep: anytype, rel_proj: anytype, part_o: anytype, part_ml: anytype, sink: anytype, gate: anytype, out: anytype) bool {
    const rkv = Cache{ .k = .{ .buf = kv.k.buf, .off = kv.k.off }, .v = .{ .buf = kv.v.buf, .off = kv.v.off } };
    const rs = Ref{ .buf = segs.buf, .off = segs.off };
    const rq = Ref{ .buf = q.buf, .off = q.off };
    const rrp = Ref{ .buf = rel_prep.buf, .off = rel_prep.off };
    const rrj = Ref{ .buf = rel_proj.buf, .off = rel_proj.off };
    if (launch.path == .prompt and l.window > 0) {
        promptSlidingLaunch(p, e, r, l, launch, rs, rq, rkv, rrp, rrj, .{ .buf = sink.buf, .off = sink.off }, .{ .buf = gate.buf, .off = gate.off }, .{ .buf = out.buf, .off = out.off });
        return true;
    }
    promptGlobalPartialsLaunch(p, e, r, l, launch, rs, rq, rkv, rrp, rrj, .{ .buf = part_o.buf, .off = part_o.off }, .{ .buf = part_ml.buf, .off = part_ml.off });
    return false;
}
