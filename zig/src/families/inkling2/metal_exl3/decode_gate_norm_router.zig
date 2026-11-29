//! Fused decode AR/RMSNorm + 128-expert top-8 router (+ optional hoisted EXL3 rotations) at rows <= 64.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ref_mod = @import("inkling2_metal_ref");

pub const Ref = ref_mod.Ref;
pub const max_rows: u32 = 64;
pub const env_name = "TF_INK_FUSE_GATE_NORM_ROUTER";

pub const ArRouterArgs = extern struct {
    sources: u32,
    rows: u32,
    has_rot: u32,
    signs: u32,
};

pub const NormRouterArgs = extern struct {
    rows: u32,
    has_rot: u32,
    signs: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(ArRouterArgs) != 16 or @sizeOf(NormRouterArgs) != 16) @compileError("DecodeGnr ABI drift");
}

pub const RotInputs = struct {
    su_g: Ref,
    su_u: Ref,
    rot_g: Ref,
    rot_u: Ref,
    signs: bool,
};

pub const Pipelines = struct {
    lib: mtl.Library,
    ar_norm_router_rot: mtl.Pipeline,
    norm_router_rot: mtl.Pipeline,

    pub fn loadOptional(device: mtl.Device) !?Pipelines {
        if (!try @import("sys").environment.read(bool, env_name, false)) return null;
        const p = try load(device);
        std.log.info("inkling2: fused decode gate_norm+router enabled (<=5.1KB TG, rows<=64, 0-ULP; {s})", .{env_name});
        return p;
    }

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.decode_gate_norm_router, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const ar_norm_router_rot = try mtl.Pipeline.init(device, lib, "tf_ink2_ar_norm_router_rot", false);
        errdefer ar_norm_router_rot.deinit();
        const norm_router_rot = try mtl.Pipeline.init(device, lib, "tf_ink2_norm_router_rot", false);
        errdefer norm_router_rot.deinit();
        if (ar_norm_router_rot.maxThreads() < 1024 or norm_router_rot.maxThreads() < 1024)
            return error.GlueLaunchLimit;
        return .{ .lib = lib, .ar_norm_router_rot = ar_norm_router_rot, .norm_router_rot = norm_router_rot };
    }

    pub fn deinit(p: *Pipelines) void {
        p.norm_router_rot.deinit();
        p.ar_norm_router_rot.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    pub fn encodeArNormRouter(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        blocks: Ref,
        partial: Ref,
        query: Ref,
        norm_w: Ref,
        r_weight: Ref,
        r_bias: Ref,
        mlp_normed: Ref,
        ids: Ref,
        r_weights: Ref,
        rot: ?RotInputs,
        sources: u32,
        rows: u32,
    ) void {
        std.debug.assert(sources > 0 and sources <= 5 and rows > 0 and rows <= max_rows);
        const su_g = if (rot) |rt| rt.su_g else norm_w;
        const su_u = if (rot) |rt| rt.su_u else norm_w;
        const rot_g = if (rot) |rt| rt.rot_g else mlp_normed;
        const rot_u = if (rot) |rt| rt.rot_u else mlp_normed;
        e.setPipeline(p.ar_norm_router_rot);
        const bufs = [_]Ref{ blocks, partial, query, norm_w, r_weight, r_bias, su_g, su_u, mlp_normed, ids, r_weights, rot_g, rot_u };
        for (bufs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(ArRouterArgs{
            .sources = sources,
            .rows = rows,
            .has_rot = @intFromBool(rot != null),
            .signs = if (rot) |rt| @intFromBool(rt.signs) else 0,
        }, 13);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn encodeNormRouter(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x_in: Ref,
        norm_w: Ref,
        r_weight: Ref,
        r_bias: Ref,
        mlp_normed: Ref,
        ids: Ref,
        r_weights: Ref,
        rot: ?RotInputs,
        rows: u32,
    ) void {
        std.debug.assert(rows > 0 and rows <= max_rows);
        const su_g = if (rot) |rt| rt.su_g else norm_w;
        const su_u = if (rot) |rt| rt.su_u else norm_w;
        const rot_g = if (rot) |rt| rt.rot_g else mlp_normed;
        const rot_u = if (rot) |rt| rt.rot_u else mlp_normed;
        e.setPipeline(p.norm_router_rot);
        const bufs = [_]Ref{ x_in, norm_w, r_weight, r_bias, su_g, su_u, mlp_normed, ids, r_weights, rot_g, rot_u };
        for (bufs, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(NormRouterArgs{
            .rows = rows,
            .has_rot = @intFromBool(rot != null),
            .signs = if (rot) |rt| @intFromBool(rt.signs) else 0,
        }, 11);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }
};
