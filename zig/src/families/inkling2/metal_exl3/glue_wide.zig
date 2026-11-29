//! TF_INK_WIDE_AR: the attention-residual mix as two wide launches, bitwise equal to glue.ar / glue.arBf16.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
const Ref = @import("inkling2_metal_ref").Ref;

/// Rows a pass may hand the wide path; larger passes keep the shipped kernel.
pub const max_rows: u32 = 64;
const hidden: u32 = 2304;
const max_sources: u32 = 5;
const max_queries: u32 = 3;

pub const Wide = struct {
    src: mtl.Pipeline,
    src_bf16: mtl.Pipeline,
    mix: mtl.Pipeline,
    mix_bf16: mtl.Pipeline,
    /// [query][row][source] { inverse RMS, logit }, written by the first launch and read by the second.
    cells: mtl.Buffer,

    pub fn load(device: mtl.Device) !Wide {
        const lib = try mtl.Library.fromSource(device, sources.glue_wide, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [4]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for ([_][]const u8{ "tf_inkling2_ar_wide_src", "tf_inkling2_ar_wide_src_bf16", "tf_inkling2_ar_wide_mix", "tf_inkling2_ar_wide_mix_bf16" }, &pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        const cells = try device.buffer(max_queries * max_rows * max_sources * 8, mtl.ResourceOptions.shared);
        return .{ .src = pipes[0], .src_bf16 = pipes[1], .mix = pipes[2], .mix_bf16 = pipes[3], .cells = cells };
    }

    pub fn deinit(w: *Wide) void {
        w.cells.deinit();
        w.mix_bf16.deinit();
        w.mix.deinit();
        w.src_bf16.deinit();
        w.src.deinit();
    }
};

/// TF_INK_WIDE_AR set and not "0".
pub fn enabled() bool {
    return @import("sys").environment.read(bool, "TF_INK_WIDE_AR", false) catch false;
}

const Args = extern struct { sources: u32, queries: u32, rows: u32 };

/// glue.arRows (bf16 = false) or glue.arRowsBf16 (true).
pub fn arSrc(w: *const Wide, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, sources_: u32, queries_: u32, rows: u32, bf16: bool) Ref {
    std.debug.assert(sources_ > 0 and sources_ <= max_sources and queries_ > 0 and queries_ <= max_queries and rows > 0 and rows <= max_rows);
    const args = Args{ .sources = sources_, .queries = queries_, .rows = rows };
    const cells = Ref{ .buf = w.cells, .off = 0 };
    e.setPipeline(if (bf16) w.src_bf16 else w.src);
    inline for (.{ blocks, partial, queries, cells }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(args, 4);
    e.dispatchGroups(mtl.Size.of(sources_, queries_, rows), mtl.Size.of(256, 1, 1));
    return cells;
}

pub fn arRows(w: *const Wide, e: mtl.ComputeEncoder, blocks: Ref, partial: Ref, queries: Ref, out: Ref, sources_: u32, queries_: u32, rows: u32, bf16: bool) void {
    const cells = arSrc(w, e, blocks, partial, queries, sources_, queries_, rows, bf16);
    const args = Args{ .sources = sources_, .queries = queries_, .rows = rows };
    e.barrier();
    e.setPipeline(if (bf16) w.mix_bf16 else w.mix);
    inline for (.{ blocks, partial, cells, out }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(args, 4);
    e.dispatchThreads(mtl.Size.of(hidden, queries_, rows), mtl.Size.of(256, 1, 1));
}
