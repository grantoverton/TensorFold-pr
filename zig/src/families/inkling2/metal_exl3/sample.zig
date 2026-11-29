//! Inkling 2 Mini Metal on-GPU exact 3-kernel histogram sampler and path accept dispatcher.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("inkling2_exl3_metal");
pub const plan = @import("../sample_plan.zig");
const Ref = @import("inkling2_metal_ref").Ref;

pub const Run = struct {
    rows: []const plan.RowParams,
    out_ids: Ref,
    write_logits: bool = false,
    accept: ?AcceptRun = null,
};

pub const AcceptRun = struct {
    tokens: Ref,
    windows: []const plan.AcceptWindow,
    results: Ref,
};

pub const State = struct {
    mass_f32: mtl.Pipeline,
    mass_bf16: mtl.Pipeline,
    search_f32: mtl.Pipeline,
    search_bf16: mtl.Pipeline,
    draw_f32: mtl.Pipeline,
    draw_bf16: mtl.Pipeline,
    accept: mtl.Pipeline,
    shards: mtl.Buffer,
    cutoffs: mtl.Buffer,
    logits_priv: ?mtl.Buffer = null,

    pub fn load(device: mtl.Device, need_logits_priv: bool, vocab: usize) !State {
        return loadSource(device, sources.sample, need_logits_priv, vocab);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8, need_logits_priv: bool, vocab: usize) !State {
        std.debug.assert(vocab > 0 and vocab <= plan.max_vocab);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [7]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for ([_][]const u8{
            "tf_ink2_sample_mass",
            "tf_ink2_sample_mass_bf16",
            "tf_ink2_sample_search",
            "tf_ink2_sample_search_bf16",
            "tf_ink2_sample_draw",
            "tf_ink2_sample_draw_bf16",
            "tf_ink2_sample_accept",
        }, &pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        const shards = try device.buffer(plan.max_rows * plan.max_shards * @sizeOf(plan.ShardStat), mtl.ResourceOptions.private);
        errdefer shards.deinit();
        const cutoffs = try device.buffer(plan.max_rows * @sizeOf(plan.Cutoff), mtl.ResourceOptions.private);
        errdefer cutoffs.deinit();
        const logits_priv: ?mtl.Buffer = if (need_logits_priv)
            try device.buffer(plan.max_rows * vocab * 4, mtl.ResourceOptions.private)
        else
            null;
        return .{
            .mass_f32 = pipes[0],
            .mass_bf16 = pipes[1],
            .search_f32 = pipes[2],
            .search_bf16 = pipes[3],
            .draw_f32 = pipes[4],
            .draw_bf16 = pipes[5],
            .accept = pipes[6],
            .shards = shards,
            .cutoffs = cutoffs,
            .logits_priv = logits_priv,
        };
    }

    pub fn deinit(s: *State) void {
        if (s.logits_priv) |b| b.deinit();
        s.cutoffs.deinit();
        s.shards.deinit();
        s.accept.deinit();
        s.draw_bf16.deinit();
        s.draw_f32.deinit();
        s.search_bf16.deinit();
        s.search_f32.deinit();
        s.mass_bf16.deinit();
        s.mass_f32.deinit();
    }

    /// Encode Pass 1 (mass), Pass 2 (histogram search), Pass 3 (SplitMix64 draw) and optional Pass 4 (accept).
    pub fn encode(
        s: *const State,
        e: mtl.ComputeEncoder,
        logits: Ref,
        bf16: bool,
        stride: u32,
        vocab: u32,
        run: Run,
    ) void {
        const rows: u32 = @intCast(run.rows.len);
        std.debug.assert(rows > 0 and rows <= plan.max_rows and vocab > 0 and vocab <= plan.max_vocab and stride >= vocab);
        const n_shards = plan.shardCount(vocab);
        const args = plan.SampleArgs{
            .rows = rows,
            .vocab = vocab,
            .stride = stride,
            .shards = n_shards,
            .max_shards = @intCast(plan.max_shards),
        };
        const row_bytes = std.mem.sliceAsBytes(run.rows);
        e.setPipeline(if (bf16) s.mass_bf16 else s.mass_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBytes(row_bytes, 1);
        e.setBuffer(s.shards, 0, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(n_shards, rows, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(if (bf16) s.search_bf16 else s.search_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBytes(row_bytes, 1);
        e.setBuffer(s.shards, 0, 2);
        e.setBuffer(s.cutoffs, 0, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(512, 1, 1));
        e.barrier();
        e.setPipeline(if (bf16) s.draw_bf16 else s.draw_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBytes(row_bytes, 1);
        e.setBuffer(s.shards, 0, 2);
        e.setBuffer(s.cutoffs, 0, 3);
        e.setBuffer(run.out_ids.buf, run.out_ids.off, 4);
        e.setValue(args, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(512, 1, 1));
        if (run.accept) |acc| {
            e.barrier();
            s.encodeAccept(e, acc.tokens, run.out_ids, acc.windows, acc.results);
        }
    }

    /// Encode Pass 4 (tf_ink2_sample_accept) walking parent links against sampled IDs and optional stop tokens.
    pub fn encodeAccept(
        s: *const State,
        e: mtl.ComputeEncoder,
        tokens: Ref,
        sampled_ids: Ref,
        windows: []const plan.AcceptWindow,
        results: Ref,
    ) void {
        if (windows.len == 0) return;
        std.debug.assert(windows.len * @sizeOf(plan.AcceptWindow) <= 4096);
        e.setPipeline(s.accept);
        e.setBuffer(tokens.buf, tokens.off, 0);
        e.setBuffer(sampled_ids.buf, sampled_ids.off, 1);
        e.setBytes(std.mem.sliceAsBytes(windows), 2);
        e.setBuffer(results.buf, results.off, 3);
        e.setValue(plan.AcceptArgs{ .n_windows = @intCast(windows.len) }, 4);
        e.dispatchThreads(mtl.Size.of(windows.len, 1, 1), mtl.Size.of(@min(windows.len, 32), 1, 1));
    }
};
