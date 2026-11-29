//! TF_INK_PREFILL_TAIL on the GPU, on the Inkling 2 Mini EXL3 pack's own weights and the production 48-visit forward.
const std = @import("std");
const mtl = @import("metal");
const state = @import("state.zig");
const forward = @import("forward.zig");
const xs = @import("experts_exl3.zig");
const Model = @import("model.zig").Model;

const capacity = 1100;
const H = state.hidden;

const Ids = enum { random, phrase };
const Case = struct { chunks: []const usize };
const cases = [_]Case{
    .{ .chunks = &.{16} },
    .{ .chunks = &.{17} },
    .{ .chunks = &.{64} },
    .{ .chunks = &.{511} },
    .{ .chunks = &.{512} },
    .{ .chunks = &.{ 512, 100 } },
    .{ .chunks = &.{ 64, 512 } },
    .{ .chunks = &.{ 512, 512 } },
    .{ .chunks = &.{ 17, 17 } },
};

const Rig = struct {
    m: *Model,
    prompt: state.Scratch,
    small: state.Scratch,
    conv: [2]mtl.Buffer,
    kv: [2]mtl.Buffer,
    kv_bytes: usize,
    logits: []u8,
    hidden: []u8,
    probe: []u8,

    fn scratch(r: *Rig, rows: usize) *state.Scratch {
        return if (rows > state.batch_rows) &r.prompt else &r.small;
    }

    /// Copy each cache's device-private conv states and KV rows to host-readable buffers.
    fn pull(r: *Rig, caches: *[2]state.Cache) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = r.m.queue.commandBuffer();
        const b = cb.blit();
        for (caches, 0..) |*c, i| {
            b.copy(c.conv, 0, r.conv[i], 0, state.conv_bytes);
            b.copy(c.kv, 0, r.kv[i], 0, r.kv_bytes);
        }
        b.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("prefill tail gpu test: {s}\n", .{msg});
            return error.GpuFailed;
        }
    }
};

const Where = struct { store: []const u8, ids: Ids, case: usize, stage: usize, rows: usize, at: usize };

fn same(what: []const u8, w: Where, off: []const u8, on: []const u8) !void {
    const i = std.mem.indexOfDiff(u8, off, on) orelse return;
    std.debug.print("MISMATCH {s}: store={s} ids={s} case={d} stage={d} rows={d} cache rows before={d}: first differing byte {d} of {d} (tail off 0x{x:0>2}, tail on 0x{x:0>2})\n", .{ what, w.store, @tagName(w.ids), w.case, w.stage, w.rows, w.at, i, off.len, off[i], on[i] });
    return error.TailMismatch;
}

/// One forward of `ids` into both caches: tail off into caches[0], tail on into caches[1].
fn stage(r: *Rig, caches: *[2]state.Cache, ids: []const u32, w: Where) !bool {
    const s = r.scratch(ids.len);
    r.m.prefill_tail = false;
    try forward.run(r.m, s, &caches[0], ids, .{});
    caches[0].len += ids.len;
    @memcpy(r.logits, caches[0].logits.slice(u8, state.vocabulary * 4));
    @memcpy(r.hidden, s.mlp_normed.slice(u8, H * 2));
    @memcpy(r.probe, s.mlp_out.slice(u8, H * 2));
    r.m.prefill_tail = true;
    defer r.m.prefill_tail = false;
    try forward.run(r.m, s, &caches[1], ids, .{});
    caches[1].len += ids.len;
    try same("last row logits", w, r.logits, caches[1].logits.slice(u8, state.vocabulary * 4));
    try same("last row final hidden", w, r.hidden, s.mlp_normed.slice(u8, H * 2));
    try r.pull(caches);
    try same("conv histories", w, r.conv[0].slice(u8, state.conv_bytes), r.conv[1].slice(u8, state.conv_bytes));
    try same("KV cache", w, r.kv[0].slice(u8, r.kv_bytes), r.kv[1].slice(u8, r.kv_bytes));
    return !std.mem.eql(u8, r.probe, s.mlp_out.slice(u8, H * 2));
}

fn fillIds(rnd: std.Random, ids: []u32, kind: Ids, vocab: u32) void {
    switch (kind) {
        .random => for (ids) |*v| {
            v.* = rnd.uintLessThan(u32, vocab);
        },
        .phrase => { // a small vocabulary in repeating runs, as prose and code repeat theirs
            var words: [48]u32 = undefined;
            for (&words) |*v| v.* = rnd.uintLessThan(u32, vocab);
            var i: usize = 0;
            while (i < ids.len) {
                const start = rnd.uintLessThan(usize, words.len);
                const run = 1 + rnd.uintLessThan(usize, 9);
                for (0..run) |j| {
                    if (i == ids.len) break;
                    ids[i] = words[(start + j) % words.len];
                    i += 1;
                }
            }
        },
    }
}

test "prefill tail: a prompt chunk leaves the same logits, conv histories and KV cache with the tail skip on" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("prefill tail gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    try std.testing.expect(m.exl3 != null);

    // The expert Store's flags are pinned per Store, not read from the environment.
    m.exl3.?.deinit();
    m.exl3 = null;
    var stores: [2]xs.Store = undefined;
    stores[0] = try xs.Store.loadWith(gpa, m.device, &m.checkpoint, &m.config, state.max_rows, .{ .rot_hoist = false, .gu_par = false });
    stores[1] = xs.Store.loadWith(gpa, m.device, &m.checkpoint, &m.config, state.max_rows, .{ .rot_hoist = true, .gu_par = true }) catch |err| {
        stores[0].deinit();
        return err;
    };
    // m.deinit frees the Store it holds; the other is freed here.
    var held: usize = 0;
    defer stores[1 - held].deinit();
    const Setup = struct { store: usize, wide: bool, name: []const u8 };
    const setups = [_]Setup{
        .{ .store = 0, .wide = false, .name = "shipped" },
        .{ .store = 1, .wide = false, .name = "rotate hoist + gate/up side by side" },
        .{ .store = 1, .wide = true, .name = "rotate hoist + gate/up side by side + wide router" },
    };

    var r: Rig = undefined;
    r.m = m;
    r.prompt = try state.Scratch.init(m.device, state.prompt_rows);
    defer r.prompt.deinit();
    r.small = try state.Scratch.init(m.device, state.batch_rows);
    defer r.small.deinit();
    r.kv_bytes = state.kvBytes(capacity);
    const shared = mtl.ResourceOptions.shared;
    for (&r.conv) |*b| b.* = try m.device.buffer(state.conv_bytes, shared);
    defer for (r.conv) |b| b.deinit();
    for (&r.kv) |*b| b.* = try m.device.buffer(r.kv_bytes, shared);
    defer for (r.kv) |b| b.deinit();
    r.logits = try gpa.alloc(u8, state.vocabulary * 4);
    defer gpa.free(r.logits);
    r.hidden = try gpa.alloc(u8, H * 2);
    defer gpa.free(r.hidden);
    r.probe = try gpa.alloc(u8, H * 2);
    defer gpa.free(r.probe);

    const last_layer = m.weight_plan.visits[m.weight_plan.n_visits - 1].layer;
    try std.testing.expect(!stores[0].hoists(last_layer, 4));
    const tail_hoists = stores[1].hoists(last_layer, 4);

    var prng = std.Random.DefaultPrng.init(0x7a11);
    const rnd = prng.random();
    var ids: [1100]u32 = undefined;
    var chunk_stages: usize = 0;
    var decode_stages: usize = 0;
    var skipped: usize = 0;
    for (setups) |setup| {
        m.exl3 = stores[setup.store];
        held = setup.store;
        m.router_wide = setup.wide;
        for ([_]Ids{ .random, .phrase }) |kind| for (cases, 0..) |c, ci| {
            var caches: [2]state.Cache = undefined;
            caches[0] = try state.Cache.init(m.device, capacity, &m.weight_plan);
            defer caches[0].deinit();
            caches[1] = try state.Cache.init(m.device, capacity, &m.weight_plan);
            defer caches[1].deinit();
            var total: usize = 1;
            for (c.chunks) |n| total += n;
            fillIds(rnd, ids[0..total], kind, m.config.text.unpadded_vocab);
            var at: usize = 0;
            for (c.chunks, 0..) |n, stage_i| {
                const differs = try stage(&r, &caches, ids[at..][0..n], .{ .store = setup.name, .ids = kind, .case = ci, .stage = stage_i, .rows = n, .at = at });
                // The skip runs on chunks past the 16-row window and never at or under it.
                if (differs != (n > state.window_rows)) {
                    std.debug.print("prefill tail gpu test: store={s} case={d} stage={d} rows={d}: the last visit's first-row expert output {s} between tail off and on\n", .{ setup.name, ci, stage_i, n, if (differs) "differs" else "is identical" });
                    return error.TailSkipNotAsExpected;
                }
                if (differs) skipped += 1;
                chunk_stages += 1;
                at += n;
            }
            // The decode row that follows reads the chunk's KV rows and conv histories.
            const differs = try stage(&r, &caches, ids[at..][0..1], .{ .store = setup.name, .ids = kind, .case = ci, .stage = c.chunks.len, .rows = 1, .at = at });
            try std.testing.expect(!differs);
            decode_stages += 1;
            try std.testing.expectEqual(caches[0].len, caches[1].len);
        };
    }
    std.debug.print("prefill tail on vs off: byte-identical last-row logits, final hidden row, conv histories ({d} bytes) and KV cache ({d} bytes) after {d} prompt chunks (17, 64, 511, 512 rows; second chunks of 100, 512 and 17 rows) and {d} following decode rows; the skip ran on {d} chunks and not on the 16-row controls; expert Store as shipped, with rotate hoist + gate/up side by side, and with those plus the wide router (last visit hoists at 4 rows: {})\n", .{ state.conv_bytes, r.kv_bytes, chunk_stages, decode_stages, skipped, tail_hoists });
}
