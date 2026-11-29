//! A variable-loop plan on the GPU at 1 to 5 core passes, on the production Inkling 2 Mini EXL3 pack's weights.
const std = @import("std");
const mtl = @import("metal");
const state = @import("state.zig");
const forward = @import("forward.zig");
const snapshot = @import("snapshot.zig");
const Model = @import("model.zig").Model;

const capacity = 256;
const prompt_rows = 100;
const steps = 5; // prompt chunk, decode row, window's first row, decode row, decode row after restore
const V = state.vocabulary * 4;

/// What one plan left behind: each step's logits, the convolution histories and the KV cache.
const Run = struct {
    visits: usize,
    logits: []u8, // steps x vocabulary f32
    conv: []u8,
    kv: []u8,
    key_at: [state.max_visit_slots]usize,
    kv_end: usize,

    fn deinit(r: *Run, gpa: std.mem.Allocator) void {
        gpa.free(r.logits);
        gpa.free(r.conv);
        gpa.free(r.kv);
    }

    /// Bytes of the KV buffer before visit `slot`'s keys.
    fn kvBefore(r: *const Run, slot: usize) usize {
        return if (slot >= r.visits) r.kv_end else r.key_at[slot];
    }
};

fn pull(m: *Model, cache: *const state.Cache, conv: []u8, kv: []u8) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const shared = mtl.ResourceOptions.shared;
    const conv_buf = try m.device.buffer(conv.len, shared);
    defer conv_buf.deinit();
    const kv_buf = try m.device.buffer(kv.len, shared);
    defer kv_buf.deinit();
    const cb = m.queue.commandBuffer();
    const b = cb.blit();
    b.copy(cache.conv, 0, conv_buf, 0, conv.len);
    b.copy(cache.kv, 0, kv_buf, 0, kv.len);
    b.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("varloop gpu test: {s}\n", .{msg});
        return error.GpuFailed;
    }
    @memcpy(conv, conv_buf.slice(u8, conv.len));
    @memcpy(kv, kv_buf.slice(u8, kv.len));
}

fn same(what: []const u8, passes: u32, a: []const u8, b: []const u8) !void {
    if (a.len != b.len) {
        std.debug.print("MISMATCH {s} at {d} passes: {d} bytes against {d}\n", .{ what, passes, a.len, b.len });
        return error.VarloopMismatch;
    }
    const i = std.mem.indexOfDiff(u8, a, b) orelse return;
    std.debug.print("MISMATCH {s} at {d} passes: first differing byte {d} of {d} (0x{x:0>2} against 0x{x:0>2})\n", .{ what, passes, i, a.len, a[i], b[i] });
    return error.VarloopMismatch;
}

fn differs(what: []const u8, passes: u32, a: []const u8, b: []const u8) !void {
    if (a.len == b.len and std.mem.eql(u8, a, b)) {
        std.debug.print("UNEXPECTEDLY EQUAL {s} at {d} passes ({d} bytes)\n", .{ what, passes, a.len });
        return error.VarloopNoEffect;
    }
}

/// The model's current plan over `ids`, in the steps the file comment lists.
fn runPlan(gpa: std.mem.Allocator, m: *Model, ids: []const u32, passes: u32) !Run {
    const visits: usize = m.weight_plan.n_visits;
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, visits);
    defer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.batch_rows, state.max_attention_stride, visits);
    defer small.deinit();
    var cache = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer cache.deinit();
    try std.testing.expectEqual(visits, cache.visits);

    var out: Run = .{ .visits = visits, .logits = try gpa.alloc(u8, steps * V), .conv = undefined, .kv = undefined, .key_at = cache.key_at, .kv_end = state.kvBytesFor(capacity, visits) };
    errdefer gpa.free(out.logits);
    out.conv = try gpa.alloc(u8, state.convBytesFor(visits));
    errdefer gpa.free(out.conv);
    out.kv = try gpa.alloc(u8, out.kv_end);
    errdefer gpa.free(out.kv);

    var at: usize = 0;
    // 1: a prompt chunk
    try forward.run(m, &prompt, &cache, ids[at..][0..prompt_rows], .{});
    cache.len += prompt_rows;
    at += prompt_rows;
    @memcpy(out.logits[0 * V ..][0..V], cache.logits.slice(u8, V));
    // 2: a decode row
    try forward.run(m, &small, &cache, ids[at..][0..1], .{});
    cache.len += 1;
    at += 1;
    @memcpy(out.logits[1 * V ..][0..V], cache.logits.slice(u8, V));
    // 3: a four-row speculative window, two rows accepted: the rejected rows' histories are dropped per visit
    try cache.begin(m.queue, 4);
    try forward.run(m, &small, &cache, ids[at..][0..4], .{ .all = true });
    try cache.commit(m.queue, 2);
    try std.testing.expectEqual(@as(usize, prompt_rows + 3), cache.len);
    at += 2;
    @memcpy(out.logits[2 * V ..][0..V], small.logits_all.slice(u8, V));
    // 4: a decode row after the partial accept
    try forward.run(m, &small, &cache, ids[at..][0..1], .{});
    cache.len += 1;
    at += 1;
    @memcpy(out.logits[3 * V ..][0..V], cache.logits.slice(u8, V));
    try pull(m, &cache, out.conv, out.kv);

    // The window with its two rejected rows must leave what the same rows leave one at a time.
    {
        var plain = try state.Cache.init(m.device, capacity, &m.weight_plan);
        defer plain.deinit();
        try forward.run(m, &prompt, &plain, ids[0..prompt_rows], .{});
        plain.len += prompt_rows;
        for (ids[prompt_rows..at]) |*id| {
            try forward.run(m, &small, &plain, id[0..1], .{});
            plain.len += 1;
        }
        try std.testing.expectEqual(cache.len, plain.len);
        try same("row after a partly accepted window against single rows", passes, out.logits[3 * V ..][0..V], plain.logits.slice(u8, V));
        const conv1 = try gpa.alloc(u8, out.conv.len);
        defer gpa.free(conv1);
        const kv1 = try gpa.alloc(u8, out.kv.len);
        defer gpa.free(kv1);
        try pull(m, &plain, conv1, kv1);
        try same("histories after a partly accepted window against single rows", passes, out.conv, conv1);
    }

    // 5: a snapshot restored into a fresh cache carries every visit's state
    var snap = try snapshot.save(m.device, m.queue, &cache);
    defer snap.deinit();
    try std.testing.expectEqual(snapshot.bytesFor(cache.len, visits), snap.bytes);
    try std.testing.expectEqual(visits, snap.visits);
    var fresh = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer fresh.deinit();
    try snapshot.restore(&fresh, m.queue, &snap);
    try std.testing.expectEqual(cache.len, fresh.len);
    const conv2 = try gpa.alloc(u8, out.conv.len);
    defer gpa.free(conv2);
    const kv2 = try gpa.alloc(u8, out.kv.len);
    defer gpa.free(kv2);
    try pull(m, &fresh, conv2, kv2);
    try same("restored convolution histories", passes, out.conv, conv2);
    // a snapshot keeps each visit's live keys: compare what the next row reads through its logits
    try forward.run(m, &small, &cache, ids[at..][0..1], .{});
    @memcpy(out.logits[4 * V ..][0..V], cache.logits.slice(u8, V));
    try forward.run(m, &small, &fresh, ids[at..][0..1], .{});
    try same("the row after a restored snapshot", passes, out.logits[4 * V ..][0..V], fresh.logits.slice(u8, V));
    return out;
}

test "varloop loops: 1 to 5 core passes run the planned visits on the GPU and three passes is the fixed plan bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("varloop gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    try std.testing.expect(m.exl3 != null);
    try std.testing.expect(!m.config.text.loop.?.varloop);
    try std.testing.expectEqual(@as(u32, 48), m.weight_plan.n_visits);
    // the fixed checkpoint refuses a pass count, as serving it with --loops does
    try std.testing.expectError(error.LoopsNeedVarloop, m.setLoops(3));
    try std.testing.expectError(error.LoopsNeedVarloop, m.setLoops(1));

    var prng = std.Random.DefaultPrng.init(0x100b5);
    const rnd = prng.random();
    var ids: [prompt_rows + 8]u32 = undefined;
    for (&ids) |*v| v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);

    // The control: the production pack on its own fixed plan, untouched.
    var control = try runPlan(gpa, m, &ids, 3);
    defer control.deinit(gpa);

    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be re-planned.
    m.config.text.loop.?.varloop = true;
    try std.testing.expectError(error.BadLoops, m.setLoops(0));
    try std.testing.expectError(error.BadLoops, m.setLoops(6));

    var runs: [5]Run = undefined;
    var made: usize = 0;
    defer for (runs[0..made]) |*r| r.deinit(gpa);
    const visit_counts = [_]u32{ 24, 36, 48, 60, 72 };
    for ([_]u32{ 1, 2, 3, 4, 5 }, 0..) |passes, k| {
        try m.setLoops(passes);
        try std.testing.expectEqual(visit_counts[k], m.weight_plan.n_visits);
        try std.testing.expectEqual(passes, m.config.text.loop.?.passes);
        runs[k] = try runPlan(gpa, m, &ids, passes);
        made += 1;
    }

    // Three passes of the variable-loop plan are the fixed plan.
    try same("three-pass logits against the fixed plan", 3, control.logits, runs[2].logits);
    try same("three-pass convolution histories against the fixed plan", 3, control.conv, runs[2].conv);
    try same("three-pass KV cache against the fixed plan", 3, control.kv, runs[2].kv);

    const slot_conv = state.convBytesFor(1);
    for ([_]u32{ 1, 2, 4, 5 }) |passes| {
        const r = &runs[passes - 1];
        // visits both plans run before either leaves the shared passes: the prelude and min(passes, 3) core passes
        const shared: usize = 6 + 12 * @as(usize, @min(passes, 3));
        try same("shared visits' convolution histories", passes, control.conv[0 .. shared * slot_conv], r.conv[0 .. shared * slot_conv]);
        try std.testing.expectEqual(control.kvBefore(shared), r.kvBefore(shared));
        try same("shared visits' KV rows", passes, control.kv[0..control.kvBefore(shared)], r.kv[0..r.kvBefore(shared)]);
        // the coda runs after a different last pass: its histories, and every step's logits, are its own
        const coda = r.visits - 6;
        try differs("coda convolution histories", passes, control.conv[42 * slot_conv ..], r.conv[coda * slot_conv ..]);
        for (0..steps) |s| try differs("step logits", passes, control.logits[s * V ..][0..V], r.logits[s * V ..][0..V]);
    }
    // passes four and five extend the same computation: the five-pass plan's first 54 visits are the four-pass plan's
    try same("four passes inside five: convolution histories", 5, runs[3].conv[0 .. 54 * slot_conv], runs[4].conv[0 .. 54 * slot_conv]);
    try same("four passes inside five: KV rows", 5, runs[3].kv[0..runs[3].kvBefore(54)], runs[4].kv[0..runs[4].kvBefore(54)]);
    try same("one pass inside two: KV rows", 2, runs[0].kv[0..runs[0].kvBefore(18)], runs[1].kv[0..runs[1].kvBefore(18)]);
    // a later pass does change what the pass before it left for the visits after: pass two is not pass one again
    try differs("pass two against pass one histories", 2, runs[1].conv[6 * slot_conv .. 18 * slot_conv], runs[1].conv[18 * slot_conv .. 30 * slot_conv]);

    std.debug.print("varloop loops (TEST-ONLY: production Mini weights with is_varloop forced): plans of 24, 36, 48, 60 and 72 visits ran a {d}-row prompt chunk, decode rows, a 4-row window with 2 accepted and a snapshot restore; three passes equal the fixed plan bitwise in {d} logit bytes, {d} convolution-history bytes and {d} KV bytes; shared visits (prelude and common passes) equal the fixed plan's at 1, 2, 4 and 5 passes; codas and logits differ at every other count\n", .{ prompt_rows, control.logits.len, control.conv.len, control.kv.len });
}
