//! TF_INK_VL_READOUT_TRACE's readouts on the GPU, at three and five core passes.
const std = @import("std");
const mtl = @import("metal");
const state = @import("state.zig");
const forward = @import("forward.zig");
const readout_trace = @import("readout_trace.zig");
const Model = @import("model.zig").Model;

const capacity = 128;
const prompt_rows = 40;
const steps = 6;
const V = state.vocabulary * 4;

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
        std.debug.print("vl readout gpu test: {s}\n", .{msg});
        return error.GpuFailed;
    }
    @memcpy(conv, conv_buf.slice(u8, conv.len));
    @memcpy(kv, kv_buf.slice(u8, kv.len));
}

const Where = struct { passes: u32, step: usize, r: u32 = 0 };

fn same(what: []const u8, w: Where, a: []const u8, b: []const u8) !void {
    if (a.len != b.len) return error.ReadoutMismatch;
    const i = std.mem.indexOfDiff(u8, a, b) orelse return;
    std.debug.print("MISMATCH {s}: {d} passes, decode row {d}, readout {d}: first differing byte {d} of {d} (0x{x:0>2} against 0x{x:0>2})\n", .{ what, w.passes, w.step, w.r, i, a.len, a[i], b[i] });
    return error.ReadoutMismatch;
}

fn argmax(logits: []const f32) u32 {
    var best: u32 = 0;
    for (logits, 0..) |v, i| if (v > logits[best]) {
        best = @intCast(i);
    };
    return best;
}

/// An r-pass stream holding what the R-pass stream `src` holds for the visits readout r runs.
fn graft(m: *Model, src: *const state.Cache, dst: *state.Cache, r: u32, passes: u32) !void {
    try std.testing.expectEqual(@as(usize, 12 + 12 * passes), src.visits);
    try std.testing.expectEqual(@as(usize, 12 + 12 * r), dst.visits);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const slot_conv = state.convBytesFor(1);
    const cb = m.queue.commandBuffer();
    const b = cb.blit();
    for (0..dst.visits) |d| {
        // prelude and passes 1..r: the same slot; the six coda visits: the full plan's last six slots
        const s: usize = if (d < 6 + 12 * r) d else 6 + 12 * passes + (d - (6 + 12 * r));
        try std.testing.expectEqual(src.rings[s], dst.rings[d]);
        try std.testing.expectEqual(src.globals[s], dst.globals[d]);
        const n = @as(usize, src.rings[s]) * state.kv_width * 2;
        b.copy(src.kv, src.key_at[s], dst.kv, dst.key_at[d], n);
        b.copy(src.kv, src.value_at[s], dst.kv, dst.value_at[d], n);
        b.copy(src.conv, s * slot_conv, dst.conv, d * slot_conv, slot_conv);
    }
    b.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("vl readout gpu test graft: {s}\n", .{msg});
        return error.GpuFailed;
    }
    dst.len = src.len;
}

fn atPasses(gpa: std.mem.Allocator, m: *Model, prompt_ids: []const u32, passes: u32, prompt: *state.Scratch, small: *state.Scratch) !void {
    try m.setLoops(passes);
    const visits: usize = m.weight_plan.n_visits;
    var trace = try readout_trace.Trace.init(m);
    defer trace.deinit();
    try std.testing.expectEqual(passes, trace.passes);
    const idbuf = try m.device.buffer(16, mtl.ResourceOptions.shared);
    defer idbuf.deinit();
    const id: state.Ref = .{ .buf = idbuf, .off = 0 };

    // the plain stream
    var plain = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer plain.deinit();
    const off_logits = try gpa.alloc(u8, steps * V);
    defer gpa.free(off_logits);
    var chain: [steps + 1]u32 = undefined;
    try forward.run(m, prompt, &plain, prompt_ids, .{});
    plain.len += prompt_rows;
    chain[0] = argmax(plain.logits.slice(f32, state.vocabulary));
    for (0..steps) |j| {
        try forward.run(m, small, &plain, chain[j..][0..1], .{});
        plain.len += 1;
        @memcpy(off_logits[j * V ..][0..V], plain.logits.slice(u8, V));
        chain[j + 1] = argmax(plain.logits.slice(f32, state.vocabulary));
    }

    // the traced stream
    var traced = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer traced.deinit();
    const want = try gpa.alloc(u8, V);
    defer gpa.free(want);
    var agree: [readout_trace.max_passes]usize = @splat(0);
    var refs: usize = 0;
    try forward.run(m, prompt, &traced, prompt_ids, .{});
    traced.len += prompt_rows;
    try std.testing.expectEqual(chain[0], argmax(traced.logits.slice(f32, state.vocabulary)));
    for (0..steps) |j| {
        idbuf.slice(u32, 4)[0] = chain[j];
        const len0 = traced.len;
        var ids: [readout_trace.max_passes]u32 = undefined;
        for (1..passes + 1) |rr| {
            const r: u32 = @intCast(rr);
            ids[r - 1] = try trace.readout(m, &traced, id, r, .both);
            try std.testing.expect(traced.pending == null and traced.len == len0);
            if (r == passes) continue;
            @memcpy(want, trace.scratch.logits_all.slice(u8, V));
            try std.testing.expectEqual(ids[r - 1], argmax(std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(want)))));
            // the reference: an r-pass plan on a grafted r-pass stream, as the same one-row window
            try m.setLoops(r);
            {
                var ref = try state.Cache.init(m.device, capacity, &m.weight_plan);
                defer ref.deinit();
                try graft(m, &traced, &ref, r, passes);
                try ref.begin(m.queue, 1);
                try forward.run(m, small, &ref, chain[j..][0..1], .{ .all = true, .logits_mode = .both });
                try ref.rollback(m.queue);
                try same("readout logits against the grafted r-pass stream", .{ .passes = passes, .step = j, .r = r }, want, small.logits_all.slice(u8, V));
                refs += 1;
            }
            try m.setLoops(passes);
            try std.testing.expectEqual(visits, @as(usize, m.weight_plan.n_visits));
        }
        // the serving entry point takes the same readouts
        const got = try trace.readouts(m, &traced, id);
        try std.testing.expectEqualSlices(u32, ids[0..passes], got);
        // the real row, after all that side work
        try forward.run(m, small, &traced, chain[j..][0..1], .{});
        traced.len += 1;
        try same("the real row's logits after its readouts", .{ .passes = passes, .step = j }, off_logits[j * V ..][0..V], traced.logits.slice(u8, V));
        // readout R is the real row
        try std.testing.expectEqual(chain[j + 1], ids[passes - 1]);
        for (ids[0..passes], 0..) |x, i| agree[i] += @intFromBool(x == chain[j + 1]);
        trace.record(0, len0, chain[j], chain[j + 1]);
    }
    try std.testing.expectEqual(@as(u64, steps), trace.rows);
    try std.testing.expectEqual(@as(u64, steps), trace.agree[passes - 1]);
    for (0..passes) |i| try std.testing.expectEqual(@as(u64, agree[i]), trace.agree[i]);

    const conv_a = try gpa.alloc(u8, state.convBytesFor(visits));
    defer gpa.free(conv_a);
    const conv_b = try gpa.alloc(u8, conv_a.len);
    defer gpa.free(conv_b);
    const kv_a = try gpa.alloc(u8, state.kvBytesFor(capacity, visits));
    defer gpa.free(kv_a);
    const kv_b = try gpa.alloc(u8, kv_a.len);
    defer gpa.free(kv_b);
    try pull(m, &plain, conv_a, kv_a);
    try pull(m, &traced, conv_b, kv_b);
    try same("convolution histories, traced against plain", .{ .passes = passes, .step = steps }, conv_a, conv_b);
    try same("KV cache, traced against plain", .{ .passes = passes, .step = steps }, kv_a, kv_b);
    std.debug.print("vl readout trace (TEST-ONLY: production Mini weights with is_varloop forced) at {d} passes: {d} decode rows, each with readouts 1..{d}; real-row logits ({d} bytes a row), {d} convolution-history bytes and {d} KV bytes equal the untraced stream bitwise; readout {d} named the real token on {d} of {d} rows; {d} early readouts equal a grafted r-pass stream's logits bitwise; rows agreeing with the final token by readout: {any}\n", .{ passes, steps, passes, V, conv_a.len, kv_a.len, passes, agree[passes - 1], steps, refs, agree[0..passes] });
}

test "vl readout trace: readouts leave the stream bitwise as it was, readout R is the real token, and readout r is the r-pass plan on the full plan's coda state" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("vl readout gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    try std.testing.expect(m.exl3 != null);
    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be planned at five passes.
    m.config.text.loop.?.varloop = true;

    var prng = std.Random.DefaultPrng.init(0x2d5d);
    const rnd = prng.random();
    var ids: [prompt_rows]u32 = undefined;
    for (&ids) |*v| v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, state.max_visit_slots);
    defer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, state.max_visit_slots);
    defer small.deinit();
    for ([_]u32{ 3, 5 }) |passes| try atPasses(gpa, m, &ids, passes, &prompt, &small);
}

// ---- slice-A drafter taps taken during the readout window (2DSD slice B closeout) ----

const tap_rows = 2;
const H2 = state.hidden * 2;

/// The reference's capture.
fn refTaps(m: *Model, small: *state.Scratch, ref: *state.Cache, token: u32, slots: [3]u8, to: mtl.Buffer) !void {
    const keep = m.tap_cache_slots;
    defer m.tap_cache_slots = keep;
    m.tap_cache_slots = slots;
    try ref.begin(m.queue, 1);
    forward.run(m, small, ref, &.{token}, .{ .all = true, .logits_mode = .both, .taps = .{ .buf = to, .off = 0 } }) catch |err| {
        ref.rollback(m.queue) catch {};
        return err;
    };
    try ref.rollback(m.queue);
}

fn tapsAtPasses(m: *Model, prompt_ids: []const u32, passes: u32, prompt: *state.Scratch, small: *state.Scratch) !void {
    try m.setLoops(passes);
    var trace = try readout_trace.Trace.init(m);
    defer trace.deinit();
    const shared = mtl.ResourceOptions.shared;
    const idbuf = try m.device.buffer(16, shared);
    defer idbuf.deinit();
    const id: state.Ref = .{ .buf = idbuf, .off = 0 };
    const ref_buf = try m.device.buffer(state.captureBytes(1), shared);
    defer ref_buf.deinit();
    var stream = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer stream.deinit();
    try forward.run(m, prompt, &stream, prompt_ids, .{});
    stream.len += prompt_rows;
    var token = argmax(stream.logits.slice(f32, state.vocabulary));
    var mine: [readout_trace.tap_set_bytes]u8 = undefined;
    var before: [readout_trace.tap_set_bytes]u8 = undefined;
    var checked: usize = 0;
    for (0..tap_rows) |j| {
        idbuf.slice(u32, 4)[0] = token;
        var last: u32 = 0;
        for (1..passes + 1) |rr| {
            const r: u32 = @intCast(rr);
            const w: Where = .{ .passes = passes, .step = j, .r = r };
            // keeping the taps does not move the readout
            trace.capture = false;
            const plain_id = try trace.readout(m, &stream, id, r, .argmax);
            trace.capture = true;
            last = try trace.readout(m, &stream, id, r, .argmax);
            try std.testing.expectEqual(plain_id, last);
            @memcpy(&mine, trace.tapsOf(r));
            // the reference: an r-pass plan on a copy of the stream (at r = R the copy is the whole stream).
            try m.setLoops(r);
            {
                var ref = try state.Cache.init(m.device, capacity, &m.weight_plan);
                defer ref.deinit();
                try graft(m, &stream, &ref, r, passes);
                const core: u8 = @intCast(6 + 12 * (r - 1));
                try refTaps(m, small, &ref, token, .{ core + 1, core + 6, core + 11 }, ref_buf);
                const got = ref_buf.slice(u8, state.captureBytes(1));
                try same("layer 7 input at pass r against the r-pass plan", w, got[0..H2], mine[1 * H2 ..][0..H2]);
                try same("layer 12 input at pass r against the r-pass plan", w, got[H2..][0..H2], mine[2 * H2 ..][0..H2]);
                try same("layer 17 input at pass r against the r-pass plan", w, got[2 * H2 ..][0..H2], mine[3 * H2 ..][0..H2]);
                try refTaps(m, small, &ref, token, .{ 2, @intCast(6 + 12 * r + 4), 0 }, ref_buf);
                try same("layer 2 input against the r-pass plan", w, got[0..H2], mine[0..H2]);
                try same("layer 22 input on readout r's coda against the r-pass plan", w, got[H2..][0..H2], mine[4 * H2 ..][0..H2]);
                checked += 5;
            }
            try m.setLoops(passes);
            if (r > 1) {
                // the prelude does not depend on the pass; the core inputs do
                try same("layer 2 input across readouts", w, before[0..H2], mine[0..H2]);
                try std.testing.expect(!std.mem.eql(u8, before[H2..][0..H2], mine[H2..][0..H2]));
                try std.testing.expect(!std.mem.eql(u8, before[4 * H2 ..][0..H2], mine[4 * H2 ..][0..H2]));
            }
            try std.testing.expect(!std.mem.allEqual(u8, &mine, 0));
            before = mine;
        }
        try forward.run(m, small, &stream, &.{token}, .{});
        stream.len += 1;
        token = argmax(stream.logits.slice(f32, state.vocabulary));
        try std.testing.expectEqual(token, last);
    }
    std.debug.print("vl readout taps (TEST-ONLY: production Mini weights with is_varloop forced) at {d} passes: {d} decode rows x readouts 1..{d}: {d} tap rows ({d} bytes each; inputs of layers 2, 7, 12, 17, 22) equal an r-pass plan's capture on a copy of the stream bitwise; readouts unchanged by the capture\n", .{ passes, tap_rows, passes, checked, H2 });
}

test "vl readout taps: the slice-A tap set kept during readout r is the r-pass plan's inputs of layers 2, 7, 12, 17 and 22 on a copy of the stream" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const home = @import("sys").getenv("HOME") orelse "";
    const dir = if (@import("sys").getenv("TF_INK2_EXL3_PACK")) |p| try gpa.dupe(u8, p) else try std.fmt.allocPrint(gpa, "{s}/inkling2-exl3-2p5bpw", .{home});
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, dir) catch |err| {
        std.debug.print("vl readout gpu test needs the EXL3 pack at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer m.deinit();
    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be planned at five passes.
    m.config.text.loop.?.varloop = true;
    var prng = std.Random.DefaultPrng.init(0x2d5d);
    const rnd = prng.random();
    var ids: [prompt_rows]u32 = undefined;
    for (&ids) |*v| v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, state.max_visit_slots);
    defer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, state.max_visit_slots);
    defer small.deinit();
    for ([_]u32{ 3, 5 }) |passes| try tapsAtPasses(m, &ids, passes, &prompt, &small);
}
