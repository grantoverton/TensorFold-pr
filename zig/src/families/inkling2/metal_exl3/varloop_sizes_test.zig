//! A variable-loop plan's Metal state sizes at 1 to 5 core passes (24 to 72 visits), beside Mini's fixed 48.
const std = @import("std");
const state = @import("state.zig");
const snapshot = @import("snapshot.zig");
const glue = @import("glue.zig");

const t = std.testing;
const visits_at = [_]usize{ 24, 36, 48, 60, 72 };

test "varloop sizes: the widest plan is five passes, 72 visits, and Mini's 48 keeps its bytes" {
    try t.expectEqual(@as(usize, 48), state.visit_slots);
    try t.expectEqual(@as(usize, 72), state.max_visit_slots);
    try t.expectEqual(state.conv_bytes, state.convBytesFor(48));
    try t.expectEqual(state.taps_bytes, state.tapsBytesFor(48));
    try t.expectEqual(@as(usize, 1_916_928), state.convBytesFor(48));
    try t.expectEqual(@as(usize, 12_140_544), state.tapsBytesFor(48));
    for ([_]usize{ 1, 16, 4096, 262_144, 1_048_576 }) |capacity| {
        try t.expectEqual(state.kvBytes(capacity), state.kvBytesFor(capacity, 48));
        try t.expectEqual(state.cacheBytes(capacity), state.cacheBytesFor(capacity, 48));
        try t.expectEqual(snapshot.bytes(capacity), snapshot.bytesFor(capacity, 48));
    }
    try t.expectEqual(state.scratchBytes(state.batch_rows), state.scratchBytesFor(state.batch_rows, state.max_attention_stride, 48));
    try t.expectEqual(state.scratchBytesWithStride(state.prompt_rows, 4), state.scratchBytesFor(state.prompt_rows, 4, 48));
}

test "varloop sizes: every sixth visit is global at every pass count" {
    const globals = [_]usize{ 4, 6, 8, 10, 12 };
    for (visits_at, globals) |visits, want| try t.expectEqual(want, state.globalVisits(visits));
}

test "varloop sizes: convolution states and staged taps grow one slot a visit" {
    // a visit holds 3 rows of its four states (1024 + 1024 + 2304 + 2304 BF16 values) and 19 staged rows
    const conv = [_]usize{ 958_464, 1_437_696, 1_916_928, 2_396_160, 2_875_392 };
    const taps = [_]usize{ 6_070_272, 9_105_408, 12_140_544, 15_175_680, 18_210_816 };
    for (visits_at, conv, taps) |visits, c, s| {
        try t.expectEqual(c, state.convBytesFor(visits));
        try t.expectEqual(s, state.tapsBytesFor(visits));
        // the last visit's last state ends exactly at the buffer's end
        try t.expectEqual(c, state.convByteOffset(visits - 1, 3, 0, 3) + 3 * 2304 * 2);
        try t.expectEqual(s, state.convByteOffset(visits - 1, 3, 0, 3 + state.window_rows) + 19 * 2304 * 2);
    }
}

test "varloop sizes: KV bytes at a 4096-token window" {
    // a sliding visit.
    const want = [_]usize{
        20 * 6_291_456 + 4 * 16_777_216,
        30 * 6_291_456 + 6 * 16_777_216,
        40 * 6_291_456 + 8 * 16_777_216,
        50 * 6_291_456 + 10 * 16_777_216,
        60 * 6_291_456 + 12 * 16_777_216,
    };
    try t.expectEqual(@as(usize, 192_937_984), want[0]);
    try t.expectEqual(@as(usize, 385_875_968), want[2]);
    try t.expectEqual(@as(usize, 578_813_952), want[4]);
    for (visits_at, want) |visits, kv| {
        try t.expectEqual(kv, state.kvBytesFor(4096, visits));
        try t.expectEqual(kv + 2 * state.convBytesFor(visits) + state.tapsBytesFor(visits) + 200_058 * 4, state.cacheBytesFor(4096, visits));
    }
}

test "varloop sizes: a compact snapshot keeps each visit's live keys and its convolution states" {
    // 100 tokens in: every visit holds 100 keys of K and V at 1024 BF16 values each (409,600 bytes a visit)
    try t.expectEqual(@as(u64, 24 * 409_600 + 958_464), snapshot.bytesFor(100, 24));
    try t.expectEqual(@as(u64, 72 * 409_600 + 2_875_392), snapshot.bytesFor(100, 72));
    // 5000 tokens in: a sliding visit holds its 1536-key ring (6,291,456 bytes), a global one all 5000 (20,480,000)
    try t.expectEqual(@as(u64, 20 * 6_291_456 + 4 * 20_480_000 + 958_464), snapshot.bytesFor(5000, 24));
    try t.expectEqual(@as(u64, 50 * 6_291_456 + 10 * 20_480_000 + 2_396_160), snapshot.bytesFor(5000, 60));
    try t.expectEqual(@as(u64, 958_464), snapshot.bytesFor(0, 24));
}

test "varloop sizes: the scratch convolution tables and a flight's tables hold every visit" {
    var last: usize = 0;
    for (visits_at) |visits| {
        const n = state.scratchBytesFor(state.batch_rows, state.max_attention_stride, visits);
        try t.expect(n > last);
        last = n;
    }
    // twelve more visits add twelve visits' table rows and nothing else
    const step = state.scratchBytesFor(64, 64, 60) - state.scratchBytesFor(64, 64, 48);
    try t.expectEqual(state.scratchBytesFor(64, 64, 72) - state.scratchBytesFor(64, 64, 60), step);
    try t.expectEqual(@as(usize, 12 * 3 * 64 * @sizeOf(state.InkConvSeg)) + 12 * 2 * 64 * @sizeOf(glue.InkConvDynSeg), step);
    try t.expectEqual(@as(usize, 72 * 3), @typeInfo(@FieldType(state.Meta, "conv_segs")).array.len);
    try t.expectEqual(@as(usize, 72 * 2), @typeInfo(@FieldType(state.Meta, "conv_dyn_segs")).array.len);
}

test "varloop sizes: the commit-histories launch plan takes every visit of the widest plan" {
    const rp = @import("runtime_plan.zig");
    try t.expectEqual(@as(usize, 72), rp.max_visit_slots);
    try t.expectEqual(state.max_visit_slots, rp.max_visit_slots);
    for (visits_at) |visits| {
        const c: rp.Call = .{ .rows = visits, .n = 3 + state.window_rows, .k = state.window_rows };
        try t.expect(rp.valid(.commit_histories, c));
        // one thread a history value: three rows of the four states for every visit
        try t.expectEqual(visits * 3 * state.conv_row_values, rp.dispatchCount(.commit_histories, c));
        try t.expectEqual(state.convBytesFor(visits), rp.outputCount(.commit_histories, c) * 2);
        const a = rp.commitHistoriesArgs(.{ .rows = visits, .n = 19, .k = 7 });
        try t.expectEqual(@as(u32, @intCast(visits)), a.slots);
        try t.expectEqual(@as(u32, 7), a.offset);
        try t.expectEqual(@as(u32, 19), a.tap_rows);
    }
    try t.expect(!rp.valid(.commit_histories, .{ .rows = 73, .n = 19, .k = 1 }));
    try t.expect(!rp.valid(.commit_histories, .{ .rows = 72, .n = 19, .k = 17 }));
    try t.expect(!rp.valid(.commit_histories, .{ .rows = 0, .n = 19, .k = 1 }));
}
