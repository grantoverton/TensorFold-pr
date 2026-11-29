//! Host-side ABI, env default, and launch-budget tests for Decode Wave 8 high-grid loop controllers.
const std = @import("std");
const sys = @import("sys");
const loop_w8 = @import("metal_exl3/decode_loop_w8.zig");

test "decode wave 8: TF_INK_LOOP_DECODE_W8 defaults off" {
    try std.testing.expect(!try sys.environment.read(bool, loop_w8.env_name, false));
}

test "decode wave 8: loop controller ABI and grid bounds" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(loop_w8.LoopArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(loop_w8.NormArgs));
    try std.testing.expectEqual(@as(u32, 64), loop_w8.max_rows);
    try std.testing.expectEqual(@as(u32, 2304), loop_w8.hidden);
    try std.testing.expectEqual(@as(u32, 64), loop_w8.rank);
}
