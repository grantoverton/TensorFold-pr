//! Host-side env default and ABI tests for Decode Wave 9 high-grid aux/expert glue (TF_INK_EXL3_AUX_W9).
const std = @import("std");
const sys = @import("sys");
const aux_w9 = @import("metal_exl3/decode_aux_w9.zig");

test "decode wave 9: TF_INK_EXL3_AUX_W9 defaults off" {
    try std.testing.expect(!try sys.environment.read(bool, aux_w9.env_name, false));
}

test "decode wave 9: aux_w9 dispatch bounds" {
    try std.testing.expectEqual(@as(u32, 64), aux_w9.max_rows);
    try std.testing.expect(aux_w9.Pipelines.canMlpPost(16));
    try std.testing.expect(!aux_w9.Pipelines.canMlpPost(17));
    try std.testing.expect(aux_w9.Pipelines.canArMix(64, 1));
    try std.testing.expect(aux_w9.Pipelines.canArMix(8, 3));
    try std.testing.expect(!aux_w9.Pipelines.canArMix(9, 3));
}
