//! Host unit tests for Decode Wave 7 TF_INK_DECODE_CB_BATCH guards and kernel exports.
const std = @import("std");
const src = @import("inkling2_exl3_metal");
const cb_w7 = @import("metal_exl3/experts_exl3_cb_w7.zig");
const t = std.testing;

test "decode wave 7: TF_INK_DECODE_CB_BATCH env default and kernel export" {
    try t.expectEqualStrings("TF_INK_DECODE_CB_BATCH", cb_w7.env_cb_batch);
    try t.expect(!(try cb_w7.cbBatchEnabled()));
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_group_w7, "tf_exl3_group_compact_w7") != null);
}

test "decode wave 7: GroupW7 eligibility bounds" {
    try t.expect(!cb_w7.GroupW7.canUse(0, 8, 128));
    try t.expect(!cb_w7.GroupW7.canUse(65, 512, 128));
    try t.expect(!cb_w7.GroupW7.canUse(64, 513, 128));
    try t.expect(!cb_w7.GroupW7.canUse(7, 56, 129));
    try t.expect(!cb_w7.GroupW7.canUse(1, 0, 128));
    try t.expect(cb_w7.GroupW7.canUse(1, 8, 128));
    try t.expect(cb_w7.GroupW7.canUse(7, 56, 128));
    try t.expect(cb_w7.GroupW7.canUse(64, 512, 128));
}
