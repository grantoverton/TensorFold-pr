//! Inkling 2 Mini EXL3 tensor-unit launches (tensor-op units kernels gated off M1/M2, plain-ALU compact).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "metal inkling2 exl3_units tf_exl3_gu_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_down_units", .threads = 256, .tg_memory = 16384, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_compact", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_pre_m5_matmul", .threads = 128, .tg_memory = 6272, .reserved = 128 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_pre_m5_gu", .threads = 128, .tg_memory = 6272, .reserved = 128 },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_8kb", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_gu_8kb", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m1_1kb", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m2_2kb", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_m8_8kb", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_gu_m1_1kb", .threads = 256, .tg_memory = 1024, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_gu_m2_2kb", .threads = 256, .tg_memory = 2048, .reserved = 256, .offline = false },
    .{ .name = "metal inkling2 exl3_units tf_exl3_units_v3_gu_m8_8kb", .threads = 256, .tg_memory = 8192, .reserved = 256, .offline = false },
};

test "Inkling2 EXL3 units launches reserve their threads and gate tensor ops off M1/M2" {
    for (records) |record| {
        try std.testing.expectEqual(@as(u32, 0), record.m1);
        try std.testing.expectEqual(@as(u32, 0), record.m2);
        try std.testing.expectEqual(record.threads, record.reserved);
        const tensor_op = std.mem.endsWith(u8, record.name, "_units") or std.mem.indexOf(u8, record.name, "_v3_") != null;
        try std.testing.expectEqual(!tensor_op, record.offline);
        try std.testing.expect(std.mem.startsWith(u8, record.name, "metal inkling2 exl3_units "));
    }
}
