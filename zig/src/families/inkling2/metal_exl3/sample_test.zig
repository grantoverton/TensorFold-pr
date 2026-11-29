//! Inkling 2 Mini Metal GPU sampler batch-plan host tests.
const std = @import("std");
const backend = @import("backend.zig");
const fwd = @import("forward.zig");

const t = std.testing;

test "planVerifyBatchWith routes eligible sampled rows to GPU and preserves host fallbacks" {
    const det: backend.SlotReq = .{ .rows = 4, .sampling = null, .has_masks = false, .has_logprobs = false };
    const samp: backend.SlotReq = .{ .rows = 4, .sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 40, .top_p = 0.95 }, .has_masks = false, .has_logprobs = false };
    const masked: backend.SlotReq = .{ .rows = 2, .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = true, .has_logprobs = false };
    const lp: backend.SlotReq = .{ .rows = 2, .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = false, .has_logprobs = true };
    const pen: backend.SlotReq = .{ .rows = 2, .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = false, .has_logprobs = false, .has_penalties = true };
    const bias: backend.SlotReq = .{ .rows = 2, .sampling = .{ .seed = 1, .temperature = 0.7 }, .has_masks = false, .has_logprobs = false, .has_logit_bias = true };

    const off = backend.planVerifyBatchWith(&.{samp}, false);
    try t.expect(!off.gpu_sample);
    try t.expect(off.write_logits);
    try t.expectEqual(fwd.LogitMode.logits, off.mode);

    const greedy_on = backend.planVerifyBatchWith(&.{det}, true);
    try t.expect(!greedy_on.gpu_sample);
    try t.expect(!greedy_on.write_logits);
    try t.expectEqual(fwd.LogitMode.argmax, greedy_on.mode);

    const samp_on = backend.planVerifyBatchWith(&.{samp}, true);
    try t.expect(samp_on.gpu_sample);
    try t.expect(!samp_on.write_logits);

    const mixed_gd = backend.planVerifyBatchWith(&.{ det, samp }, true);
    try t.expect(mixed_gd.gpu_sample);
    try t.expect(!mixed_gd.write_logits);

    for ([_]backend.SlotReq{ masked, lp, pen, bias }) |host_slot| {
        const mixed = backend.planVerifyBatchWith(&.{ samp, host_slot }, true);
        try t.expect(mixed.gpu_sample);
        try t.expect(mixed.write_logits);
        const host_only = backend.planVerifyBatchWith(&.{host_slot}, true);
        try t.expect(!host_only.gpu_sample);
        try t.expect(host_only.write_logits);
    }
}
