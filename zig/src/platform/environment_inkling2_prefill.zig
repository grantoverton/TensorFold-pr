//! Inkling 2 Mini Wave 6-11 prefill environment rules, kept separate so environment.zig stays within 600 lines.
pub fn rules(comptime Rule: type) [9]Rule {
    return .{
        .{ .name = "TF_INK_PREFILL_REL_ONFLY", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 computes Inkling 2 Mini relative attention bias on the fly in zero-TG prompt kernels with a bias-free far loop past R=1024; bit-identical; default 0)" },
        .{ .name = "TF_INK_EXL3_PREFILL_W6", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs Wave 6 trellis-prefetched unrolled 8KB-TG 0-ULP EXL3 prefill NAX kernel past 256 rows; bit-identical; default 0)" },
        .{ .name = "TF_INK_PREFILL_ONE_TG", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs 1-TG register-cached AR, 3-way F32 RMSNorm, register-buffered loop_gates, and 16-row router scorer for wide prefill; bit-identical; default 0)" },
        .{ .name = "TF_INK_STAGE_MS_PREFILL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 extends TF_INK_STAGE_MS per-stage GPU timing to prefill chunks past 16 rows; default 0)" },
        .{ .name = "TF_INK_PREFILL_CONV_RES_FUSE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 fuses wide-prompt direct static attn conv + partial + AR (+ ungated mlp_norm) in 200 B TG and overlaps conv history commits; bit-identical; default 0)" },
        .{ .name = "TF_INK_EXL3_PREFILL_LOAD_SORT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs 32-TG parallel expert grouping + fused LPT heavy-first load-sorted W3 compact past 256 rows; bit-identical; default 0)" },
        .{ .name = "TF_INK_PREFILL_LOOP_W7", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs 16-row 0-TG loop_zeta and bank-conflict-free 6.4KB-TG loop_blend past 16 rows; bit-identical; default 0)" },
        .{ .name = "TF_INK_PREFILL_ATTN_W7", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs 1-lane-SFU 1KB-TG attention merge, tab4 sliding attention, and keep!=1 rescale skip in prompt attention; bit-identical; default 0)" },
        .{ .name = "TF_INK_EXL3_PREFILL_GROUP_PAR", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs 32-TG parallel expert grouping + natural ascending-order work-tile compact past 256 rows; bit-identical; default 0)" },
    };
}
