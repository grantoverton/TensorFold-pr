//! Inkling 2 Mini Wave 4 decode environment rules, kept separate so environment.zig stays within 600 lines.
pub fn rules(comptime Rule: type) [14]Rule {
    return .{
        .{ .name = "TF_INK_FUSE_GATE_NORM_ROUTER", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 fuses decode AR/RMSNorm, 128-expert top-8 router, and hoisted gate/up rotations at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_EXL3_GROUP_COMPACT_1TG", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs single-launch 1-TG 256-thread ballot group + EXL3 compact at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_EXL3_COMBINE_MLP_POST", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 fuses EXL3 down rotate_out + top-8 combine with post-MLP static conv + residual at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_ATTN_GQA3_V2", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs R=2 6-lane-SFU 2x-unrolled GQA3 decode attention, 1-lane-SFU decode merge, and clamped bfloat4 rel_table at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_EXL3_DECODE_SMALL_M", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 uses 1KB/2KB/4KB/8KB compact-TG single-band V3 EXL3 kernels at rows <= 8; 0-ULP; default 0)" },
        .{ .name = "TF_INK_ATTN_GQA3_V2_DIRECT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables R=2 6-lane-SFU direct1/direct4 GQA3 V2, R=2 tree V2, and bfloat4 rel_table at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_DF2_FAST_HOLD", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables 4KB-TG half-row prefetched DFlash2 Q4 linears/head, 2x-fewer-SFU prep, and direct1/R=2 drafter attention; 0-ULP; default 0)" },
        .{ .name = "TF_INK_DECODE_CB_BATCH", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables unretained decode CBs, once-per-encoder EXL3 resource declaration, O(1) 4KB-TG simd_match group+compact, and paired K+V conv at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_LOOP_DECODE_W8", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables high-grid 8-row-reuse tiled loop controllers at rows <= 64 while preserving fused decode_gnr norm+router+rot; 0-ULP; default 0)" },
        .{ .name = "TF_INK_EXL3_AUX_W9", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables high-grid parallel-source AR+norm+router+rot, 8-SG/4-SG EXL3 combine, single-read AR mix, and 32-thr mlp_post at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_TREE_CONV_FUSE_W10", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables 32-thr 1.2KB-TG tree post-conv partial at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_GNR_GATED_W10", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables high-grid gated norm + 8-row-reuse 128-TG router + rot_gu at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_PREP_W10", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables high-grid Q=1/3 arMix, ungated arBf16Norm, layer0 norm, and fused gated prep at rows <= 64; 0-ULP; default 0)" },
        .{ .name = "TF_INK_FAST_PROFILE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables the proven Inkling 2 Mini Metal fast-path defaults when unset; set 0 to use bare defaults; default 1)" },
    };
}
