//! Real Metal GPU parity test for Inkling 2 Mini 3-kernel histogram sampler and path accept.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const lanes = @import("lanes");
const sample = @import("metal_exl3/sample.zig");
const sp = @import("sample_plan.zig");
const sref = @import("sample_ref.zig");

const t = std.testing;
const gpa = t.allocator;

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "Metal 3-kernel histogram sampler and accept match host and gpu_full across full 200058 vocab" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const vocab: usize = sp.max_vocab;
    const n_pad: usize = std.mem.alignForward(usize, vocab, 32);
    var st = try sample.State.load(device, false, vocab);
    defer st.deinit();

    const rows: usize = 7;
    const f32_buf = try device.buffer(rows * vocab * 4, mtl.ResourceOptions.shared);
    defer f32_buf.deinit();
    const bf16_buf = try device.buffer(rows * n_pad * 2, mtl.ResourceOptions.shared);
    defer bf16_buf.deinit();
    const out_f32 = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer out_f32.deinit();
    const out_bf16 = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer out_bf16.deinit();
    const tok_buf = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer tok_buf.deinit();
    const acc_buf = try device.buffer(2 * @sizeOf(sp.AcceptResult), mtl.ResourceOptions.shared);
    defer acc_buf.deinit();

    const f32_slice = f32_buf.slice(f32, rows * vocab);
    const bf16_slice = bf16_buf.slice(u16, rows * n_pad);
    @memset(bf16_slice, 0);
    var rng = std.Random.DefaultPrng.init(0xcafe_babe);
    const rand = rng.random();
    for (0..rows) |r| {
        const dst_f = f32_slice[r * vocab ..][0..vocab];
        const dst_b = bf16_slice[r * n_pad ..][0..n_pad];
        if (r == 5) {
            for (0..vocab) |v| {
                const raw_b = f32ToBf16(1.5);
                dst_b[v] = raw_b;
                dst_f[v] = sp.softcap30(bf16ToF32(raw_b));
            }
        } else {
            for (0..vocab) |v| {
                const raw: f32 = if (v < 32)
                    6.5 - @as(f32, @floatFromInt(v)) * 0.12 + rand.float(f32) * 0.05
                else if (v == 123456)
                    7.2
                else
                    -10.0 + rand.float(f32) * 5.0;
                const raw_b = f32ToBf16(raw);
                dst_b[v] = raw_b;
                dst_f[v] = sp.softcap30(bf16ToF32(raw_b));
            }
        }
    }

    const s1: lanes.Sampling = .{ .seed = 101, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.0 };
    const s2: lanes.Sampling = .{ .seed = 102, .temperature = 0.7, .top_k = 40, .top_p = 1.0, .min_p = 0.0 };
    const s3: lanes.Sampling = .{ .seed = 103, .temperature = 0.8, .top_k = 0, .top_p = 0.95, .min_p = 0.0 };
    const s4: lanes.Sampling = .{ .seed = 104, .temperature = 0.6, .top_k = 24, .top_p = 0.9, .min_p = 0.05 };
    const s5: lanes.Sampling = .{ .seed = 105, .temperature = 1.0, .top_k = 700, .top_p = 0.6, .min_p = 0.0 };
    const row_cfgs = [rows]sp.RowParams{
        sp.greedyRowParams(),
        sp.rowParamsFrom(s1, 11),
        sp.rowParamsFrom(s2, 12),
        sp.rowParamsFrom(s3, 13),
        sp.rowParamsFrom(s4, 14),
        sp.rowParamsFrom(s5, 15),
        sp.inactiveRowParams(),
    };
    const sentinel: u32 = 0xdead_beef;
    out_f32.slice(u32, rows)[6] = sentinel;
    out_bf16.slice(u32, rows)[6] = sentinel;

    var want_ids: [rows]u32 = undefined;
    for (0..6) |r| want_ids[r] = sref.sampleRow(f32_slice[r * vocab ..][0..vocab], row_cfgs[r]).token;
    want_ids[6] = sentinel;

    try t.expectEqual(try lanes.gpu_full.draw(gpa, f32_slice[1 * vocab ..][0..vocab], s1, 11, null), want_ids[1]);
    try t.expectEqual(try lanes.gpu_full.draw(gpa, f32_slice[2 * vocab ..][0..vocab], s2, 12, null), want_ids[2]);
    try t.expectEqual(try lanes.gpu_full.draw(gpa, f32_slice[3 * vocab ..][0..vocab], s3, 13, null), want_ids[3]);
    try t.expectEqual(try lanes.gpu_full.draw(gpa, f32_slice[4 * vocab ..][0..vocab], s4, 14, null), want_ids[4]);
    try t.expectEqual(try lanes.gpu_full.draw(gpa, f32_slice[5 * vocab ..][0..vocab], s5, 15, null), want_ids[5]);

    const toks = tok_buf.slice(u32, rows);
    toks[0] = 5;
    toks[1] = want_ids[0];
    toks[2] = want_ids[1];
    toks[3] = want_ids[2] +% 1;
    toks[4] = 9;
    toks[5] = want_ids[4];
    toks[6] = 0;
    var wins = [2]sp.AcceptWindow{
        .{ .row_base = 0, .n_rows = 4, .n_stops = 0 },
        .{ .row_base = 4, .n_rows = 2, .n_stops = 1 },
    };
    wins[0].parents[0] = -1;
    wins[0].parents[1] = 0;
    wins[0].parents[2] = 1;
    wins[0].parents[3] = 2;
    wins[1].parents[0] = -1;
    wins[1].parents[1] = 0;
    wins[1].stops[0] = want_ids[5];

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    st.encode(e, .{ .buf = f32_buf }, false, @intCast(vocab), @intCast(vocab), .{
        .rows = &row_cfgs,
        .out_ids = .{ .buf = out_f32 },
        .accept = .{ .tokens = .{ .buf = tok_buf }, .windows = &wins, .results = .{ .buf = acc_buf } },
    });
    e.barrier();
    st.encode(e, .{ .buf = bf16_buf }, true, @intCast(n_pad), @intCast(vocab), .{
        .rows = &row_cfgs,
        .out_ids = .{ .buf = out_bf16 },
    });
    e.end();
    cb.commit();
    cb.wait();
    try t.expect(cb.failure() == null);

    try t.expectEqualSlices(u32, &want_ids, out_f32.slice(u32, rows));
    try t.expectEqualSlices(u32, &want_ids, out_bf16.slice(u32, rows));

    const got_acc = acc_buf.slice(sp.AcceptResult, 2);
    for (0..2) |wi| {
        const ref = sp.acceptPath(toks, &want_ids, wins[wi]);
        try t.expectEqual(ref.keep_len, got_acc[wi].keep_len);
        try t.expectEqual(ref.bonus_token, got_acc[wi].bonus_token);
        try t.expectEqual(ref.stop_hit, got_acc[wi].stop_hit);
        try t.expectEqualSlices(u32, ref.path[0..ref.keep_len], got_acc[wi].path[0..got_acc[wi].keep_len]);
    }
    try t.expectEqual(@as(u32, 3), got_acc[0].keep_len);
    try t.expectEqual(@as(u32, 2), got_acc[1].keep_len);
    try t.expectEqual(@as(u32, 1), got_acc[1].stop_hit);
}
