//! TF_INK_DRAFT_CONF on the GPU.
const std = @import("std");
const mtl = @import("metal");
const k = @import("dspark_kernels.zig");
const shader = @import("inkling2_exl3_metal").inkling2_dspark;

const V: usize = k.vocab;
const sentinel: u32 = 0xdeadbeef;
const untouched: f32 = -7.25;
/// The GPU sums 200,058 FP32 terms in a different order from the host's FP64 sum.
const chance_rel: f64 = 2e-5;
const chance_abs: f64 = 1e-7;

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
}
fn val(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
const nan_bits: u16 = 0x7fc0;
const pinf_bits: u16 = 0x7f80;
const ninf_bits: u16 = 0xff80;

const Want = struct { pick: u32, last_pick: u32, chance: f64, lead: f32, best_finite: bool };

/// The host's reading of a row, in index order.
fn reference(row: []const u16) Want {
    var best: f32 = -std.math.inf(f32);
    var second: f32 = -std.math.inf(f32);
    var at: u32 = std.math.maxInt(u32);
    var last: u32 = 0;
    for (row, 0..) |bits, i| {
        const raw = val(bits);
        const v: f32 = if (std.math.isNan(raw)) -std.math.inf(f32) else raw;
        if (v >= best) last = @intCast(i);
        if (at == std.math.maxInt(u32)) {
            best = v;
            at = @intCast(i);
        } else if (v > best) {
            second = best;
            best = v;
            at = @intCast(i);
        } else second = @max(second, v);
    }
    const finite = std.math.isFinite(best);
    var sum: f64 = 0;
    if (finite) for (row) |bits| {
        const raw = val(bits);
        if (!std.math.isNan(raw)) sum += @exp(@as(f64, raw) - @as(f64, best));
    };
    const first_nan = std.math.isNan(val(row[0]));
    return .{
        .pick = if (first_nan) 0 else at,
        .last_pick = if (first_nan) 0 else last,
        .chance = if (finite) 1.0 / sum else 0,
        .lead = if (finite) @min(best - second, std.math.floatMax(f32)) else 0,
        .best_finite = finite,
    };
}

const Kind = enum { normal, ties, near_tie, nan_rows, inf_rows, flat, any_bits };

fn fillNormal(rnd: std.Random, row: []u16, sigma: f32) void {
    for (row) |*v| v.* = bf16(std.math.clamp(rnd.floatNorm(f32) * sigma, -29.5, 29.5));
}
fn place(rnd: std.Random) usize {
    return rnd.uintLessThan(usize, V);
}

/// One row of a kind; `n` varies the planted shape so each kind's corners all come up.
fn fill(rnd: std.Random, row: []u16, kind: Kind, n: usize) void {
    const sigmas = [_]f32{ 0.5, 3, 8 };
    switch (kind) {
        .normal => fillNormal(rnd, row, sigmas[n % 3]),
        .ties => {
            fillNormal(rnd, row, sigmas[n % 3]);
            const top = bf16(29.75);
            const base = rnd.uintLessThan(usize, V - 2048);
            switch (n % 6) {
                0 => for (0..2 + n % 4) |_| {
                    row[place(rnd)] = top;
                },
                1 => { // the same thread's stride
                    row[base] = top;
                    row[base + 1024] = top;
                },
                2 => { // neighbours in one simdgroup
                    row[base] = top;
                    row[base + 1] = top;
                },
                3 => { // the row's two ends
                    row[0] = top;
                    row[V - 1] = top;
                },
                4 => { // two simdgroups of one stride step
                    row[base] = top;
                    row[base + 32] = top;
                    row[base + 1024 + 64] = top;
                },
                else => for (0..64) |_| {
                    row[place(rnd)] = top;
                },
            }
        },
        .near_tie => {
            fillNormal(rnd, row, sigmas[n % 3]);
            const top = bf16(29.75);
            const a = place(rnd);
            var b = place(rnd);
            if (b == a) b = (a + 1) % V;
            row[@max(a, b)] = top; // the greatest sits after its near-twin
            row[@min(a, b)] = top - 1; // one BF16 step below
            if (n % 2 == 1) row[place(rnd)] = top - 1;
        },
        .nan_rows => {
            fillNormal(rnd, row, sigmas[n % 3]);
            switch (n % 6) {
                0 => for (0..200) |_| {
                    row[place(rnd)] = nan_bits;
                },
                1 => for (row) |*v| {
                    if (rnd.uintLessThan(u32, 10) < 3) v.* = nan_bits;
                },
                2 => { // the first two logits a thread reads
                    row[5] = nan_bits;
                    row[1029] = nan_bits;
                },
                3 => row[0] = nan_bits, // the pick must be 0
                4 => @memset(row, nan_bits),
                else => { // every logit but one
                    @memset(row, nan_bits);
                    row[place(rnd)] = bf16(1.5);
                },
            }
        },
        .inf_rows => {
            fillNormal(rnd, row, sigmas[n % 3]);
            switch (n % 8) {
                0 => row[place(rnd)] = pinf_bits,
                1 => {
                    row[place(rnd)] = pinf_bits;
                    row[place(rnd)] = pinf_bits;
                    row[place(rnd)] = pinf_bits;
                },
                2 => for (row) |*v| {
                    if (rnd.uintLessThan(u32, 10) < 3) v.* = ninf_bits;
                },
                3 => @memset(row, ninf_bits),
                4 => { // the first two logits a thread reads
                    row[5] = ninf_bits;
                    row[1029] = ninf_bits;
                },
                5 => {
                    row[place(rnd)] = pinf_bits;
                    for (0..200) |_| row[place(rnd)] = nan_bits;
                    for (0..200) |_| row[place(rnd)] = ninf_bits;
                },
                6 => { // every logit but one is -inf
                    @memset(row, ninf_bits);
                    row[place(rnd)] = bf16(-3.25);
                },
                else => @memset(row, pinf_bits),
            }
        },
        .flat => switch (n % 3) {
            0 => @memset(row, bf16(rnd.floatNorm(f32))),
            1 => { // one sure token
                @memset(row, bf16(-30));
                row[place(rnd)] = bf16(30);
            },
            else => @memset(row, 0),
        },
        .any_bits => for (row) |*v| {
            v.* = rnd.int(u16);
        },
    }
}

const counts = [_]struct { kind: Kind, rows: usize }{
    .{ .kind = .normal, .rows = 60 },
    .{ .kind = .ties, .rows = 60 },
    .{ .kind = .near_tie, .rows = 40 },
    .{ .kind = .nan_rows, .rows = 42 },
    .{ .kind = .inf_rows, .rows = 48 },
    .{ .kind = .flat, .rows = 12 },
    .{ .kind = .any_bits, .rows = 38 },
};
const total_rows = blk: {
    var n: usize = 0;
    for (counts) |c| n += c.rows;
    break :blk n;
};

test "draft conf: the confidence pick equals chain_pick bitwise and reports a sane chance and lead" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var chain = try k.Chain.loadWith(device, shader, true);
    defer chain.deinit();
    try std.testing.expect(chain.pick_conf != null);

    const shared = mtl.ResourceOptions.shared;
    const logits = try device.buffer(total_rows * V * 2, shared);
    defer logits.deinit();
    const held_plain = try device.buffer(total_rows * 8 * 4, shared);
    defer held_plain.deinit();
    const held_conf = try device.buffer(total_rows * 8 * 4, shared);
    defer held_conf.deinit();
    const conf = try device.buffer(total_rows * 16 * 4, shared);
    defer conf.deinit();
    @memset(held_plain.slice(u32, total_rows * 8), sentinel);
    @memset(held_conf.slice(u32, total_rows * 8), sentinel);
    @memset(conf.slice(f32, total_rows * 16), untouched);

    var prng = std.Random.DefaultPrng.init(0x44c0f);
    const rnd = prng.random();
    const all = logits.slice(u16, total_rows * V);
    const kinds = try gpa.alloc(Kind, total_rows);
    defer gpa.free(kinds);
    {
        var row: usize = 0;
        for (counts) |c| for (0..c.rows) |n| {
            fill(rnd, all[row * V ..][0..V], c.kind, n);
            kinds[row] = c.kind;
            row += 1;
        };
    }

    // Each row is one draft step of its own stream: step row % 7, as a hold's seven drafts are.
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        for (0..total_rows) |row| {
            const l = k.Ref{ .buf = logits, .off = row * V * 2 };
            const step: u32 = @intCast(row % 7);
            k.chainPick(&chain, e, l, .{ .buf = held_plain, .off = row * 8 * 4 }, step);
            k.chainPickConf(&chain, e, l, .{ .buf = held_conf, .off = row * 8 * 4 }, .{ .buf = conf, .off = row * 16 * 4 }, step);
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("draft conf gpu test: {s}\n", .{msg});
            return error.GpuFailed;
        }
    }

    const plain = held_plain.slice(u32, total_rows * 8);
    const picked = held_conf.slice(u32, total_rows * 8);
    const got = conf.slice(f32, total_rows * 16);
    var tie_rule_fires: usize = 0;
    var worst_rel: f64 = 0;
    var broken_rows: usize = 0;
    var min_chance: f64 = 1;
    var max_chance: f64 = 0;
    for (0..total_rows) |row| {
        const step = row % 7;
        const want = reference(all[row * V ..][0..V]);
        const chance = got[row * 16 + 2 * step];
        const lead = got[row * 16 + 2 * step + 1];
        errdefer std.debug.print("FAILED row {d} kind={s} step={d}: chain_pick={d} conf pick={d} host pick={d}; chance gpu={e} host={e}; lead gpu={e} host={e}; best finite={}\n", .{ row, @tagName(kinds[row]), step, plain[row * 8 + step + 1], picked[row * 8 + step + 1], want.pick, chance, want.chance, lead, want.lead, want.best_finite });
        // The picks: both kernels, bit for bit, and the host's first-greatest rule.
        try std.testing.expectEqualSlices(u32, plain[row * 8 ..][0..8], picked[row * 8 ..][0..8]);
        try std.testing.expectEqual(want.pick, picked[row * 8 + step + 1]);
        for (0..8) |slot| if (slot != step + 1) try std.testing.expectEqual(sentinel, picked[row * 8 + slot]);
        // Only this step's two floats are written.
        for (0..16) |slot| if (slot != 2 * step and slot != 2 * step + 1) try std.testing.expectEqual(untouched, got[row * 16 + slot]);
        // The chance and the lead.
        try std.testing.expect(std.math.isFinite(chance) and chance >= 0 and chance <= 1);
        try std.testing.expect(std.math.isFinite(lead) and lead >= 0);
        const err = @abs(@as(f64, chance) - want.chance);
        try std.testing.expect(err <= chance_abs + chance_rel * want.chance);
        try std.testing.expectEqual(@as(u32, @bitCast(want.lead)), @as(u32, @bitCast(lead)));
        if (want.chance > 0) worst_rel = @max(worst_rel, err / want.chance);
        if (!want.best_finite) broken_rows += 1 else {
            min_chance = @min(min_chance, want.chance);
            max_chance = @max(max_chance, want.chance);
        }
        if (want.last_pick != want.pick) tie_rule_fires += 1;
    }
    // The comparison can fire: a last-greatest tie rule names a different token on the tied rows.
    try std.testing.expect(tie_rule_fires >= 40);
    std.debug.print("draft conf pick vs chain_pick: bitwise equal over {d} rows (random, exact ties, near-ties, NaN, +-inf, flat, any-bits); chance within {e:.1} relative of a host FP64 softmax (worst {e:.2}, range {e:.2} to {d:.6}), lead bit-exact; {d} rows with no finite best report chance 0 and lead 0; a last-greatest tie rule would differ on {d} rows\n", .{ total_rows, chance_rel, worst_rel, min_chance, max_chance, broken_rows, tie_rule_fires });
}
