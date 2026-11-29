//! TF_INK_DF2_FROM_CLAMP and absorb's refusals on the GPU, on the Inkling 2 Mini EXL3 pack and the DFlash2
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const Model = @import("model.zig").Model;
const dflash2 = @import("dflash2.zig");

const Drafter = dflash2.Drafter;
const rig = Drafter.rig;
const context_rows = 40;

fn dirOf(gpa: std.mem.Allocator, env: [*:0]const u8, name: []const u8) ![]u8 {
    if (@import("sys").getenv(env)) |p| return gpa.dupe(u8, p);
    return std.fmt.allocPrint(gpa, "{s}/{s}", .{ @import("sys").getenv("HOME") orelse "", name });
}

/// The top 16 bits of an f32, as the taps arrive.
fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

const Rig = struct {
    gpa: std.mem.Allocator,
    m: *Model,
    d: *Drafter,

    fn init(gpa: std.mem.Allocator) !Rig {
        const pack = try dirOf(gpa, "TF_INK2_EXL3_PACK", "inkling2-exl3-2p5bpw");
        defer gpa.free(pack);
        const dir = try dirOf(gpa, "TF_INK2_DFLASH2", "inkling2-dflash2");
        defer gpa.free(dir);
        const m = Model.load(gpa, std.testing.io, pack) catch |err| {
            std.debug.print("df2 cachefix gpu test needs the EXL3 pack at {s} ({s})\n", .{ pack, @errorName(err) });
            return err;
        };
        errdefer m.deinit();
        const d = Drafter.init(gpa, std.testing.io, m.device, m, dir) catch |err| {
            std.debug.print("df2 cachefix gpu test needs the DFlash2 checkpoint at {s} ({s})\n", .{ dir, @errorName(err) });
            return err;
        };
        return .{ .gpa = gpa, .m = m, .d = d };
    }

    fn deinit(r: Rig) void {
        r.d.deinit();
        r.m.deinit();
    }
};

/// What a pass leaves for one block at row 0: its attention rows (the last layer's), logits, top 32 and picks.
const Out = struct {
    attn: []u8,
    logits: []u8,
    uv: []u8,
    ui: []u8,
    seq: [8]u32,

    fn take(gpa: std.mem.Allocator, d: *Drafter, stride: usize) !Out {
        const c = &d.config;
        const n: usize = c.block;
        var o: Out = .{
            .attn = try gpa.dupe(u8, rig.scratch(d, "attn").slice(u8, n * c.heads * 128 * 2)),
            .logits = undefined,
            .uv = undefined,
            .ui = undefined,
            .seq = undefined,
        };
        errdefer gpa.free(o.attn);
        o.logits = try gpa.dupe(u8, rig.scratch(d, "logits").slice(u8, n * stride * 2));
        errdefer gpa.free(o.logits);
        o.uv = try gpa.dupe(u8, rig.scratch(d, "uv").slice(u8, n * 32 * 4));
        errdefer gpa.free(o.uv);
        o.ui = try gpa.dupe(u8, rig.scratch(d, "ui").slice(u8, n * 32 * 4));
        @memcpy(&o.seq, rig.scratch(d, "seq").slice(u32, 16)[0..8]);
        return o;
    }

    fn free(o: Out, gpa: std.mem.Allocator) void {
        gpa.free(o.attn);
        gpa.free(o.logits);
        gpa.free(o.uv);
        gpa.free(o.ui);
    }

    /// The first field two outputs differ in, null when they are bitwise the same.
    fn differs(x: Out, y: Out) ?[]const u8 {
        if (!std.mem.eql(u8, x.attn, y.attn)) return "attention rows";
        if (!std.mem.eql(u8, x.logits, y.logits)) return "logits";
        if (!std.mem.eql(u8, x.uv, y.uv)) return "top-32 values";
        if (!std.mem.eql(u8, x.ui, y.ui)) return "top-32 ids";
        if (!std.mem.eql(u32, &x.seq, &y.seq)) return "picks";
        return null;
    }
};

fn passOne(r: Rig, l: *dflash2.Lane, pending: u32, clamp: bool, stride: usize) !Out {
    r.d.from_clamp = clamp;
    defer r.d.from_clamp = false;
    r.d.trim = false; // every row of the block through the head
    try rig.pass(r.d, &.{.{ .lane = l, .pending = pending, .anchor = l.end, .depth = r.d.config.block - 1 }});
    return Out.take(r.gpa, r.d, stride);
}

test "df2 cachefix: with the from clamp a pass ignores the keys before a resumed lane's from, and from 0 is unchanged" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const r = try Rig.init(gpa);
    defer r.deinit();
    const d = r.d;
    const c = &d.config;
    try std.testing.expectEqual(@as(u32, 8), c.block);
    const stride: usize = @intCast(r.m.weights.unembed.shape[0]);
    const width = c.taps.len * c.hidden;
    var prng = std.Random.DefaultPrng.init(0xdf2c);
    const rnd = prng.random();
    const real = try r.m.device.buffer(context_rows * width * 2, mtl.ResourceOptions.shared);
    defer real.deinit();
    const junk = try r.m.device.buffer(128 * width * 2, mtl.ResourceOptions.shared);
    defer junk.deinit();

    // a resumed lane: `from` inside a 128-key block (a short context, and one past the ring's first lap)
    var phantom_total: usize = 0;
    var cases: usize = 0;
    for ([_]u64{ 200, 5001, 2175 }) |from| {
        const first = from / 128 * 128;
        const phantom: usize = @intCast(from - first);
        try std.testing.expect(phantom > 0);
        for (real.slice(u16, context_rows * width)) |*v| v.* = bf16(rnd.floatNorm(f32));
        for (junk.slice(u16, phantom * width)) |*v| v.* = bf16(rnd.floatNorm(f32));
        const pending = rnd.uintLessThan(u32, d.vocab);

        // stale: the ring holds other rows at [first, from), as a reused stream's lane does; then the context
        const stale = try rig.lane(d);
        defer rig.drop(d, stale);
        try rig.feedAt(d, stale, .{ .buf = junk, .off = 0 }, first, phantom);
        try rig.feedAt(d, stale, .{ .buf = real, .off = 0 }, from, context_rows);
        // fresh: only the context, the ring before it as allocated
        const fresh = try rig.lane(d);
        defer rig.drop(d, fresh);
        try rig.feedAt(d, fresh, .{ .buf = real, .off = 0 }, from, context_rows);
        try std.testing.expectEqual(from, stale.from);
        try std.testing.expectEqual(from, fresh.from);

        const stale_on = try passOne(r, stale, pending, true, stride);
        defer stale_on.free(gpa);
        const fresh_on = try passOne(r, fresh, pending, true, stride);
        defer fresh_on.free(gpa);
        const stale_off = try passOne(r, stale, pending, false, stride);
        defer stale_off.free(gpa);
        const fresh_off = try passOne(r, fresh, pending, false, stride);
        defer fresh_off.free(gpa);
        for (stale_on.seq[1..]) |pick| if (pick >= d.vocab) return error.PassIncomplete;

        // the clamp off reads the phantom keys: the stale ring changes the block (the test can tell)
        if (stale_off.differs(fresh_off) == null) {
            std.debug.print("df2 cachefix gpu test: from={d}: clamp off, the stale and the fresh lane agree: the phantom keys were not read, nothing to tell apart\n", .{from});
            return error.NothingToTell;
        }
        // the clamp on reads none of them
        if (stale_on.differs(fresh_on)) |what| {
            std.debug.print("MISMATCH {s}: from={d} ({d} phantom keys at [{d}, {d})): clamp on, the lane with stale keys before from differs from the fresh lane with the same context\n", .{ what, from, phantom, first, from });
            return error.PhantomKeysRead;
        }
        phantom_total += phantom;
        cases += 1;
    }

    // from 0 (every lane that never resumed): the clamp changes nothing, 1 and 8 blocks
    var ls: [rig.max_blocks]*dflash2.Lane = undefined;
    var made: usize = 0;
    defer for (ls[0..made]) |l| rig.drop(d, l);
    for (&ls) |*l| {
        for (real.slice(u16, context_rows * width)) |*v| v.* = bf16(rnd.floatNorm(f32));
        l.* = try rig.lane(d);
        made += 1;
        try rig.feed(d, l.*, .{ .buf = real, .off = 0 }, context_rows);
        try std.testing.expectEqual(@as(u64, 0), l.*.from);
    }
    const n: usize = c.block;
    var zero_rows: usize = 0;
    for ([_]usize{ 1, 8 }) |nb| {
        var blocks: [rig.max_blocks]Drafter.Blk = undefined;
        for (blocks[0..nb], 0..) |*k, s| k.* = .{ .lane = ls[s], .pending = rnd.uintLessThan(u32, d.vocab), .anchor = context_rows, .depth = c.block - 1 };
        var kept: [2]struct { attn: []u8, logits: []u8, seq: []u32 } = undefined;
        var have: usize = 0;
        defer for (kept[0..have]) |k| {
            gpa.free(k.attn);
            gpa.free(k.logits);
            gpa.free(k.seq);
        };
        for ([_]bool{ false, true }) |clamp| {
            d.from_clamp = clamp;
            defer d.from_clamp = false;
            d.trim = false;
            try rig.pass(d, blocks[0..nb]);
            kept[have].attn = try gpa.dupe(u8, rig.scratch(d, "attn").slice(u8, nb * n * c.heads * 128 * 2));
            kept[have].logits = try gpa.dupe(u8, rig.scratch(d, "logits").slice(u8, nb * n * stride * 2));
            kept[have].seq = try gpa.dupe(u32, rig.scratch(d, "seq").slice(u32, rig.max_blocks * 16)[0 .. nb * 16]);
            have += 1;
        }
        if (!std.mem.eql(u8, kept[0].attn, kept[1].attn) or !std.mem.eql(u8, kept[0].logits, kept[1].logits) or !std.mem.eql(u32, kept[0].seq, kept[1].seq)) {
            std.debug.print("MISMATCH from 0: blocks={d}: the clamp on differs from off for lanes that never resumed\n", .{nb});
            return error.FromZeroChanged;
        }
        zero_rows += nb * n;
    }
    std.debug.print("df2 from clamp: {d} resumed lanes ({d} phantom keys in all) bitwise equal to a fresh lane with the same context with the clamp on (attention rows, logits, top 32, picks), and different with it off; from 0: {d} block rows over 1 and 8 blocks bitwise the same on and off\n", .{ cases, phantom_total, zero_rows });
}

test "df2 cachefix: a refused absorb leaves no open encoder and no lane moved" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const r = try Rig.init(gpa);
    defer r.deinit();
    const d = r.d;
    const c = &d.config;
    const width = c.taps.len * c.hidden;
    var prng = std.Random.DefaultPrng.init(0xab50);
    const rnd = prng.random();
    const feats = try r.m.device.buffer(context_rows * width * 2, mtl.ResourceOptions.shared);
    defer feats.deinit();
    for (feats.slice(u16, context_rows * width)) |*v| v.* = bf16(rnd.floatNorm(f32));

    // streams are the lanes' keys only here: absorb reads a stream's fields for prompt rows alone
    const known = try gpa.create(lanes.Stream);
    defer gpa.destroy(known);
    const unknown = try gpa.create(lanes.Stream);
    defer gpa.destroy(unknown);
    const api = d.drafter();
    try api.open(known);
    defer api.release(known);
    const good: lanes.backend.Features = .{ .buffer = @intFromPtr(feats.id), .rows = context_rows, .row_bytes = @intCast(width * 2), .space = .device, .dtype = .bf16 };
    var bad = good;
    bad.dtype = .f32;
    const lane = d.lanes.get(known).?;

    // a good item first, then a refused one: the error comes back and the good item's rows were not half taken
    const refusals = [_]struct { item: lanes.drafter.Absorb, want: anyerror }{
        .{ .item = .{ .stream = unknown, .features = good, .start = 0, .follow = &.{}, .prompt = false }, .want = error.DraftStreamUnknown },
        .{ .item = .{ .stream = known, .features = bad, .start = 0, .follow = &.{}, .prompt = false }, .want = error.DraftFeaturesUnsupported },
        .{ .item = .{ .stream = known, .features = good, .start = 0, .follow = &.{}, .rows = &.{0}, .prompt = false }, .want = error.DraftRowsUnsupported },
    };
    for (refusals) |x| {
        const items = [_]lanes.drafter.Absorb{ .{ .stream = known, .features = good, .start = 0, .follow = &.{}, .prompt = false }, x.item };
        try std.testing.expectError(x.want, api.absorb(&items));
        try std.testing.expectEqual(@as(u64, 0), lane.end);
    }
    // the drafter still works: the same rows absorbed, then a block drafted from them
    try api.absorb(&.{.{ .stream = known, .features = good, .start = 0, .follow = &.{}, .prompt = false }});
    try std.testing.expectEqual(@as(u64, context_rows), lane.end);
    try api.hold(&.{.{ .stream = known, .pending = 2, .position = context_rows + 1, .depth = c.block - 1 }});
    var picks: [7]u32 = undefined;
    try api.held(&.{known}, &.{picks[0 .. c.block - 1]});
    for (picks[0 .. c.block - 1]) |p| try std.testing.expect(p < d.vocab);
    std.debug.print("df2 absorb refusals: {d} refused batches (unknown stream, unsupported features, row picks) returned their errors with the lane left at 0 rows; the next absorb took {d} rows and a hold drafted {d} tokens\n", .{ refusals.len, context_rows, c.block - 1 });
}
