//! TF_INK_DF2_TRIM on the GPU, on the Inkling 2 Mini EXL3 pack's head and the DFlash2 checkpoint's own weights.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const dflash2 = @import("dflash2.zig");

const Drafter = dflash2.Drafter;
const rig = Drafter.rig;
const context_rows = 40;
const sentinel: u32 = 0xffffffff;

fn dirOf(gpa: std.mem.Allocator, env: [*:0]const u8, name: []const u8) ![]u8 {
    if (@import("sys").getenv(env)) |p| return gpa.dupe(u8, p);
    return std.fmt.allocPrint(gpa, "{s}/{s}", .{ @import("sys").getenv("HOME") orelse "", name });
}

/// The top 16 bits of an f32, as the taps arrive.
fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

const Full = struct {
    seq: []u32,
    uv: []u8,
    ui: []u8,
    hid: []u8,
    logits: []u8,
};

const Where = struct { blocks: usize, block: usize, depth: u32, slot: usize };

fn same(what: []const u8, w: Where, full: []const u8, trimmed: []const u8) !void {
    const i = std.mem.indexOfDiff(u8, full, trimmed) orelse return;
    std.debug.print("MISMATCH {s}: blocks={d} block={d} depth={d} slot={d}: first differing byte {d} of {d} (full 0x{x:0>2}, trimmed 0x{x:0>2})\n", .{ what, w.blocks, w.block, w.depth, w.slot, i, full.len, full[i], trimmed[i] });
    return error.TrimMismatch;
}

test "df2 trim: a pass's drafts and the rows the walk reads are the same with the head and top-k on rows 1..depth only" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    const pack = try dirOf(gpa, "TF_INK2_EXL3_PACK", "inkling2-exl3-2p5bpw");
    defer gpa.free(pack);
    const dir = try dirOf(gpa, "TF_INK2_DFLASH2", "inkling2-dflash2");
    defer gpa.free(dir);
    const m = Model.load(gpa, std.testing.io, pack) catch |err| {
        std.debug.print("df2 trim gpu test needs the EXL3 pack at {s} ({s})\n", .{ pack, @errorName(err) });
        return err;
    };
    defer m.deinit();
    const d = Drafter.init(gpa, std.testing.io, m.device, m, dir) catch |err| {
        std.debug.print("df2 trim gpu test needs the DFlash2 checkpoint at {s} ({s})\n", .{ dir, @errorName(err) });
        return err;
    };
    defer d.deinit();
    const c = &d.config;
    const n: usize = c.block;
    try std.testing.expectEqual(@as(usize, 8), n);
    const vocab = d.vocab;
    const stride: usize = @intCast(m.weights.unembed.shape[0]);
    const rank: usize = c.rank;
    const rows_max = n * rig.max_blocks;

    var prng = std.Random.DefaultPrng.init(0xdf27);
    const rnd = prng.random();

    // every lane its own context
    const width = c.taps.len * c.hidden;
    const feats = try m.device.buffer(context_rows * width * 2, mtl.ResourceOptions.shared);
    defer feats.deinit();
    var lanes: [rig.max_blocks]*dflash2.Lane = undefined;
    var made: usize = 0;
    defer for (lanes[0..made]) |l| rig.drop(d, l);
    for (&lanes) |*l| {
        for (feats.slice(u16, context_rows * width)) |*v| v.* = bf16(rnd.floatNorm(f32));
        l.* = try rig.lane(d);
        made += 1;
        try rig.feed(d, l.*, .{ .buf = feats, .off = 0 }, context_rows);
    }

    const full: Full = .{
        .seq = try gpa.alloc(u32, rig.max_blocks * 16),
        .uv = try gpa.alloc(u8, rows_max * 32 * 4),
        .ui = try gpa.alloc(u8, rows_max * 32 * 4),
        .hid = try gpa.alloc(u8, rows_max * rank * 2),
        .logits = try gpa.alloc(u8, rows_max * stride * 2),
    };
    defer {
        gpa.free(full.seq);
        gpa.free(full.uv);
        gpa.free(full.ui);
        gpa.free(full.hid);
        gpa.free(full.logits);
    }
    const seq = rig.scratch(d, "seq").slice(u32, rig.max_blocks * 16);
    const uv = rig.scratch(d, "uv").slice(u8, rows_max * 32 * 4);
    const ui = rig.scratch(d, "ui").slice(u8, rows_max * 32 * 4);
    const hid = rig.scratch(d, "hid").slice(u8, rows_max * rank * 2);
    const logits = rig.scratch(d, "logits").slice(u8, rows_max * stride * 2);

    // 1, 2 and 8 blocks at one depth each, then mixed depths
    var cases: [3 * 7 + 3][rig.max_blocks]u32 = undefined;
    var counts: [cases.len]usize = undefined;
    var n_cases: usize = 0;
    for ([_]usize{ 1, 2, 8 }) |nb| for (1..n) |depth| {
        cases[n_cases] = @splat(@intCast(depth));
        counts[n_cases] = nb;
        n_cases += 1;
    };
    for ([_]struct { usize, [rig.max_blocks]u32 }{ .{ 8, .{ 1, 2, 3, 4, 5, 6, 7, 3 } }, .{ 8, .{ 7, 1, 7, 1, 2, 6, 3, 5 } }, .{ 2, .{ 7, 1, 0, 0, 0, 0, 0, 0 } } }) |mixed| {
        cases[n_cases] = mixed[1];
        counts[n_cases] = mixed[0];
        n_cases += 1;
    }

    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen.deinit(gpa);
    var drafts: usize = 0;
    var trimmed_rows: usize = 0;
    var full_rows: usize = 0;
    for (cases[0..n_cases], counts[0..n_cases]) |depths, nb| {
        var blocks: [rig.max_blocks]Drafter.Blk = undefined;
        for (blocks[0..nb], 0..) |*k, s| k.* = .{ .lane = lanes[s], .pending = rnd.uintLessThan(u32, vocab), .anchor = context_rows, .depth = depths[s] };

        @memset(seq, sentinel);
        d.trim = false;
        try rig.pass(d, blocks[0..nb]);
        for (0..nb) |s| for (1..n) |j| {
            const pick = seq[rig.seqAt(s) + j];
            if (pick >= vocab) {
                std.debug.print("df2 trim gpu test: blocks={d} block={d}: the full pass left slot {d} at {d}\n", .{ nb, s, j, pick });
                return error.FullPassIncomplete;
            }
            try seen.put(gpa, pick, {});
        };
        @memcpy(full.seq, seq);
        @memcpy(full.uv, uv);
        @memcpy(full.ui, ui);
        @memcpy(full.hid, hid);
        @memcpy(full.logits[0 .. nb * n * stride * 2], logits[0 .. nb * n * stride * 2]);

        @memset(seq, sentinel);
        d.trim = true;
        defer d.trim = false;
        try rig.pass(d, blocks[0..nb]);
        var first: usize = 0; // the block's first trimmed row
        for (0..nb) |s| {
            const depth = depths[s];
            for (0..n - 1) |j| {
                const got = seq[rig.seqAt(s) + 1 + j];
                const w: Where = .{ .blocks = nb, .block = s, .depth = depth, .slot = j };
                if (j >= depth) {
                    // the trimmed walk stops at depth: a slot past it written means the trim did not run
                    if (got != sentinel) {
                        std.debug.print("df2 trim gpu test: blocks={d} block={d} depth={d}: slot {d} past the depth was written ({d}); the trim did not run\n", .{ nb, s, depth, j, got });
                        return error.TrimDidNotRun;
                    }
                    continue;
                }
                const want = full.seq[rig.seqAt(s) + 1 + j];
                if (got != want) {
                    std.debug.print("MISMATCH pick: blocks={d} block={d} depth={d} slot={d}: full {d}, trimmed {d}\n", .{ nb, s, depth, j, want, got });
                    return error.TrimMismatch;
                }
                const fr = s * n + 1 + j; // the full pass's row
                const tr = first + j;
                try same("top-32 values", w, full.uv[fr * 128 ..][0..128], uv[tr * 128 ..][0..128]);
                try same("top-32 ids", w, full.ui[fr * 128 ..][0..128], ui[tr * 128 ..][0..128]);
                try same("selector row", w, full.hid[fr * rank * 2 ..][0 .. rank * 2], hid[tr * rank * 2 ..][0 .. rank * 2]);
                try same("logits row", w, full.logits[fr * stride * 2 ..][0 .. stride * 2], logits[tr * stride * 2 ..][0 .. stride * 2]);
                drafts += 1;
            }
            first += depth;
        }
        trimmed_rows += first;
        full_rows += nb * n;
    }
    // the picks are not one degenerate token: the comparison above had something to tell apart
    if (seen.count() < 16) {
        std.debug.print("df2 trim gpu test: only {d} distinct picks over every case\n", .{seen.count()});
        return error.DegeneratePicks;
    }
    std.debug.print("df2 trim on vs off: identical picks, top-32 values and ids, selector rows and logits rows for {d} drafts over {d} passes (1, 2 and 8 blocks at depths 1-7, and mixed depths); the trimmed head ran {d} rows where the full one ran {d}; {d} distinct picks\n", .{ drafts, n_cases, trimmed_rows, full_rows, seen.count() });
}
