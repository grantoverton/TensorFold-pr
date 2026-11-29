//! TF_INK_2DSD_DF2 ticks against the fixed-depth forward, bitwise (docs/design/inkling2-2dsd-df2.md, "GPU test").
const std = @import("std");
const mtl = @import("metal");
const blocks = @import("../twodsd_blocks.zig");
const state = @import("state.zig");
const forward = @import("forward.zig");
const layers = @import("forward_layers.zig");
const df2 = @import("twodsd_df2.zig");
const dflash2 = @import("dflash2.zig");
const Model = @import("model.zig").Model;

const capacity = 192;
const prompt_rows = 40;
const tail_rows = 2;

fn dirOf(gpa: std.mem.Allocator, env: [*:0]const u8, name: []const u8) ![]u8 {
    if (@import("sys").getenv(env)) |p| return gpa.dupe(u8, p);
    return std.fmt.allocPrint(gpa, "{s}/{s}", .{ @import("sys").getenv("HOME") orelse "", name });
}

fn pull(m: *Model, cache: *const state.Cache, conv: []u8, kv: []u8) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const shared = mtl.ResourceOptions.shared;
    const conv_buf = try m.device.buffer(conv.len, shared);
    defer conv_buf.deinit();
    const kv_buf = try m.device.buffer(kv.len, shared);
    defer kv_buf.deinit();
    const cb = m.queue.commandBuffer();
    const b = cb.blit();
    b.copy(cache.conv, 0, conv_buf, 0, conv.len);
    b.copy(cache.kv, 0, kv_buf, 0, kv.len);
    b.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("2dsd df2 gpu test: {s}\n", .{msg});
        return error.GpuFailed;
    }
    @memcpy(conv, conv_buf.slice(u8, conv.len));
    @memcpy(kv, kv_buf.slice(u8, kv.len));
}

const Where = struct { passes: u32, case: []const u8, step: usize };

/// Quiet while a planted fault runs: its mismatch is the expected outcome.
var quiet = false;

fn same(what: []const u8, w: Where, a: []const u8, b: []const u8) !void {
    if (a.len != b.len) return error.TwodsdMismatch;
    const i = std.mem.indexOfDiff(u8, a, b) orelse return;
    if (!quiet) std.debug.print("MISMATCH {s}: {d} passes, case {s}, decode row {d}: first differing byte {d} of {d} (0x{x:0>2} against 0x{x:0>2})\n", .{ what, w.passes, w.case, w.step, i, a.len, a[i], b[i] });
    return error.TwodsdMismatch;
}

fn sameKv(w: Where, cache: *const state.Cache, a: []const u8, b: []const u8, len: usize) !void {
    const head = state.kv_width / 8 * 2;
    for (0..cache.visits) |slot| {
        const ring: usize = cache.rings[slot];
        try std.testing.expect(len <= ring);
        for ([_]usize{ cache.key_at[slot], cache.value_at[slot] }) |base| for (0..8) |kvh| {
            const off = base + kvh * ring * head;
            const i = std.mem.indexOfDiff(u8, a[off..][0 .. len * head], b[off..][0 .. len * head]) orelse continue;
            if (!quiet) std.debug.print("MISMATCH keys and values: {d} passes, case {s}, decode row {d}: slot {d}, head {d}, position {d}\n", .{ w.passes, w.case, w.step, slot, kvh, i / head });
            return error.TwodsdMismatch;
        };
    }
}

fn argmax(logits: []const f32) u32 {
    var best: u32 = 0;
    for (logits, 0..) |v, i| if (v > logits[best]) {
        best = @intCast(i);
    };
    return best;
}

const Case = struct {
    name: []const u8,
    /// A letter a decoded token: the draft naming it right ('a') or wrong ('x'). Past the end: right.
    drafts: []const u8,
    /// A letter a decoded row: its pass-1 readout made right ('a'), wrong ('x') or left alone ('r'). Past the end: 'r'.
    reads: []const u8,
    steps: usize,
    each: bool,
    k: u8 = 8,
    tight: bool = false,
    /// Drop the stream after this many tokens (tokens may still be banked), then go on through the ticks.
    drop_at: ?usize = null,
    drafter: bool = false,
    fault: df2.Fault = .none,
    /// Plant embed-table-OOB ids as drafts (the driver must clamp them before embed).
    oob_ids: bool = false,
};

const Seen = struct {
    chain: []const u32,
    first: usize,
    c: *const Case,
    vocab: u32,
    embed_vocab: u32,
    passes: u32,
    shifts: usize = 0,
    ticks: usize = 0,
    blocks_in: usize = 0,
    rows_in: usize = 0,
    reads_right: usize = 0,
    reads_wrong: usize = 0,
    real: usize = 0,
    real_right: usize = 0,
    /// Ticks with a block at every pass.
    full: usize = 0,

    fn letter(s: []const u8, i: usize, past: u8) u8 {
        return if (i < s.len) s[i] else past;
    }

    fn force(ctx: *anyopaque, pos: u64, anchor: u32, out: []u32) void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        const i: usize = @intCast(pos - s.first);
        var on = i < s.chain.len and anchor == s.chain[i];
        for (out, 0..) |*o, d| {
            const q = i + 1 + d;
            const truth = if (q < s.chain.len) s.chain[q] else 7;
            if (s.c.oob_ids) {
                o.* = if (d % 2 == 0) s.embed_vocab else std.math.maxInt(u32);
                on = false;
                continue;
            }
            const right = on and q < s.chain.len and letter(s.c.drafts, q - 1, 'a') == 'a';
            o.* = if (right) truth else (truth + 1 + @as(u32, @intCast(d))) % s.vocab;
            on = right;
        }
    }

    fn edit(ctx: *anyopaque, plan: *const blocks.TickPlan, readouts: *blocks.Readouts) void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        s.ticks += 1;
        if (plan.n == s.passes) s.full += 1;
        for (plan.segs[0..plan.n], 0..) |sg, j| {
            if (sg.enter) {
                s.blocks_in += 1;
                s.rows_in += sg.n;
            }
            if (sg.exit != .r1) continue;
            // rows on the greedy path only: a row behind a wrong token answers whatever it answers
            for (0..sg.n) |r| {
                const i: usize = @intCast(sg.pos + r - s.first);
                if (i + 1 >= s.chain.len or sg.tokens[r] != s.chain[i]) break;
                const truth = s.chain[i + 1];
                switch (letter(s.c.reads, i, 'r')) {
                    'a' => {
                        readouts[j][r] = truth;
                        s.reads_right += 1;
                    },
                    'x' => {
                        if (readouts[j][r] == truth) readouts[j][r] = (truth + 1) % s.vocab;
                        s.reads_wrong += 1;
                    },
                    else => {
                        s.real += 1;
                        s.real_right += @intFromBool(readouts[j][r] == truth);
                    },
                }
            }
        }
    }
};

const Buffers = struct {
    conv_a: []u8,
    conv_b: []u8,
    kv_a: []u8,
    kv_b: []u8,

    fn init(gpa: std.mem.Allocator, visits: usize) !Buffers {
        const conv_a = try gpa.alloc(u8, state.convBytesFor(visits));
        errdefer gpa.free(conv_a);
        const conv_b = try gpa.alloc(u8, conv_a.len);
        errdefer gpa.free(conv_b);
        const kv_a = try gpa.alloc(u8, state.kvBytesFor(capacity, visits));
        errdefer gpa.free(kv_a);
        const kv_b = try gpa.alloc(u8, kv_a.len);
        return .{ .conv_a = conv_a, .conv_b = conv_b, .kv_a = kv_a, .kv_b = kv_b };
    }

    fn deinit(b: *Buffers, gpa: std.mem.Allocator) void {
        gpa.free(b.conv_a);
        gpa.free(b.conv_b);
        gpa.free(b.kv_a);
        gpa.free(b.kv_b);
    }

    fn compare(b: *Buffers, m: *Model, w: Where, ref: *const state.Cache, got: *const state.Cache) !void {
        try std.testing.expectEqual(ref.len, got.len);
        try std.testing.expect(got.pending == null);
        try pull(m, ref, b.conv_a, b.kv_a);
        try pull(m, got, b.conv_b, b.kv_b);
        try same("convolution histories against the fixed-depth stream", w, b.conv_a, b.conv_b);
        try sameKv(w, ref, b.kv_a, b.kv_b, ref.len);
    }
};

const Rig = struct {
    m: *Model,
    d: ?*dflash2.Drafter,
    ids: [prompt_rows]u32,
    prompt: state.Scratch,
    small: state.Scratch,
    /// The prompt's drafter features, as a fed prompt leaves them.
    taps: mtl.Buffer,
};

fn runCase(gpa: std.mem.Allocator, rig: *Rig, passes: u32, c: Case, bufs: *Buffers) !Seen {
    const m = rig.m;
    const steps = c.steps;
    const U = @as(usize, m.config.text.unpadded_vocab) * 4;
    var ref = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer ref.deinit();
    var got = try state.Cache.init(m.device, capacity, &m.weight_plan);
    defer got.deinit();
    var stream = try df2.Stream.init(m, c.k);
    defer stream.deinit();
    stream.keep_logits = true;
    stream.fault = c.fault;
    const chain = try gpa.alloc(u32, steps + 1 + tail_rows);
    defer gpa.free(chain);

    try forward.run(m, &rig.prompt, &ref, &rig.ids, .{});
    ref.len += prompt_rows;
    var lane: ?*dflash2.Lane = null;
    defer if (lane) |l| dflash2.Drafter.rig.drop(rig.d.?, l);
    if (c.drafter) {
        try forward.run(m, &rig.prompt, &got, &rig.ids, .{ .taps = layers.at(rig.taps, 0) });
        stream.drafter = rig.d.?;
        lane = try dflash2.Drafter.rig.lane(rig.d.?);
        try dflash2.Drafter.rig.feed(rig.d.?, lane.?, layers.at(rig.taps, 0), prompt_rows);
    } else try forward.run(m, &rig.prompt, &got, &rig.ids, .{});
    got.len += prompt_rows;
    chain[0] = argmax(ref.logits.slice(f32, state.vocabulary));
    try std.testing.expectEqual(chain[0], argmax(got.logits.slice(f32, state.vocabulary)));
    {
        var scout = try state.Cache.init(m.device, capacity, &m.weight_plan);
        defer scout.deinit();
        try forward.run(m, &rig.prompt, &scout, &rig.ids, .{});
        scout.len += prompt_rows;
        for (0..steps) |j| {
            try forward.run(m, &rig.small, &scout, chain[j..][0..1], .{});
            scout.len += 1;
            chain[j + 1] = argmax(scout.logits.slice(f32, state.vocabulary));
        }
    }

    var seen: Seen = .{ .chain = chain[0 .. steps + 1], .first = prompt_rows, .c = &c, .vocab = m.config.text.unpadded_vocab, .embed_vocab = m.config.text.vocab, .passes = passes };
    if (!c.drafter) stream.force = .{ .ctx = &seen, .f = Seen.force };
    const limit: usize = if (c.tight) prompt_rows + steps - 1 else capacity - 1;
    var drops_banked: usize = 0;
    for (0..steps) |j| {
        const w: Where = .{ .passes = passes, .case = c.name, .step = j };
        try forward.run(m, &rig.small, &ref, chain[j..][0..1], .{});
        ref.len += 1;
        try std.testing.expectEqual(chain[j + 1], argmax(ref.logits.slice(f32, state.vocabulary)));
        const z = try stream.next(m, &got, chain[j], limit, lane, .{ .ctx = &seen, .f = Seen.edit });
        if (z != chain[j + 1]) {
            if (!quiet) std.debug.print("MISMATCH token: {d} passes, case {s}, decode row {d}: {d} against {d}\n", .{ passes, c.name, j, z, chain[j + 1] });
            return error.TwodsdMismatch;
        }
        try same("last-pass logits against the fixed-depth row", w, ref.logits.slice(u8, U), stream.io.logits_all.slice(u8, (stream.last_row + 1) * U)[stream.last_row * U ..]);
        if (c.each) {
            try stream.flush(m);
            try bufs.compare(m, w, &ref, &got);
        }
        if (c.drop_at) |at| if (j + 1 == at) {
            drops_banked += @intFromBool(stream.bank_i < stream.bank_n);
            try stream.drop(m);
            try bufs.compare(m, w, &ref, &got);
        };
    }
    const w_end: Where = .{ .passes = passes, .case = c.name, .step = steps };
    try stream.drop(m);
    try bufs.compare(m, w_end, &ref, &got);
    for (steps..steps + tail_rows) |j| {
        try forward.run(m, &rig.small, &ref, chain[j..][0..1], .{});
        ref.len += 1;
        chain[j + 1] = argmax(ref.logits.slice(f32, state.vocabulary));
        try forward.run(m, &rig.small, &got, chain[j..][0..1], .{});
        got.len += 1;
        try same("a fixed-depth row's logits after the request", .{ .passes = passes, .case = c.name, .step = j }, ref.logits.slice(u8, U), got.logits.slice(u8, U));
    }
    try bufs.compare(m, .{ .passes = passes, .case = c.name, .step = steps + tail_rows }, &ref, &got);
    try std.testing.expectEqual(@as(u64, steps), stream.stats.tokens);
    try std.testing.expectEqual(@as(u64, seen.ticks), stream.stats.ticks);
    seen.shifts = @intCast(stream.stats.shifts);
    if (!quiet) {
        const st = stream.stats;
        const ss = stream.sched.stats;
        std.debug.print("2dsd df2 (TEST-ONLY: production Mini weights with is_varloop forced) at {d} passes, k {d}, case {s}{s}: {d} tokens in {d} ticks ({d:.2} a tick; {d} banked, {d} restarts, {d} window moves, {d} ticks with a block at every pass); {d} blocks entered with {d} rows, {d} drafts kept at review, {d} accepted; pass-1 readouts set right {d}, wrong {d}, left real {d} ({d} right){s}; logits, histories and keys bitwise the fixed-depth stream's\n", .{ passes, c.k, c.name, if (c.drafter) " (the DFlash2 drafter's own drafts)" else "", steps, st.ticks, @as(f64, @floatFromInt(steps)) / @as(f64, @floatFromInt(@max(st.ticks, 1))), st.banked, st.restarts, st.shifts, seen.full, seen.blocks_in, seen.rows_in, ss.kept, ss.accepted, seen.reads_right, seen.reads_wrong, seen.real, seen.real_right, if (c.drop_at != null) (if (drops_banked > 0) ", dropped with tokens banked" else ", dropped") else "" });
    }
    return seen;
}

const all_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const real64 = "rrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr";

fn loadRig(gpa: std.mem.Allocator, with_drafter: bool) !Rig {
    const pack = try dirOf(gpa, "TF_INK2_EXL3_PACK", "inkling2-exl3-2p5bpw");
    defer gpa.free(pack);
    const m = Model.load(gpa, std.testing.io, pack) catch |err| {
        std.debug.print("2dsd df2 gpu test needs the EXL3 pack at {s} ({s})\n", .{ pack, @errorName(err) });
        return err;
    };
    errdefer m.deinit();
    try std.testing.expect(m.exl3 != null);
    // TEST-ONLY: mark the fixed checkpoint variable-loop so the same weights can be planned at five passes.
    m.config.text.loop.?.varloop = true;
    var d: ?*dflash2.Drafter = null;
    if (with_drafter) {
        const dir = try dirOf(gpa, "TF_INK2_DFLASH2", "inkling2-dflash2");
        defer gpa.free(dir);
        d = dflash2.Drafter.init(gpa, std.testing.io, m.device, m, dir) catch |err| {
            std.debug.print("2dsd df2 gpu test needs the DFlash2 checkpoint at {s} ({s})\n", .{ dir, @errorName(err) });
            return err;
        };
    }
    errdefer if (d) |x| x.deinit();
    var prng = std.Random.DefaultPrng.init(0x2d5d);
    const rnd = prng.random();
    var ids: [prompt_rows]u32 = undefined;
    for (&ids) |*v| v.* = rnd.uintLessThan(u32, m.config.text.unpadded_vocab);
    var prompt = try state.Scratch.initFor(m.device, state.prompt_rows, state.max_attention_stride, state.max_visit_slots);
    errdefer prompt.deinit();
    var small = try state.Scratch.initFor(m.device, state.window_rows, state.max_attention_stride, state.max_visit_slots);
    errdefer small.deinit();
    const taps = try m.device.buffer(prompt_rows * state.feature_row_bytes, mtl.ResourceOptions.shared);
    return .{ .m = m, .d = d, .ids = ids, .prompt = prompt, .small = small, .taps = taps };
}

fn freeRig(r: *Rig) void {
    r.taps.deinit();
    r.small.deinit();
    r.prompt.deinit();
    if (r.d) |d| d.deinit();
    r.m.deinit();
}

test "2dsd df2 ticks: blocks of drafts at mixed passes give the fixed-depth rows' logits, histories and keys bitwise" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    var rig = try loadRig(gpa, true);
    defer freeRig(&rig);
    const m = rig.m;
    {
        try m.setLoops(3);
        var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
        defer bufs.deinit(gpa);
        // every draft and readout right. k=8 cannot hold a block at every pass (24 rows > the 16-row window); k=4 can.
        const agree = try runCase(gpa, &rig, 3, .{ .name = "agree", .drafts = all_a, .reads = all_a, .steps = 48, .each = false }, &bufs);
        try std.testing.expectEqual(@as(usize, 0), agree.full);
        try std.testing.expect(agree.ticks * 3 <= 48);
        try std.testing.expect(agree.shifts >= 1);
        const k4_agree = try runCase(gpa, &rig, 3, .{ .name = "k4-agree", .drafts = all_a, .reads = all_a, .steps = 48, .each = false, .k = 4 }, &bufs);
        try std.testing.expect(k4_agree.full >= 1);
        try std.testing.expect(k4_agree.shifts >= 1);
        _ = try runCase(gpa, &rig, 3, .{ .name = "agree-each", .drafts = all_a, .reads = all_a, .steps = 40, .each = true }, &bufs);
        _ = try runCase(gpa, &rig, 3, .{ .name = "capped", .drafts = all_a, .reads = all_a, .steps = 30, .each = false, .tight = true }, &bufs);
        // wrong drafts anywhere in a block and wrong pass-1 readouts: review and verify cut, wrong anchors restart
        const dmix = "aaxaaaaxaxaaaaaaaxxaaaaaaaaxaaaaaaxaaaaaaaaaaaaaxa";
        const rmix = "aaaaxaaaaaaaxaaaaaxxaaaaaaaaaaaaaxaaaaaaaaaaaaaaaa";
        for ([_]bool{ true, false }) |each| {
            _ = try runCase(gpa, &rig, 3, .{ .name = if (each) "wrong-drafts-each" else "wrong-drafts", .drafts = dmix, .reads = all_a, .steps = 44, .each = each }, &bufs);
            _ = try runCase(gpa, &rig, 3, .{ .name = if (each) "wrong-reads-each" else "wrong-reads", .drafts = all_a, .reads = rmix, .steps = 44, .each = each }, &bufs);
            _ = try runCase(gpa, &rig, 3, .{ .name = if (each) "both-wrong-each" else "both-wrong", .drafts = dmix, .reads = rmix, .steps = 44, .each = each }, &bufs);
        }
        _ = try runCase(gpa, &rig, 3, .{ .name = "all-wrong-each", .drafts = "xxxxxxxxxxxx", .reads = "xxxxxxxxxxxx", .steps = 12, .each = true }, &bufs);
        _ = try runCase(gpa, &rig, 3, .{ .name = "real-reads-each", .drafts = dmix, .reads = real64, .steps = 40, .each = true }, &bufs);
        // one-row and four-row blocks
        _ = try runCase(gpa, &rig, 3, .{ .name = "oob-ids-each", .drafts = all_a, .reads = all_a, .steps = 16, .each = true, .oob_ids = true }, &bufs);
        _ = try runCase(gpa, &rig, 3, .{ .name = "k1-each", .drafts = all_a, .reads = rmix, .steps = 20, .each = true, .k = 1 }, &bufs);
        _ = try runCase(gpa, &rig, 3, .{ .name = "k4-each", .drafts = dmix, .reads = rmix, .steps = 32, .each = true, .k = 4 }, &bufs);
        // a drop mid-request: the stream is the fixed-depth stream, the ticks start again from it
        for ([_]usize{ 5, 9, 14 }) |at| _ = try runCase(gpa, &rig, 3, .{ .name = "drop", .drafts = all_a, .reads = all_a, .steps = 30, .each = false, .drop_at = at }, &bufs);
        // the DFlash2 drafter's own drafts, pass-1 readouts forced right and left real
        _ = try runCase(gpa, &rig, 3, .{ .name = "drafter-each", .drafts = "", .reads = all_a, .steps = 40, .each = true, .drafter = true }, &bufs);
        _ = try runCase(gpa, &rig, 3, .{ .name = "drafter-real", .drafts = "", .reads = real64, .steps = 48, .each = false, .drafter = true }, &bufs);
    }
    {
        try m.setLoops(5);
        var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
        defer bufs.deinit(gpa);
        const agree = try runCase(gpa, &rig, 5, .{ .name = "agree", .drafts = all_a, .reads = all_a, .steps = 48, .each = false }, &bufs);
        try std.testing.expectEqual(@as(usize, 0), agree.full);
        const k3_agree = try runCase(gpa, &rig, 5, .{ .name = "k3-agree", .drafts = all_a, .reads = all_a, .steps = 48, .each = false, .k = 3 }, &bufs);
        try std.testing.expect(k3_agree.full >= 1);
        _ = try runCase(gpa, &rig, 5, .{ .name = "agree-each", .drafts = all_a, .reads = all_a, .steps = 40, .each = true }, &bufs);
        const dmix = "aaaxaaaaxaaaaaaaxxaaaaaaaaaxaaaaaaaaaaxaaaaaa";
        const rmix = "aaaaaxaaaaaaaaxaaaaaaaaaaaaaaaxaaaaaaaaaaaaaa";
        _ = try runCase(gpa, &rig, 5, .{ .name = "both-wrong-each", .drafts = dmix, .reads = rmix, .steps = 40, .each = true }, &bufs);
        _ = try runCase(gpa, &rig, 5, .{ .name = "real-reads", .drafts = dmix, .reads = real64, .steps = 40, .each = false }, &bufs);
        _ = try runCase(gpa, &rig, 5, .{ .name = "drop", .drafts = all_a, .reads = all_a, .steps = 30, .each = false, .drop_at = 11 }, &bufs);
    }
}

test "2dsd df2 ticks: planted faults go red" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const gpa = std.testing.allocator;
    var rig = try loadRig(gpa, false);
    defer freeRig(&rig);
    const m = rig.m;
    for ([_]u32{ 3, 5 }) |passes| {
        try m.setLoops(passes);
        var bufs = try Buffers.init(gpa, m.weight_plan.n_visits);
        defer bufs.deinit(gpa);
        for ([_]df2.Fault{ .pass_slot, .gather_row, .no_commit }) |f| {
            quiet = true;
            const r = runCase(gpa, &rig, passes, .{ .name = @tagName(f), .drafts = all_a, .reads = all_a, .steps = 24, .each = true, .fault = f }, &bufs);
            quiet = false;
            if (r) |_| {
                std.debug.print("planted fault {s} at {d} passes stayed green\n", .{ @tagName(f), passes });
                return error.PlantedFaultStayedGreen;
            } else |err| {
                if (err != error.TwodsdMismatch and err != error.TestExpectedEqual) return err;
                std.debug.print("2dsd df2 planted fault {s} at {d} passes: red ({s}), as it must be\n", .{ @tagName(f), passes, @errorName(err) });
            }
        }
    }
}
