//! The variable-loop checkpoint (TML-d24-varloop-research).
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");

const t = std.testing;
pub const varloop = @embedFile("fixtures/varloop_config.json");
const mini = @embedFile("fixtures/mini_config.json");
const small = @embedFile("fixtures/config.json");

fn parsed(a: std.mem.Allocator, json: []const u8) !config.Config {
    var why: config.Why = .{};
    return config.parse(a, json, &why);
}

fn refused(json: []const u8, from: []const u8, to: []const u8, want: anyerror, says: []const u8) !void {
    if (std.mem.count(u8, json, from) != 1) return error.EditAnchor;
    const edited = try std.mem.replaceOwned(u8, t.allocator, json, from, to);
    defer t.allocator.free(edited);
    var why: config.Why = .{};
    try t.expectError(want, config.parse(t.allocator, edited, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), says) != null);
}

test "the varloop checkpoint's config.json parses: is_varloop, three passes by default, 48 visits" {
    const c = try parsed(t.allocator, varloop);
    const l = c.text.loop.?;
    try t.expect(l.varloop);
    try t.expectEqual(@as(u32, 6), l.core_start);
    try t.expectEqual(@as(u32, 18), l.core_end);
    try t.expectEqual(@as(u32, 3), l.passes);
    try t.expectEqual(@as(u32, 64), l.gate_rank);
    try t.expect(!l.overridden());
    try t.expectEqual(@as(u32, 48), c.text.visitCount());
    try t.expectEqual(@as(u32, 24), c.text.layers);
    try t.expectEqual(@as(u32, 2304), c.text.hidden);
    try t.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, c.mtp.?.taps[0..c.mtp.?.taps_n]);
}

test "the fixed-loop Mini config still parses as not varloop" {
    const c = try parsed(t.allocator, mini);
    try t.expect(!c.text.loop.?.varloop);
    try t.expect(!c.text.loop.?.overridden());
    try t.expectEqual(@as(u32, 3), c.text.loop.?.passes);
}

test "an is_varloop that is not a boolean and a varloop num_passes outside 1 to 5 are refused" {
    try refused(varloop, "\"is_varloop\": true", "\"is_varloop\": 1", error.BadConfig, "is_varloop is not true or false");
    try refused(varloop, "\"is_varloop\": true", "\"is_varloop\": \"yes\"", error.BadConfig, "is_varloop is not true or false");
    try refused(varloop, "\"num_passes\": 3", "\"num_passes\": 6", error.Unsupported, "a varloop checkpoint runs 1 to 5 core passes");
    try refused(varloop, "\"num_passes\": 3", "\"num_passes\": 0", error.BadConfig, "num_passes is not a positive whole number");
    // every count the checkpoint was trained with is a legal stored default
    for ([_][]const u8{ "\"num_passes\": 1", "\"num_passes\": 2" }, [_]u32{ 1, 2 }) |to, n| {
        const edited = try std.mem.replaceOwned(u8, t.allocator, varloop, "\"num_passes\": 3", to);
        defer t.allocator.free(edited);
        // the draft head's taps name visits of a three-pass plan, so a shorter stored default drops the head
        const headless = try std.mem.replaceOwned(u8, t.allocator, edited, "\"mtp_config\"", "\"mtp_config_unused\"");
        defer t.allocator.free(headless);
        const c = try parsed(t.allocator, headless);
        try t.expectEqual(n, c.text.loop.?.passes);
        try t.expect(!c.text.loop.?.overridden());
    }
    try refused(mini, "\"is_varloop\": false", "\"is_varloop\": null", error.BadConfig, "is_varloop is not true or false");
}

test "--loops re-plans a varloop config for 1 to 5 passes and leaves the checkpoint's count the default" {
    const c = try parsed(t.allocator, varloop);
    const visits = [_]u32{ 24, 36, 48, 60, 72 };
    for ([_]u32{ 1, 2, 3, 4, 5 }, visits) |n, want| {
        const r = try config.withLoops(c, n);
        try t.expectEqual(n, r.text.loop.?.passes);
        try t.expectEqual(want, r.text.visitCount());
        try t.expectEqual(n != 3, r.text.loop.?.overridden());
        try t.expect(r.text.loop.?.varloop);
        // the draft head's taps stay the checkpoint's own: they name visits of its stored pass count
        try t.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, r.mtp.?.taps[0..r.mtp.?.taps_n]);
    }
    // an override of an override is still measured against the checkpoint's stored count
    const back = try config.withLoops(try config.withLoops(c, 5), 3);
    try t.expect(!back.text.loop.?.overridden());
    try t.expectEqual(@as(u32, 48), back.text.visitCount());
    // without --loops nothing changes
    try t.expectEqual(@as(u32, 3), c.text.loop.?.passes);
}

test "--loops is refused for a fixed-loop checkpoint, for Small and for a count outside 1 to 5" {
    const fixed = try parsed(t.allocator, mini);
    for ([_]u32{ 1, 2, 3, 4, 5 }) |n| try t.expectError(error.LoopsNeedVarloop, config.withLoops(fixed, n));
    const plain = try parsed(t.allocator, small);
    try t.expectError(error.LoopsNeedVarloop, config.withLoops(plain, 2));
    const c = try parsed(t.allocator, varloop);
    for ([_]u32{ 0, 6, 7, 48, std.math.maxInt(u32) }) |n| try t.expectError(error.BadLoops, config.withLoops(c, n));
    try t.expectEqualStrings("inkling2_loop: the model has exactly three core passes; --loops cannot override them", config.loopsRefusal(error.LoopsNeedVarloop));
    try t.expectEqualStrings("inkling2_loop: --loops takes 1 to 5 core passes for a varloop checkpoint", config.loopsRefusal(error.BadLoops));
}

const prelude = [_]u32{ 0, 1, 2, 3, 4, 5 };
const core = [_]u32{ 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
const coda = [_]u32{ 18, 19, 20, 21, 22, 23 };
const none6 = [_]?u32{ null, null, null, null, null, null };

fn twelve(comptime v: anytype, comptime T: type) [12]T {
    return @splat(v);
}

/// Physical layers visited, in order, at each pass count.
const layers_at = [5][]const u32{
    &(prelude ++ core ++ coda),
    &(prelude ++ core ++ core ++ coda),
    &(prelude ++ core ++ core ++ core ++ coda),
    &(prelude ++ core ++ core ++ core ++ core ++ coda),
    &(prelude ++ core ++ core ++ core ++ core ++ core ++ coda),
};

const zero6 = [_]u32{ 0, 0, 0, 0, 0, 0 };
/// The pass of each visit: zero outside the core, one-based inside it.
const pass_at = [5][]const u32{
    &(zero6 ++ twelve(1, u32) ++ zero6),
    &(zero6 ++ twelve(1, u32) ++ twelve(2, u32) ++ zero6),
    &(zero6 ++ twelve(1, u32) ++ twelve(2, u32) ++ twelve(3, u32) ++ zero6),
    &(zero6 ++ twelve(1, u32) ++ twelve(2, u32) ++ twelve(3, u32) ++ twelve(4, u32) ++ zero6),
    &(zero6 ++ twelve(1, u32) ++ twelve(2, u32) ++ twelve(3, u32) ++ twelve(4, u32) ++ twelve(5, u32) ++ zero6),
};

/// The visit that began the previous pass, whose two bank states feed this visit's messages.
const previous_at = [5][]const ?u32{
    &(none6 ++ twelve(@as(?u32, null), ?u32) ++ none6),
    &(none6 ++ twelve(@as(?u32, null), ?u32) ++ twelve(@as(?u32, 6), ?u32) ++ none6),
    &(none6 ++ twelve(@as(?u32, null), ?u32) ++ twelve(@as(?u32, 6), ?u32) ++ twelve(@as(?u32, 18), ?u32) ++ none6),
    &(none6 ++ twelve(@as(?u32, null), ?u32) ++ twelve(@as(?u32, 6), ?u32) ++ twelve(@as(?u32, 18), ?u32) ++ twelve(@as(?u32, 30), ?u32) ++ none6),
    &(none6 ++ twelve(@as(?u32, null), ?u32) ++ twelve(@as(?u32, 6), ?u32) ++ twelve(@as(?u32, 18), ?u32) ++ twelve(@as(?u32, 30), ?u32) ++ twelve(@as(?u32, 42), ?u32) ++ none6),
};

fn planAt(a: std.mem.Allocator, passes: u32) !struct { c: config.Config, p: plan_.Plan } {
    const c = try config.withLoops(try parsed(a, varloop), passes);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    return .{ .c = c, .p = try plan_.build(&c.text, &prec) };
}

test "the varloop visit sequence at 1 to 5 passes: the prelude once, the core once a pass, the coda once" {
    const counts = [_]u32{ 24, 36, 48, 60, 72 };
    for ([_]u32{ 1, 2, 3, 4, 5 }, 0..) |passes, k| {
        const got = try planAt(t.allocator, passes);
        const p = &got.p;
        try t.expectEqual(counts[k], p.n_visits);
        try t.expectEqual(counts[k], @as(u32, @intCast(layers_at[k].len)));
        for (p.visits[0..p.n_visits], 0..) |v, i| {
            try t.expectEqual(layers_at[k][i], v.layer);
            try t.expectEqual(pass_at[k][i], v.pass);
            try t.expectEqual(previous_at[k][i], v.previous_core_start);
            try t.expectEqual(@as(u32, @intCast(i)), v.cache_slot); // every visit owns its KV and conv slot
        }
    }
}

test "message banking edges: one bank and reset before each pass after the first, none at one pass" {
    for ([_]u32{ 1, 2, 3, 4, 5 }) |passes| {
        const got = try planAt(t.allocator, passes);
        const p = &got.p;
        var gated: u32 = 0;
        var resets: u32 = 0; // the runtime banks and resets where pass > 1 and layer == core_start
        var banks: u32 = 0; // a finished pass with a successor leaves its two bank states
        for (p.visits[0..p.n_visits], 0..) |v, i| {
            gated += @intFromBool(v.hasMessages());
            try t.expectEqual(v.pass >= 2, v.hasMessages());
            if (v.pass > 1 and v.layer == 6) {
                resets += 1;
                // the bank comes from the pass that began 12 visits earlier, at core layer 6 ...
                const from = v.previous_core_start.?;
                try t.expectEqual(@as(u32, @intCast(i)) - 12, from);
                try t.expectEqual(@as(u32, 6), p.visits[from].layer);
                try t.expectEqual(v.pass - 1, p.visits[from].pass);
                // ... and that pass's last visit (layer 17) is the visit just before this one
                try t.expectEqual(@as(u32, 17), p.visits[i - 1].layer);
                try t.expectEqual(v.pass - 1, p.visits[i - 1].pass);
            }
            if (v.pass > 0 and v.pass < passes and v.layer == 17) banks += 1;
        }
        try t.expectEqual(12 * (passes - 1), gated);
        try t.expectEqual(passes - 1, resets);
        try t.expectEqual(passes - 1, banks);
        // the coda follows the last pass with no messages, and the last core visit never banks
        const first_coda = p.visits[p.n_visits - 6];
        try t.expectEqual(@as(u32, 18), first_coda.layer);
        try t.expect(!first_coda.hasMessages());
        try t.expectEqual(passes, p.visits[p.n_visits - 7].pass);
    }
}

test "what does not move with the pass count: 24 weight layers, the block sources and the final readout" {
    const base = (try planAt(t.allocator, 3)).p;
    const globals = [_]u32{ 4, 6, 8, 10, 12 };
    const locals = [_]u32{ 20, 30, 40, 50, 60 };
    for ([_]u32{ 1, 2, 3, 4, 5 }, 0..) |passes, k| {
        const p = (try planAt(t.allocator, passes)).p;
        try t.expectEqual(@as(u32, 24), p.n);
        try t.expectEqual(@as(u32, 5), p.final_sources); // four finished blocks and the last layer's output
        try t.expectEqual(globals[k], p.visitCount(.global));
        try t.expectEqual(locals[k], p.visitCount(.local));
        for (0..24) |i| try t.expectEqual(base.layers[i], p.layers[i]);
    }
    // the block a core layer starts with is the same on every pass: layer 6 sees one, layer 12 two, layer 17 three
    try t.expectEqual(@as(u32, 1), base.layers[6].blocks_in);
    try t.expect(base.layers[6].boundary and base.layers[12].boundary and base.layers[18].boundary);
    try t.expectEqual(@as(u32, 2), base.layers[12].blocks_in);
    try t.expectEqual(@as(u32, 3), base.layers[17].blocks_in);
    try t.expectEqual(@as(u32, 3), base.layers[18].blocks_in);
}

test "the host cache layout holds one private KV and convolution slot a visit at every pass count" {
    // context 1: a sliding visit keeps 1024 keys (4,194,304 bytes of K and V), a global visit 64 (262,144).
    const want = [_]u64{
        20 * 4_194_304 + 4 * 262_144 + 24 * 79_872,
        30 * 4_194_304 + 6 * 262_144 + 36 * 79_872,
        40 * 4_194_304 + 8 * 262_144 + 48 * 79_872,
        50 * 4_194_304 + 10 * 262_144 + 60 * 79_872,
        60 * 4_194_304 + 12 * 262_144 + 72 * 79_872,
    };
    try t.expectEqual(@as(u64, 86_851_584), want[0]);
    try t.expectEqual(@as(u64, 260_554_752), want[4]);
    for ([_]u32{ 1, 2, 3, 4, 5 }, 0..) |passes, k| {
        const got = try planAt(t.allocator, passes);
        const layout = try loop.CacheLayout.init(&got.c.text, &got.p, 1);
        try t.expectEqual(got.p.n_visits, layout.n);
        try t.expectEqual(want[k], layout.bytes);
    }
}

test "the CUDA loop host keeps refusing a varloop checkpoint; Metal serves it" {
    const c = try parsed(t.allocator, varloop);
    try t.expectError(error.Inkling2VarloopMetalOnly, loop.validateLoad(&c, 1, false));
    const fixed = try parsed(t.allocator, mini);
    try loop.validateLoad(&fixed, 1, false);
}

// ---- early-loop readout plans (2DSD slice B1) ----

test "a readout plan at r keeps the prelude, the first r core passes and the coda, each on the full plan's own slot" {
    for ([_]u32{ 1, 2, 3, 4, 5 }) |passes| {
        const full = (try planAt(t.allocator, passes)).p;
        for (1..passes + 1) |rr| {
            const r: u32 = @intCast(rr);
            const got = try plan_.readout(&full, r);
            // the visits of an r-pass model: 6 + 12 r + 6
            try t.expectEqual(12 + 12 * r, got.n_visits);
            for (got.visits[0..got.n_visits], 0..) |v, i| {
                try t.expectEqual(layers_at[r - 1][i], v.layer);
                try t.expectEqual(pass_at[r - 1][i], v.pass);
                try t.expectEqual(previous_at[r - 1][i], v.previous_core_start);
                // prelude and core passes sit where the full plan put them.
                const want_slot: u32 = if (i < 6 + 12 * r) @intCast(i) else @intCast(6 + 12 * passes + (i - (6 + 12 * r)));
                try t.expectEqual(want_slot, v.cache_slot);
            }
            // nothing about the layers themselves moves
            try t.expectEqual(full.n, got.n);
            try t.expectEqual(full.final_sources, got.final_sources);
            for (0..full.n) |k| try t.expectEqual(full.layers[k], got.layers[k]);
        }
    }
}

test "the readout plan at the full pass count is the full plan, and counts outside 1..R are refused" {
    for ([_]u32{ 1, 2, 3, 4, 5 }) |passes| {
        const full = (try planAt(t.allocator, passes)).p;
        const same = try plan_.readout(&full, passes);
        try t.expectEqual(full.n_visits, same.n_visits);
        for (full.visits[0..full.n_visits], same.visits[0..same.n_visits]) |a, b| try t.expectEqual(a, b);
        try t.expectError(error.ReadoutPass, plan_.readout(&full, 0));
        try t.expectError(error.ReadoutPass, plan_.readout(&full, passes + 1));
    }
    // written out for the served default: three passes, readout after pass one
    const full = (try planAt(t.allocator, 3)).p;
    const r1 = try plan_.readout(&full, 1);
    const slots = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 42, 43, 44, 45, 46, 47 };
    for (r1.visits[0..r1.n_visits], slots) |v, s| try t.expectEqual(s, v.cache_slot);
    const r2 = try plan_.readout(&full, 2);
    try t.expectEqual(@as(u32, 36), r2.n_visits);
    try t.expectEqual(@as(u32, 29), r2.visits[29].cache_slot);
    try t.expectEqual(@as(u32, 42), r2.visits[30].cache_slot);
    try t.expectEqual(@as(?u32, 6), r2.visits[18].previous_core_start);
}

test "a plan without a loop has no readout" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const c = try parsed(arena.allocator(), small);
    const prec = try arena.allocator().alloc(plan_.Precision, c.text.layers);
    @memset(prec, .nvfp4);
    const p = try plan_.build(&c.text, prec);
    try t.expectError(error.ReadoutPass, plan_.readout(&p, 1));
}

// ---- slice-A drafter taps (2DSD slice B closeout, design contract section 11) ----

test "the slice-A taps of a plan are the inputs of layers 2, 7, 12, 17 and 22 at its last core pass" {
    // written out from the contract: target_layer_ids = [2, 31, 36, 41, 46] at three passes
    const full = (try planAt(t.allocator, 3)).p;
    const at3 = try plan_.sliceTapVisits(&full);
    try t.expectEqualSlices(u32, &.{ 2, 31, 36, 41, 46 }, &at3);
    for (at3, [_]u32{ 2, 7, 12, 17, 22 }) |vi, layer| try t.expectEqual(layer, full.visits[vi].layer);
    // a readout plan taps its own last pass, and the coda where the readout runs it: the full plan's coda slots
    const want_slots = [_][5]u32{ .{ 2, 7, 12, 17, 46 }, .{ 2, 19, 24, 29, 46 }, .{ 2, 31, 36, 41, 46 } };
    const want_visits = [_][5]u32{ .{ 2, 7, 12, 17, 22 }, .{ 2, 19, 24, 29, 34 }, .{ 2, 31, 36, 41, 46 } };
    for (1..4) |rr| {
        const r: u32 = @intCast(rr);
        const rp = try plan_.readout(&full, r);
        const got = try plan_.sliceTapVisits(&rp);
        try t.expectEqualSlices(u32, &want_visits[r - 1], &got);
        for (got, want_slots[r - 1], [_]u32{ 0, r, r, r, 0 }) |vi, slot, pass| {
            try t.expectEqual(slot, rp.visits[vi].cache_slot);
            try t.expectEqual(pass, rp.visits[vi].pass);
        }
    }
    // five passes: pass 5's core visits start at 6 + 12 * 4 = 54, the coda at 66
    const five = (try planAt(t.allocator, 5)).p;
    try t.expectEqualSlices(u32, &.{ 2, 55, 60, 65, 70 }, &(try plan_.sliceTapVisits(&five)));
}
