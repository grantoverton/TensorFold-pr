//! Host tests for EXL3 projection stage dispatch barrier discipline.
const std = @import("std");
const proj = @import("exl3_projection.zig");

const StageEvent = enum { dispatch, barrier };

const MockEncoder = struct {
    events: [16]StageEvent = undefined,
    len: usize = 0,
    pub fn setPipeline(_: *MockEncoder, _: anytype) void {}
    pub fn setBuffer(_: *MockEncoder, _: anytype, _: usize, _: usize) void {}
    pub fn setValue(_: *MockEncoder, _: anytype, _: usize) void {}
    pub fn dispatchGroups(self: *MockEncoder, _: anytype, _: anytype) void {
        self.events[self.len] = .dispatch;
        self.len += 1;
    }
    pub fn dispatchIndirect(self: *MockEncoder, _: anytype, _: usize, _: anytype) void {
        self.events[self.len] = .dispatch;
        self.len += 1;
    }
    pub fn barrier(self: *MockEncoder) void {
        self.events[self.len] = .barrier;
        self.len += 1;
    }
    fn slice(self: *const MockEncoder) []const StageEvent {
        return self.events[0..self.len];
    }
};

fn expectNoBackToBackBarriers(events: []const StageEvent) !void {
    for (1..events.len) |i| {
        try std.testing.expect(!(events[i - 1] == .barrier and events[i] == .barrier));
    }
}

test "EXL3 stages never emit back-to-back barriers across units and indexed modes" {
    const pipes: proj.Pipelines = .{
        .rotate_in = undefined,
        .matmul = undefined,
        .rotate_out = undefined,
        .prefill = null,
        .route32 = null,
        .lut = undefined,
    };
    const v: proj.View = .{ .buffer = undefined, .offset = 0 };
    const a: proj.Args = .{
        .k = 2304,
        .n = 1152,
        .rows = 8,
        .halves = 6,
        .codebook = 2,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 8,
        .indexed = 1,
        .experts = 128,
        .x_stride = 2304,
        .y_stride = 1152,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    const r: proj.Rows = .{ .count = 8, .x_stride = 2304, .y_stride = 1152 };

    const Case = struct {
        middle: proj.Middle,
        want: []const StageEvent,
    };
    const ul: proj.UnitsLaunch = .{
        .pipeline = undefined,
        .counts = v,
        .members = v,
        .meta = undefined,
        .arg_word = 0,
        .cap = 512,
        .experts = 128,
    };

    const u_fused_rot = blk: {
        var u = ul;
        u.rotate_in = true;
        u.rotate_out = false;
        u.barriers = true;
        break :blk u;
    };
    const u_fused_hoist = blk: {
        var u = ul;
        u.rotate_in = false;
        u.rotate_out = false;
        u.barriers = true;
        break :blk u;
    };
    const u_par_gate = blk: {
        var u = ul;
        u.rotate_in = false;
        u.rotate_out = false;
        u.barriers = false;
        break :blk u;
    };
    const u_full = blk: {
        var u = ul;
        u.rotate_in = true;
        u.rotate_out = true;
        u.barriers = true;
        break :blk u;
    };
    const u_rot_no_trail = blk: {
        var u = ul;
        u.rotate_in = false;
        u.rotate_out = true;
        u.barriers = false;
        break :blk u;
    };

    const cases = [_]Case{
        .{ .middle = .{ .indexed = true }, .want = &.{ .dispatch, .barrier, .dispatch, .barrier, .dispatch, .barrier } },
        .{ .middle = .{ .units = u_full }, .want = &.{ .dispatch, .barrier, .dispatch, .barrier, .dispatch, .barrier } },
        .{ .middle = .{ .units = u_fused_rot }, .want = &.{ .dispatch, .barrier, .dispatch, .barrier } },
        .{ .middle = .{ .units = u_fused_hoist }, .want = &.{ .dispatch, .barrier } },
        .{ .middle = .{ .units = u_par_gate }, .want = &.{.dispatch} },
        .{ .middle = .{ .units = u_rot_no_trail }, .want = &.{ .dispatch, .barrier, .dispatch } },
    };

    for (cases) |c| {
        var enc: MockEncoder = .{};
        proj.stagesOn(&pipes, &enc, a, v, v, v, v, v, v, v, v, r, c.middle);
        try std.testing.expectEqualSlices(StageEvent, c.want, enc.slice());
        try expectNoBackToBackBarriers(enc.slice());
    }
}
