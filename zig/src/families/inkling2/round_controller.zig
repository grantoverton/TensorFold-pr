//! Load-timed + online-EMA cost-model round controller for Inkling 2 Mini + DFlash2 (TF_INK_COST_CONTROLLER=1).
const std = @import("std");
const lanes = @import("lanes");

const Allocator = std.mem.Allocator;
const Stream = lanes.Stream;
const Cost = lanes.config.Cost;
const Trim = lanes.trim.Trim;
const Window = lanes.trim.Window;
const Choice = lanes.trim.Choice;
const Commit = lanes.trim.Commit;

pub const env_name = "TF_INK_COST_CONTROLLER";
pub const max_rows: usize = 64;
pub const max_depth: usize = 7;
pub const max_lanes: usize = 64;
pub const cal_bins: usize = 8;
pub const cost_buckets: usize = 4;

/// Callback supplying a stream's raw per-position draft confidences q[0..len] from DFlash2.
pub const ConfReader = struct {
    ctx: *anyopaque,
    read: *const fn (ctx: *anyopaque, stream: *Stream, out: []f32) anyerror!usize,
};

pub const Options = struct {
    max_draft: u32 = max_depth,
    budget_slack: u32 = 2,
    plain_margin: f64 = 1.01,
    cal_prior_weight: f64 = 6.0,
    cal_decay: f64 = 0.985,
    lane_ema_alpha: f64 = 0.20,
    cost_ema_alpha: f64 = 0.05,
    plain_probe_init: u32 = 8,
    plain_probe_max: u32 = 32,
};

const default_ema = [max_depth]f64{ 0.78, 0.68, 0.60, 0.54, 0.48, 0.43, 0.38 };

const LaneState = struct {
    stream: ?*Stream = null,
    last_used: u64 = 0,
    ema: [max_depth]f64 = default_ema,
    last_q: [max_depth]f32 = @splat(0.5),
    last_q_len: usize = 0,
    plain_streak: u32 = 0,
    plain_wait: u32 = 8,
    rounds: u64 = 0,
};

/// Unified verify-row trimmer and next-round budget optimizer maximizing aggregate expected tokens per ms.
pub const Controller = struct {
    gpa: Allocator,
    opts: Options,
    reader: ConfReader,
    verify_base_ms: [max_rows + 1]f64,
    bucket_scale: [cost_buckets]f64 = @splat(1.0),
    bucket_obs: [cost_buckets]u64 = @splat(0),
    draft_block_ms: f64,
    draft_row_ms: f64,
    cal_hits: [cal_bins]f64 = undefined,
    cal_n: [cal_bins]f64 = undefined,
    lanes: [max_lanes]LaneState = @splat(.{}),
    tick: u64 = 0,
    rounds_observed: u64 = 0,

    pub fn init(gpa: Allocator, verify_costs: []const Cost, draft_block_ms: f64, reader: ConfReader, opts: Options) !*Controller {
        const self = try gpa.create(Controller);
        const block_ms = if (draft_block_ms > 0.05 and std.math.isFinite(draft_block_ms)) draft_block_ms else 1.5;
        const per_row = block_ms / @as(f64, @floatFromInt(@max(1, opts.max_draft)));
        self.* = .{
            .gpa = gpa,
            .opts = opts,
            .reader = reader,
            .verify_base_ms = buildVerifyCurve(verify_costs),
            .draft_block_ms = block_ms,
            .draft_row_ms = per_row,
        };
        for (0..cal_bins) |b| {
            const center = (@as(f64, @floatFromInt(b)) + 0.5) / @as(f64, @floatFromInt(cal_bins));
            self.cal_n[b] = opts.cal_prior_weight;
            self.cal_hits[b] = opts.cal_prior_weight * center;
        }
        return self;
    }

    pub fn deinit(self: *Controller) void {
        self.gpa.destroy(self);
    }

    pub fn trim(self: *Controller) Trim {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub const vtable: Trim.VTable = .{
        .choose = chooseFn,
        .commit = commitFn,
        .budgets = budgetsFn,
        .observe_round = observeRoundFn,
        .release = releaseFn,
    };

    /// Piecewise-linear verify curve for R=1..64 from load-timed Cost samples, extrapolated by tail slope.
    pub fn buildVerifyCurve(costs: []const Cost) [max_rows + 1]f64 {
        var out: [max_rows + 1]f64 = @splat(0.0);
        var sorted: [max_rows]Cost = undefined;
        var n: usize = 0;
        for (costs) |c| {
            if (c.width == 0 or c.width > max_rows or !(c.ms > 0) or !std.math.isFinite(c.ms)) continue;
            var replaced = false;
            for (sorted[0..n]) |*s| if (s.width == c.width) {
                s.ms = @min(s.ms, c.ms);
                replaced = true;
                break;
            };
            if (!replaced and n < max_rows) {
                sorted[n] = c;
                n += 1;
            }
        }
        if (n == 0) {
            for (1..max_rows + 1) |r| out[r] = 15.0 + 0.65 * @as(f64, @floatFromInt(r - 1));
            return out;
        }
        std.mem.sort(Cost, sorted[0..n], {}, struct {
            fn less(_: void, a: Cost, b: Cost) bool {
                return a.width < b.width;
            }
        }.less);
        for (1..n) |i| {
            if (sorted[i].ms < sorted[i - 1].ms) sorted[i].ms = sorted[i - 1].ms;
        }
        const tail_slope: f64 = if (n >= 2) blk: {
            const a = sorted[n - 2];
            const b = sorted[n - 1];
            const raw = (b.ms - a.ms) / @as(f64, @floatFromInt(b.width - a.width));
            break :blk @max(0.05, raw);
        } else sorted[0].ms / @as(f64, @floatFromInt(@max(1, sorted[0].width)));
        for (1..max_rows + 1) |r| {
            if (r <= sorted[0].width) {
                out[r] = sorted[0].ms;
            } else if (r >= sorted[n - 1].width) {
                out[r] = sorted[n - 1].ms + tail_slope * @as(f64, @floatFromInt(r - sorted[n - 1].width));
            } else {
                var hi: usize = 1;
                while (hi < n and sorted[hi].width < r) : (hi += 1) {}
                const lo = sorted[hi - 1];
                const up = sorted[hi];
                const frac = @as(f64, @floatFromInt(r - lo.width)) / @as(f64, @floatFromInt(up.width - lo.width));
                out[r] = lo.ms + frac * (up.ms - lo.ms);
            }
        }
        return out;
    }

    pub fn bucketFor(rows: usize) usize {
        if (rows <= 8) return 0;
        if (rows <= 16) return 1;
        if (rows <= 32) return 2;
        return 3;
    }

    /// Predicted target verify ms at `rows`, combining the load-timed curve with bounded online bucket EMA.
    pub fn verifyMs(self: *const Controller, rows: usize) f64 {
        const clamped = std.math.clamp(rows, 1, max_rows);
        return self.verify_base_ms[clamped] * self.bucket_scale[bucketFor(clamped)];
    }

    /// Modeled DFlash2 draft pass ms for `active_lanes` blocks and `total_drafts` trimmed head/top-k rows.
    pub fn draftMs(self: *const Controller, active_lanes: usize, total_drafts: usize) f64 {
        if (active_lanes == 0 or total_drafts == 0) return 0.0;
        const passes: f64 = @floatFromInt((active_lanes + 7) / 8);
        const lanes_f: f64 = @floatFromInt(active_lanes);
        const core = self.draft_block_ms * (0.55 * passes + 0.15 * lanes_f);
        const head = self.draft_row_ms * 0.30 * @as(f64, @floatFromInt(total_drafts));
        return core + head;
    }

    fn binOf(q: f64) usize {
        const clamped = std.math.clamp(q, 0.0, 0.999999);
        return @min(cal_bins - 1, @as(usize, @intFromFloat(clamped * @as(f64, @floatFromInt(cal_bins)))));
    }

    pub fn calibrate(self: *const Controller, q: f64) f64 {
        const b = binOf(q);
        const p = self.cal_hits[b] / self.cal_n[b];
        return std.math.clamp(p, 0.01, 0.995);
    }

    fn laneOf(self: *Controller, stream: *Stream) *LaneState {
        self.tick +%= 1;
        var free_idx: ?usize = null;
        var oldest_idx: usize = 0;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (&self.lanes, 0..) |*l, i| {
            if (l.stream == stream) {
                l.last_used = self.tick;
                return l;
            }
            if (l.stream == null and free_idx == null) free_idx = i;
            if (l.last_used < oldest_tick) {
                oldest_tick = l.last_used;
                oldest_idx = i;
            }
        }
        const slot = free_idx orelse oldest_idx;
        self.lanes[slot] = .{
            .stream = stream,
            .last_used = self.tick,
            .plain_wait = self.opts.plain_probe_init,
        };
        return &self.lanes[slot];
    }

    pub fn release(self: *Controller, stream: *Stream) void {
        for (&self.lanes) |*l| if (l.stream == stream) {
            l.* = .{};
            return;
        };
    }

    /// Decision A: select verified draft count k_i for every held window maximizing aggregate expected tok/ms.
    pub fn choose(self: *Controller, windows: []const Window, alone: bool, out: []Choice) !void {
        _ = alone;
        const n = windows.len;
        if (n == 0) return;
        std.debug.assert(n <= max_lanes and out.len == n);
        var cum: [max_lanes][max_depth]f64 = undefined;
        var avail: [max_lanes]usize = @splat(0);
        var fixed_rows: usize = 0;
        var fixed_expected: f64 = 0.0;
        var any_drafted: usize = 0;
        for (windows, out, 0..) |w, *o, i| {
            const want = w.rows -| 1;
            o.* = .{ .count = want };
            if (!w.drafted or want == 0 or w.parents != null) {
                fixed_rows += w.rows;
                fixed_expected += @floatFromInt(w.rows);
                continue;
            }
            fixed_rows += 1;
            fixed_expected += 1.0;
            const cap = @min(@as(usize, want), max_depth);
            var raw: [max_depth]f32 = @splat(0.5);
            const got = try self.reader.read(self.reader.ctx, w.stream, raw[0..cap]);
            const lane = self.laneOf(w.stream);
            lane.last_q_len = cap;
            var prod: f64 = 1.0;
            for (0..cap) |j| {
                const q: f64 = if (j < got) std.math.clamp(@as(f64, raw[j]), 0.0, 1.0) else lane.ema[j];
                lane.last_q[j] = @floatCast(q);
                prod *= self.calibrate(q);
                cum[i][j] = prod;
            }
            avail[i] = cap;
            any_drafted += 1;
        }
        if (any_drafted == 0) return;
        const amort_draft = self.draftMs(any_drafted, any_drafted * 3);
        var cur: [max_lanes]usize = @splat(0);
        var best: [max_lanes]usize = @splat(0);
        var rows = fixed_rows;
        var expected = fixed_expected;
        var best_rate = expected / (self.verifyMs(rows) + amort_draft);
        while (rows < max_rows) {
            var pick: ?usize = null;
            var pick_p: f64 = 0.0;
            for (0..n) |i| {
                if (cur[i] >= avail[i]) continue;
                const p = cum[i][cur[i]];
                if (pick == null or p > pick_p) {
                    pick = i;
                    pick_p = p;
                }
            }
            const idx = pick orelse break;
            cur[idx] += 1;
            rows += 1;
            expected += pick_p;
            const rate = expected / (self.verifyMs(rows) + amort_draft);
            if (rate > best_rate) {
                best_rate = rate;
                best = cur;
            }
        }
        for (windows, out, 0..) |w, *o, i| {
            if (w.drafted and w.parents == null) o.* = .{ .count = @intCast(best[i]) };
        }
    }

    /// Updates per-lane per-depth acceptance EMA and global confidence bin calibration after verification.
    pub fn commit(self: *Controller, c: Commit) void {
        const lane = self.laneOf(c.stream);
        lane.rounds += 1;
        if (!c.drafted or c.rows <= 1) return;
        const proposed: usize = @min(@as(usize, c.rows - 1), max_depth);
        const accepted: usize = c.path.len -| 1;
        const obs_limit = @min(proposed, accepted + 1);
        for (0..obs_limit) |j| {
            const hit: f64 = if (j < accepted) 1.0 else 0.0;
            lane.ema[j] += self.opts.lane_ema_alpha * (hit - lane.ema[j]);
            if (j < lane.last_q_len) {
                const b = binOf(lane.last_q[j]);
                self.cal_hits[b] = self.opts.cal_decay * self.cal_hits[b] + hit;
                self.cal_n[b] = self.opts.cal_decay * self.cal_n[b] + 1.0;
            }
        }
        lane.last_q_len = 0;
        if (accepted > 0) {
            lane.plain_streak = 0;
            lane.plain_wait = self.opts.plain_probe_init;
        }
    }

    /// Decision B: pick next-round per-lane mode (copy=0, plain=0, or draft depth d_i) maximizing aggregate tok/ms.
    pub fn chooseBudgets(
        self: *Controller,
        streams: []const *Stream,
        copy_ahead: []const bool,
        cap_depth: u32,
        batch_rows: u32,
        out: []i64,
    ) void {
        const n = streams.len;
        if (n == 0) return;
        std.debug.assert(n <= max_lanes and copy_ahead.len == n and out.len == n);
        const dmax: usize = @min(@as(usize, cap_depth), @min(@as(usize, self.opts.max_draft), max_depth));
        const row_cap: usize = @min(@as(usize, batch_rows), max_rows);
        if (dmax == 0) {
            @memset(out, 0);
            return;
        }
        var cum: [max_lanes][max_depth]f64 = undefined;
        var eligible: [max_lanes]bool = @splat(false);
        var lane_ptrs: [max_lanes]*LaneState = undefined;
        var n_eligible: usize = 0;
        for (streams, copy_ahead, 0..) |s, is_copy, i| {
            lane_ptrs[i] = self.laneOf(s);
            if (is_copy) continue;
            eligible[i] = true;
            n_eligible += 1;
            var prod: f64 = 1.0;
            for (0..dmax) |j| {
                prod *= std.math.clamp(lane_ptrs[i].ema[j], 0.01, 0.99);
                cum[i][j] = prod;
            }
        }
        if (n_eligible == 0) {
            @memset(out, 0);
            return;
        }
        // Plain baseline: 1 row per stream, zero DFlash2 draft cost.
        const plain_rate = @as(f64, @floatFromInt(n)) / self.verifyMs(n);
        var cur: [max_lanes]usize = @splat(0);
        var best: [max_lanes]usize = @splat(0);
        var rows: usize = n;
        var expected: f64 = @floatFromInt(n);
        var active_lanes: usize = 0;
        var total_drafts: usize = 0;
        var best_rate = plain_rate * self.opts.plain_margin;
        var any_beat = false;
        while (rows < row_cap) {
            var pick: ?usize = null;
            var pick_score: f64 = -1.0;
            for (0..n) |i| {
                if (!eligible[i] or cur[i] >= dmax) continue;
                const p = cum[i][cur[i]];
                if (pick == null or p > pick_score) {
                    pick = i;
                    pick_score = p;
                }
            }
            const idx = pick orelse break;
            if (cur[idx] == 0) active_lanes += 1;
            cur[idx] += 1;
            total_drafts += 1;
            rows += 1;
            expected += pick_score;
            const round_ms = self.verifyMs(rows) + self.draftMs(active_lanes, total_drafts);
            const rate = expected / round_ms;
            if (rate > best_rate) {
                best_rate = rate;
                best = cur;
                any_beat = true;
            }
        }
        var best_rows: usize = n;
        for (0..n) |i| if (eligible[i] and any_beat) {
            best_rows += best[i];
        };
        var slack_left: usize = row_cap -| best_rows;
        for (0..n) |i| {
            if (!eligible[i]) {
                out[i] = 0;
                continue;
            }
            const lane = lane_ptrs[i];
            if (any_beat and best[i] > 0) {
                lane.plain_streak = 0;
                lane.plain_wait = self.opts.plain_probe_init;
                const add = @min(@as(usize, self.opts.budget_slack), @min(dmax - best[i], slack_left));
                slack_left -= add;
                out[i] = @intCast(best[i] + add);
            } else {
                lane.plain_streak +|= 1;
                if (lane.plain_streak >= lane.plain_wait) {
                    lane.plain_streak = 0;
                    lane.plain_wait = @min(lane.plain_wait * 2, self.opts.plain_probe_max);
                    const probe = @min(@as(usize, 2), @min(dmax, slack_left));
                    slack_left -= probe;
                    out[i] = @intCast(probe);
                } else {
                    out[i] = 0;
                }
            }
        }
    }

    /// Updates bounded online cost-curve bucket EMA from observed round durations (outlier-clamped).
    pub fn observeRound(self: *Controller, streams: u32, rows: u32, drafted_lanes: u32, round_ms: f64) void {
        _ = streams;
        if (rows == 0 or !(round_ms > 0.1) or !std.math.isFinite(round_ms)) return;
        const clamped = std.math.clamp(@as(usize, rows), 1, max_rows);
        const est_draft = if (drafted_lanes > 0) self.draftMs(drafted_lanes, drafted_lanes * 3) else 0.0;
        const verify_obs = @max(1.0, round_ms - est_draft);
        const b = bucketFor(clamped);
        const base = self.verify_base_ms[clamped];
        if (!(base > 0.1)) return;
        const pred = base * self.bucket_scale[b];
        const clean_obs = std.math.clamp(verify_obs, 0.5 * pred, 2.0 * pred);
        const target_scale = std.math.clamp(clean_obs / base, 0.65, 1.85);
        self.bucket_scale[b] += self.opts.cost_ema_alpha * (target_scale - self.bucket_scale[b]);
        self.bucket_obs[b] += 1;
        self.rounds_observed += 1;
    }

    fn chooseFn(ptr: *anyopaque, windows: []const Window, alone: bool, _: Allocator, out: []Choice) anyerror!void {
        const self: *Controller = @ptrCast(@alignCast(ptr));
        try self.choose(windows, alone, out);
    }

    fn commitFn(ptr: *anyopaque, c: Commit) anyerror!void {
        const self: *Controller = @ptrCast(@alignCast(ptr));
        self.commit(c);
    }

    fn budgetsFn(ptr: *anyopaque, streams: []const *Stream, copy_ahead: []const bool, cap_depth: u32, batch_rows: u32, out: []i64) anyerror!void {
        const self: *Controller = @ptrCast(@alignCast(ptr));
        self.chooseBudgets(streams, copy_ahead, cap_depth, batch_rows, out);
    }

    fn observeRoundFn(ptr: *anyopaque, streams: u32, rows: u32, drafted_lanes: u32, round_ms: f64) void {
        const self: *Controller = @ptrCast(@alignCast(ptr));
        self.observeRound(streams, rows, drafted_lanes, round_ms);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const self: *Controller = @ptrCast(@alignCast(ptr));
        self.release(stream);
    }
};
