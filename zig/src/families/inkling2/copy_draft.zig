//! Pure-CPU O(1)-amortized ring-hash n-gram copy drafter for Inkling 2 Mini (TF_INK_COPY_DRAFT=1).
const std = @import("std");
const lanes = @import("lanes");

const Allocator = std.mem.Allocator;
const Proposer = lanes.proposer.Proposer;

pub const env_name = "TF_INK_COPY_DRAFT";
pub const default_min_match: i64 = 4;
pub const ngram_len: usize = 4;
pub const max_match_len: usize = 32;
pub const max_copy_tokens: usize = 15;
pub const window_cap: usize = 16384;
pub const hash_buckets: usize = 16384;
pub const max_probes: usize = 16;
const none_pos: u32 = std.math.maxInt(u32);

pub const Config = struct {
    min_match: usize = 4,
    elevated_match: usize = 6,
    miss_cooldown_1: u32 = 2,
    miss_cooldown_2: u32 = 8,
    miss_cooldown_max: u32 = 24,
    max_tokens: usize = max_copy_tokens,
};

/// Bounded ring-hash 4-gram suffix matcher: idempotent at a fixed (history.len, tail), zero steady-state allocs.
pub const CopyDraft = struct {
    gpa: Allocator,
    cfg: Config = .{},
    head: [hash_buckets]u32 = @splat(none_pos),
    prev: [window_cap]u32 = @splat(none_pos),
    indexed: usize = 0,
    last_tail_hash: u64 = 0,
    out_buf: [max_copy_tokens]u32 = @splat(0),
    out_len: usize = 0,
    last_match: i64 = 0,
    last_end: usize = 0,
    cooldown: u32 = 0,
    consec_misses: u32 = 0,
    effective_min: usize = 4,
    proposals: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(gpa: Allocator, cfg: Config) !*CopyDraft {
        const self = try gpa.create(CopyDraft);
        self.* = .{
            .gpa = gpa,
            .cfg = cfg,
            .effective_min = @max(ngram_len, cfg.min_match),
        };
        return self;
    }

    pub fn deinit(self: *CopyDraft) void {
        self.gpa.destroy(self);
    }

    pub fn proposer(self: *CopyDraft) Proposer {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{
        .propose = proposeFn,
        .propose_after = proposeAfterFn,
        .last_match = lastMatchFn,
        .last_end = lastEndFn,
        .observe = observeFn,
        .priced = true,
        .round = roundFn,
    };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const self: *CopyDraft = @ptrCast(@alignCast(ptr));
        return self.proposeAfter(context, &.{}, max_draft);
    }

    fn proposeAfterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, max_draft: i64) anyerror![]const u32 {
        const self: *CopyDraft = @ptrCast(@alignCast(ptr));
        return self.proposeAfter(history, tail, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const self: *CopyDraft = @ptrCast(@alignCast(ptr));
        return self.last_match;
    }

    fn lastEndFn(ptr: *anyopaque) usize {
        const self: *CopyDraft = @ptrCast(@alignCast(ptr));
        return self.last_end;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const self: *CopyDraft = @ptrCast(@alignCast(ptr));
        self.observe(proposed, accepted);
    }

    fn roundFn(ptr: *anyopaque, rows: u32, kept: u32) void {
        const self: *CopyDraft = @ptrCast(@alignCast(ptr));
        self.onRound(rows, kept);
    }

    fn resetIndex(self: *CopyDraft) void {
        @memset(&self.head, none_pos);
        @memset(&self.prev, none_pos);
        self.indexed = 0;
        self.last_tail_hash = 0;
    }

    fn hash4(a: u32, b: u32, c: u32, d: u32) usize {
        var h: u64 = (@as(u64, a) << 32) | @as(u64, b);
        h ^= ((@as(u64, c) << 32) | @as(u64, d)) *% 0x9E37_79B9_7F4A_7C15;
        h ^= h >> 30;
        h *%= 0xBF58_476D_1CE4_E5B9;
        h ^= h >> 27;
        return @intCast(h & (hash_buckets - 1));
    }

    fn bucketAt(history: []const u32, end_pos: usize) usize {
        return hash4(history[end_pos - 4], history[end_pos - 3], history[end_pos - 2], history[end_pos - 1]);
    }

    fn tailDigest(history: []const u32, end_pos: usize) u64 {
        if (end_pos < ngram_len) return 0;
        var h: u64 = (@as(u64, history[end_pos - 4]) << 32) | history[end_pos - 3];
        h ^= ((@as(u64, history[end_pos - 2]) << 32) | history[end_pos - 1]) *% 0x94D0_49BB_1331_11EB;
        return h;
    }

    fn extendIndex(self: *CopyDraft, history: []const u32) void {
        if (history.len < ngram_len) return;
        const shrunk = self.indexed > history.len;
        const drifted = self.indexed >= ngram_len and tailDigest(history, self.indexed) != self.last_tail_hash;
        if (shrunk or drifted) self.resetIndex();
        const start_min = history.len -| window_cap;
        var end_pos = @max(@max(self.indexed + 1, ngram_len), start_min + ngram_len);
        while (end_pos <= history.len) : (end_pos += 1) {
            const b = bucketAt(history, end_pos);
            const pos_u32: u32 = @intCast(end_pos - 1);
            const slot = (end_pos - 1) & (window_cap - 1);
            self.prev[slot] = self.head[b];
            self.head[b] = pos_u32;
        }
        self.indexed = history.len;
        self.last_tail_hash = tailDigest(history, history.len);
    }

    fn tokenAt(history: []const u32, tail: []const u32, idx: usize) u32 {
        return if (idx < history.len) history[idx] else tail[idx - history.len];
    }

    /// Match-length-scaled draft count: short matches stay conservative, long verbatim copies reach up to 15.
    pub fn draftCountForMatch(match_len: usize, cap: usize) usize {
        const want: usize = if (match_len >= 16) 15 else if (match_len >= 8) 11 else if (match_len >= 6) 7 else @min(match_len, 5);
        return @min(want, @min(cap, max_copy_tokens));
    }

    /// Idempotent lookup at (history.len, tail): never mutates cooldown, so multiple asks per round stay identical.
    pub fn proposeAfter(self: *CopyDraft, history: []const u32, tail: []const u32, max_draft: i64) []const u32 {
        self.out_len = 0;
        self.last_match = 0;
        self.last_end = 0;
        if (max_draft < 2 or self.cooldown > 0) return &.{};
        const total = history.len + tail.len;
        if (total < ngram_len or history.len <= ngram_len) return &.{};
        self.extendIndex(history);
        const query_bucket = hash4(
            tokenAt(history, tail, total - 4),
            tokenAt(history, tail, total - 3),
            tokenAt(history, tail, total - 2),
            tokenAt(history, tail, total - 1),
        );
        const min_valid: usize = history.len -| window_cap;
        const min_req = @max(ngram_len, self.effective_min);
        var cand = self.head[query_bucket];
        var probes: usize = 0;
        var best_len: usize = 0;
        var best_end: usize = 0;
        while (cand != none_pos and probes < max_probes) : (probes += 1) {
            const end_pos: usize = @as(usize, cand) + 1;
            if (cand < min_valid) break;
            if (end_pos < history.len and end_pos >= ngram_len) {
                var matched: usize = 0;
                const max_check = @min(max_match_len, @min(end_pos, total));
                while (matched < max_check and history[end_pos - 1 - matched] == tokenAt(history, tail, total - 1 - matched)) : (matched += 1) {}
                if (matched > best_len) {
                    best_len = matched;
                    best_end = end_pos;
                    if (matched >= max_match_len) break;
                }
            }
            const next = self.prev[@as(usize, cand) & (window_cap - 1)];
            if (next >= cand) break;
            cand = next;
        }
        self.last_match = @intCast(best_len);
        self.last_end = best_end;
        if (best_len < min_req) return &.{};
        const avail = history.len - best_end;
        if (avail < 2) return &.{};
        const cap = @min(@as(usize, @intCast(max_draft)), @min(avail, self.cfg.max_tokens));
        const take = draftCountForMatch(best_len, cap);
        if (take < 2) return &.{};
        @memcpy(self.out_buf[0..take], history[best_end..][0..take]);
        self.out_len = take;
        self.proposals += 1;
        return self.out_buf[0..take];
    }

    /// Updates cooldown and adaptive threshold after a verified copy window finishes.
    pub fn observe(self: *CopyDraft, proposed: i64, accepted: i64) void {
        if (proposed <= 0) return;
        if (accepted == 0) {
            self.misses += 1;
            self.consec_misses +|= 1;
            self.cooldown = switch (self.consec_misses) {
                1 => self.cfg.miss_cooldown_1,
                2 => self.cfg.miss_cooldown_2,
                else => self.cfg.miss_cooldown_max,
            };
            self.effective_min = @max(self.cfg.elevated_match, self.cfg.min_match);
        } else {
            self.hits += 1;
            self.consec_misses = 0;
            if (accepted >= 2) self.effective_min = @max(ngram_len, self.cfg.min_match);
        }
    }

    /// Called once per completed decode round (copy, head, or plain): ticks down cooldown deterministically.
    pub fn onRound(self: *CopyDraft, rows: u32, kept: u32) void {
        _ = rows;
        _ = kept;
        if (self.cooldown > 0) self.cooldown -= 1;
    }
};

/// LaneHost proposer factory creating one CopyDraft per request when TF_INK_COPY_DRAFT=1.
pub const Factory = struct {
    cfg: Config = .{},

    pub fn make(ctx: *anyopaque, gpa: Allocator, prompt: []const u32, eos: []const u32) anyerror!Proposer {
        _ = prompt;
        _ = eos;
        const self: *Factory = @ptrCast(@alignCast(ctx));
        const inst = try CopyDraft.init(gpa, self.cfg);
        return inst.proposer();
    }

    pub fn free(_: *anyopaque, p: Proposer) void {
        const inst: *CopyDraft = @ptrCast(@alignCast(p.ptr));
        inst.deinit();
    }
};
