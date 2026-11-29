//! Inkling 2 Mini Metal EXL3 image tower loader with load-time Block-FP8 to BF16 vision linear dequantization.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const st = @import("core").safetensors;
const bf16_round = @import("bf16_round");
const config = @import("../config.zig");
const fp8d = @import("../fp8_dense.zig");
const up = @import("../metal/vision.zig");

pub const Prepared = up.Prepared;
pub const prepare = up.prepare;
pub const problem = up.problem;
pub const Options = up.Options;

/// Wraps upstream Metal vision tower with optional load-time dequantized BF16 buffers for Block-FP8 EXL3 packs.
pub const Tower = struct {
    gpa: std.mem.Allocator,
    inner: *up.Tower,
    checkpoint: ck.Checkpoint,
    dequant: std.ArrayList(mtl.Buffer) = .empty,
    follow: ?mtl.ResidencySet.Follow = null,

    /// Loads model.visual.* from index/dense/model shards, dequantizing Block-FP8 linears to BF16 when present.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, device: mtl.Device, queue: mtl.Queue, cfg: *const config.Config, opts: Options) !*Tower {
        var checkpoint = ck.Checkpoint.init(gpa);
        errdefer checkpoint.deinit();
        try readShards(&checkpoint, io, dir, device);
        var dequant: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (dequant.items) |b| b.deinit();
            dequant.deinit(gpa);
        }
        try dequantizeFp8Linears(gpa, device, &checkpoint, &dequant);
        const inner = try up.Tower.loadFromCheckpoint(gpa, device, queue, cfg, opts, &checkpoint);
        errdefer inner.deinit();
        const t = try gpa.create(Tower);
        t.* = .{ .gpa = gpa, .inner = inner, .checkpoint = checkpoint, .dequant = dequant };
        return t;
    }

    pub fn deinit(t: *Tower) void {
        t.setResident(null);
        t.inner.deinit();
        for (t.dequant.items) |b| b.deinit();
        t.dequant.deinit(t.gpa);
        t.checkpoint.deinit();
        t.gpa.destroy(t);
    }

    /// Total device bytes held by scratch, vision shards and any dequantized BF16 vision linear buffers.
    pub fn bytes(t: *const Tower) u64 {
        var total: u64 = t.inner.bytes();
        for (t.checkpoint.shards.items) |s| total += s.buffer.length();
        for (t.dequant.items) |b| total += b.length();
        return total;
    }

    /// Registers or removes the tower's scratch, shard and dequantized weight buffers from a residency set.
    pub fn setResident(t: *Tower, hook: ?mtl.ResidencySet.Follow) void {
        if (t.follow) |f| {
            for (t.checkpoint.shards.items) |s| f.leave(f.ctx, s.buffer);
            for (t.dequant.items) |b| f.leave(f.ctx, b);
        }
        t.inner.setResident(hook);
        t.follow = hook;
        if (hook) |f| {
            for (t.checkpoint.shards.items) |s| f.join(f.ctx, s.buffer);
            for (t.dequant.items) |b| f.join(f.ctx, b);
        }
    }

    /// Encodes one prepared image grid [gh * gw, token_width] into a new BF16 buffer [gh * gw, text_hidden].
    pub fn encodeInput(t: *Tower, pixels: []const f32, gh: u32, gw: u32) !mtl.Buffer {
        return t.inner.encodeInput(pixels, gh, gw);
    }
};

/// Reads shards containing model.visual.* via model.safetensors.index.json, dense-*.safetensors, or model.safetensors.
fn readShards(checkpoint: *ck.Checkpoint, io: std.Io, dir: []const u8, device: mtl.Device) !void {
    const gpa = checkpoint.allocator;
    const index_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
    defer gpa.free(index_path);
    const index = std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(256 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (index) |b| gpa.free(b);
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);
    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |n| gpa.free(n);
        owned_names.deinit(gpa);
    }
    var doc: ?std.json.Parsed(std.json.Value) = null;
    defer if (doc) |d| d.deinit();
    if (index) |json| {
        doc = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        const map = doc.?.value.object.get("weight_map") orelse return error.BadCheckpointIndex;
        if (map != .object) return error.BadCheckpointIndex;
        var it = map.object.iterator();
        while (it.next()) |e| {
            if (!std.mem.startsWith(u8, e.key_ptr.*, "model.visual.") or e.value_ptr.* != .string) continue;
            const name = e.value_ptr.string;
            const seen = for (files.items) |f| {
                if (std.mem.eql(u8, f, name)) break true;
            } else false;
            if (!seen) try files.append(gpa, name);
        }
    } else {
        try collectDenseShards(gpa, io, dir, &owned_names, &files);
        if (files.items.len == 0) try files.append(gpa, "model.safetensors");
    }
    if (files.items.len == 0) return error.NoVisionTensors;
    var loaded: usize = 0;
    for (files.items) |name| {
        const joined = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(joined);
        const path = try gpa.dupeSentinel(u8, joined, 0);
        defer gpa.free(path);
        const before = checkpoint.tensors.count();
        try checkpoint.addFileSelected(device, path, "", "model.visual.");
        if (checkpoint.tensors.count() > before) loaded += 1;
    }
    if (loaded == 0) return error.NoVisionTensors;
}

/// Scans `dir` for sorted dense-*.safetensors shards when no safetensors index file is present.
fn collectDenseShards(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, owned: *std.ArrayList([]u8), out: *std.ArrayList([]const u8)) !void {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return;
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, entry.name, "dense-") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const copy = try gpa.dupe(u8, entry.name);
        try owned.append(gpa, copy);
        try out.append(gpa, copy);
    }
    const Ctx = struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    };
    std.mem.sort([]const u8, out.items, {}, Ctx.less);
}

/// Dequantizes one 2D Block-FP8 matrix into caller-provided BF16 storage using validated 128x128 or 1x128 scales.
pub fn dequantBlockFp8Matrix(src_fp8: []const u8, n: usize, k: usize, scale_dtype: st.DType, scale_shape: []const usize, scale_bytes: []const u8, dst_bf16: []u16) !void {
    if (src_fp8.len != n * k or dst_bf16.len != n * k) return error.UnexpectedVisionTensor;
    const scale = fp8d.validateScaleMeta(scale_dtype, scale_shape, scale_bytes.len, n, k) catch return error.UnexpectedVisionTensor;
    fp8d.decodeStripBf16(src_fp8, 0, n, k, scale_dtype, scale_bytes, scale, dst_bf16);
}

/// Converts every F8_E4M3 2D vision weight in `checkpoint` to a Metal BF16 buffer using its paired *_scale_inv tensor.
fn dequantizeFp8Linears(gpa: std.mem.Allocator, device: mtl.Device, checkpoint: *ck.Checkpoint, out_bufs: *std.ArrayList(mtl.Buffer)) !void {
    var converted: usize = 0;
    var total_bytes: usize = 0;
    var scale_name_buf: [256]u8 = undefined;
    var it = checkpoint.tensors.iterator();
    while (it.next()) |entry| {
        const x = entry.value_ptr.*;
        if (x.dtype != .f8_e4m3) continue;
        if (x.rank != 2) return error.UnexpectedVisionTensor;
        const n = x.shape[0];
        const k = x.shape[1];
        if (n == 0 or k == 0 or x.bytes != n * k) return error.UnexpectedVisionTensor;
        const scale_name = try std.fmt.bufPrint(&scale_name_buf, "{s}_scale_inv", .{entry.key_ptr.*});
        const sc = checkpoint.get(scale_name) catch return error.UnexpectedVisionTensor;
        const dst_bytes = n * k * 2;
        const dst_buf = try device.buffer(dst_bytes, mtl.ResourceOptions.shared);
        errdefer dst_buf.deinit();
        try dequantBlockFp8Matrix(x.host(u8), n, k, sc.dtype, sc.shape[0..sc.rank], sc.host(u8), dst_buf.slice(u16, n * k));
        try out_bufs.append(gpa, dst_buf);
        entry.value_ptr.* = .{ .buffer = dst_buf, .offset = 0, .bytes = dst_bytes, .dtype = .bf16, .shape = x.shape, .rank = x.rank };
        converted += 1;
        total_bytes += dst_bytes;
    }
    if (converted > 0) {
        std.log.info("inkling2_exl3 vision: dequantized {d} Block-FP8 vision linears to BF16 ({d:.1} MiB)", .{ converted, @as(f64, @floatFromInt(total_bytes)) / (1 << 20) });
    }
}

test "exl3 vision: Block-FP8 128x128 dequantization matches exact e4m3 * scale_inv across block tiles" {
    const n: usize = 256;
    const k: usize = 256;
    var src: [n * k]u8 = @splat(0);
    // OCP E4M3 codes: 0x38 = +1.0, 0x40 = +2.0, 0xbc = -1.5, 0x00 = 0.0
    src[0] = 0x38;
    src[128] = 0x40;
    src[128 * k + 0] = 0xbc;
    src[128 * k + 128] = 0x40;
    const scales = [_]f32{ 0.5, 1.25, 2.0, 0.25 };
    var dst: [n * k]u16 = undefined;
    try dequantBlockFp8Matrix(&src, n, k, .f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&scales), &dst);
    try std.testing.expectEqual(bf16_round.bits(0.5), dst[0]);
    try std.testing.expectEqual(bf16_round.bits(2.5), dst[128]);
    try std.testing.expectEqual(bf16_round.bits(-3.0), dst[128 * k + 0]);
    try std.testing.expectEqual(bf16_round.bits(0.5), dst[128 * k + 128]);
    try std.testing.expectEqual(@as(u16, 0), dst[1]);
}

test "exl3 vision: dequantBlockFp8Matrix refuses mismatched scale shapes" {
    var src: [128 * 128]u8 = @splat(0x38);
    var dst: [128 * 128]u16 = undefined;
    const bad_scales = [_]f32{ 1.0, 1.0 };
    try std.testing.expectError(error.UnexpectedVisionTensor, dequantBlockFp8Matrix(&src, 128, 128, .f32, &.{ 1, 2 }, std.mem.sliceAsBytes(&bad_scales), &dst));
}
