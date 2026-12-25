//! TP2 EXL3 projections. The host owns the rotated input and
//! destination; the wave partials belong to one model's execution stream.
const std = @import("std");
const gpu = @import("gpu");
const Call = @import("exl3_linear.zig").Call;

const raw = @embedFile("ds41_loom");
const image: [raw.len]u8 align(8) = raw.*;
const decode = @embedFile("ds41_decode");
const companion: [decode.len]u8 align(8) = decode.*;
pub const images = [_][]align(8) const u8{ &image, &companion };
const max_n = 129280 / 2;

// Neither an unmodified TensorFold peer nor a different Loom build may join.
pub fn identity(kit: [64]u8) [64]u8 {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(&kit);
    for (images) |bytes| hash.update(bytes);
    return std.fmt.bytesToHex(hash.finalResult(), .lower);
}

// Wide Engram and vocabulary matrices use TensorFold's SK=1, WK=8 plan.
// The narrow projections share a native grouped launch and split scratch.
const waves = 8;

pub const Kernels = struct {
    head: gpu.Function,
    engram4: gpu.Function,
    engram5: gpu.Function,
    finish: gpu.Function,
    attn_w4_s8: gpu.Function,
    attn_w8_s1: gpu.Function,
    wide_k12_w8_s1: gpu.Function,
    wide_k10_w8_s1: gpu.Function,
    wide_k10_w4_s8: gpu.Function,
    greedy_local: gpu.Function,
    greedy_merge: gpu.Function,
    kv_pair: gpu.Function,
    dense_f16_mv: gpu.Function,
    dense_f16_mm: gpu.Function,
    dense_fp8_mv: gpu.Function,
    dense_fp8_mm: gpu.Function,
    work: gpu.DeviceBuffer,

    pub fn load(kit: *const gpu.Kit) !Kernels {
        const prefix = "loom.";
        const DenseF16 = @import("hip_load.zig").params.DenseF16;
        const DenseFp8 = @import("hip_load.zig").params.DenseFp8;
        return .{
            .head = try kit.function(prefix ++ "mul1_5120_k6_p8", &.{}),
            .engram4 = try kit.function(prefix ++ "mul1_3072_k4_p8", &.{}),
            .engram5 = try kit.function(prefix ++ "mul1_3072_k5_p8", &.{}),
            .finish = try kit.function(prefix ++ "finish_s1_w8_f32", &.{}),
            .attn_w4_s8 = try kit.function(prefix ++ "attn_w4_s8", &.{}),
            .attn_w8_s1 = try kit.function(prefix ++ "attn_w8_s1", &.{}),
            .wide_k12_w8_s1 = try kit.function(prefix ++ "wide_k12_w8_s1", &.{}),
            .wide_k10_w8_s1 = try kit.function(prefix ++ "wide_k10_w8_s1", &.{}),
            .wide_k10_w4_s8 = try kit.function(prefix ++ "wide_k10_w4_s8", &.{}),
            .greedy_local = try kit.function(prefix ++ "greedy_local", &.{}),
            .greedy_merge = try kit.function(prefix ++ "greedy_merge", &.{}),
            .kv_pair = try kit.function(prefix ++ "kv_pair", &.{}),
            .dense_f16_mv = (try gpu.Kernel(prefix ++ "dense_f16_mv", DenseF16).bind(kit, &.{})).f,
            .dense_f16_mm = (try gpu.Kernel(prefix ++ "dense_f16_mm", DenseF16).bind(kit, &.{})).f,
            .dense_fp8_mv = (try gpu.Kernel(prefix ++ "dense_fp8_mv", DenseFp8).bind(kit, &.{})).f,
            .dense_fp8_mm = (try gpu.Kernel(prefix ++ "dense_fp8_mm", DenseFp8).bind(kit, &.{})).f,
            .work = try gpu.DeviceBuffer.alloc(kit.d, waves * max_n * @sizeOf(f32)),
        };
    }

    pub fn unload(self: *Kernels) void {
        self.work.free();
    }

    fn launch(f: gpu.Function, stream: gpu.Stream, strips: u32, groups: u32, buffers: []const u64) !void {
        var args: gpu.Args = .{};
        args.add(strips);
        for (buffers) |ptr| args.add(ptr);
        try gpu.launch.launch(f, .{ .grid = .{ .x = groups }, .block = .{ .x = 32 } }, stream, &args);
    }

    pub fn kvPair(self: *const Kernels, stream: gpu.Stream, kv: u64, score: u64, slot: u64, raw_kv: u64, raw_score: u64, pair_kv: u64, pair_score: u64) !void {
        var args: gpu.Args = .{};
        for ([_]u64{ kv, score, slot, raw_kv, raw_score, pair_kv, pair_score }) |ptr| args.add(ptr);
        try gpu.launch.launch(self.kv_pair, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, stream, &args);
    }

    // One {fp32 score, u32 global token} per lane, per row, per rank.
    pub const candidate_words = 32 * 2;

    pub fn localBest(self: *const Kernels, stream: gpu.Stream, logits: u64, dst: u64, n: u32, rank: u32, rows: usize) !void {
        var args: gpu.Args = .{};
        args.add(logits);
        args.add(dst);
        args.add(n);
        args.add(rank * n);
        try gpu.launch.launch(self.greedy_local, .{ .grid = .{ .x = 32, .y = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
    }

    pub fn mergeBest(self: *const Kernels, stream: gpu.Stream, gathered: u64, token: u64, rows: usize) !void {
        var args: gpu.Args = .{};
        args.add(gathered);
        args.add(token);
        try gpu.launch.launch(self.greedy_merge, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 32 } }, stream, &args);
    }

    pub fn project(self: *const Kernels, stream: gpu.Stream, c: Call) !bool {
        const l = c.layer;
        if (c.rope != null or c.rot != null or c.y_dtype != .f32 or l.dense != 0 or l.dense_f16 != 0 or l.plan_n != 0) return false;
        const dot = if (l.k == 5120 and l.n == max_n and l.k2 == 12)
            self.head
        else if (l.k == 3072 and l.n == 25600 and (l.k2 == 8 or l.k2 == 10))
            if (l.k2 == 8) self.engram4 else self.engram5
        else
            return false;
        const strips = l.n / 128;
        try launch(dot, stream, strips, strips * 4 * waves, &.{ c.xh, l.words, self.work.ptr });
        try launch(self.finish, stream, strips, strips, &.{ self.work.ptr, l.svh, c.y });
        return true;
    }
};
