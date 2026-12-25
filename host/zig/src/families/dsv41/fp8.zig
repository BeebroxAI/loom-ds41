//! FP16 matrices whose values came from block-scaled FP8 (1214's Engram wkv: E4M3 bytes, one E8M0 scale a 32 x 32
//! block), packed back to that form without loss: codes [N, K] and an FP16 multiplier a block, 2^8 times the block's
//! scale, because dense_f16.hip widens a code by moving its fields into FP16's (which divides by 2^8).
const std = @import("std");

pub const side = 32;

pub fn blocks(n: usize, k: usize) usize {
    return (n / side) * (k / side);
}

/// src: FP16 [n, k], little-endian. error.NotFp8 if any value is not its block's scale times an E4M3 value.
pub fn pack(src: []const u8, n: usize, k: usize, codes: []u8, mult: []f16) !void {
    if (n % side != 0 or k % side != 0 or src.len != n * k * 2 or codes.len != n * k or mult.len != blocks(n, k)) return error.BadSize;
    for (mult, 0..) |*m, b| {
        const n0 = b / (k / side) * side;
        const k0 = b % (k / side) * side;
        var top: u16 = 0;
        for (n0..n0 + side) |i| for (k0..k0 + side) |j| {
            top = @max(top, at(src, i * k + j) & 0x7fff);
        };
        if (top >= 0x7c00) return error.NotFp8;
        // the smallest scale 2^e that brings the block's largest value within E4M3's 448 = 0.875 x 2^9
        const f = std.math.frexp(@as(f32, @as(f16, @bitCast(top))));
        const e: i32 = if (top == 0) -8 else if (f.significand <= 0.875) f.exponent - 9 else f.exponent - 8;
        if (e + 8 < -24 or e + 8 > 15) return error.NotFp8;
        m.* = std.math.ldexp(@as(f16, 1), e + 8);
        const inv = std.math.ldexp(@as(f32, 1), -e);
        for (n0..n0 + side) |i| for (k0..k0 + side) |j| {
            codes[i * k + j] = try encode(@as(f32, @as(f16, @bitCast(at(src, i * k + j)))) * inv);
        };
    }
}

fn at(src: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, src[2 * i ..][0..2], .little);
}

/// v as E4M3 (fn: no infinities), exactly.
fn encode(v: f32) !u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast(bits >> 31 << 7);
    const a = @abs(v);
    if (a < 0x1p-6) {
        const q = a * 512;
        if (q != @floor(q)) return error.NotFp8;
        return sign | @as(u8, @intFromFloat(q));
    }
    const code = ((bits & 0x7fffffff) >> 20) - ((127 - 7) << 3);
    if (bits & 0xfffff != 0 or code > 0x7e) return error.NotFp8;
    return sign | @as(u8, @intCast(code));
}

/// What dense_f16.hip reads for a code.
fn widen(code: u8, m: f16) f16 {
    const c: u16 = code;
    return @as(f16, @bitCast((c & 0x80) << 8 | (c & 0x7f) << 7)) * m;
}

test "every E4M3 value at every scale the FP16 slice can hold packs and widens to the same bits" {
    const gpa = std.testing.allocator;
    const n = 64;
    const k = 96;
    const src = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(src);
    var codes: [n * k]u8 = undefined;
    var mult: [blocks(n, k)]f16 = undefined;
    var e: i32 = -19;
    while (e <= 6) : (e += 1) {
        for (0..n * k) |i| {
            var c: u8 = @truncate(i *% 37);
            if (c & 0x7f == 0x7f) c ^= 1;
            // each block its own scale; rounded to FP16 as the pack's writer did
            const s = std.math.ldexp(@as(f16, 1), e + 8 + @as(i32, @intCast(i % k / 32)) - 1);
            std.mem.writeInt(u16, src[2 * i ..][0..2], @bitCast(widen(c, s)), .little);
        }
        try pack(src, n, k, &codes, &mult);
        for (0..n * k) |i| {
            const got: u16 = @bitCast(widen(codes[i], mult[i / k / 32 * (k / 32) + i % k / 32]));
            try std.testing.expectEqual(at(src, i), got);
        }
    }
}

test "a slice that is not FP8 is refused, not rounded" {
    var src: [32 * 32 * 2]u8 = @splat(0);
    var codes: [32 * 32]u8 = undefined;
    var mult: [1]f16 = undefined;
    try pack(&src, 32, 32, &codes, &mult); // all zero
    for ([_]f16{ 1.0625, std.math.inf(f16), std.math.nan(f16) }) |bad| {
        std.mem.writeInt(u16, src[10..12], @bitCast(bad), .little);
        try std.testing.expectError(error.NotFp8, pack(&src, 32, 32, &codes, &mult));
    }
}
