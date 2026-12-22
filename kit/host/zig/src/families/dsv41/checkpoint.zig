//! The checkpoint's tensors as the split takes them, by the loader's keys (plan.zig): whole, by input rows or by
//! output columns, in the dtypes the Python loader keeps, so each entry's bytes equal the lane's rank cache entry.
//! A dense projection (part "dense": the `.weight` tensor, bf16 or fp16 [N, K]) is sliced the same way: its input rows are the
//! weight's columns, its output columns the weight's rows.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const DType = @import("rank_cache.zig").DType;
const plan = @import("plan.zig");
const Config = @import("config.zig").Config;

/// One planned entry's layout once read.
pub const Slice = struct {
    dtype: DType,
    rank: u8,
    shape: [st.max_rank]usize,
    bytes: usize,
};

/// Every shard of a checkpoint folder, mapped read-only, with its tensors by name.
pub const Shards = struct {
    gpa: std.mem.Allocator,
    files: []st.File,
    names: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Shards {
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var paths: std.ArrayList([]const u8) = .empty;
        defer {
            for (paths.items) |p| gpa.free(p);
            paths.deinit(gpa);
        }
        var it = d.iterate();
        while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".safetensors")) {
            try paths.append(gpa, try std.fs.path.join(gpa, &.{ dir, e.name }));
        };
        std.mem.sort([]const u8, paths.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        var sh: Shards = .{ .gpa = gpa, .files = try gpa.alloc(st.File, paths.items.len) };
        var n: usize = 0;
        errdefer {
            for (sh.files[0..n]) |*f| f.close(io);
            gpa.free(sh.files);
            sh.names.deinit(gpa);
        }
        for (paths.items) |p| {
            sh.files[n] = try st.File.open(gpa, io, p);
            n += 1;
            var names = sh.files[n - 1].names.iterator();
            while (names.next()) |kv| {
                const slot = try sh.names.getOrPut(gpa, kv.key_ptr.*);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = @intCast(n - 1);
            }
        }
        return sh;
    }

    pub fn close(sh: *Shards, io: std.Io) void {
        for (sh.files) |*f| f.close(io);
        sh.gpa.free(sh.files);
        sh.names.deinit(sh.gpa);
        sh.* = undefined;
    }

    pub fn get(sh: *const Shards, name: []const u8) ?st.Tensor {
        const i = sh.names.get(name) orelse return null;
        return sh.files[i].get(name);
    }

    fn require(sh: *const Shards, name: []const u8, dtype: st.DType, shape: []const usize) !st.Tensor {
        const t = sh.get(name) orelse {
            std.log.err("missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (!t.is(dtype, shape)) {
            std.log.err("{s}: expected {t} {any}, got {t} {any}", .{ name, dtype, shape, t.dtype, t.shape[0..t.rank] });
            return error.UnexpectedTensor;
        }
        return t;
    }
};

/// No APE term is applied by the compressor. Accept either sign of zero, never subnormals, infinities or NaNs.
fn checkApe(bytes: []const u8) !void {
    for (0..bytes.len / 4) |i| {
        if (std.mem.readInt(u32, bytes[4 * i ..][0..4], .little) & 0x7fff_ffff != 0) return error.NonzeroCompressorApe;
    }
}

/// Check the complete source, not a rank's subset of wo_a or a --no-dspark plan.
/// The application also authenticates the pinned shards; geometry alone is not checkpoint identity.
pub fn validate1214(sh: *const Shards, c: Config) !void {
    if (sh.names.count() != 192457) return error.UnexpectedTensorCount;
    var counts: [13]usize = @splat(0);
    for (sh.files) |*file| {
        var it = file.names.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (!std.mem.endsWith(u8, name, ".trellis")) continue;
            const t = kv.value_ptr;
            if (t.dtype != .i16 or t.rank != 3 or t.shape[2] % 8 != 0) return error.UnexpectedTensor;
            const k2 = t.shape[2] / 8;
            const expected: usize = if (std.mem.startsWith(u8, name, "mtp.")) 8 else if (std.mem.eql(u8, name, "head.trellis") or
                std.mem.endsWith(u8, name, ".attn.indexer.wq_b.trellis")) 12 else if (std.mem.indexOf(u8, name, ".ffn.experts.") != null) blk: {
                var parts = std.mem.splitScalar(u8, name, '.');
                _ = parts.next();
                const i = try std.fmt.parseInt(usize, parts.next().?, 10);
                break :blk if (i >= 18 and i <= 25) 5 else 6;
            } else 10;
            if (k2 != expected) {
                std.log.err("{s}: expected K2={d}, got {d}", .{ name, expected, k2 });
                return error.UnexpectedK2;
            }
            counts[k2] += 1;
        }
    }
    if (counts[5] != 9216 or counts[6] != 36864 or counts[8] != 1198 or counts[10] != 600 or counts[12] != 9)
        return error.UnexpectedK2Inventory;

    var buf: [128]u8 = undefined;
    for (c.kv_sources.slice()) |i| {
        const ape = try sh.require(try std.fmt.bufPrint(&buf, "layers.{d}.attn.compressor.ape", .{i}), .f32, &.{ c.ratios[i], c.head_dim });
        checkApe(ape.bytes) catch |err| {
            std.log.err("layers.{d}.attn.compressor.ape is not zero", .{i});
            return err;
        };
        _ = try sh.require(try std.fmt.bufPrint(&buf, "layers.{d}.attn.compressor.wkv.weight", .{i}), .f16, &.{ c.head_dim, c.hidden });
        if (c.ratios[i] > 1) {
            _ = try sh.require(try std.fmt.bufPrint(&buf, "layers.{d}.attn.compressor.wgate.weight", .{i}), .f16, &.{ c.head_dim, c.hidden });
        }
        _ = try sh.require(try std.fmt.bufPrint(&buf, "layers.{d}.attn.indexer.wk.weight", .{i}), .f16, &.{ c.index_head_dim, c.head_dim });
    }
    const inputs = (c.engram_ngram - 1) * c.engram_heads * c.engram_head_dim;
    for (c.engram_layers.slice()) |i| {
        _ = try sh.require(try std.fmt.bufPrint(&buf, "layers.{d}.engram.wkv.weight", .{i}), .f16, &.{ (c.hc + 1) * c.hidden, inputs });
        for ([_]u8{ 'q', 'k' }) |part| {
            _ = try sh.require(try std.fmt.bufPrint(&buf, "layers.{d}.engram.{c}_weight", .{ i, part }), .bf16, &.{ c.hc, c.hidden });
        }
    }
    // Text routing still needs every MTP bias, not the image-only bias_vl absent from this pack.
    for (0..c.draft_layers) |j| {
        _ = try sh.require(try std.fmt.bufPrint(&buf, "mtp.{d}.ffn.gate.bias", .{j}), .f16, &.{c.draft_experts});
    }
    const last = c.draft_layers - 1;
    for (c.markovNames(), [_]st.DType{ .bf16, .f16 }) |name, dtype| {
        _ = try sh.require(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.{s}.weight", .{ last, name }), dtype, &.{ c.vocab, c.markov_rank });
    }
    _ = try sh.require(try std.fmt.bufPrint(&buf, "mtp.{d}.confidence_head.proj.weight", .{last}), .f16, &.{ 1, c.hidden + c.markov_rank });
}

/// The blocks whose wo_b and shared expert's w2 the shards hold dense (`.weight` in place of `.trellis`; plan.Dense),
/// the target layers' and, with `dspark`, the DSpark stages'.
pub fn denseOf(sh: *const Shards, c: Config, dspark: bool) !plan.Dense {
    if (c.pack == .flash_1214) {
        try validate1214(sh, c);
        return .{};
    }
    var dn: plan.Dense = .{};
    const blocks = c.layers + if (dspark and c.dspark_block > 0) c.draft_layers else 0;
    if (blocks > 64) return error.TooManyBlocks;
    for (0..blocks) |i| {
        var pb: [32]u8 = undefined;
        const p = if (i < c.layers) try std.fmt.bufPrint(&pb, "layers.{d}", .{i}) else try std.fmt.bufPrint(&pb, "mtp.{d}", .{i - c.layers});
        var nb: [96]u8 = undefined;
        const bit = @as(u64, 1) << @intCast(i);
        if (sh.get(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b.weight", .{p})) != null) dn.wo_b |= bit;
        if (sh.get(try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts.w2.weight", .{p})) != null) dn.shared_w2 |= bit;
    }
    return dn;
}

/// A loader key split into its fields: "name|dtype" (plain) or "prefix|cols|rows|part" (an EXL3 part).
const Key = struct {
    name: []const u8,
    dtype: ?DType = null,
    exl3: bool = false,
    cols: ?[2]usize = null,
    rows: ?[2]usize = null,
    part: []const u8 = "",

    fn parse(key: []const u8) !Key {
        var f: [4][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, key, '|');
        while (it.next()) |x| : (n += 1) {
            if (n == 4) return error.BadKey;
            f[n] = x;
        }
        if (n == 2) {
            const d: ?DType = if (std.mem.eql(u8, f[1], "None")) null else if (std.mem.eql(u8, f[1], "torch.float32")) .f32 else if (std.mem.eql(u8, f[1], "torch.float16")) .f16 else return error.BadKey;
            return .{ .name = f[0], .dtype = d };
        }
        if (n != 4) return error.BadKey;
        return .{ .name = f[0], .exl3 = true, .cols = try range(f[1]), .rows = try range(f[2]), .part = f[3] };
    }

    /// "None" or Python's "(a, b)".
    fn range(text: []const u8) !?[2]usize {
        if (std.mem.eql(u8, text, "None")) return null;
        if (text.len < 5 or text[0] != '(' or text[text.len - 1] != ')') return error.BadKey;
        var it = std.mem.splitSequence(u8, text[1 .. text.len - 1], ", ");
        const a = try std.fmt.parseInt(usize, it.next() orelse return error.BadKey, 10);
        const b = try std.fmt.parseInt(usize, it.next() orelse return error.BadKey, 10);
        if (it.next() != null or b < a) return error.BadKey;
        return .{ a, b };
    }
};

fn dtypeOf(d: st.DType) !DType {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .u8 => .u8,
        else => error.UnsupportedDType,
    };
}

const Source = struct { t: st.Tensor, name: []const u8 };

fn source(sh: *const Shards, k: Key, buf: []u8) !Source {
    const name = if (!k.exl3) k.name else blk: {
        const tail = if (std.mem.eql(u8, k.part, "tr")) "trellis" else if (std.mem.eql(u8, k.part, "suh")) "suh" else if (std.mem.eql(u8, k.part, "svh")) "svh" else if (std.mem.eql(u8, k.part, "dense")) "weight" else return error.BadKey;
        break :blk try std.fmt.bufPrint(buf, "{s}.{s}", .{ k.name, tail });
    };
    return .{ .t = sh.get(name) orelse return error.MissingTensor, .name = name };
}

/// The layout `key` reads into.
pub fn describe(sh: *const Shards, key: []const u8) !Slice {
    const k = try Key.parse(key);
    var buf: [256]u8 = undefined;
    const s = try source(sh, k, &buf);
    var out: Slice = .{ .dtype = try dtypeOf(s.t.dtype), .rank = s.t.rank, .shape = s.t.shape, .bytes = 0 };
    if (k.dtype) |d| {
        if (d != out.dtype and !(d == .f32 and (out.dtype == .f16 or out.dtype == .bf16))) return error.UnsupportedConversion;
        out.dtype = d;
    }
    if (k.exl3) {
        if (std.mem.eql(u8, k.part, "dense")) {
            // [N, K]: output columns are the weight's rows, input rows its columns
            if (s.t.rank != 2) return error.UnexpectedTensor;
            if (k.cols) |c| if (c[1] > s.t.dim(0)) return error.BadSlice;
            if (k.rows) |r| if (r[1] > s.t.dim(1)) return error.BadSlice;
            if (k.cols) |c| out.shape[0] = c[1] - c[0];
            if (k.rows) |r| out.shape[1] = r[1] - r[0];
        } else if (std.mem.eql(u8, k.part, "tr")) {
            if (s.t.rank != 3) return error.UnexpectedTensor;
            if (k.rows) |r| if (r[1] / 16 > s.t.dim(0)) return error.BadSlice;
            if (k.cols) |c| if (c[1] / 16 > s.t.dim(1)) return error.BadSlice;
            if (k.rows) |r| out.shape[0] = (r[1] - r[0]) / 16;
            if (k.cols) |c| out.shape[1] = (c[1] - c[0]) / 16;
        } else if (std.mem.eql(u8, k.part, "suh")) {
            if (s.t.rank != 1) return error.UnexpectedTensor;
            if (k.rows) |r| {
                if (r[1] > s.t.dim(0)) return error.BadSlice;
                out.shape[0] = r[1] - r[0];
            }
        } else {
            if (s.t.rank != 1) return error.UnexpectedTensor;
            if (k.cols) |c| {
                if (c[1] > s.t.dim(0)) return error.BadSlice;
                out.shape[0] = c[1] - c[0];
            }
        }
    }
    var n: usize = out.dtype.size();
    for (out.shape[0..out.rank]) |d| n *= d;
    out.bytes = n;
    return out;
}

/// Where `key`'s source tensor lies in its shard (a reader that takes the whole tensor in one read, then readFrom).
pub const Span = struct { file: *const st.File, offset: usize, len: usize };

pub fn span(sh: *const Shards, key: []const u8) !Span {
    const k = try Key.parse(key);
    var buf: [256]u8 = undefined;
    const s = try source(sh, k, &buf);
    const f = &sh.files[sh.names.get(s.name).?];
    return .{ .file = f, .offset = @intFromPtr(s.t.bytes.ptr) - @intFromPtr(f.map.memory.ptr), .len = s.t.bytes.len };
}

/// `key`'s bytes into `out` (describe(key).bytes long).
pub fn read(sh: *const Shards, key: []const u8, out: []u8) !void {
    return readFrom(sh, key, null, out);
}

/// read, the source tensor's bytes taken from `bytes` (its span, read by the caller) instead of the mapped shard: a
/// column slice touches every row of its tensor, which through the map is a disk read a row.
pub fn readFrom(sh: *const Shards, key: []const u8, bytes: ?[]const u8, out: []u8) !void {
    const k = try Key.parse(key);
    var buf: [256]u8 = undefined;
    const s = try source(sh, k, &buf);
    var t = s.t;
    if (bytes) |b| {
        if (b.len != t.bytes.len) return error.BadSize;
        t.bytes = b;
    }
    const want = try describe(sh, key);
    if (out.len != want.bytes) return error.BadSize;
    if (!k.exl3) {
        const from = try dtypeOf(t.dtype);
        if (k.dtype == null or k.dtype.? == from) return @memcpy(out, t.bytes);
        if (from == .f16 and k.dtype.? == .f32) return widenHalf(t.bytes, out);
        if (from == .bf16 and k.dtype.? == .f32) return widenBfloat(t.bytes, out);
        return error.UnsupportedConversion;
    }
    const es = (try dtypeOf(t.dtype)).size();
    if (std.mem.eql(u8, k.part, "dense")) {
        // weight [N, K]: rows n of the output columns, each its input rows' span
        const kk = t.dim(1);
        const n0 = if (k.cols) |c| c[0] else 0;
        const k0 = if (k.rows) |r| r[0] else 0;
        const w = want.shape[1] * es;
        if (w == kk * es) return @memcpy(out, t.bytes[n0 * w ..][0..out.len]);
        for (0..want.shape[0]) |i| @memcpy(out[i * w ..][0..w], t.bytes[((n0 + i) * kk + k0) * es ..][0..w]);
        return;
    }
    if (std.mem.eql(u8, k.part, "tr")) {
        const row = t.dim(1) * t.dim(2) * es; // one K tile row: every N tile's words
        const k0 = if (k.rows) |r| r[0] / 16 else 0;
        if (k.cols) |c| { // output columns, of the given input rows when both are set (the 2D split's wo_b, down, Engram)
            const tile = t.dim(2) * es;
            const lo = c[0] / 16 * tile;
            const w = (c[1] - c[0]) / 16 * tile;
            const kt = if (k.rows) |r| (r[1] - r[0]) / 16 else t.dim(0);
            for (0..kt) |i| @memcpy(out[i * w ..][0..w], t.bytes[(k0 + i) * row + lo ..][0..w]);
            return;
        }
        if (k.rows != null) return @memcpy(out, t.bytes[k0 * row ..][0..out.len]);
        return @memcpy(out, t.bytes);
    }
    const sel: ?[2]usize = if (std.mem.eql(u8, k.part, "suh")) k.rows else k.cols;
    if (sel) |r| return @memcpy(out, t.bytes[r[0] * es ..][0..out.len]);
    @memcpy(out, t.bytes);
}

/// f16 -> f32, exact (the loader's .to(torch.float32) of an f16 tensor).
fn widenHalf(src: []const u8, out: []u8) void {
    const n = src.len / 2;
    for (0..n) |i| {
        const h: f16 = @bitCast(std.mem.readInt(u16, src[2 * i ..][0..2], .little));
        std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(@as(f32, h)), .little);
    }
}

/// Engram Q/K: BF16 is the high 16 bits of F32. Do not round through FP16 before the F32 product.
fn widenBfloat(src: []const u8, out: []u8) void {
    for (0..src.len / 2) |i| {
        const bits: u32 = std.mem.readInt(u16, src[2 * i ..][0..2], .little);
        std.mem.writeInt(u32, out[4 * i ..][0..4], bits << 16, .little);
    }
}

test "compressor APE accepts only zero, including signed zero" {
    try checkApe(&.{ 0, 0, 0, 0, 0, 0, 0, 128 });
    try std.testing.expectError(error.NonzeroCompressorApe, checkApe(&.{ 0, 0, 0, 0, 1, 0, 0, 0 }));
    try std.testing.expectError(error.NonzeroCompressorApe, checkApe(&.{ 0, 0, 192, 127 }));
}

test "loader keys parse as Python prints them" {
    const p = try Key.parse("layers.3.ffn.experts.17.w2|None|(1152, 2304)|tr");
    try std.testing.expect(p.exl3 and p.cols == null and p.rows.?[0] == 1152 and p.rows.?[1] == 2304);
    const q = try Key.parse("layers.0.ffn.gate.bias|torch.float32");
    try std.testing.expect(!q.exl3 and q.dtype.? == .f32);
    try std.testing.expectError(error.BadKey, Key.parse("a|b|c"));
    try std.testing.expectError(error.BadKey, Key.parse("a|(2, 1)|None|tr"));
}

test "column, row and whole slices of a toy trellis and its scales" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // a trellis [2, 4, 2] i16 (K 32, N 64, two words a tile), its suh [32] f16 and svh [64] f16, a bias in f16
    var body: [16 * 2 + 32 * 2 + 64 * 2 + 4 * 2]u8 = undefined;
    for (&body, 0..) |*x, i| x.* = @truncate(i);
    const json = "{\"w.trellis\":{\"dtype\":\"I16\",\"shape\":[2,4,2],\"data_offsets\":[0,32]}," ++
        "\"w.suh\":{\"dtype\":\"F16\",\"shape\":[32],\"data_offsets\":[32,96]}," ++
        "\"w.svh\":{\"dtype\":\"F16\",\"shape\":[64],\"data_offsets\":[96,224]}," ++
        "\"g.bias\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[224,232]}}";
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    try file.appendSlice(a, &body);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var sh = try Shards.open(a, io, dir);
    defer sh.close(io);
    // output columns 32..64 of the trellis: tiles 2 and 3 of each K row (bytes 8..16 and 24..32)
    var cols: [16]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 16), (try describe(&sh, "w|(32, 64)|None|tr")).bytes);
    try read(&sh, "w|(32, 64)|None|tr", &cols);
    var expect: [16]u8 = undefined;
    @memcpy(expect[0..8], body[8..16]);
    @memcpy(expect[8..16], body[24..32]);
    try std.testing.expectEqualSlices(u8, &expect, &cols);
    var rows: [16]u8 = undefined;
    try read(&sh, "w|None|(16, 32)|tr", &rows);
    try std.testing.expectEqualSlices(u8, body[16..32], &rows);
    // both: K tile row 1, its tiles 2 and 3 (the 2D split's down and wo_b keys)
    var both: [8]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 8), (try describe(&sh, "w|(32, 64)|(16, 32)|tr")).bytes);
    try read(&sh, "w|(32, 64)|(16, 32)|tr", &both);
    try std.testing.expectEqualSlices(u8, body[24..32], &both);
    var suh: [32]u8 = undefined;
    try read(&sh, "w|None|(16, 32)|suh", &suh);
    try std.testing.expectEqualSlices(u8, body[32 + 32 .. 96], &suh);
    var svh: [64]u8 = undefined;
    try read(&sh, "w|(32, 64)|None|svh", &svh);
    try std.testing.expectEqualSlices(u8, body[96 + 64 .. 224], &svh);
    // the same from a copy of the tensor's span, as tf-dsv41-rank-cache reads it
    const sp = try span(&sh, "w|(32, 64)|(16, 32)|tr");
    try std.testing.expectEqual(@as(usize, 8 + json.len), sp.offset);
    try std.testing.expectEqual(@as(usize, 32), sp.len);
    var copy: [32]u8 = undefined;
    @memcpy(&copy, file.items[sp.offset..][0..sp.len]);
    var both2: [8]u8 = undefined;
    try readFrom(&sh, "w|(32, 64)|(16, 32)|tr", &copy, &both2);
    try std.testing.expectEqualSlices(u8, &both, &both2);
    try std.testing.expectError(error.BadSize, readFrom(&sh, "w|(32, 64)|(16, 32)|tr", copy[0..16], &both2));
    var wide: [16]u8 = undefined;
    try read(&sh, "g.bias|torch.float32", &wide);
    const h0: f16 = @bitCast(std.mem.readInt(u16, body[224..226], .little));
    try std.testing.expectEqual(@as(f32, h0), @as(f32, @bitCast(std.mem.readInt(u32, wide[0..4], .little))));
}

test "a dense weight's slices: input rows are its columns, output columns its rows" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // w.weight bf16 [4, 8] (N 4, K 8): value 8 n + k in the low byte of each element
    var body: [4 * 8 * 2]u8 = undefined;
    for (0..32) |i| std.mem.writeInt(u16, body[2 * i ..][0..2], @intCast(i), .little);
    const json = "{\"w.weight\":{\"dtype\":\"BF16\",\"shape\":[4,8],\"data_offsets\":[0,64]}}";
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    try file.appendSlice(a, &body);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var sh = try Shards.open(a, io, dir);
    defer sh.close(io);
    // input rows 4..8 of every output column: [4, 4], row n = 8 n + 4 .. 8 n + 8
    const d = try describe(&sh, "w|None|(4, 8)|dense");
    try std.testing.expectEqual(DType.bf16, d.dtype);
    try std.testing.expectEqual(@as(usize, 4), d.shape[0]);
    try std.testing.expectEqual(@as(usize, 4), d.shape[1]);
    var rows: [32]u8 = undefined;
    try read(&sh, "w|None|(4, 8)|dense", &rows);
    for (0..4) |n| for (0..4) |j| try std.testing.expectEqual(@as(u16, @intCast(8 * n + 4 + j)), std.mem.readInt(u16, rows[2 * (4 * n + j) ..][0..2], .little));
    // output columns 2..4 of input rows 0..4
    var both: [16]u8 = undefined;
    try read(&sh, "w|(2, 4)|(0, 4)|dense", &both);
    for (0..2) |n| for (0..4) |j| try std.testing.expectEqual(@as(u16, @intCast(8 * (n + 2) + j)), std.mem.readInt(u16, both[2 * (4 * n + j) ..][0..2], .little));
    // the whole weight
    var whole: [64]u8 = undefined;
    try read(&sh, "w|None|None|dense", &whole);
    try std.testing.expectEqualSlices(u8, &body, &whole);
    // Engram uses exact BF16 widening even for values outside the FP16 range.
    var wide: [128]u8 = undefined;
    try read(&sh, "w.weight|torch.float32", &wide);
    for (0..32) |i| try std.testing.expectEqual(@as(u32, @intCast(i)) << 16, std.mem.readInt(u32, wide[i * 4 ..][0..4], .little));
}

test "FP16 Engram cache conversion preserves both TP2 halves of every output row bit for bit" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const json = "{\"w.weight\":{\"dtype\":\"F16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    const values = [16]u8{ 0x01, 0x00, 0xff, 0x7b, 0, 0x80, 0x01, 0xbc, 0x12, 0x34, 0x56, 0x78, 0, 0x3c, 0xff, 0xfb };
    var file: [8 + json.len + values.len]u8 = undefined;
    std.mem.writeInt(u64, file[0..8], json.len, .little);
    @memcpy(file[8..][0..json.len], json);
    @memcpy(file[8 + json.len ..], &values);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &file });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var sh = try Shards.open(a, io, dir);
    defer sh.close(io);
    for ([_][]const u8{ "w|None|(0, 2)|dense", "w|None|(2, 4)|dense" }, 0..) |key, rank| {
        const layout = try describe(&sh, key);
        try std.testing.expect(layout.dtype == .f16 and layout.bytes == 8);
        var out: [8]u8 = undefined;
        try readFrom(&sh, key, &values, &out);
        for (0..2) |row| try std.testing.expectEqualSlices(u8, values[row * 8 + rank * 4 ..][0..4], out[row * 4 ..][0..4]);
    }
}
