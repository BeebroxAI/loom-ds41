//! The token embedding read from the rank cache a row at a time (TF_DS_EMBED_FILE=1) instead of held on the device: a
//! pass reads at most its rows' distinct tokens. The kernel's page cache keeps the common rows and may drop them.
const std = @import("std");
const linux = std.os.linux;
const rank_cache = @import("rank_cache.zig");

pub const max_ids = 4096;

pub const EmbedFile = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File, // the model's
    offset: u64,
    row: usize, // bytes
    vocab: usize,
    /// A sparse set of the pass's tokens: `distinct[place[id]] == id` below `count` says the pass has the token.
    place: []u32,
    distinct: [max_ids]u32 = undefined,
    count: usize = 0,
    host: []u8, // batch_rows rows on their way to the staging ring

    pub const batch_rows = 128;

    pub fn init(gpa: std.mem.Allocator, io: std.Io, file: std.Io.File, e: rank_cache.Entry, vocab: usize, hidden: usize) !EmbedFile {
        if (e.rank != 2 or e.dtype != .bf16 or e.shape[0] != vocab or e.shape[1] != hidden) return error.UnexpectedTensor;
        const place = try gpa.alloc(u32, vocab);
        errdefer gpa.free(place);
        @memset(place, 0);
        const host = try gpa.alloc(u8, batch_rows * hidden * 2);
        // Start warm. These are clean pages the kernel can drop; advice that fails costs only the first reads.
        _ = linux.fadvise(file.handle, @intCast(e.offset), @intCast(e.bytes), linux.POSIX_FADV.WILLNEED);
        return .{ .gpa = gpa, .io = io, .file = file, .offset = e.offset, .row = hidden * 2, .vocab = vocab, .place = place, .host = host };
    }

    pub fn deinit(f: *EmbedFile) void {
        f.gpa.free(f.place);
        f.gpa.free(f.host);
        f.* = undefined;
    }

    /// Starts a pass: index[i] is ids[i]'s row among the pass's `count` distinct tokens.
    pub fn pick(f: *EmbedFile, ids: []const i64, index: []i64) !void {
        if (ids.len > max_ids or index.len < ids.len) return error.ChunkTooLong;
        f.count = 0;
        for (ids, index[0..ids.len]) |id, *at| {
            if (id < 0 or id >= f.vocab) return error.BadToken;
            const t: u32 = @intCast(id);
            const p = f.place[t];
            if (p < f.count and f.distinct[p] == t) {
                at.* = p;
                continue;
            }
            f.place[t] = @intCast(f.count);
            f.distinct[f.count] = t;
            at.* = @intCast(f.count);
            f.count += 1;
        }
        // rows not cached are read together, not one after the other
        if (f.count > 1) for (f.distinct[0..f.count]) |t| {
            _ = linux.fadvise(f.file.handle, @intCast(f.offset + @as(u64, t) * f.row), @intCast(f.row), linux.POSIX_FADV.WILLNEED);
        };
    }

    /// The rows of the pass's distinct tokens [first, first + batch_rows), valid until the next call.
    pub fn batch(f: *EmbedFile, first: usize) ![]const u8 {
        const n = @min(batch_rows, f.count - first);
        for (f.distinct[first..][0..n], 0..) |t, i| {
            const out = f.host[i * f.row ..][0..f.row];
            if (try f.file.readPositionalAll(f.io, out, f.offset + @as(u64, t) * f.row) != f.row) return error.ShortRead;
        }
        return f.host[0 .. n * f.row];
    }
};

test "a pass's rows are the table's, repeated tokens once, and a stale set never matches" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const vocab = 300;
    const hidden = 4;
    var bytes: [16 + vocab * hidden * 2]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @truncate(i *% 31 +% (i >> 8));
    var file = try tmp.dir.createFile(io, "t", .{ .read = true });
    defer file.close(io);
    try file.writePositionalAll(io, &bytes, 0);
    var f = try EmbedFile.init(gpa, io, file, .{ .dtype = .bf16, .rank = 2, .shape = blk: {
        var s: @FieldType(rank_cache.Entry, "shape") = @splat(1);
        s[0] = vocab;
        s[1] = hidden;
        break :blk s;
    }, .offset = 16, .bytes = vocab * hidden * 2 }, vocab, hidden);
    defer f.deinit();
    var many: [vocab + 5]i64 = undefined;
    for (&many, 0..) |*x, i| x.* = @intCast((i * 7) % vocab);
    for ([_][]const i64{ &.{ 5, 299, 5, 0 }, &.{ 0, 7 }, &many, &.{299} }, [_]usize{ 3, 2, vocab, 1 }) |ids, distinct| {
        var index: [many.len]i64 = undefined;
        try f.pick(ids, &index);
        try std.testing.expectEqual(distinct, f.count);
        var table: [vocab * hidden * 2]u8 = undefined;
        var at: usize = 0;
        while (at < f.count) : (at += EmbedFile.batch_rows) {
            const b = try f.batch(at);
            @memcpy(table[at * f.row ..][0..b.len], b);
        }
        for (ids, index[0..ids.len]) |id, i| {
            const want = bytes[16 + @as(usize, @intCast(id)) * f.row ..][0..f.row];
            try std.testing.expectEqualSlices(u8, want, table[@as(usize, @intCast(i)) * f.row ..][0..f.row]);
        }
    }
    var one: [1]i64 = undefined;
    try std.testing.expectError(error.BadToken, f.pick(&.{vocab}, &one));
    try std.testing.expectError(error.BadToken, f.pick(&.{-1}, &one));
}
