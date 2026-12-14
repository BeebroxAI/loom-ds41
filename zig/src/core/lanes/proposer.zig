//! Copy proposals from a stream's own context (Python SuffixLookupProposer) behind a small proposer interface.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// What the round loop asks of a proposer: a copied continuation, its evidence, and how it fared.
pub const Proposer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        propose: *const fn (ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32,
        last_match: *const fn (ptr: *anyopaque) i64,
        observe: ?*const fn (ptr: *anyopaque, proposed: i64, accepted: i64) void = null,
    };

    /// Tokens valid until the next `propose`.
    pub fn propose(p: Proposer, context: []const u32, max_draft: i64) ![]const u32 {
        return p.vtable.propose(p.ptr, context, max_draft);
    }

    pub fn lastMatch(p: Proposer) i64 {
        return p.vtable.last_match(p.ptr);
    }

    pub fn observe(p: Proposer, proposed: i64, accepted: i64) void {
        if (p.vtable.observe) |f| f(p.ptr, proposed, accepted);
    }
};

pub const max_ngram = 8;
const Key = [max_ngram]u32;

pub const Params = struct {
    ngram: usize = 3,
    min_match: i64 = 6,
    max_extension: i64 = 64,
    silence_rounds: i64 = 16,
    window: usize = 4,
    confident_match: i64 = 24,
};

/// Continuations backed by enough matching context; silent for a while after a run of rejected proposals.
pub const SuffixLookup = struct {
    gpa: Allocator,
    params: Params,
    // Each bucket chains exclusive n-gram ends, newest first. Zero is the
    // terminator; previous[end - 1] links to the next older candidate.
    heads: []u32 = &.{},
    previous: std.ArrayList(u32) = .empty,
    last_key: Key = undefined,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    out: std.ArrayList(u32) = .empty,
    proposals: i64 = 0,
    proposed_tokens: i64 = 0,
    judged_tokens: i64 = 0,
    accepted_tokens: i64 = 0,
    silenced_rounds: i64 = 0,
    last_match: i64 = 0,
    last_confident: bool = false,

    pub fn init(gpa: Allocator, params: Params) !SuffixLookup {
        if (params.ngram < 1 or params.ngram > max_ngram) return error.BadNgram;
        if (params.min_match < @as(i64, @intCast(params.ngram))) return error.MinMatchBelowNgram;
        var p = params;
        p.window = @max(1, p.window);
        return .{ .gpa = gpa, .params = p };
    }

    pub fn deinit(s: *SuffixLookup) void {
        s.gpa.free(s.heads);
        s.previous.deinit(s.gpa);
        s.recent.deinit(s.gpa);
        s.out.deinit(s.gpa);
    }

    pub fn proposer(s: *SuffixLookup) Proposer {
        return .{ .ptr = s, .vtable = &vtable };
    }

    pub const vtable: Proposer.VTable = .{ .propose = proposeFn, .last_match = lastMatchFn, .observe = observeFn };

    fn proposeFn(ptr: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.propose(context, max_draft);
    }

    fn lastMatchFn(ptr: *anyopaque) i64 {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        return s.last_match;
    }

    fn observeFn(ptr: *anyopaque, proposed: i64, accepted: i64) void {
        const s: *SuffixLookup = @ptrCast(@alignCast(ptr));
        s.observe(proposed, accepted) catch {};
    }

    fn bucket(tokens: []const u32, count: usize) usize {
        var h: u32 = 0;
        for (tokens) |t| h = (h ^ t) *% 0x9e3779b1;
        return (h ^ (h >> 16)) & (count - 1);
    }

    fn keyAt(s: *const SuffixLookup, context: []const u32, end: usize) Key {
        var key: Key = @splat(0xFFFF_FFFF);
        const n = s.params.ngram;
        @memcpy(key[0..n], context[end - n .. end]);
        return key;
    }

    fn extend(s: *SuffixLookup, context: []const u32) !void {
        const n = s.params.ngram;
        const indexed = s.previous.items.len;
        if (indexed > context.len or (indexed != 0 and !std.mem.eql(u32, &s.keyAt(context, indexed), &s.last_key))) {
            s.previous.clearRetainingCapacity();
        }
        if (s.previous.items.len == context.len) return;

        // Grow geometrically, leaving room for decode without rehashing
        // the prompt. Only bucket growth or a request reset needs a rebuild.
        if (context.len > s.heads.len * 4) {
            const count = std.math.ceilPowerOfTwoAssert(usize, @max(8, context.len / 2));
            const heads = try s.gpa.alloc(u32, count);
            s.gpa.free(s.heads);
            s.heads = heads;
            s.previous.clearRetainingCapacity();
        }
        if (s.previous.items.len == 0) @memset(s.heads, 0);
        const start = @max(s.previous.items.len, n - 1);
        try s.previous.resize(s.gpa, context.len);
        for (start..context.len) |position| {
            const end = position + 1;
            const head = &s.heads[bucket(context[end - n .. end], s.heads.len)];
            s.previous.items[position] = head.*;
            head.* = @intCast(end);
        }
        s.last_key = s.keyAt(context, context.len);
    }

    fn matchLength(s: *const SuffixLookup, context: []const u32, end: usize) i64 {
        // A hash hit is not a match. Verify the entire n-gram even if the
        // configured extension cap is shorter than it.
        const n: i64 = @intCast(s.params.ngram);
        const limit = @min(@max(s.params.max_extension, n), end);
        var length: usize = 0;
        while (length < limit and context[end - 1 - length] == context[context.len - 1 - length]) length += 1;
        if (length < n) return 0;
        return @min(s.params.max_extension, @as(i64, @intCast(length)));
    }

    /// Python `propose`: the copied continuation (owned by the proposer until the next call), or empty.
    pub fn propose(s: *SuffixLookup, context: []const u32, max_draft: i64) ![]const u32 {
        const n = s.params.ngram;
        s.out.clearRetainingCapacity();
        if (max_draft <= 0 or context.len < n + 1) return s.out.items;
        if (s.silent_for > 0) {
            s.silent_for -= 1;
            s.silenced_rounds += 1;
            return s.out.items;
        }
        try s.extend(context);
        var best_end: usize = 0;
        var best_len: i64 = 0;
        var end: usize = s.previous.items[context.len - 1];
        // Older ends cannot improve the tie once even their full prefix is too short.
        while (end > best_len) : (end = s.previous.items[end - 1]) {
            const length = s.matchLength(context, end);
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= s.params.max_extension) break;
            }
        }
        s.last_confident = false;
        s.last_match = best_len;
        if (best_len < s.params.min_match) return s.out.items;
        s.last_confident = best_len >= s.params.confident_match;
        const to = @min(context.len, best_end + @as(usize, @intCast(max_draft)));
        try s.out.appendSlice(s.gpa, context[best_end..to]);
        if (s.out.items.len > 0) {
            s.proposals += 1;
            s.proposed_tokens += @intCast(s.out.items.len);
        }
        return s.out.items;
    }

    pub fn observe(s: *SuffixLookup, proposed: i64, accepted: i64) !void {
        s.judged_tokens += proposed;
        s.accepted_tokens += accepted;
        if (proposed <= 0) return;
        try s.recent.append(s.gpa, accepted);
        if (s.recent.items.len > s.params.window) {
            const drop = s.recent.items.len - s.params.window;
            std.mem.copyForwards(i64, s.recent.items, s.recent.items[drop..]);
            s.recent.shrinkRetainingCapacity(s.params.window);
        }
        if (s.recent.items.len >= s.params.window and std.mem.max(i64, s.recent.items) == 0) {
            s.silent_for = s.params.silence_rounds;
            s.recent.clearRetainingCapacity();
        }
    }
};

test "suffix lookup copies the continuation after a repeated n-gram" {
    const gpa = std.testing.allocator;
    var s = try SuffixLookup.init(gpa, .{ .ngram = 2, .min_match = 2 });
    defer s.deinit();
    const ctx = [_]u32{ 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    const got = try s.propose(&ctx, 3);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 9 }, got);
    try std.testing.expectEqual(@as(i64, 3), s.last_match);
}

test "suffix lookup prefers a longer old match but the newest capped tie" {
    const ctx = [_]u32{ 9, 1, 2, 3, 10, 0, 1, 2, 3, 20, 9, 1, 2, 3 };
    var s = try SuffixLookup.init(std.testing.allocator, .{ .min_match = 3, .confident_match = 4 });
    defer s.deinit();
    try std.testing.expectEqualSlices(u32, &.{10}, try s.propose(&ctx, 1));
    try std.testing.expect(s.last_confident);
    s.params.max_extension = 3;
    try std.testing.expectEqualSlices(u32, &.{20}, try s.propose(&ctx, 1));
    try std.testing.expectEqual(3, s.last_match);
    try std.testing.expect(!s.last_confident);
}

test "suffix lookup rejects partial hash collisions even below the n-gram cap" {
    var s = try SuffixLookup.init(std.testing.allocator, .{ .ngram = 2, .min_match = 2, .max_extension = 1 });
    defer s.deinit();
    var ctx = [_]u32{ 1, 42, 99, 2, 42, 7, 1, 42 };
    const bucket = SuffixLookup.bucket;
    while (bucket(ctx[3..5], 8) != bucket(ctx[0..2], 8)) ctx[3] += 1;
    _ = try s.propose(ctx[0..5], 2);
    try std.testing.expectEqual(0, s.last_match);
    _ = try s.propose(&ctx, 2);
    try std.testing.expectEqual(1, s.last_match);
    s.params.max_extension = 2;
    try std.testing.expectEqualSlices(u32, &.{99}, try s.propose(&ctx, 1));
}

test "suffix lookup grows across rehash, skips silent rounds and rebuilds after reset" {
    var s = try SuffixLookup.init(std.testing.allocator, .{ .ngram = 8, .min_match = 8, .window = 1, .silence_rounds = 1 });
    defer s.deinit();
    const key = [_]u32{ 0xffffffff, 2, 3, 4, 5, 6, 7, 8 };
    const padding: [128]u32 = @splat(0);
    const ctx = key ++ [_]u32{11} ++ padding ++ key;
    for (9..ctx.len) |len| _ = try s.propose(ctx[0..len], 1);
    try std.testing.expectEqualSlices(u32, &.{11}, try s.propose(&ctx, 1));
    try s.observe(1, 0);
    const reset = key ++ [_]u32{22} ++ key;
    try std.testing.expectEqual(0, (try s.propose(&key, 1)).len);
    try std.testing.expectEqual(0, (try s.propose(&reset, 1)).len);
    try std.testing.expectEqual(1, s.silenced_rounds);
    try std.testing.expectEqualSlices(u32, &.{22}, try s.propose(&reset, 1));
}
