//! The live status line (connections, decode and prefill tok/s), redrawn in a terminal, and /health's copy of it.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json.zig");
const log = @import("log.zig");
const Allocator = std.mem.Allocator;

/// Python's ``round(x, 1)``.
fn round1(x: f64) f64 {
    var buf: [64]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d:.1}", .{x}) catch return x;
    return std.fmt.parseFloat(f64, text) catch x;
}

/// /health's ``live``: open requests, how many wait, decode and prefill tokens a second.
pub fn snapshot(a: Allocator, engine: api.Engine) Allocator.Error!json.Value {
    var status: api.Status = .{};
    engine.status(&status, &.{});
    const o = try json.newObject(a);
    try o.put(a, "connections", try json.intValue(a, status.running + status.waiting));
    try o.put(a, "waiting", try json.intValue(a, status.waiting));
    if (status.prefilling) |n| {
        try o.put(a, "prefilling", try json.intValue(a, n));
        try o.put(a, "decoding", try json.intValue(a, status.running - n));
        try o.put(a, "prefill_total_tokens", try json.intValue(a, status.prefill_total_tokens));
        try o.put(a, "prefill_processed_tokens", try json.intValue(a, status.prefill_processed_tokens));
        try o.put(a, "prefill_cached_tokens", try json.intValue(a, status.prefill_cached_tokens));
    }
    try o.put(a, "decode_tokens_per_second", .{ .float = round1(status.decode_tokens_per_second) });
    try o.put(a, "prefill_tokens_per_second", .{ .float = round1(status.prefill_tokens_per_second) });
    return .{ .object = o };
}

/// ``[tensorfold] 3 connections (1 waiting) · decode 142 tok/s · prefill 1,210 tok/s``.
pub fn line(buf: []u8, status: api.Status) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    const open = status.running + status.waiting;
    w.print("[tensorfold] {d} connection{s}", .{ open, if (open == 1) "" else "s" }) catch {};
    if (status.waiting > 0) w.print(" ({d} waiting)", .{status.waiting}) catch {};
    var d: [32]u8 = undefined;
    var p: [32]u8 = undefined;
    w.print(" \u{b7} decode {s} tok/s \u{b7} prefill {s} tok/s", .{ grouped(&d, round1(status.decode_tokens_per_second)), grouped(&p, round1(status.prefill_tokens_per_second)) }) catch {};
    return w.buffered();
}

/// ``f"{x:,.0f}"``: rounded half to even, thousands separated by commas.
fn grouped(buf: []u8, x: f64) []const u8 {
    const n: u64 = @intFromFloat(@max(0, @round(x) - @as(f64, if (@abs(x - @trunc(x)) == 0.5 and @mod(@trunc(x), 2) == 0) 1 else 0)));
    var digits: [24]u8 = undefined;
    const text = std.fmt.bufPrint(&digits, "{d}", .{n}) catch return "0";
    var w: std.Io.Writer = .fixed(buf);
    for (text, 0..) |ch, i| {
        if (i > 0 and (text.len - i) % 3 == 0) w.writeByte(',') catch {};
        w.writeByte(ch) catch {};
    }
    return w.buffered();
}

/// Redraws the line every half second while the server runs in a terminal.
pub const Ticker = struct {
    engine: api.Engine,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    pub fn start(t: *Ticker) void {
        t.thread = std.Thread.spawn(.{}, run, .{t}) catch null;
    }

    fn run(t: *Ticker) void {
        while (!t.stop.load(.acquire)) {
            std.Io.sleep(log.io(), .fromMilliseconds(500), .awake) catch {};
            if (t.stop.load(.acquire)) break;
            var status: api.Status = .{};
            t.engine.status(&status, &.{});
            var buf: [256]u8 = undefined;
            log.status(line(&buf, status), columns());
        }
    }

    pub fn finish(t: *Ticker) void {
        t.stop.store(true, .release);
        if (t.thread) |th| th.join();
        log.clearStatus();
    }
};

const Winsize = extern struct { row: u16, col: u16, xpixel: u16, ypixel: u16 };

/// The terminal's width (``COLUMNS``, then the tty), else 100.
pub var columns_env: ?[]const u8 = null;

fn columns() usize {
    if (columns_env) |c| if (std.fmt.parseInt(usize, c, 10)) |n| return n else |_| {};
    var ws: Winsize = .{ .row = 0, .col = 0, .xpixel = 0, .ypixel = 0 };
    const os = @import("builtin").os.tag;
    if (os == .linux) {
        if (std.os.linux.ioctl(1, std.os.linux.T.IOCGWINSZ, @intFromPtr(&ws)) == 0 and ws.col > 0) return ws.col;
    } else if (os.isDarwin()) {
        if (std.c.ioctl(1, @bitCast(@as(u32, 0x40087468)), &ws) == 0 and ws.col > 0) return ws.col;
    }
    return 100;
}

/// Whether to draw: stdout is a terminal and TENSORFOLD_NO_LIVE is not 1.
pub fn wanted(io: std.Io, no_live: bool) bool {
    if (no_live) return false;
    return std.Io.File.stdout().isTty(io) catch false;
}

test "status line" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("[tensorfold] 3 connections (1 waiting) \u{b7} decode 142 tok/s \u{b7} prefill 1,210 tok/s", line(&buf, .{ .running = 2, .waiting = 1, .decode_tokens_per_second = 142.2, .prefill_tokens_per_second = 1210.4 }));
}

/// Only native chat tool metadata reaches /health. Retain the last minute
/// so a short call between dashboard polls is still visible. No request arena
/// references, argument strings, prompts or reasoning are held by this buffer.
pub const ToolActivity = struct {
    const capacity = 12;
    const Entry = struct {
        request: u64,
        index: i64,
        model: []const u8, // the server's published ID, never the request body
        name: [96]u8 = undefined,
        len: usize,
        bytes: u64 = 0,
        updated: i96,
        state: enum { streaming, sent, interrupted } = .streaming,

        fn before(_: void, x: Entry, y: Entry) bool {
            if ((x.state == .streaming) != (y.state == .streaming)) return x.state == .streaming;
            return x.updated > y.updated;
        }
    };
    mutex: std.Io.Mutex = .init,
    entries: [capacity]Entry = undefined,
    count: usize = 0,

    fn safeName(name: []const u8) []const u8 {
        if (name.len == 0 or name.len > 96) return "tool";
        for (name) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "_.:-", c) == null) return "tool";
        return name;
    }

    /// Never evict a live call for a newly arriving one. Bound fan-out even
    /// when a single model response produces many parallel invocations.
    fn slot(t: *ToolActivity) ?*Entry {
        if (t.count < capacity) {
            t.count += 1;
            return &t.entries[t.count - 1];
        }
        var oldest: ?*Entry = null;
        for (&t.entries) |*e| {
            if (e.state != .streaming and (oldest == null or e.updated < oldest.?.updated)) oldest = e;
        }
        return oldest;
    }

    pub fn note(t: *ToolActivity, io: std.Io, request: u64, model: []const u8, index: i64, name: ?[]const u8, bytes: usize) void {
        t.mutex.lockUncancelable(io);
        defer t.mutex.unlock(io);
        const now = @import("clock.zig").nowNs(io);
        for (t.entries[0..t.count]) |*e| {
            if (e.request == request and e.index == index) {
                e.bytes += bytes;
                e.updated = now;
                return;
            }
        }
        const label = safeName(name orelse return);
        const e = t.slot() orelse return;
        e.* = .{ .request = request, .index = index, .model = model, .len = label.len, .bytes = bytes, .updated = now };
        @memcpy(e.name[0..label.len], label);
    }

    pub fn finish(t: *ToolActivity, io: std.Io, request: u64, sent: bool) void {
        t.mutex.lockUncancelable(io);
        defer t.mutex.unlock(io);
        const now = @import("clock.zig").nowNs(io);
        for (t.entries[0..t.count]) |*e| {
            if (e.request != request) continue;
            e.state = if (sent) .sent else .interrupted;
            e.updated = now;
        }
    }

    pub fn snapshotCalls(t: *ToolActivity, io: std.Io, a: Allocator) ![]json.Value {
        return t.snapshotAt(io, a, @import("clock.zig").nowNs(io));
    }

    fn snapshotAt(t: *ToolActivity, io: std.Io, a: Allocator, now: i96) ![]json.Value {
        var buf: [capacity]Entry = undefined;
        var n: usize = 0;
        {
            t.mutex.lockUncancelable(io);
            defer t.mutex.unlock(io);
            for (t.entries[0..t.count]) |e| {
                if (e.state != .streaming and now - e.updated >= 60 * std.time.ns_per_s) continue;
                buf[n] = e;
                n += 1;
            }
        }
        if (n == 0) return &.{};
        std.mem.sort(Entry, buf[0..n], {}, Entry.before);
        const calls = try a.alloc(json.Value, n);
        for (calls, buf[0..n]) |*call, e| {
            const o = try json.newObject(a);
            try o.put(a, "id", .{ .string = try std.fmt.allocPrint(a, "{x}-{d}", .{ e.request, e.index }) });
            try o.put(a, "name", .{ .string = try a.dupe(u8, e.name[0..e.len]) });
            try o.put(a, "model", .{ .string = e.model });
            try o.put(a, "state", .{ .string = @tagName(e.state) });
            try o.put(a, "bytes", try json.intValue(a, e.bytes));
            try o.put(a, "age_ms", try json.intValue(a, @divTrunc(@max(0, now - e.updated), std.time.ns_per_ms)));
            call.* = .{ .object = o };
        }
        return calls;
    }
};

test "live tools: concurrent requests and parallel indexes stay separate, then expire after delivery or disconnect" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var t: ToolActivity = .{};
    t.note(io, 1, "L2", 0, "write", 0);
    t.note(io, 1, "L2", 1, "read", 4);
    t.note(io, 2, "L1", 0, "secret\nbody", 3);
    t.note(io, 1, "L2", 0, null, 1700);
    t.note(io, 1, "L2", 0, null, 301);
    t.finish(io, 2, false);
    const rows = try t.snapshotCalls(io, a);
    try std.testing.expectEqual(@as(usize, 3), rows.len);
    try std.testing.expectEqualStrings("interrupted", rows[2].strField("state").?);
    try std.testing.expectEqualStrings("tool", rows[2].strField("name").?);
    for (rows[0..2]) |row| {
        try std.testing.expectEqualStrings("streaming", row.strField("state").?);
        try std.testing.expectEqualStrings("L2", row.strField("model").?);
        try std.testing.expectEqual(@as(i64, if (std.mem.eql(u8, row.strField("name").?, "write")) 2001 else 4), row.get("bytes").?.int64().?);
    }
    const later = @import("clock.zig").nowNs(io) + 61 * std.time.ns_per_s;
    try std.testing.expectEqual(@as(usize, 2), (try t.snapshotAt(io, a, later)).len);
    t.finish(io, 1, true);
    try std.testing.expectEqualStrings("sent", (try t.snapshotCalls(io, a))[0].strField("state").?);
    try std.testing.expectEqual(@as(usize, 0), (try t.snapshotAt(io, a, later)).len);
}

test "live tools: overflow preserves active calls and reuses a finished slot" {
    const io = std.testing.io;
    var t: ToolActivity = .{};
    for (0..ToolActivity.capacity + 1) |i| t.note(io, i, "m", 0, "read", 1);
    try std.testing.expectEqual(ToolActivity.capacity, t.count);
    try std.testing.expectEqual(@as(u64, 0), t.entries[0].request);
    t.finish(io, 2, true);
    t.note(io, 99, "m", 0, "write", 1);
    try std.testing.expectEqual(@as(u64, 99), t.entries[2].request);
}
