//! A lane host's ends with no memory left: a failed round, named cancellations and a close each end every job once.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Reason = api.Reason;

/// A request's finished events: how many came, and the last one's reason.
const Box = struct {
    finished: usize = 0,
    reason: ?Reason = null,
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        if (e.* == .finished) {
            b.finished += 1;
            b.reason = e.finished.reason;
        }
    }
};

const prompt = [_]u32{ 2, 7, 1, 8, 2, 8 };
const request: api.Request = .{ .prompt = &prompt, .max_tokens = 8 };

/// The ends below, called on a host with no engine thread whose allocator fails from `arm` on.
const Rig = struct {
    failing: std.testing.FailingAllocator,
    boxes: [3]Box = .{ .{}, .{}, .{} },

    fn arm(r: *Rig) void {
        r.failing.fail_index = r.failing.alloc_index;
    }
    fn disarm(r: *Rig) void {
        r.failing.fail_index = std.math.maxInt(usize);
    }
    fn expectEach(r: *Rig, reason: Reason) !void {
        for (&r.boxes) |*b| {
            try std.testing.expectEqual(@as(usize, 1), b.finished);
            try std.testing.expectEqual(reason, b.reason.?);
        }
    }
};

const End = enum { fail, cancel, close };

/// Three requests submitted, the first admitted (its stream never opened), then `end` with every allocation failing.
fn endWithoutMemory(end: End) !void {
    var rig: Rig = .{ .failing = std.testing.FailingAllocator.init(std.testing.allocator, .{}) };
    const gpa = rig.failing.allocator();
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    defer host.stop();
    const e = host.engine();
    for (&rig.boxes, 1..) |*b, id| try e.submit(id, &request, .{ .ctx = b, .event = Box.event });
    try host.admitted.append(gpa, host.queued.orderedRemove(0));
    if (end == .fail) {
        try host.admitted.appendSlice(gpa, host.queued.items);
        host.queued.clearRetainingCapacity();
    }
    if (end == .cancel) for (1..rig.boxes.len + 1) |id| e.cancel(id);
    rig.arm();
    switch (end) {
        .fail => host.failAll("the round failed"),
        .cancel => host.takeCancels(),
        .close => host.closeAll(),
    }
    rig.disarm();
    try rig.expectEach(if (end == .fail) .failed else .cancelled);
    try std.testing.expectEqual(@as(usize, 0), host.queued.items.len + host.admitted.items.len + host.cancels.items.len);
}

test "a failed round ends every admitted job once, failed, when no allocation can succeed" {
    try endWithoutMemory(.fail);
}

test "named cancellations end their queued and admitted jobs once, cancelled, when no allocation can succeed" {
    try endWithoutMemory(.cancel);
}

test "a close ends every queued and admitted job once, cancelled, when no allocation can succeed" {
    try endWithoutMemory(.close);
}

/// Reads the host's status inside its finished event, as another request's /health may at that moment.
const Reader = struct {
    engine: api.Engine,
    seen: ?api.Status = null,
    done: std.atomic.Value(bool) = .init(false),
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *@This() = @ptrCast(@alignCast(ctx));
        if (e.* != .finished) return;
        var s: api.Status = .{};
        r.engine.status(&s, &.{});
        r.seen = s;
        r.done.store(true, .release);
    }
};

/// A lone driver that reads the prompt and hands the stream back finished.
const Lone = struct {
    be: lanes.backend.Backend,
    fn run(ctx: *anyopaque, s: *lanes.Stream, _: api.LoneHooks) anyerror!bool {
        const l: *@This() = @ptrCast(@alignCast(ctx));
        _ = try l.be.opening(std.testing.allocator, s);
        s.finished = true;
        return false;
    }
};

test "a request has left the status before its finished event, after which its job is freed" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    var lone: Lone = .{ .be = target.backend() };
    // ended by a round, by its prompt pass (one token), and by the lone driver
    for ([_]u32{ 8, 1, 8 }, 1..) |max_tokens, id| {
        if (id == 3) host.lone = .{ .ctx = &lone, .run = Lone.run };
        const r: api.Request = .{ .prompt = &prompt, .max_tokens = max_tokens };
        var reader: Reader = .{ .engine = host.engine() };
        try host.engine().submit(id, &r, .{ .ctx = &reader, .event = Reader.event });
        while (!reader.done.load(.acquire)) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        try std.testing.expectEqual(@as(u32, 0), reader.seen.?.running);
    }
}
