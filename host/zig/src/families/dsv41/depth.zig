//! Virtual visits, not physical layer numbers, advance through the repeated core.
//! Both ranks, prefill and graph capture must traverse exactly the same order.
const std = @import("std");

pub const first = 24;
pub const coda = 36;
const extra = coda - first;

pub const Visit = struct {
    layer: usize,
    repeat: bool = false,
    boundary: enum { none, save, enter, exit } = .none,
};

/// The 1214 decoder is one stretch after the last Engram read. Never carry
/// an anchor between stretches or cross a host/graph boundary in the core.
pub inline fn stop(begin: usize, end: usize, recurrent: bool) !usize {
    if (!recurrent or end <= first) return end;
    if (begin > first or end != 40) return error.SplitRecurrentCore;
    return end + extra;
}

pub inline fn at(step: usize, recurrent: bool) Visit {
    if (!recurrent or step < first) return .{ .layer = step };
    if (step < coda) return .{ .layer = step, .boundary = if (step == first) .save else .none };
    return .{
        .layer = step - extra,
        .repeat = step < coda + extra,
        .boundary = if (step == coda) .enter else if (step == coda + extra) .exit else .none,
    };
}

test "decoder-only split and Engram stretches replay only the core and never the taps" {
    for ([_]usize{ 0, 14, 20 }) |start| {
        var visits: [40]usize = @splat(0);
        var balance: isize = 0;
        for (start..try stop(start, 40, true)) |i| {
            const v = at(i, true);
            switch (v.boundary) {
                .save => balance += 1,
                .enter => balance -= 1,
                .exit, .none => {},
            }
            try std.testing.expectEqual(i >= 24 and i < 36, balance == 1);
            try std.testing.expectEqual(visits[v.layer] == 1, v.repeat);
            visits[v.layer] += 1;
        }
        for (visits, 0..) |n, li| {
            const expected: usize = if (li < start) 0 else if (li >= 24 and li < 36) 2 else 1;
            try std.testing.expectEqual(expected, n);
        }
    }
    try std.testing.expectEqual(14, try stop(1, 14, true));
    try std.testing.expectError(error.SplitRecurrentCore, stop(14, 31, true));
    try std.testing.expectError(error.SplitRecurrentCore, stop(31, 40, true));
    for (0..try stop(0, 40, false)) |i| try std.testing.expectEqual(Visit{ .layer = i }, at(i, false));
}
