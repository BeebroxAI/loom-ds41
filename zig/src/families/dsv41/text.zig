//! 1214: encoding.py defines low/high/max and accepts integer budgets from 1 to 100.
//! Other OpenAI aliases follow the checkpoint's adapter (chat_template.jinja).
//! Without an effort the default is high (75); "none" switches thinking off.
//! Reasoning split ("</think>" closes the block the generation prompt opens) and DSML tool calls are the server's own.

/// A name and its number, as engine_api.Effort takes them.
pub const Effort = struct { name: []const u8, value: i64 };

pub const efforts = [_]Effort{
    .{ .name = "minimal", .value = 50 },
    .{ .name = "low", .value = 50 },
    .{ .name = "medium", .value = 75 },
    .{ .name = "high", .value = 75 },
    .{ .name = "xhigh", .value = 75 },
    .{ .name = "max", .value = 100 },
};

test "1214 effort aliases map to the encoder's low, high and max budgets" {
    const std = @import("std");
    for ([_]struct { []const u8, i64 }{ .{ "minimal", 50 }, .{ "low", 50 }, .{ "medium", 75 }, .{ "high", 75 }, .{ "xhigh", 75 }, .{ "max", 100 } }) |t| {
        const hit = for (efforts) |e| {
            if (std.mem.eql(u8, e.name, t[0])) break e.value;
        } else 0;
        try std.testing.expectEqual(t[1], hit);
    }
}
