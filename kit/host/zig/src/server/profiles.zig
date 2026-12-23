//! The comparison engine's published IDs select execution profiles, not naming aliases.
const std = @import("std");
const errors = @import("errors.zig");
const Value = @import("json.zig").Value;
const Config = @import("server.zig").Config;

pub const stock = "dsv41-1214-loom-ab";
pub const efficient = stock ++ "-efficient";
pub const wide_t1 = stock ++ "-wide-t1";
pub const max = stock ++ "-max";

/// The engine opens and validates any configured adapter before the server starts.
/// Do not let --alias publish an unavailable profile on the comparison endpoint.
pub fn ids(a: std.mem.Allocator, served: []const u8, aliases: []const []const u8, tinyerc1: ?[]const u8, loop_max: ?[]const u8) ![]const []const u8 {
    if (std.mem.eql(u8, served, stock)) {
        const has_max = loop_max != null and loop_max.?.len != 0;
        if (tinyerc1 != null and tinyerc1.?.len != 0) {
            if (has_max) return &.{ stock, efficient, wide_t1, max };
            return &.{ stock, efficient };
        }
        if (has_max) return &.{ stock, wide_t1, max };
        return &.{stock};
    }
    var names: std.ArrayList([]const u8) = .empty;
    for ([_][]const []const u8{ &.{served}, aliases }) |group| for (group) |raw| {
        const id = std.mem.trim(u8, raw, " \t\r\n");
        if (id.len == 0) continue;
        for (names.items) |seen| {
            if (std.mem.eql(u8, seen, id)) break;
        } else try names.append(a, id);
    };
    return names.items;
}

pub const Selection = struct { name: []const u8, profile: u8 = 0 };

/// Resolve both the reply ID and the execution mode before any generation or SSE headers.
pub fn resolve(cx: *errors.Cx, config: *const Config, body: Value) errors.Refused!Selection {
    const served: Selection = .{ .name = config.served_name };
    const model = body.get("model") orelse return served;
    const strict = std.mem.eql(u8, config.served_name, stock);
    if (model == .string) {
        for (config.model_ids) |id| {
            if (!std.mem.eql(u8, id, model.string)) continue;
            if (!strict or std.mem.eql(u8, id, stock)) return .{ .name = id };
            if (std.mem.eql(u8, id, efficient)) return .{ .name = id, .profile = 1 };
            if (std.mem.eql(u8, id, wide_t1)) return .{ .name = id, .profile = 2 };
            if (std.mem.eql(u8, id, max)) return .{ .name = id, .profile = 3 };
        }
    } else if (strict) return cx.refuse("model must be a string");
    if (!strict) return served;
    cx.kind = .model_not_found;
    cx.message = "Unknown or unavailable model. See /v1/models for available models.";
    return error.Refused;
}

test "only the comparison engine publishes profiles; aliases cannot activate them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const aliases: []const []const u8 = &.{ efficient, stock ++ "-deep", max };
    for ([_]?[]const u8{ null, "" }) |unset| {
        const names = try ids(a, stock, aliases, unset, unset);
        try std.testing.expectEqual(@as(usize, 1), names.len);
        try std.testing.expectEqualStrings(stock, names[0]);
        const efficient_only = try ids(a, stock, aliases, "/adapter", unset);
        try std.testing.expectEqual(@as(usize, 2), efficient_only.len);
        try std.testing.expectEqualStrings(stock, efficient_only[0]);
        try std.testing.expectEqualStrings(efficient, efficient_only[1]);
        const max_only = try ids(a, stock, aliases, unset, "/loop");
        try std.testing.expectEqual(@as(usize, 3), max_only.len);
        try std.testing.expectEqualStrings(stock, max_only[0]);
        try std.testing.expectEqualStrings(wide_t1, max_only[1]);
        try std.testing.expectEqualStrings(max, max_only[2]);
    }
    const enabled = try ids(a, stock, aliases, "/adapter", "/loop");
    try std.testing.expectEqual(@as(usize, 4), enabled.len);
    try std.testing.expectEqualStrings(stock, enabled[0]);
    try std.testing.expectEqualStrings(efficient, enabled[1]);
    try std.testing.expectEqualStrings(wide_t1, enabled[2]);
    try std.testing.expectEqualStrings(max, enabled[3]);
    const other = try ids(a, "other", &.{ "alias ", "alias" }, "/adapter", "/loop");
    try std.testing.expectEqual(@as(usize, 2), other.len);
    try std.testing.expectEqualStrings("other", other[0]);
    try std.testing.expectEqualStrings("alias", other[1]);
}
