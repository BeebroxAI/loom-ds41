//! DeepSeek-V4.1 Flash 1214 text protocol (encoding/encoding.py at 1589ebaa).
//! Keep token boundaries as data, not escape sequences: a pasted conversation, schema or
//! tool result may contain every protocol spelling. Literal fragments must still BPE together.
const std = @import("std");
const tokenizer = @import("tokenizer");
const json = @import("json.zig");
const model_text = @import("model_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Error = model_text.Error;
const eql = std.mem.eql;

/// The 1017 recipe and custom templates retain their own renderers.
pub fn matches(source: []const u8) bool {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});
    return eql(u8, &std.fmt.bytesToHex(digest, .lower), "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910");
}

const dsml = "｜DSML｜";
const tools_intro =
    \\
    \\
    \\## Tools
    \\
    \\You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:
    \\
    \\<｜DSML｜ calls>
    \\<｜DSML｜ invoke name="$TOOL_NAME">
    \\<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
    \\...
    \\</｜DSML｜ invoke>
    \\<｜DSML｜ invoke name="$TOOL_NAME2">
    \\...
    \\</｜DSML｜ invoke>
    \\</｜DSML｜ calls>
    \\
    \\String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.
    \\
    \\If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.
    \\
    \\Otherwise, output directly after </think> with tool calls or final response.
    \\
    \\### Available Tool Schemas
    \\
    \\
;

const Prompt = struct {
    a: Allocator,
    problem: *[]const u8,
    text: std.ArrayList(u8) = .empty,
    controls: std.ArrayList(tokenizer.Control) = .empty,

    fn fail(p: *Prompt, reason: []const u8) Error {
        p.problem.* = reason;
        return error.Template;
    }

    fn literal(p: *Prompt, s: []const u8) Error!void {
        try p.text.appendSlice(p.a, s);
    }

    fn control(p: *Prompt, s: []const u8) Error!void {
        const start = p.text.items.len;
        try p.literal(s);
        try p.controls.append(p.a, .{ .start = start, .end = start + s.len });
    }

    /// Only these eight markers survive in the assistant's answer, reasoning and argument keys/values.
    fn assistant(p: *Prompt, s: []const u8) Error!void {
        const markers = [_][]const u8{ "<｜polygon｜>", "<｜/polygon｜>", "<｜point｜>", "<｜/point｜>", "<｜box｜>", "<｜/box｜>", "<｜ref｜>", "<｜/ref｜>" };
        var cursor: usize = 0;
        var search: usize = 0;
        while (std.mem.indexOfPos(u8, s, search, "<｜")) |i| {
            search = i + "<｜".len;
            for (markers) |marker| {
                if (!std.mem.startsWith(u8, s[i..], marker)) continue;
                try p.literal(s[cursor..i]);
                try p.control(marker);
                cursor = i + marker.len;
                search = cursor;
                break;
            }
        }
        try p.literal(s[cursor..]);
    }

    /// Only compiler-owned text goes through here, never a schema or a function name.
    fn markup(p: *Prompt, comptime s: []const u8) Error!void {
        var cursor: usize = 0;
        while (std.mem.indexOfAnyPos(u8, s, cursor, "<\xef")) |i| {
            try p.literal(s[cursor..i]);
            const marker = for ([_][]const u8{ dsml, "<think>", "</think>" }) |m| {
                if (std.mem.startsWith(u8, s[i..], m)) break m;
            } else {
                try p.literal(s[i..][0..1]);
                cursor = i + 1;
                continue;
            };
            try p.control(marker);
            cursor = i + marker.len;
        }
        try p.literal(s[cursor..]);
    }

    fn toolName(p: *Prompt, function: Value, ns: ?Value) Error![]const u8 {
        const name = function.strField("name") orelse return p.fail("a tool needs a function name");
        const namespace = if (ns) |n| n.str() orelse n.strField("name") orelse return p.fail("invalid tool namespace") else null;
        if (namespace) |prefix| if (std.mem.indexOf(u8, prefix, "::") != null) return p.fail("invalid tool namespace");
        if (std.mem.indexOf(u8, name, "::")) |sep| {
            if (std.mem.indexOf(u8, name[sep + 2 ..], "::") != null or (namespace != null and !eql(u8, namespace.?, name[0..sep])))
                return p.fail("conflicting tool namespaces");
            return name;
        }
        return if (namespace) |prefix| std.mem.concat(p.a, u8, &.{ prefix, "::", name }) else name;
    }

    fn schemas(p: *Prompt, tools: Value) Error!void {
        if (tools != .array) return p.fail("tools must be a list");
        try p.markup(tools_intro);
        for (tools.array, 0..) |tool, i| {
            if (i != 0) try p.literal("\n");
            const function = tool.field("function") orelse tool;
            const ns = tool.field("namespace") orelse function.field("namespace");
            const name = try p.toolName(function, ns);
            var schema = function;
            if (ns != null or function.has("namespace")) {
                const obj = try json.copyObject(p.a, function.object);
                _ = obj.orderedRemove("namespace");
                try obj.put(p.a, "name", .{ .string = name });
                if (ns) |n| if (n.strField("description")) |desc| if (desc.len > 0) {
                    const joined = try std.mem.concat(p.a, u8, &.{ desc, "\n", function.strField("description") orelse "" });
                    try obj.put(p.a, "description", .{ .string = joined });
                };
                schema = .{ .object = obj };
            }
            try p.literal(try json.stringify(p.a, schema, .{ .ascii = false }));
        }
        try p.literal("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    }

    fn calls(p: *Prompt, list: Value) Error!void {
        if (list != .array) return p.fail("tool_calls must be a list");
        try p.markup("\n\n<｜DSML｜ calls>");
        for (list.array) |call| {
            const function = call.field("function") orelse return p.fail("a tool call needs a function");
            const ns = call.field("namespace") orelse function.field("namespace");
            try p.markup("\n<｜DSML｜ invoke name=\"");
            try p.literal(try p.toolName(function, ns));
            try p.literal("\">\n");
            // messages.toolArguments already decoded up to two layers of JSON.
            const args = function.get("arguments") orelse return p.fail("a tool call needs arguments");
            if (args != .object) return p.fail("tool arguments must be normalized before rendering");
            for (args.object.keys(), args.object.values(), 0..) |k, v, i| {
                if (i != 0) try p.literal("\n");
                try p.markup("<｜DSML｜ parameter name=\"");
                try p.assistant(k);
                try p.literal(if (v == .string) "\" string=\"true\">" else "\" string=\"false\">");
                try p.assistant(v.str() orelse try json.stringify(p.a, v, .{ .ascii = false }));
                try p.markup("</｜DSML｜ parameter>");
            }
            try p.markup("\n</｜DSML｜ invoke>");
        }
        try p.markup("\n</｜DSML｜ calls>");
    }

    // Image normalization escapes literal placeholders before inserting paired
    // identity delimiters. Keep all other user/tool protocol text literal.
    fn normalizedContent(p: *Prompt, s: []const u8) Error!void {
        const marker = @import("messages.zig").deepseek_image;
        var cursor: usize = 0;
        while (std.mem.indexOfPos(u8, s, cursor, marker)) |at| {
            try p.literal(s[cursor..at]);
            try p.control(marker);
            cursor = at + marker.len;
        }
        try p.literal(s[cursor..]);
    }

    fn part(p: *Prompt, block: Value) Error!void {
        if (block == .string) return p.normalizedContent(block.string);
        if (block.typeIs("text")) return p.literal(block.strField("text") orelse "");
        try p.literal("[Unsupported ");
        try p.literal(block.strField("type") orelse "None");
        try p.literal("]");
    }

    fn user(p: *Prompt, turn: Turn) Error!void {
        try p.control("<｜User｜>");
        var next: usize = 0;
        for (turn.blocks.items, 0..) |block, i| {
            if (i != 0) try p.literal("\n\n");
            if (block != .null) {
                try p.part(block);
                continue;
            }
            const content = turn.results.items[next].content;
            next += 1;
            try p.literal("<tool_result>");
            if (content == .array) {
                for (content.array, 0..) |inner, k| {
                    if (k != 0) try p.literal("\n\n");
                    try p.part(inner);
                }
            } else if (content == .string) {
                try p.normalizedContent(content.string);
            } else try p.literal(try @import("tool_specs.zig").pyStr(p.a, content));
            try p.literal("</tool_result>");
        }
    }

    fn header(p: *Prompt, thinking: bool) Error!void {
        try p.control("<｜Assistant｜>");
        try p.control(if (thinking) "<think>" else "</think>");
    }
};

fn roleIs(msg: Value, role: []const u8) bool {
    return eql(u8, msg.strField("role") orelse "", role);
}

const Result = struct {
    order: usize,
    content: Value,

    fn before(_: void, x: Result, y: Result) bool {
        return x.order < y.order;
    }
};

const Turn = struct {
    msg: Value,
    user: bool = false,
    blocks: std.ArrayList(Value) = .empty, // null slots receive the sorted results
    results: std.ArrayList(Result) = .empty,
    has_text: bool = false,

    fn add(t: *Turn, a: Allocator, block: Value, tool: bool, order: *const std.StringHashMapUnmanaged(usize)) Error!void {
        if (tool or block.typeIs("tool_result")) {
            const id = block.strField(if (tool) "tool_call_id" else "tool_use_id") orelse "";
            try t.results.append(a, .{ .order = order.get(id) orelse 0, .content = block.get("content") orelse .{ .string = "" } });
            try t.blocks.append(a, .null);
        } else {
            if (block == .string or block.typeIs("text")) t.has_text = true;
            try t.blocks.append(a, block);
        }
    }
};

/// Coalesce adjacent tool/user runs before finding the last real user. Only result
/// slots are reordered; text interleaved with parallel results stays in place.
fn turns(a: Allocator, list: []const Value, prepend_system: bool) Error![]Turn {
    var out: std.ArrayList(Turn) = .empty;
    try out.ensureTotalCapacityPrecise(a, list.len + @as(usize, @intFromBool(prepend_system)));
    if (prepend_system) out.appendAssumeCapacity(.{ .msg = .null });
    var order: std.StringHashMapUnmanaged(usize) = .empty;
    for (list) |msg| {
        const tool = roleIs(msg, "tool");
        if (!tool and !roleIs(msg, "user")) {
            out.appendAssumeCapacity(.{ .msg = msg });
            if (roleIs(msg, "assistant")) if (msg.get("tool_calls")) |calls| if (calls == .array and calls.array.len > 0) {
                order.clearRetainingCapacity();
                for (calls.array, 0..) |call, i| {
                    var id = call.strField("id") orelse "";
                    if (id.len == 0) {
                        const function = call.get("function") orelse continue;
                        id = function.strField("id") orelse "";
                    }
                    if (id.len > 0) try order.put(a, id, i);
                }
            };
            continue;
        }
        const prev = out.getLastOrNull();
        if (prev == null or !prev.?.user or (!tool and prev.?.msg.field("task") != null))
            out.appendAssumeCapacity(.{ .msg = if (tool) .null else msg, .user = true });
        const t = &out.items[out.items.len - 1];
        const content = msg.get("content") orelse Value{ .string = "" };
        if (tool) {
            try t.add(a, msg, true, &order);
        } else if (content == .array) {
            for (content.array) |block| try t.add(a, block, false, &order);
        } else try t.add(a, content, false, &order);
    }
    for (out.items) |t| if (t.results.items.len > 1) std.mem.sort(Result, t.results.items, {}, Result.before);
    return out.items;
}

fn budget(o: model_text.RenderOptions) ?i64 {
    if (o.reasoning_effort_value) |n| return n;
    const e = o.reasoning_effort orelse return 75;
    if (eql(u8, e, "low") or eql(u8, e, "minimal")) return 50;
    if (eql(u8, e, "high") or eql(u8, e, "medium") or eql(u8, e, "xhigh")) return 75;
    if (eql(u8, e, "max")) return 100;
    return std.fmt.parseInt(i64, e, 10) catch null;
}

pub fn render(a: Allocator, messages: Value, o: model_text.RenderOptions, problem: *[]const u8) Error!Prompt {
    var p: Prompt = .{ .a = a, .problem = problem };
    if (messages != .array) return p.fail("messages must be a list");
    const tools: Value = o.tools orelse .null;
    const prepend = tools.truthy() and (messages.array.len == 0 or !roleIs(messages.array[0], "system"));
    const list = try turns(a, messages.array, prepend);
    var last_user: ?usize = null;
    var drop = o.drop_thinking and !tools.truthy();
    for (list, 0..) |t, i| {
        if (json.truthyField(t.msg, "tools")) drop = false;
        if ((t.user and (t.has_text or t.blocks.items.len == 0)) or (i > 0 and roleIs(t.msg, "system"))) last_user = i;
    }
    try p.control("<｜begin▁of▁sentence｜>");
    for (list, 0..) |t, i| {
        const m = t.msg;
        const system = (i == 0 and prepend) or roleIs(m, "system");
        if (system or (i == 0 and o.enable_thinking)) try p.control("<｜System｜>");
        if (i == 0 and o.enable_thinking) {
            const n = budget(o) orelse return p.fail("invalid reasoning effort");
            if (n < 1 or n > 100) return p.fail("reasoning effort must be between 1 and 100");
            try p.text.print(a, "Reasoning Effort: {d} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", .{n});
        }
        const content = m.strField("content") orelse "";
        if (system) {
            try p.literal(content);
            const offered: Value = m.firstTruthy(&.{"tools"}) orelse if (i == 0) tools else .null;
            if (offered.truthy()) try p.schemas(offered);
            if (m.firstTruthy(&.{"response_format"})) |schema| {
                try p.literal("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                try p.literal(try json.stringify(a, schema, .{ .ascii = false }));
            }
        } else if (t.user) {
            try p.user(t);
        } else if (roleIs(m, "latest_reminder")) {
            try p.control("<｜latest_reminder｜>");
            try p.literal(content);
        } else if (roleIs(m, "assistant")) {
            const task_output = i > 0 and list[i - 1].msg.field("task") != null;
            if (o.enable_thinking and !task_output and (!drop or last_user == null or i > last_user.?)) {
                try p.assistant(m.strField("reasoning_content") orelse "");
                try p.control("</think>");
            }
            try p.assistant(content);
            if (m.firstTruthy(&.{"tool_calls"})) |calls| try p.calls(calls);
            if (!json.truthyField(m, "wo_eos")) try p.control("<｜end▁of▁sentence｜>");
        } else return p.fail("unknown DeepSeek message role");

        const last = i + 1 == list.len;
        if (!last and !roleIs(list[i + 1].msg, "assistant") and !roleIs(list[i + 1].msg, "latest_reminder")) continue;
        if (m.field("task")) |task| {
            const name = task.str() orelse return p.fail("invalid DeepSeek task");
            if (eql(u8, name, "action")) try p.header(o.enable_thinking);
            inline for (.{ "action", "query", "authority", "domain", "title", "read_url" }) |key| {
                if (eql(u8, name, key)) {
                    try p.control("<｜" ++ key ++ "｜>");
                    break;
                }
            } else return p.fail("invalid DeepSeek task");
        } else if ((t.user or (system and i > 0)) and (!last or o.add_generation_prompt)) {
            try p.header(o.enable_thinking and (!drop or last_user == null or i >= last_user.?));
        }
    }
    return p;
}
