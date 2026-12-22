//! A DeepSeek-V4.1 reply read as the official encoder reads it (deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa
//! encoding/encoding.py parse_message_from_completion_text and parse_tool_calls), for the DeepSeek-V4.1 dialect
//! (messages.dialectOf): the integration owner's decision U40, the reply-side twin of U38/U39. The reasoning runs to
//! </think> (thinking mode), the content to the calls block's "\n\n<｜DSML｜ calls" (only that separator left out, nothing
//! trimmed), and every invoke of the block is a call whatever the request offered, its qualified name kept until
//! OpenAI serialization and its arguments the encoder's JSON text (decode_dsml_to_arguments: a string="true"
//! value json.dumps'd with ensure_ascii=False, a string="false" one as written). Where the encoder raises (a block it
//! cannot read, text after it) the reply keeps that text as content and makes no call; a reply still thinking at its
//! end is all reasoning. Whole and streamed replies come from the same reading: `shown` is what a streamed reply may
//! show so far, always a prefix of what `parse` gives once it ends. Other dialects keep the served lane's reading
//! (reply_text, tool_parse, tool_stream; reply_parity.zig's record).
const std = @import("std");
const json = @import("json.zig");
const ids = @import("ids.zig");
const reply_text = @import("reply_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const think_end = "</think>";
/// encoding.py's tool_calls_start_token: "\n\n<" + dsml_token + tool_calls_block_name
pub const calls_start = "\n\n<\u{ff5c}DSML\u{ff5c} calls";
const calls_end = "</\u{ff5c}DSML\u{ff5c} calls>";
const invoke_start = "<\u{ff5c}DSML\u{ff5c} invoke";
const invoke_end = "</\u{ff5c}DSML\u{ff5c} invoke";
const param_start = "<\u{ff5c}DSML\u{ff5c} parameter";
const param_end = "/\u{ff5c}DSML\u{ff5c} parameter";

pub const Call = struct { name: []const u8, arguments: []const u8 };
pub const Parsed = struct { reasoning: []const u8, content: []const u8, calls: []const Call };

/// _read_until_stop: the text from `at` to the earliest of `stops` (its index), and where reading goes on.
const Read = struct { content: []const u8, next: usize, stop: ?usize };

fn readUntil(text: []const u8, at: usize, stops: []const []const u8) Read {
    var best: ?usize = null;
    var which: ?usize = null;
    for (stops, 0..) |s, i| if (std.mem.indexOfPos(u8, text, at, s)) |p| if (best == null or p < best.?) {
        best = p;
        which = i;
    };
    const p = best orelse return .{ .content = text[at..], .next = text.len, .stop = null };
    return .{ .content = text[at..p], .next = p + stops[which.?].len, .stop = which };
}

/// The reply's reasoning, content and calls (`thinking`: the prompt opened the think block).
pub fn parse(a: Allocator, text: []const u8, thinking: bool) Allocator.Error!Parsed {
    var at: usize = 0;
    var reasoning: []const u8 = "";
    if (thinking) {
        const r = readUntil(text, 0, &.{ think_end, calls_start });
        reasoning = r.content;
        if (r.stop == null) return .{ .reasoning = reasoning, .content = "", .calls = &.{} }; // still thinking
        // DSML before </think> is invalid, not a request to execute a tool.
        if (r.stop.? == 1) return .{ .reasoning = text, .content = "", .calls = &.{} };
        at = r.next;
    }
    const c = readUntil(text, at, &.{calls_start});
    if (c.stop == null) return .{ .reasoning = reasoning, .content = c.content, .calls = &.{} };
    return block(a, text, reasoning, c.content, c.next, at);
}

/// The calls block from `at` (past calls_start); a block the encoder cannot read leaves text[raw..] as the content.
fn block(a: Allocator, text: []const u8, reasoning: []const u8, content: []const u8, at: usize, raw: usize) Allocator.Error!Parsed {
    const calls = parseCalls(a, text, at) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Format => return .{ .reasoning = reasoning, .content = text[raw..], .calls = &.{} },
    };
    return .{ .reasoning = reasoning, .content = content, .calls = calls };
}

/// parse_tool_calls from `at`, then nothing but the end (the caller's tool_ends_text check).
fn parseCalls(a: Allocator, text: []const u8, start: usize) (Allocator.Error || error{Format})![]const Call {
    var calls: std.ArrayList(Call) = .empty;
    var at = start;
    while (at < text.len) {
        const r = readUntil(text, at, &.{ invoke_start, calls_end });
        if (!std.mem.eql(u8, r.content, ">\n")) return error.Format;
        at = r.next;
        if (r.stop == null) return error.Format;
        if (r.stop.? == 1) break;
        const n = readUntil(text, at, &.{ param_start, invoke_end });
        at = n.next;
        const name = toolName(n.content) orelse return error.Format;
        if (std.mem.indexOf(u8, name, "::")) |sep| if (std.mem.indexOf(u8, name[sep + 2 ..], "::") != null) return error.Format;
        var keys: std.ArrayList([]const u8) = .empty;
        var args: std.ArrayList(u8) = .empty;
        try args.append(a, '{');
        var stop = n.stop;
        while (stop != null and stop.? == 0) {
            const pc = readUntil(text, at, &.{param_end});
            at = pc.next;
            const p = param(pc.content) orelse return error.Format;
            for (keys.items) |k| if (std.mem.eql(u8, k, p.name)) return error.Format; // a duplicate parameter
            try keys.append(a, p.name);
            if (keys.items.len > 1) try args.appendSlice(a, ", ");
            try args.appendSlice(a, try json.stringify(a, .{ .string = p.name }, .{ .ascii = false }));
            try args.appendSlice(a, ": ");
            try args.appendSlice(a, if (p.string) try json.stringify(a, .{ .string = p.value }, .{ .ascii = false }) else p.value);
            const sep = readUntil(text, at, &.{ param_start, invoke_end });
            if (!std.mem.eql(u8, sep.content, ">\n")) return error.Format;
            at = sep.next;
            stop = sep.stop;
        }
        if (stop == null) return error.Format;
        try args.append(a, '}');
        try calls.append(a, .{ .name = name, .arguments = args.items });
    }
    if (at != text.len) return error.Format; // text after the block
    return calls.items;
}

/// Python's \s for the bytes a name line may start with.
fn pySpace(c: u8) bool {
    return c == ' ' or (c >= '\t' and c <= '\r') or (c >= 0x1c and c <= 0x1f);
}

/// ^\s*name="(.*?)">\n$ (DOTALL; $ also before a final newline).
fn toolName(s: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < s.len and pySpace(s[i])) i += 1;
    const r = s[i..];
    if (!std.mem.startsWith(u8, r, "name=\"")) return null;
    const body = r[6..];
    if (std.mem.endsWith(u8, body, "\">\n\n")) return body[0 .. body.len - 4];
    if (std.mem.endsWith(u8, body, "\">\n")) return body[0 .. body.len - 3];
    return null;
}

/// ^ name="(.*?)" string="(true|false)">(.*?)<$ (DOTALL; $ also before a final newline).
const Parameter = struct { name: []const u8, string: bool, value: []const u8 };

fn paramHeader(s: []const u8) ?Parameter {
    if (!std.mem.startsWith(u8, s, " name=\"")) return null;
    const r = s[7..];
    const t = std.mem.indexOf(u8, r, "\" string=\"true\">");
    const f = std.mem.indexOf(u8, r, "\" string=\"false\">");
    const is_true = t != null and (f == null or t.? < f.?);
    const at = (if (is_true) t else f) orelse return null;
    const rest = r[at + (if (is_true) "\" string=\"true\">".len else "\" string=\"false\">".len) ..];
    return .{ .name = r[0..at], .string = is_true, .value = rest };
}

fn param(s: []const u8) ?Parameter {
    var p = paramHeader(s) orelse return null;
    const rest = p.value;
    p.value = if (std.mem.endsWith(u8, rest, "<")) rest[0 .. rest.len - 1] else if (std.mem.endsWith(u8, rest, "<\n")) rest[0 .. rest.len - 2] else return null;
    return p;
}

/// What a streamed reply may show of `text` so far: the reasoning and content no later text changes (an end that
/// could still begin </think> or the calls block held back).
pub fn shown(text: []const u8, thinking: bool) struct { reasoning: []const u8, content: []const u8, calls_at: ?usize = null } {
    var at: usize = 0;
    var reasoning: []const u8 = "";
    if (thinking) {
        const r = readUntil(text, 0, &.{ think_end, calls_start });
        if (r.stop == null) {
            const held = @max(reply_text.partialTag(text, think_end), reply_text.partialTag(text, calls_start));
            return .{ .reasoning = text[0 .. text.len - held], .content = "" };
        }
        reasoning = r.content;
        if (r.stop.? == 1) return .{ .reasoning = reasoning, .content = "" };
        at = r.next;
    }
    const rest = text[at..];
    const c = readUntil(rest, 0, &.{calls_start});
    if (c.stop != null) return .{ .reasoning = reasoning, .content = c.content, .calls_at = at + c.next };
    return .{ .reasoning = reasoning, .content = rest[0 .. rest.len - reply_text.partialTag(rest, calls_start)] };
}

/// The calls as OpenAI tool calls, each with a fresh id.
pub fn openai(a: Allocator, calls: []const Call) Allocator.Error!?[]Value {
    if (calls.len == 0) return null;
    const out = try a.alloc(Value, calls.len);
    for (calls, out) |c, *slot| {
        const function = try json.newObject(a);
        try function.put(a, "name", .{ .string = c.name });
        try function.put(a, "arguments", .{ .string = c.arguments });
        const call = try json.newObject(a);
        try call.put(a, "id", .{ .string = try ids.make(a, "call_", 24) });
        try call.put(a, "type", .{ .string = "function" });
        try call.put(a, "function", .{ .object = function });
        slot.* = .{ .object = call };
    }
    return out;
}

/// encoding.py's tool_calls_to_openai_format. Translated APIs that only carry a
/// function name continue to receive namespace::name rather than losing the prefix.
pub fn separateNamespaces(a: Allocator, calls: []const Value) Allocator.Error!void {
    for (calls) |call| {
        const function = call.get("function").?.object;
        const name = function.get("name").?.string;
        const sep = std.mem.indexOf(u8, name, "::") orelse continue;
        try call.object.put(a, "namespace", .{ .string = name[0..sep] });
        try function.put(a, "name", .{ .string = name[sep + 2 ..] });
    }
}

/// Streaming DSML uses offsets into the growing decoder buffer, never borrowed
/// slices across commits. Only publish argument prefixes. Even a closed invoke
/// is provisional: a duplicate key or trailing text can invalidate the block.
pub const CallStream = struct {
    const wire = @import("tool_streaming.zig");
    const Prefix = struct {
        name: []const u8,
        args: std.ArrayList(u8) = .empty,
        emitted: usize = 0,
    };
    single: bool,
    start: ?usize = null,
    prefixes: std.ArrayList(Prefix) = .empty,
    state: enum { invoke, name, header, value, separator, done } = .invoke,
    pos: usize = 0,
    scanned: usize = 0,
    string: bool = false,

    pub fn started(s: *const CallStream) bool {
        return s.prefixes.items.len != 0 and s.prefixes.items[0].emitted != 0;
    }

    fn head(a: Allocator, name: []const u8, index: usize) !Value {
        const call = (try openai(a, &.{.{ .name = name, .arguments = "" }})).?;
        try separateNamespaces(a, call);
        return wire.headDelta(a, call[0], index);
    }

    fn flush(s: *CallStream, a: Allocator, out: *std.ArrayList(Value)) !void {
        const index = s.prefixes.items.len - 1;
        const p = &s.prefixes.items[index];
        if (p.emitted == 0) try out.append(a, try head(a, p.name, index));
        if (p.emitted != p.args.items.len) {
            // A later parameter can grow args before this batch reaches the sink.
            const bytes = try a.dupe(u8, p.args.items[p.emitted..]);
            try out.append(a, try wire.argumentDelta(a, index, bytes));
            p.emitted = p.args.items.len;
        }
    }

    /// `body` begins immediately after calls_start. Coalesce small token
    /// commits; the final parser handles short calls without a speculative delta.
    pub fn feed(s: *CallStream, a: Allocator, body: []const u8, out: *std.ArrayList(Value)) !void {
        if (s.state == .done or body.len < s.scanned + 256) return;
        s.scanned = body.len;
        while (true) switch (s.state) {
            .invoke, .separator => {
                const next = if (s.state == .invoke) invoke_start else param_start;
                const end = if (s.state == .invoke) calls_end else invoke_end;
                const rest = body[s.pos..];
                if (std.mem.startsWith(u8, rest, ">\n")) {
                    if (std.mem.startsWith(u8, rest[2..], next)) {
                        s.pos += 2 + next.len;
                        s.state = if (s.state == .invoke) .name else .header;
                        continue;
                    }
                    if (std.mem.startsWith(u8, rest[2..], end)) {
                        if (s.state == .invoke or s.single) {
                            s.state = .done;
                            return;
                        }
                        s.pos += 2 + end.len;
                        s.state = .invoke;
                        continue;
                    }
                }
                return;
            },
            .name => {
                const n = readUntil(body, s.pos, &.{ param_start, invoke_end });
                const stop = n.stop orelse return;
                const name = toolName(n.content) orelse return;
                if (std.mem.indexOf(u8, name, "::")) |sep| if (std.mem.indexOf(u8, name[sep + 2 ..], "::") != null) return;
                try s.prefixes.append(a, .{ .name = try a.dupe(u8, name) });
                try s.prefixes.items[s.prefixes.items.len - 1].args.append(a, '{');
                s.pos = n.next;
                if (stop == 1) {
                    try s.flush(a, out);
                    s.state = if (s.single) .done else .invoke;
                    if (s.single) return;
                } else s.state = .header;
            },
            .header => {
                const p = paramHeader(body[s.pos..]) orelse return;
                const args = &s.prefixes.items[s.prefixes.items.len - 1].args;
                if (args.items.len > 1) try args.appendSlice(a, ", ");
                try args.appendSlice(a, try json.stringify(a, .{ .string = p.name }, .{ .ascii = false }));
                try args.appendSlice(a, ": ");
                if (p.string) try args.append(a, '"');
                s.pos = body.len - p.value.len;
                s.string = p.string;
                s.state = .value;
            },
            .value => {
                const rest = body[s.pos..];
                const end = std.mem.indexOf(u8, rest, param_end);
                // The encoder accepts both < and <\n before the slash. Hold
                // either plus any incomplete UTF-8 DSML delimiter for next time.
                var len = end orelse rest.len - reply_text.partialTag(rest, param_end);
                if (std.mem.endsWith(u8, rest[0..len], "<\n")) len -= 2 else if (std.mem.endsWith(u8, rest[0..len], "<")) len -= 1 else if (end != null) return;
                const args = &s.prefixes.items[s.prefixes.items.len - 1].args;
                if (s.string) {
                    const encoded = try json.stringify(a, .{ .string = rest[0..len] }, .{ .ascii = false });
                    try args.appendSlice(a, encoded[1 .. encoded.len - 1]);
                    if (end != null) try args.append(a, '"');
                } else try args.appendSlice(a, rest[0..len]);
                try s.flush(a, out);
                if (end == null) {
                    s.pos += len;
                    return;
                }
                s.pos += end.? + param_end.len;
                s.state = .separator;
            },
            .done => return,
        };
    }

    /// Do not close ANY argument object until the canonical whole reply agrees
    /// with all streamed names and bytes. A broken stream must fail, not execute.
    pub fn finish(s: *const CallStream, a: Allocator, calls: []const Call, out: *std.ArrayList(Value)) !bool {
        const selected = if (s.single and calls.len > 1) calls[0..1] else calls;
        if (selected.len < s.prefixes.items.len) return false;
        for (s.prefixes.items, selected[0..s.prefixes.items.len]) |p, c| {
            if (!std.mem.eql(u8, p.name, c.name) or !std.mem.startsWith(u8, c.arguments, p.args.items[0..p.emitted])) return false;
        }
        for (selected, 0..) |c, i| {
            const sent = if (i < s.prefixes.items.len) s.prefixes.items[i].emitted else 0;
            if (sent == 0) try out.append(a, try head(a, c.name, i));
            try out.append(a, try wire.argumentDelta(a, i, c.arguments[sent..]));
        }
        return true;
    }
};

// -- the encoder's own renderings (encoding.py render_message of an assistant message after a user one) ------------

const D = "\u{ff5c}DSML\u{ff5c}";
const weather = "Checking.\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"get_weather\">\n<" ++ D ++ " parameter name=\"location\" string=\"true\">Paris</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";

test "a reply with reasoning, content and a call reads as the encoder reads it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parse(a, "Let me check the weather.</think>" ++ weather, true);
    try std.testing.expectEqualStrings("Let me check the weather.", p.reasoning);
    try std.testing.expectEqualStrings("Checking.", p.content);
    try std.testing.expectEqual(@as(usize, 1), p.calls.len);
    try std.testing.expectEqualStrings("get_weather", p.calls[0].name);
    try std.testing.expectEqualStrings("{\"location\": \"Paris\"}", p.calls[0].arguments);
    // chat mode: no reasoning, the same content and call
    const c = try parse(a, weather, false);
    try std.testing.expectEqualStrings("", c.reasoning);
    try std.testing.expectEqualStrings("Checking.", c.content);
    try std.testing.expectEqualStrings("{\"location\": \"Paris\"}", c.calls[0].arguments);
}

test "nothing trimmed, every value kind, empty arguments, namespaced names, DSML-like values" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parse(a, "\nlead </think>\n  answer\n\n", true);
    try std.testing.expectEqualStrings("\nlead ", p.reasoning);
    try std.testing.expectEqualStrings("\n  answer\n\n", p.content);
    // two calls: every JSON kind written raw (string="false"), a string with quotes and newlines escaped as
    // json.dumps(ensure_ascii=False) escapes it; then an empty invoke (the encoder's "\n\n" body) of a namespaced tool
    const two = "\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"search\">\n<" ++ D ++ " parameter name=\"query\" string=\"true\">say \"hi\"\n\u{e9} </" ++ D ++ " invoke></" ++ D ++ " parameter>\n<" ++
        D ++ " parameter name=\"n\" string=\"false\">1e22</" ++ D ++ " parameter>\n<" ++ D ++ " parameter name=\"tags\" string=\"false\">[\"a\", null]</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n<" ++
        D ++ " invoke name=\"ns1::lookup\">\n\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";
    const q = try parse(a, two, false);
    try std.testing.expectEqualStrings("", q.content);
    try std.testing.expectEqual(@as(usize, 2), q.calls.len);
    try std.testing.expectEqualStrings("{\"query\": \"say \\\"hi\\\"\\n\u{e9} </" ++ D ++ " invoke>\", \"n\": 1e22, \"tags\": [\"a\", null]}", q.calls[0].arguments);
    try std.testing.expectEqualStrings("ns1::lookup", q.calls[1].name);
    try std.testing.expectEqualStrings("{}", q.calls[1].arguments);
    const calls = (try openai(a, q.calls)).?;
    try separateNamespaces(a, calls);
    try std.testing.expectEqualStrings("ns1", calls[1].strField("namespace").?);
    try std.testing.expectEqualStrings("lookup", calls[1].get("function").?.strField("name").?);
    const deltas = try @import("tool_streaming.zig").deltas(a, calls);
    const second = deltas[2].get("tool_calls").?.array[0];
    try std.testing.expectEqual(@as(i64, 1), second.get("index").?.int64().?);
    try std.testing.expectEqualStrings("ns1", second.strField("namespace").?);
    try std.testing.expectEqualStrings("lookup", second.get("function").?.strField("name").?);
    try std.testing.expectEqualStrings("{}", deltas[3].get("tool_calls").?.array[0].get("function").?.strField("arguments").?);
}

test "what the encoder rejects stays text; a reply still thinking is all reasoning" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // a block cut off by the length: the content from the separator on, no call
    const cut = weather[0 .. weather.len - 20];
    const p = try parse(a, cut, false);
    try std.testing.expectEqualStrings(cut, p.content);
    try std.testing.expectEqual(@as(usize, 0), p.calls.len);
    // text after the block
    const after = try parse(a, weather ++ " more", false);
    try std.testing.expectEqualStrings(weather ++ " more", after.content);
    // a duplicate parameter
    const dup = "\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"f\">\n<" ++ D ++ " parameter name=\"x\" string=\"true\">1</" ++ D ++ " parameter>\n<" ++ D ++ " parameter name=\"x\" string=\"true\">2</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";
    try std.testing.expectEqual(@as(usize, 0), (try parse(a, dup, false)).calls.len);
    const thinking = try parse(a, "still going", true);
    try std.testing.expectEqualStrings("still going", thinking.reasoning);
    try std.testing.expectEqualStrings("", thinking.content);
    const unclosed = try parse(a, weather, true);
    try std.testing.expectEqualStrings(weather, unclosed.reasoning);
    try std.testing.expectEqual(@as(usize, 0), unclosed.calls.len);
}

test "a streamed reply shows a prefix of the final reading at every cut" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const full = "think\n\n</think>Checking.\n\n" ++ weather[11..];
    const end = try parse(a, full, true);
    var cut: usize = 0;
    while (cut <= full.len) : (cut += 1) {
        const s = shown(full[0..cut], true);
        try std.testing.expect(std.mem.startsWith(u8, end.reasoning, s.reasoning));
        try std.testing.expect(std.mem.startsWith(u8, end.content, s.content));
    }
    // the separator is held back while it could begin the calls block, and shown when it does not
    try std.testing.expectEqualStrings("answer", shown("answer\n\n<", false).content);
    try std.testing.expectEqualStrings("answer\n\nmore", shown("answer\n\nmore", false).content);
    try std.testing.expectEqualStrings("almost", shown("almost</th", true).reasoning);
}

const streamed_prefix = "\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"files::write\">\n<" ++ D ++ " parameter name=\"html\" string=\"true\">";
const streamed_suffix = "</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";

test "DSML argument deltas precede the close and reassemble exactly across UTF-8, quotes, split tags and parallel calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pad = &@as([600]u8, @splat('z'));
    const payload = pad ++ "<body>\\\"\n桜</body>\t" ++ pad;
    const prefix = "work</think>Plan" ++ streamed_prefix ++ payload;
    const full = prefix ++ "</" ++ D ++ " parameter>\n<" ++ D ++ " parameter name=\"data\" string=\"false\">[1, 2, null]</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n<" ++ D ++ " invoke name=\"second\">\n<" ++ D ++ " parameter name=\"z\" string=\"true\">" ++ payload ++ streamed_suffix;
    const parsed = try parse(a, full, true);
    try std.testing.expectEqual(@as(usize, 2), parsed.calls.len);
    const start = shown(prefix, true).calls_at.?;
    try std.testing.expect(shown("thought" ++ streamed_prefix, true).calls_at == null);
    for ([_]bool{ false, true }) |single| {
        var stream: CallStream = .{ .single = single };
        var out: std.ArrayList(Value) = .empty;
        for (start..full.len + 1) |cut| {
            if (cut < full.len and full[cut] & 0xc0 == 0x80) continue;
            try stream.feed(a, full[start..cut], &out);
            if (cut == prefix.len) {
                try std.testing.expect(out.items.len > 2);
                const first = out.items[0].get("tool_calls").?.array[0];
                try std.testing.expectEqualStrings("files", first.strField("namespace").?);
                try std.testing.expectEqualStrings("write", first.get("function").?.strField("name").?);
            }
        }
        const before = out.items.len;
        try std.testing.expect(try stream.finish(a, parsed.calls, &out));
        var args: [2]std.ArrayList(u8) = .{ .empty, .empty };
        var heads = [_]usize{ 0, 0 };
        for (out.items, 0..) |d, n| {
            const item = d.get("tool_calls").?.array[0];
            const i: usize = @intCast(item.get("index").?.int64().?);
            if (item.get("id") != null) heads[i] += 1;
            const part = item.get("function").?.strField("arguments").?;
            try std.testing.expect(std.unicode.utf8ValidateSlice(part));
            try args[i].appendSlice(a, part);
            if (n < before) try std.testing.expect(args[i].items.len < parsed.calls[i].arguments.len);
        }
        try std.testing.expectEqual(@as(usize, 1), heads[0]);
        try std.testing.expectEqualStrings(parsed.calls[0].arguments, args[0].items);
        try std.testing.expectEqual(@as(usize, @intFromBool(!single)), heads[1]);
        try std.testing.expectEqualStrings(if (single) "" else parsed.calls[1].arguments, args[1].items);
    }
}

test "DSML long provisional calls never commit on truncation, duplicate keys or trailing text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = streamed_prefix ++ &@as([700]u8, @splat('x'));
    const dup = body ++ "</" ++ D ++ " parameter>\n<" ++ D ++ " parameter name=\"html\" string=\"true\">x" ++ streamed_suffix;
    for ([_][]const u8{ body, dup, body ++ streamed_suffix ++ "extra" }) |text| {
        var stream: CallStream = .{ .single = false };
        var out: std.ArrayList(Value) = .empty;
        try stream.feed(a, text[calls_start.len..], &out);
        try std.testing.expect(stream.started());
        const parsed = try parse(a, text, false);
        out.clearRetainingCapacity();
        try std.testing.expect(!try stream.finish(a, parsed.calls, &out));
        try std.testing.expectEqual(@as(usize, 0), out.items.len);
    }
}
