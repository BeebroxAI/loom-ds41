//! TF_DS_ZIP_CLOCKS=1 (any rank, its own): the GPU's time by phase of the served prompt chunks, the zipped ones
//! (Model.fillSplit) apart from the whole ones (fillWhole: a prompt's tail). Timing events are recorded on the stream
//! between the steps as they are queued, so a phase's time is its kernels' and whatever the GPU waited before them
//! (a gather's phase: the collect's wait for the wire and the next one's staging). No chunk waits for its clocks: a
//! chunk's events are read when their set comes round again, eight chunks on (the host queues at most a few chunks
//! ahead of the GPU, so that read finds them done), and at the pass's end.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");

pub const Phase = enum(u8) { gap, embed, eg_rows, eg_sum, eg_gate, x_engram, mix_attn, attn, x_attn, mix_ffn, route, moe_gate, moe_prod, moe_down, moe_whole, x_moe, cut, head };
pub const names = @typeInfo(Phase).@"enum".field_names;
pub const Kind = enum(u1) { zipped, whole };
const kinds = [_][]const u8{ "zipped", "whole" };

/// The phase a gather's wait is counted under, by the site of the gather that ended.
pub fn gatherPhase(p: coll.Phase) Phase {
    return switch (p) {
        .prompt_engram => .x_engram,
        .prompt_attn => .x_attn,
        else => .x_moe,
    };
}

pub const Clock = struct {
    const sets = 8;
    const max_marks = 1024;
    gpa: std.mem.Allocator,
    events: []gpu.Event,
    phase: []Phase,
    n: [sets]usize = @splat(0),
    kind: [sets]Kind = @splat(.zipped),
    cur: usize = 0,
    ms: [2][names.len]f64 = .{ @splat(0), @splat(0) },
    chunks: [2]u64 = @splat(0),
    rows: [2]u64 = @splat(0),
    lost: u64 = 0, // marks past a set's room

    pub fn init(gpa: std.mem.Allocator, d: *const gpu.Driver) !Clock {
        const ev = try gpa.alloc(gpu.Event, sets * max_marks);
        errdefer gpa.free(ev);
        const ph = try gpa.alloc(Phase, sets * max_marks);
        errdefer gpa.free(ph);
        var made: usize = 0;
        errdefer for (ev[0..made]) |*x| x.deinit();
        for (ev) |*x| {
            x.* = try gpu.Event.init(d, true);
            made += 1;
        }
        return .{ .gpa = gpa, .events = ev, .phase = ph };
    }

    pub fn deinit(t: *Clock) void {
        for (t.events) |*x| x.deinit();
        t.gpa.free(t.events);
        t.gpa.free(t.phase);
    }

    /// A chunk of `rows` begins: the chunk before's last interval is the GPU's wait for this one's first step.
    pub fn begin(t: *Clock, s: gpu.Stream, kind: Kind, rows: usize) !void {
        if (t.n[t.cur] != 0) try t.mark(s, .gap);
        t.cur = (t.cur + 1) % sets;
        try t.read(t.cur);
        t.kind[t.cur] = kind;
        t.chunks[@backingInt(kind)] += 1;
        t.rows[@backingInt(kind)] += rows;
        try t.mark(s, .gap);
    }

    /// The steps queued since the mark before this one are phase `p`'s.
    pub fn mark(t: *Clock, s: gpu.Stream, p: Phase) !void {
        const k = t.cur;
        if (t.n[k] == max_marks) {
            t.lost += 1;
            return;
        }
        const at = k * max_marks + t.n[k];
        try t.events[at].record(s);
        t.phase[at] = p;
        t.n[k] += 1;
    }

    fn read(t: *Clock, k: usize) !void {
        const n = t.n[k];
        t.n[k] = 0;
        if (n < 2) return;
        const ev = t.events[k * max_marks ..][0..n];
        try ev[n - 1].synchronize();
        const into = &t.ms[@backingInt(t.kind[k])];
        for (1..n) |i| into[@backingInt(t.phase[k * max_marks + i])] += try gpu.Event.elapsedMs(ev[i - 1], ev[i]);
    }

    /// The pass ended: every chunk's clocks read (the last chunk's waited for), one stderr line a kind, then cleared.
    pub fn report(t: *Clock, rank: u32) void {
        if (t.chunks[0] + t.chunks[1] == 0) return;
        for (0..sets) |i| t.read((t.cur + 1 + i) % sets) catch {};
        var buf: [4096]u8 = undefined;
        var at: usize = 0;
        for (kinds, 0..) |kind, k| {
            if (t.chunks[k] == 0) continue;
            at += (std.fmt.bufPrint(buf[at..], "{{\"rank\": {d}, \"zip_clocks\": \"{s}\", \"chunks\": {d}, \"rows\": {d}, \"lost\": {d}, \"ms\": {{", .{ rank, kind, t.chunks[k], t.rows[k], t.lost }) catch return).len;
            var first = true;
            for (names, 0..) |name, i| {
                if (t.ms[k][i] == 0) continue;
                at += (std.fmt.bufPrint(buf[at..], "{s}\"{s}\": {d:.2}", .{ if (first) "" else ", ", name, t.ms[k][i] }) catch return).len;
                first = false;
            }
            at += (std.fmt.bufPrint(buf[at..], "}}}}\n", .{}) catch return).len;
        }
        std.debug.print("{s}", .{buf[0..at]});
        t.ms = .{ @splat(0), @splat(0) };
        t.chunks = @splat(0);
        t.rows = @splat(0);
        t.lost = 0;
    }
};
