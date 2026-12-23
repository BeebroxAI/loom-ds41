//! Mixture88 1214 depth two: preserve the input to layer 24 and apply entry.p1
//! to the result of layer 35. Both TP ranks own complete, identical HC rows.
//! Slider Looped 1214 also saves pass-0's (s_0, pre_0) before enter overwrites it,
//! so loop_exit can apply LoopCD and freeze skipped rows before coda L36..39.
const std = @import("std");
const gpu = @import("gpu");
const lora = @import("lora.zig");

const hidden = 5120;
const hc = 4;
const rank = 128;
const h_bytes = hc * hidden * @sizeOf(u16);
const pre_bytes = hc * @sizeOf(f32);
const b_offset = 2 * hidden * rank * @sizeOf(f32);
const gs_offset = b_offset + rank * hidden * @sizeOf(f32);
const gm_offset = gs_offset + hc * hidden * @sizeOf(f32);
const anchor_offset = gm_offset + hc * hidden * @sizeOf(f32);
const tile_rows = 128;

const Entry = struct {
    a: []align(1) const f32,
    b: []align(1) const f32,
    gs: []align(1) const f32,
    gm: []align(1) const f32,

    fn read(file: *const lora.Tensors, comptime prefix: []const u8) !Entry {
        return .{
            .a = try file.matrix(prefix ++ "a", 2 * hidden, rank),
            .b = try file.matrix(prefix ++ "b", rank, hidden),
            .gs = try file.matrix(prefix ++ "gs", hc, hidden),
            .gm = try file.matrix(prefix ++ "gm", hc, hidden),
        };
    }
};

pub const Workspace = struct {
    storage: gpu.DeviceBuffer,
    max_rows: usize,
    anchor: u64,
    lag: u64,
    pair: u64,
    mid: u64,
    ratio: u64,
    s_first: u64,
    pre_first: u64,
    capture: gpu.Function,
    norm: gpu.Function,
    down: gpu.Function,
    up: gpu.Function,
    first_fn: gpu.Function,
    exit_fn: gpu.Function,

    /// entry_sha comes from the already SHA-256 authenticated loop.json of the adapter.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, kit: *const gpu.Kit, dir: []const u8, max_rows: usize, entry_sha: []const u8) !Workspace {
        if (max_rows == 0 or max_rows > std.math.maxInt(u16)) return error.BadAdapterGeometry;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const bytes = try lora.checked(a, io, dir, "entry.safetensors", entry_sha, 16 << 20);
        const file = try lora.Tensors.parse(a, bytes, 8);
        const entry = try Entry.read(&file, "entry.p1.");
        _ = try Entry.read(&file, "entry.p2."); // validated, not used at depth two

        // Only the BF16 anchor and F32 lag must survive across the entire
        // core. Reuse a tile of normalized pairs and projections in stream order.
        const streams = @as(usize, @min(tile_rows, max_rows)) * hc;
        const lag_offset = anchor_offset + max_rows * h_bytes;
        const pair_offset = lag_offset + max_rows * pre_bytes;
        const mid_offset = pair_offset + streams * 2 * hidden * @sizeOf(f32);
        const ratio_offset = mid_offset + streams * rank * @sizeOf(f32);
        const s_first_offset = std.mem.alignForward(usize, ratio_offset + streams * @sizeOf(f32), 64);
        const pre_first_offset = s_first_offset + max_rows * h_bytes;
        var storage = try gpu.DeviceBuffer.alloc(d, pre_first_offset + max_rows * pre_bytes);
        errdefer storage.free();
        const at = try a.alloc(f32, entry.a.len);
        for (0..rank) |j| {
            for (0..2 * hidden) |i| at[j * 2 * hidden + i] = entry.a[i * rank + j];
        }
        try storage.upload(0, std.mem.sliceAsBytes(at));
        try storage.upload(b_offset, std.mem.sliceAsBytes(entry.b));
        try storage.upload(gs_offset, std.mem.sliceAsBytes(entry.gs));
        try storage.upload(gm_offset, std.mem.sliceAsBytes(entry.gm));
        return .{
            .storage = storage,
            .max_rows = max_rows,
            .anchor = storage.ptr + anchor_offset,
            .lag = storage.ptr + lag_offset,
            .pair = storage.ptr + pair_offset,
            .mid = storage.ptr + mid_offset,
            .ratio = storage.ptr + ratio_offset,
            .s_first = storage.ptr + s_first_offset,
            .pre_first = storage.ptr + pre_first_offset,
            .capture = try kit.function("loom.workspace_save", &.{}),
            .norm = try kit.function("loom.workspace_norm", &.{}),
            .down = try kit.function("loom.workspace_down", &.{}),
            .up = try kit.function("loom.workspace_up", &.{}),
            .first_fn = try kit.function("loom.loop_save_first", &.{}),
            .exit_fn = try kit.function("loom.loop_exit", &.{}),
        };
    }

    pub fn deinit(self: *Workspace) void {
        self.storage.free();
        self.* = undefined;
    }

    fn launch(f: gpu.Function, s: gpu.Stream, groups: u32, rows: usize, threads: u32, ptrs: []const u64) !void {
        var args: gpu.Args = .{};
        args.add(@as(u32, hidden));
        for (ptrs) |ptr| args.add(ptr);
        try gpu.launch.launch(f, .{ .grid = .{ .x = groups, .y = @intCast(rows) }, .block = .{ .x = threads } }, s, &args);
    }

    /// One outstanding anchor per model stream. Both visits require the
    /// materialized HC post, not the pending gathered FFN contribution.
    pub fn save(self: *const Workspace, s: gpu.Stream, h: u64, pre: u64, rows: usize) !void {
        if (rows == 0 or rows > self.max_rows) return error.BadAdapterGeometry;
        try launch(self.capture, s, hc, rows, 256, &.{ h, pre, self.anchor, self.lag });
    }

    /// Preserve pass-0 core exit (s_0, pre_0) before enter rewrites (h, pre).
    pub fn saveFirst(self: *const Workspace, s: gpu.Stream, h: u64, pre: u64, rows: usize) !void {
        if (rows == 0 or rows > self.max_rows) return error.BadAdapterGeometry;
        try launch(self.first_fn, s, hc, rows, 256, &.{ h, pre, self.s_first, self.pre_first });
    }

    pub fn enter(self: *const Workspace, s: gpu.Stream, h: u64, pre: u64, rows: usize) !void {
        if (rows == 0 or rows > self.max_rows) return error.BadAdapterGeometry;
        const w = self.storage.ptr;
        var start: usize = 0;
        while (start < rows) : (start += tile_rows) {
            const n = @min(tile_rows, rows - start);
            const anchor = self.anchor + start * h_bytes;
            const state = h + start * h_bytes;
            try launch(self.norm, s, hc, n, 256, &.{ anchor, state, self.lag + start * pre_bytes, pre + start * pre_bytes, self.pair, self.ratio });
            try launch(self.down, s, rank, n, 256, &.{ self.pair, w, self.mid });
            try launch(self.up, s, hidden / 32, n, 128, &.{ self.mid, w + b_offset, w + gs_offset, w + gm_offset, anchor, self.pair, self.ratio, state });
        }
    }

    /// Between pass 2's core exit and coda L36: LoopCD for looped rows, bitwise pass-0 freeze for skipped rows.
    pub fn exit(self: *const Workspace, s: gpu.Stream, h: u64, pre: u64, mask: u64, rows: usize, omega: f32) !void {
        if (rows == 0 or rows > self.max_rows or mask == 0) return error.BadAdapterGeometry;
        var args: gpu.Args = .{};
        args.add(@as(u32, hidden));
        args.add(h);
        args.add(pre);
        args.add(self.s_first);
        args.add(self.pre_first);
        args.add(mask);
        args.add(omega);
        args.add(@as(u32, 0));
        try gpu.launch.launch(self.exit_fn, .{ .grid = .{ .x = hc, .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &args);
    }
};
