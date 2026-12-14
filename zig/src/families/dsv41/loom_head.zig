//! Exercise the serving dispatch, the largest scratch boundary (505 strips),
//! and a complete rank-local top-1 decision without loading 99 GiB of experts.
const std = @import("std");
const gpu = @import("gpu");
const cache = @import("rank_cache.zig");
const weights = @import("weights.zig");
const linear = @import("exl3_linear.zig");
const loom = @import("loom.zig");
const k = 5120;
const n = 64640;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 4) return error.ExpectedKitCacheDirRank;
    const rank = try std.fmt.parseInt(u32, args[3], 10);
    if (rank > 1) return error.ExpectedTP2;
    var dir = try std.Io.Dir.cwd().openDir(io, args[2], .{ .iterate = true });
    defer dir.close(io);
    const name = try cache.find(a, io, dir, rank, 2);
    var ix = try cache.open(init.gpa, io, dir, name);
    defer ix.deinit();
    const file = try dir.openFile(io, name, .{});
    defer file.close(io);
    const src: weights.Source = .{ .cache = .{ .file = file, .io = io, .index = &ix } };
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    const kit = try gpu.Kit.open(init.gpa, io, &d, args[1], caps.archName(), .{ .vision = false, .embedded = &loom.images });
    defer kit.deinit();
    var kernels = try @import("hip_load.zig").exl3Linear(kit);
    defer kernels.unload();
    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();

    const cols = [2]usize{ rank * n, (rank + 1) * n };
    var key: [128]u8 = undefined;
    var parts: [3]gpu.DeviceBuffer = undefined;
    var loaded: usize = 0;
    defer for (parts[0..loaded]) |*p| p.free();
    for ([_][]const u8{ "tr", "suh", "svh" }, [_]usize{ k * n * 6 / 8, k * 2, n * 2 }, 0..) |part, len, i| {
        const bytes = try init.gpa.alloc(u8, len);
        defer init.gpa.free(bytes);
        try src.read(try @import("plan.zig").partKey(&key, "head", cols, null, part), bytes);
        if (i == 0) {
            const strips = try init.gpa.alloc(u8, len);
            defer init.gpa.free(strips);
            weights.strips(bytes, strips, k / 16, n / 16, 192);
            parts[i] = try gpu.DeviceBuffer.fromHost(&d, strips);
        } else parts[i] = try gpu.DeviceBuffer.fromHost(&d, bytes);
        loaded += 1;
    }
    const emb = ix.get("embed.weight|None") orelse return error.MissingEmbedding;
    var row: [k * 2]u8 = undefined;
    if (try file.readPositionalAll(io, &row, emb.offset) != row.len) return error.ShortRead;
    var x = try gpu.DeviceBuffer.fromHost(&d, &row);
    defer x.free();
    var xh = try gpu.DeviceBuffer.alloc(&d, row.len);
    defer xh.free();
    const batch = 5;
    var out = try gpu.DeviceBuffer.alloc(&d, batch * n * 4);
    defer out.free();
    const call: linear.Call = .{
        .layer = .{ .words = parts[0].ptr, .suh = parts[1].ptr, .svh = parts[2].ptr, .k = k, .n = n, .k2 = 12 },
        .x = x.ptr, .ldx = k, .x_dtype = .bf16, .xh = xh.ptr, .y = out.ptr, .ldy = n, .y_dtype = .f32, .counters = 0,
    };
    const ref = try a.alloc(f32, n);
    const got = try a.alloc(f32, n);
    try linear.rotMany(&kernels, s, &.{call}, 1, false);
    // The full head has SK=1, hence neither counters nor split scratch.
    try linear.glinear(&kernels, s, &.{call}, 1, 0, false, false);
    try s.synchronize();
    try out.download(0, std.mem.sliceAsBytes(ref));
    try gpu.fill8Async(&d, s.handle, out.ptr, 0xff, out.len);
    kernels.loom = try loom.Kernels.load(kit);
    const before = gpu.launch.count;
    try linear.glinear(&kernels, s, &.{call}, 1, 0, false, false);
    try s.synchronize();
    if (gpu.launch.count - before != 2) return error.MissedLoomDispatch;
    try out.download(0, std.mem.sliceAsBytes(got));
    var delta: f64 = 0;
    var norm: f64 = 0;
    var best: usize = 0;
    var expected: usize = 0;
    for (got, ref, 0..) |v, r, i| {
        if (!std.math.isFinite(v) or !std.math.isFinite(r)) return error.NonFinite;
        if (v > got[best]) best = i;
        if (r > ref[expected]) expected = i;
        delta += @as(f64, v - r) * (v - r);
        norm += @as(f64, r) * r;
    }
    if (norm == 0 or delta != 0 or best != expected) return error.HeadMismatch;

    // Both shards, without a network: exercise the exact candidate layout
    // and reuse the logits buffer for the merged ID just as verify does.
    const stride = loom.Kernels.candidate_words * 4;
    var gathered = try gpu.DeviceBuffer.alloc(&d, batch * 2 * stride);
    defer gathered.free();
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    const Case = struct { first: f32, left: f32, right: f32, last: f32, want: u32 };
    const cases = [_]Case{
        .{ .first = -inf, .left = 7, .right = 7, .last = 7, .want = n - 1 },
        .{ .first = -inf, .left = -1, .right = nan, .last = 8, .want = 2 * n - 1 },
        .{ .first = nan, .left = 1, .right = inf, .last = 9, .want = 0 },
        .{ .first = -inf, .left = -inf, .right = -inf, .last = -inf, .want = 0 },
        .{ .first = -1, .left = nan, .right = -0.0, .last = 0, .want = n },
    };
    for ([_]usize{ 1, batch }) |rows| {
        for (0..2) |shard| {
            for (cases[0..rows], 0..) |case, i| {
                @memset(got, -inf);
                got[0] = if (shard == 0) case.first else case.right;
                got[n - 1] = if (shard == 0) case.left else case.last;
                try out.upload(i * n * 4, std.mem.sliceAsBytes(got));
            }
            try kernels.loom.?.localBest(s, out.ptr, gathered.ptr + shard * rows * stride, n, @intCast(shard), rows);
            try s.synchronize();
        }
        try kernels.loom.?.mergeBest(s, gathered.ptr, out.ptr, rows);
        try s.synchronize();
        var ids: [batch]u32 = undefined;
        try out.download(0, std.mem.sliceAsBytes(ids[0..rows]));
        for (cases[0..rows], ids[0..rows]) |case, id| if (id != case.want) return error.GreedyMismatch;
    }
    std.debug.print("rank {d}: {d} logits; relative L2={e}, top1={d}, max={d}, kit+Loom={s}\n", .{ rank, n, @sqrt(delta / norm), cols[0] + best, ref[best], loom.identity(kit.manifest_sha256) });
}
