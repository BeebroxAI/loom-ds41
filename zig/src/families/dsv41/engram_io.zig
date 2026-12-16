//! Engram rows from the original FP8 tables on local NVMe: a weight row and its scale row a row id, read by offset with
//! one pread each on a pool of threads (engram_io.cpp's gather_rows2), so a step's random rows cost about one latency.
//! gatherDirect reads them through O_DIRECT descriptors (gather_rows2_direct_at: each row's 4 KiB-aligned span into an
//! aligned bounce buffer, then the row copied out; the same bytes, the page cache skipped), and engram_aio.zig submits
//! a decode round's rows as kernel AIO on the same descriptors.
const std = @import("std");
const dio = @import("core").direct_io;

// For scattered prompt reads, a 4 KiB page normally buys just one 256-byte
// row. Keep the original bytes instead, leaving the page cache for scales
// and decode. Sets are private to a table; never hold a lock across I/O.
const RowSet = struct {
    // Wide sets reduce premature eviction of earlier prompt chunks.
    const ways = 32;
    const width = 256;
    busy: std.atomic.Value(bool) = .init(false),
    hand: std.math.IntFittingRange(0, ways - 1) = 0,
    tags: [ways]u32 = @splat(0),
    rows: [ways][width]u8 = undefined,

    fn get(set: *RowSet, tag: u32, dst: []u8) bool {
        if (set.busy.swap(true, .acquire)) return false;
        defer set.busy.store(false, .release);
        for (set.tags, 0..) |key, k| {
            if (tag == key) {
                @memcpy(dst, &set.rows[k]);
                return true;
            }
        }
        return false;
    }

    fn put(set: *RowSet, tag: u32, src: []const u8) void {
        if (set.busy.swap(true, .acquire)) return;
        defer set.busy.store(false, .release);
        for (set.tags) |key| if (key == tag) return;
        @memcpy(&set.rows[set.hand], src);
        set.tags[set.hand] = tag;
        set.hand +%= 1;
    }
};

/// One layer's table: [rows, row_w] FP8 weights and [rows, row_s] E8M0 scales, by file and offset; fd_wd / fd_sd the same
/// files through O_DIRECT (-1 where the file system refuses it: the buffered ones serve).
pub const Table = struct {
    fd_w: std.c.fd_t,
    base_w: u64,
    row_w: usize,
    fd_s: std.c.fd_t,
    base_s: u64,
    row_s: usize,
    rows: u64,
    fd_wd: std.c.fd_t = -1,
    fd_sd: std.c.fd_t = -1,
    sets: []RowSet = &.{},
    prompt_fd: std.c.fd_t = -1,

    fn promptWeight(t: *const Table, id: u64, dst: []u8) !void {
        const tag: u32 = @intCast(id + 1);
        const set = &t.sets[id % t.sets.len];
        if (set.get(tag, dst)) return;
        try preadAll(t.prompt_fd, dst, t.base_w + id * t.row_w);
        set.put(tag, dst);
    }

    // A dup would still share the page cache with decode. Clone the immutable
    // extents into an unnamed inode instead: no payload copy, no stale files,
    // and DONTNEED can never evict a scale or a small-gather weight page.
    fn openPromptFile(dir: std.c.fd_t, src: std.c.fd_t) !std.c.fd_t {
        const linux = std.os.linux;
        const ret = linux.openat(dir, ".", .{ .TMPFILE = true, .DIRECTORY = true, .ACCMODE = .RDWR, .CLOEXEC = true }, 0o600);
        if (linux.errno(ret) != .SUCCESS) return error.NoTemporaryInode;
        const fd: std.c.fd_t = @intCast(ret);
        errdefer _ = std.c.close(fd);
        const ficlone = linux.IOCTL.IOW(0x94, 9, c_int);
        if (linux.errno(linux.ioctl(fd, ficlone, @intCast(src))) != .SUCCESS) return error.NoReflink;
        if (linux.fadvise(fd, 0, 0, linux.POSIX_FADV.RANDOM) != 0) return error.NoRandomAdvice;
        return fd;
    }
};

pub const Tables = struct {
    gpa: std.mem.Allocator,
    fds: std.ArrayList(std.c.fd_t) = .empty,
    /// By Engram layer id (layers.<id>.engram.embed.*).
    layers: std.AutoHashMapUnmanaged(u32, Table) = .empty,

    /// Every "*.safetensors" in `dir` whose header names a layer's engram.embed weight or scale.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Tables {
        var t: Tables = .{ .gpa = gpa };
        errdefer t.close();
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var halves: std.AutoHashMapUnmanaged(u32, [2]?struct { fd: std.c.fd_t, dfd: std.c.fd_t, base: u64, row: usize, rows: u64 }) = .empty;
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            const path = try std.fs.path.joinZ(a, &.{ dir, e.name });
            var file = try d.openFile(io, e.name, .{});
            defer file.close(io);
            var head: [8]u8 = undefined;
            if (try file.readPositionalAll(io, &head, 0) != 8) return error.BadSafetensors;
            const n: usize = @intCast(std.mem.readInt(u64, &head, .little));
            const json = try a.alloc(u8, n);
            if (try file.readPositionalAll(io, json, 8) != n) return error.BadSafetensors;
            // the header read here (not core.safetensors: the tables are F8_E4M3 values and F8_E8M0 scales)
            const h = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
            if (h != .object) return error.BadSafetensors;
            var opened: ?std.c.fd_t = null;
            var direct: std.c.fd_t = -1;
            var names = h.object.iterator();
            while (names.next()) |kv| {
                const name = kv.key_ptr.*;
                const which: usize = if (std.mem.endsWith(u8, name, "engram.embed.weight")) 0 else if (std.mem.endsWith(u8, name, "engram.embed.scale")) 1 else continue;
                const layer = try layerOf(name);
                const en = try entry(kv.value_ptr.*);
                if (opened == null) {
                    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
                    if (fd < 0) return error.FileNotFound;
                    try t.fds.append(gpa, fd);
                    opened = fd;
                    // and through O_DIRECT where the file system allows it
                    var df = dio.File.open(path) catch null;
                    if (df) |*f| {
                        if (f.direct) {
                            try t.fds.append(gpa, f.fd);
                            direct = f.fd;
                        } else f.close();
                    }
                }
                const gop = try halves.getOrPut(a, layer);
                if (!gop.found_existing) gop.value_ptr.* = .{ null, null };
                gop.value_ptr[which] = .{ .fd = opened.?, .dfd = direct, .base = 8 + n + en.begin, .row = en.cols * en.size, .rows = en.rows };
            }
        }
        var hv = halves.iterator();
        while (hv.next()) |kv| {
            const w = kv.value_ptr[0] orelse return error.MissingEngramTable;
            const s = kv.value_ptr[1] orelse return error.MissingEngramTable;
            if (w.rows != s.rows) return error.BadEngramTable;
            try t.layers.put(gpa, kv.key_ptr.*, .{ .fd_w = w.fd, .base_w = w.base, .row_w = w.row, .fd_s = s.fd, .base_s = s.base, .row_s = s.row, .rows = w.rows, .fd_wd = w.dfd, .fd_sd = s.dfd });
        }
        if (@import("builtin").os.tag == .linux and t.layers.count() != 0) {
            const value = std.c.getenv("TF_DS_WEIGHT_CACHE") orelse return t;
            if (std.mem.eql(u8, std.mem.span(value), "buffered")) {
                // TP2: up to 24 rows/token across the two layers. A 128K
                // prompt needs 768 MiB; leave room for uneven set occupancy.
                const count = (1 << 30) / (RowSet.width * RowSet.ways) / t.layers.count();
                var tables = t.layers.valueIterator();
                while (tables.next()) |table| {
                    if (table.row_w != RowSet.width or table.rows > std.math.maxInt(u32)) continue;
                    table.prompt_fd = Table.openPromptFile(d.handle, table.fd_w) catch |err| {
                        std.log.warn("Engram: private prompt file unavailable ({s}); keeping normal reads", .{@errorName(err)});
                        continue;
                    };
                    table.sets = try gpa.alloc(RowSet, count);
                    for (table.sets) |*set| set.* = .{};
                }
            }
        }
        return t;
    }

    pub fn close(t: *Tables) void {
        for (t.fds.items) |fd| _ = std.c.close(fd);
        t.fds.deinit(t.gpa);
        var tables = t.layers.valueIterator();
        while (tables.next()) |table| {
            if (table.prompt_fd >= 0) _ = std.c.close(table.prompt_fd);
            t.gpa.free(table.sets);
        }
        t.layers.deinit(t.gpa);
        t.* = undefined;
    }
};

/// A 2-d header entry's rows, columns, element size and data begin (from the data region's start).
fn entry(v: std.json.Value) !struct { rows: u64, cols: usize, size: usize, begin: u64 } {
    if (v != .object) return error.BadSafetensors;
    const dt = v.object.get("dtype") orelse return error.BadSafetensors;
    const shape = v.object.get("shape") orelse return error.BadSafetensors;
    const offs = v.object.get("data_offsets") orelse return error.BadSafetensors;
    if (dt != .string or shape != .array or shape.array.items.len != 2 or offs != .array or offs.array.items.len != 2) return error.BadSafetensors;
    const one = [_][]const u8{ "F8_E4M3", "F8_E5M2", "F8_E8M0", "U8", "I8" };
    const two = [_][]const u8{ "BF16", "F16" };
    var size: usize = 0;
    for (one) |x| if (std.mem.eql(u8, dt.string, x)) {
        size = 1;
    };
    for (two) |x| if (std.mem.eql(u8, dt.string, x)) {
        size = 2;
    };
    if (std.mem.eql(u8, dt.string, "F32")) size = 4;
    if (size == 0) return error.UnsupportedDType;
    for ([_]std.json.Value{ shape.array.items[0], shape.array.items[1], offs.array.items[0] }) |x| if (x != .integer or x.integer < 0) return error.BadSafetensors;
    return .{ .rows = @intCast(shape.array.items[0].integer), .cols = @intCast(shape.array.items[1].integer), .size = size, .begin = @intCast(offs.array.items[0].integer) };
}

fn layerOf(name: []const u8) !u32 {
    // "layers.<id>.engram.embed.weight" (a "model." prefix allowed)
    const at = std.mem.indexOf(u8, name, "layers.") orelse return error.BadEngramTable;
    const rest = name[at + 7 ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.BadEngramTable;
    return std.fmt.parseInt(u32, rest[0..dot], 10);
}

/// The largest row a direct read takes: its span is at most three 4 KiB blocks (read_row_direct's bounce buffer).
pub const direct_row_max = 2 * dio.alignment;

/// A row through an O_DIRECT descriptor (read_row_direct): its aligned span into `bounce`, then the row copied out.
fn readDirect(fd: std.c.fd_t, bounce: []align(dio.alignment) u8, out: []u8, at: u64) !void {
    const f: dio.File = .{ .fd = fd, .direct = true };
    @memcpy(out, try f.read(bounce, at, out.len));
}

fn preadAll(fd: std.c.fd_t, out: []u8, at: u64) !void {
    var done: usize = 0;
    while (done < out.len) {
        const n = std.c.pread(fd, out.ptr + done, out.len - done, @intCast(at + done));
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfFile;
        done += @intCast(n);
    }
}

/// Reader threads that wait for a gather and share its rows by an atomic counter.
pub const Pool = struct {
    io: std.Io,
    threads: []std.Thread,
    regular: usize,
    prompt_cond: std.Io.Condition = .init,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    gen: u64 = 0,
    stop: bool = false,
    job: ?*Job = null,
    /// Worker threads inside work() on the current job: gather() returns (and its job goes) only once they are out.
    active: usize = 0,

    const Job = struct {
        t: Table,
        ids: []const i64,
        out_w: []u8,
        out_s: []u8,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),
        direct: bool = false,
        cache_weights: bool = false,
        large_prompt: bool,
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io, n: usize) !*Pool {
        return initWithPromptWorkers(gpa, io, n, 0);
    }

    pub fn initWithPromptWorkers(gpa: std.mem.Allocator, io: std.Io, regular: usize, extra: usize) !*Pool {
        const threads = try gpa.alloc(std.Thread, regular + extra);
        errdefer gpa.free(threads);
        const p = try gpa.create(Pool);
        p.* = .{ .io = io, .threads = threads, .regular = regular };
        var started: usize = 0;
        errdefer {
            p.shutdown(started);
            gpa.destroy(p);
        }
        for (threads, 0..) |*th, i| {
            th.* = try std.Thread.spawn(.{}, loop, .{ p, i >= regular });
            started += 1;
        }
        return p;
    }

    fn shutdown(p: *Pool, n: usize) void {
        p.mutex.lockUncancelable(p.io);
        p.stop = true;
        p.cond.broadcast(p.io);
        p.prompt_cond.broadcast(p.io);
        p.mutex.unlock(p.io);
        for (p.threads[0..n]) |th| th.join();
    }

    pub fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        p.shutdown(p.threads.len);
        gpa.free(p.threads);
        gpa.destroy(p);
    }

    fn loop(p: *Pool, prompt_only: bool) void {
        const cond = if (prompt_only) &p.prompt_cond else &p.cond;
        var seen: u64 = 0;
        while (true) {
            p.mutex.lockUncancelable(p.io);
            while (p.gen == seen and !p.stop) cond.waitUncancelable(p.io, &p.mutex);
            if (p.stop) {
                p.mutex.unlock(p.io);
                return;
            }
            seen = p.gen;
            const job = p.job;
            // A delayed wake may see the next job, not the one that woke it.
            if (prompt_only and (job == null or !job.?.large_prompt)) {
                p.mutex.unlock(p.io);
                continue;
            }
            if (job != null) p.active += 1;
            p.mutex.unlock(p.io);
            if (job) |j| {
                work(j);
                p.mutex.lockUncancelable(p.io);
                p.active -= 1;
                if (p.active == 0) p.done_cond.signal(p.io);
                p.mutex.unlock(p.io);
            }
        }
    }

    fn work(j: *Job) void {
        var bounce: [3 * dio.alignment]u8 align(dio.alignment) = undefined;
        while (true) {
            const i = j.next.fetchAdd(1, .monotonic);
            if (i >= j.ids.len) return;
            const id: u64 = @intCast(j.ids[i]);
            const ok = id < j.t.rows;
            if (ok) {
                const w = j.out_w[i * j.t.row_w ..][0..j.t.row_w];
                const s = j.out_s[i * j.t.row_s ..][0..j.t.row_s];
                if (j.cache_weights) {
                    j.t.promptWeight(id, w) catch j.failed.store(true, .monotonic);
                } else if (j.direct and j.t.fd_wd >= 0) {
                    readDirect(j.t.fd_wd, &bounce, w, j.t.base_w + id * j.t.row_w) catch j.failed.store(true, .monotonic);
                } else preadAll(j.t.fd_w, w, j.t.base_w + id * j.t.row_w) catch j.failed.store(true, .monotonic);
                if (j.direct and j.t.fd_sd >= 0) {
                    readDirect(j.t.fd_sd, &bounce, s, j.t.base_s + id * j.t.row_s) catch j.failed.store(true, .monotonic);
                } else preadAll(j.t.fd_s, s, j.t.base_s + id * j.t.row_s) catch j.failed.store(true, .monotonic);
            } else j.failed.store(true, .monotonic);
        }
    }

    /// Rows `ids` of table `t` into out_w ([ids.len, row_w]) and out_s ([ids.len, row_s]); this thread reads too.
    pub fn gather(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
        return p.run(t, ids, out_w, out_s, false);
    }

    /// gather through the tables' O_DIRECT descriptors (gather_rows2_direct_at), the buffered ones where there are none.
    pub fn gatherDirect(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
        if (t.row_w > direct_row_max or t.row_s > direct_row_max) return error.RowTooWide;
        return p.run(t, ids, out_w, out_s, true);
    }

    fn run(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8, direct: bool) !void {
        if (out_w.len != ids.len * t.row_w or out_s.len != ids.len * t.row_s) return error.BadSize;
        if (ids.len == 0) return;
        const large_prompt = !direct and ids.len >= 4096;
        var job: Job = .{
            .t = t,
            .ids = ids,
            .out_w = out_w,
            .out_s = out_s,
            .direct = direct,
            .large_prompt = large_prompt,
            .cache_weights = large_prompt and t.sets.len != 0,
        };
        p.mutex.lockUncancelable(p.io);
        p.job = &job;
        p.gen += 1;
        // A decode row has only twelve lookups on a TP2 rank. Avoid
        // waking all prompt workers for fewer than half a pool of work.
        if (large_prompt and p.regular < p.threads.len) p.prompt_cond.broadcast(p.io);
        if (ids.len <= p.regular / 2) {
            for (1..ids.len) |_| p.cond.signal(p.io);
        } else p.cond.broadcast(p.io);
        p.mutex.unlock(p.io);
        work(&job);
        p.mutex.lockUncancelable(p.io);
        // The caller exhausted the claim counter. Every outstanding read
        // therefore belongs to an active worker. Close admission before
        // waiting; the last worker publishes its writes through the mutex.
        p.job = null;
        while (p.active > 0) p.done_cond.waitUncancelable(p.io, &p.mutex);
        p.mutex.unlock(p.io);
        if (@import("builtin").os.tag == .linux and job.cache_weights) {
            // All workers have published their row copies. One advisory drop
            // per chunk rather than one syscall per scattered page.
            const linux = std.os.linux;
            _ = linux.fadvise(t.prompt_fd, 0, 0, linux.POSIX_FADV.DONTNEED);
        }
        if (job.failed.load(.monotonic)) return error.ReadFailed;
    }
};

test "rows of a toy table by id, on the pool" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // a [6, 4] weight table and its [6, 1] scales for layer 14
    const json = "{\"layers.14.engram.embed.weight\":{\"dtype\":\"U8\",\"shape\":[6,4],\"data_offsets\":[0,24]}," ++
        "\"layers.14.engram.embed.scale\":{\"dtype\":\"U8\",\"shape\":[6,1],\"data_offsets\":[24,30]}}";
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    for (0..30) |i| try file.append(a, @intCast(i));
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var t = try Tables.open(a, io, dir);
    defer t.close();
    const tab = t.layers.get(14).?;
    try std.testing.expectEqual(@as(usize, 4), tab.row_w);
    const pool = try Pool.initWithPromptWorkers(a, io, 3, 4);
    defer pool.deinit(a);
    var w: [3 * 4]u8 = undefined;
    var s: [3]u8 = undefined;
    try pool.gather(tab, &.{ 5, 0, 2 }, &w, &s);
    try std.testing.expectEqualSlices(u8, &.{ 20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11 }, &w);
    try std.testing.expectEqualSlices(u8, &.{ 29, 24, 26 }, &s);
    // the O_DIRECT path (or the buffered one where the test's file system refuses it): the same bytes
    @memset(&w, 0);
    @memset(&s, 0);
    try pool.gatherDirect(tab, &.{ 5, 0, 2 }, &w, &s);
    try std.testing.expectEqualSlices(u8, &.{ 20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11 }, &w);
    try std.testing.expectEqualSlices(u8, &.{ 29, 24, 26 }, &s);
    try std.testing.expectError(error.ReadFailed, pool.gather(tab, &.{6}, w[0..4], s[0..1]));
    // Alternate small jobs with full-pool jobs, reusing the outputs
    // immediately. No worker from the previous generation may retain them.
    var ids: [4096]i64 = undefined;
    var weights: [ids.len * 4]u8 = undefined;
    var scales: [ids.len]u8 = undefined;
    for (0..16) |j| {
        const n: usize = switch (j % 4) {
            0, 2 => ids.len,
            1 => 1,
            else => ids.len - 1,
        };
        for (ids[0..n], 0..) |*id, k| id.* = @intCast((k + j) % 6);
        try pool.gather(tab, ids[0..n], weights[0 .. n * 4], scales[0..n]);
        for (ids[0..n], 0..) |id, k| {
            try std.testing.expectEqual(@as(u8, @intCast(24 + id)), scales[k]);
            try std.testing.expectEqual(@as(u8, @intCast(4 * id + 3)), weights[4 * k + 3]);
        }
    }
}

test "prompt weight cache: collisions, duplicate fills, failed reads and small gathers" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var contents: [8192]u8 = undefined;
    for (&contents, 0..) |*b, i| b.* = @truncate(i / 256);
    try tmp.dir.writeFile(io, .{ .sub_path = "weights", .data = &contents });
    const file = try tmp.dir.openFile(io, "weights", .{});
    defer file.close(io);
    var sets = [_]RowSet{.{}};
    const private_fd = if (@import("builtin").os.tag == .linux)
        Table.openPromptFile(tmp.dir.handle, file.handle) catch |err| switch (err) {
            error.NoTemporaryInode, error.NoReflink => return error.SkipZigTest,
            else => return err,
        }
    else
        return error.SkipZigTest;
    defer _ = std.c.close(private_fd);
    var t: Table = .{ .fd_w = file.handle, .prompt_fd = private_fd, .base_w = 7, .row_w = 256, .fd_s = file.handle, .base_s = 0, .row_s = 1, .rows = 33, .sets = &sets };
    const pool = try Pool.initWithPromptWorkers(a, io, 4, 4);
    defer pool.deinit(a);
    var ids: [4096]i64 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i % 31);
    const w = try a.alloc(u8, ids.len * 256);
    defer a.free(w);
    var s: [ids.len]u8 = undefined;
    try pool.gather(t, &ids, w, &s);
    for (ids, 0..) |id, i| {
        const at: usize = @intCast(id * 256 + 7);
        try std.testing.expectEqualSlices(u8, contents[at..][0..256], w[i * 256 ..][0..256]);
    }
    // Force a full turn of the FIFO independent of thread interleaving.
    sets[0] = .{};
    for (1..RowSet.ways + 2) |tag| {
        sets[0].put(@intCast(tag), contents[0..256]);
        sets[0].put(@intCast(tag), contents[0..256]);
    }
    try std.testing.expect(!sets[0].get(1, w[0..256]));
    try std.testing.expect(sets[0].get(2, w[0..256]));
    sets[0] = .{};
    try std.testing.expectError(error.EndOfFile, t.promptWeight(32, w[0..256]));
    try std.testing.expect(!sets[0].get(33, w[0..256]));
    try t.promptWeight(0, w[0..256]);
    @memset(w[0..256], 99);
    try std.testing.expect(sets[0].get(1, w[0..256]));
    try std.testing.expectEqualSlices(u8, contents[7..263], w[0..256]);
    t.prompt_fd = -1;
    try pool.gather(t, &.{23}, w[0..256], s[0..1]);
    try std.testing.expectEqualSlices(u8, contents[5895..6151], w[0..256]);
}
