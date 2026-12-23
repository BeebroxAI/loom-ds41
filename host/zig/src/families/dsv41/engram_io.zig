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
    // On a cross-gather hit, protect a slot from one-touch scans. Rotate
    // protection on promotion, never reserving empty space for hot rows.
    hot: u32 = 0,
    protected: [8]u5 = @splat(0),
    promote: u3 = 0,
    tags: [ways]u32 = @splat(0),
    rows: [ways][width]u8 = undefined,

    fn get(set: *RowSet, tag: u32, dst: []u8, protect: bool) bool {
        if (set.busy.swap(true, .acquire)) return false;
        defer set.busy.store(false, .release);
        for (set.tags, 0..) |key, k| {
            if (tag == key) {
                const slot: u5 = @intCast(k);
                const bit = @as(u32, 1) << slot;
                if (protect and set.hot & bit == 0) {
                    if (@popCount(set.hot) == set.protected.len)
                        set.hot &= ~(@as(u32, 1) << set.protected[set.promote]);
                    set.protected[set.promote] = slot;
                    set.promote +%= 1;
                    set.hot |= bit;
                }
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
        while (set.hot & (@as(u32, 1) << set.hand) != 0) set.hand +%= 1;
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

    fn promptWeight(t: *const Table, id: u64, dst: []u8, protect: bool) !bool {
        const tag: u32 = @intCast(id + 1);
        const set = &t.sets[id % t.sets.len];
        if (set.get(tag, dst, protect)) return true;
        try preadAll(t.prompt_fd, dst, t.base_w + id * t.row_w);
        set.put(tag, dst);
        return false;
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

/// Prompt weight reads bypass page cache via O_DIRECT (keeping scale pages warm in RAM); TF_DS_PROMPT_WDIRECT=0 restores buffered reads.
fn promptWDirectDefault() bool {
    if (std.c.getenv("TF_DS_PROMPT_WDIRECT")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
    return true;
}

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
            if (promptWDirectDefault()) return t;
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

// Scratch belongs to the single submitting thread. Workers write directly
// to first occurrences. Only after a successful join may duplicates fan out.
const PromptPlan = struct {
    const Copy = struct { src: u32, dst: u32 };
    seen: std.AutoHashMapUnmanaged(i64, u32) = .empty,
    first: std.ArrayList(u32) = .empty,
    copies: std.ArrayList(Copy) = .empty,

    fn prepare(plan: *PromptPlan, gpa: std.mem.Allocator, ids: []const i64) !void {
        plan.seen.clearRetainingCapacity();
        plan.first.clearRetainingCapacity();
        plan.copies.clearRetainingCapacity();
        try plan.seen.ensureTotalCapacity(gpa, @intCast(ids.len));
        try plan.first.ensureTotalCapacity(gpa, ids.len);
        for (ids, 0..) |id, i| {
            const pos: u32 = @intCast(i);
            const entry_slot = plan.seen.getOrPutAssumeCapacity(id);
            if (entry_slot.found_existing) {
                try plan.copies.append(gpa, .{ .src = entry_slot.value_ptr.*, .dst = pos });
            } else {
                entry_slot.value_ptr.* = pos;
                plan.first.appendAssumeCapacity(pos);
            }
        }
    }

    fn scatter(plan: *const PromptPlan, w: []u8, s: []u8, t: Table) void {
        for (plan.copies.items) |c| {
            @memcpy(w[c.dst * t.row_w ..][0..t.row_w], w[c.src * t.row_w ..][0..t.row_w]);
            @memcpy(s[c.dst * t.row_s ..][0..t.row_s], s[c.src * t.row_s ..][0..t.row_s]);
        }
    }

    fn deinit(plan: *PromptPlan, gpa: std.mem.Allocator) void {
        plan.seen.deinit(gpa);
        plan.first.deinit(gpa);
        plan.copies.deinit(gpa);
    }
};

// Kernel storage accounting for the whole rank, including concurrent reads.
// Not the logical byte count, and not a measurement of NAND traffic.
fn rankReadBytes() ?u64 {
    if (@import("builtin").os.tag != .linux) return null;
    const fd = std.c.open("/proc/self/io", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [512]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    var lines = std.mem.tokenizeScalar(u8, buf[0..@intCast(n)], '\n');
    const prefix = "read_bytes: ";
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, prefix)) return std.fmt.parseInt(u64, line[prefix.len..], 10) catch null;
    }
    return null;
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
    allocator: std.mem.Allocator,
    plan: PromptPlan = .{},
    w_direct: bool = true,
    mode: enum { baseline, unique, protected } = .baseline,
    trace_rank: ?[]const u8 = null,
    // The submitting thread changes between read-ahead chunks. A ring
    // confined to SINGLE_ISSUER / DEFER_TASKRUN cannot be shared here.
    ring: ?Ring = null,

    const linux = std.os.linux;
    const Ring = if (@import("builtin").os.tag == .linux) linux.IoUring else void;
    const Job = struct {
        t: Table,
        ids: []const i64,
        out_w: []u8,
        out_s: []u8,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),
        direct: bool = false,
        weights_direct: bool = false, // prompt: weights via O_DIRECT fd_wd, scales via buffered fd_s
        cache_weights: bool = false,
        large_prompt: bool,
        first: []const u32 = &.{},
        protect: bool = false,
        cache_hits: std.atomic.Value(usize) = .init(0),
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io, n: usize) !*Pool {
        return initWithPromptWorkers(gpa, io, n, 0);
    }

    pub fn initWithPromptWorkers(gpa: std.mem.Allocator, io: std.Io, regular: usize, extra: usize) !*Pool {
        const threads = try gpa.alloc(std.Thread, regular + extra);
        errdefer gpa.free(threads);
        const p = try gpa.create(Pool);
        p.* = .{ .io = io, .threads = threads, .regular = regular, .allocator = gpa, .w_direct = promptWDirectDefault() };
        if (p.w_direct) std.log.info("Engram: prompt weights via O_DIRECT with buffered cached scales (TF_DS_PROMPT_WDIRECT=0 to disable)", .{});
        if (std.c.getenv("TF_DS_PROMPT_READS")) |mode| {
            p.mode = std.meta.stringToEnum(@TypeOf(p.mode), std.mem.span(mode)) orelse {
                gpa.destroy(p);
                return error.BadPromptReadMode;
            };
        }
        if (std.c.getenv("TF_DS_ENGRAM_TRACE_RANK")) |rank| p.trace_rank = std.mem.span(rank);
        if (@import("builtin").os.tag == .linux) {
            if (std.c.getenv("TF_DS_PROMPT_QD")) |s| {
                const depth = std.fmt.parseInt(u16, std.mem.span(s), 10) catch 0;
                if (depth >= 16 and depth <= 128 and std.math.isPowerOfTwo(depth)) {
                    p.ring = Ring.init(depth, 0) catch |err| blk: {
                        std.log.warn("Engram: io_uring unavailable ({t}); using buffered workers", .{err});
                        break :blk null;
                    };
                }
            }
        }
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
        if (@import("builtin").os.tag == .linux) {
            if (p.ring) |*r| r.deinit();
            p.ring = null;
        }
        p.mutex.lockUncancelable(p.io);
        p.stop = true;
        p.cond.broadcast(p.io);
        p.prompt_cond.broadcast(p.io);
        p.mutex.unlock(p.io);
        for (p.threads[0..n]) |th| th.join();
    }

    pub fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        p.shutdown(p.threads.len);
        p.plan.deinit(gpa);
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
        if (j.large_prompt) return readRows(j, true);
        return readRows(j, false);
    }

    fn readRows(j: *Job, comptime prompt: bool) void {
        var hits: usize = 0;
        defer if (prompt and hits != 0) {
            _ = j.cache_hits.fetchAdd(hits, .monotonic);
        };
        const indexed = prompt and j.first.len != 0;
        const count = if (indexed) j.first.len else j.ids.len;
        var bounce: [3 * dio.alignment]u8 align(dio.alignment) = undefined;
        while (true) {
            const pos = j.next.fetchAdd(1, .monotonic);
            if (pos >= count) return;
            const i = if (indexed) j.first[pos] else pos;
            const id = std.math.cast(u64, j.ids[i]) orelse {
                j.failed.store(true, .monotonic);
                continue;
            };
            const ok = id < j.t.rows;
            if (ok) {
                const w = j.out_w[i * j.t.row_w ..][0..j.t.row_w];
                const s = j.out_s[i * j.t.row_s ..][0..j.t.row_s];
                if (prompt and j.weights_direct) {
                    readDirect(j.t.fd_wd, &bounce, w, j.t.base_w + id * j.t.row_w) catch {
                        j.failed.store(true, .monotonic);
                        continue;
                    };
                } else if (prompt and j.cache_weights) {
                    const hit = j.t.promptWeight(id, w, j.protect) catch {
                        j.failed.store(true, .monotonic);
                        continue;
                    };
                    hits += @intFromBool(hit);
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
        return p.runOpts(t, ids, out_w, out_s, false, false);
    }

    /// Prompt rows: weights through O_DIRECT when available (leaves page cache to the scales), scales buffered.
    pub fn gatherPrompt(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
        const wd = p.w_direct and t.fd_wd >= 0 and t.row_w <= direct_row_max;
        return p.runOpts(t, ids, out_w, out_s, false, wd);
    }

    /// gather through the tables' O_DIRECT descriptors (gather_rows2_direct_at), the buffered ones where there are none.
    pub fn gatherDirect(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
        if (t.row_w > direct_row_max or t.row_s > direct_row_max) return error.RowTooWide;
        return p.runOpts(t, ids, out_w, out_s, true, false);
    }

    // One SQE per actual read; user_data is twice the original output
    // index, with the low bit selecting scales. Refill on completion rather
    // than waiting for the slowest read in a fixed-size batch.
    fn readPrompt(r: *Ring, job: *Job, count: usize) !void {
        const t = job.t;
        var completions: [128]linux.io_uring_cqe = undefined;
        const depth = r.sq.sqes.len;
        var pending: usize = 0;
        var cursor: usize = 0;
        var hits: usize = 0;
        // No SQPOLL: entries still in SQ cannot start after we stop
        // submitting. Drain all accepted reads before reusing either slice.
        errdefer {
            var live = pending - r.sq_ready();
            while (live != 0) {
                const n = r.copy_cqes(&completions, 1) catch {
                    std.Thread.yield() catch {};
                    continue;
                };
                live -= n;
            }
        }
        while (cursor < count or pending != 0) {
            while (cursor < count and pending + 2 <= depth) : (cursor += 1) {
                const i = if (job.first.len == 0) cursor else job.first[cursor];
                const id = std.math.cast(u64, job.ids[i]) orelse return error.ReadFailed;
                if (id >= t.rows) return error.ReadFailed;
                const w = job.out_w[i * t.row_w ..][0..t.row_w];
                const s = job.out_s[i * t.row_s ..][0..t.row_s];
                if (job.cache_weights and t.sets[id % t.sets.len].get(@intCast(id + 1), w, job.protect)) {
                    hits += 1;
                } else {
                    const fd = if (job.cache_weights) t.prompt_fd else t.fd_w;
                    _ = try r.read(2 * i, fd, .{ .buffer = w }, t.base_w + id * t.row_w);
                    pending += 1;
                }
                _ = try r.read(2 * i + 1, t.fd_s, .{ .buffer = s }, t.base_s + id * t.row_s);
                pending += 1;
            }
            _ = r.submit_and_wait(1) catch |err| switch (err) {
                error.SignalInterrupt => continue,
                else => return err,
            };
            const n = try r.copy_cqes(&completions, 0);
            pending -= n;
            for (completions[0..n]) |c| {
                const scale = c.user_data & 1 != 0;
                if (c.res < 0 or @as(usize, @intCast(c.res)) != (if (scale) t.row_s else t.row_w))
                    return error.IncompletePromptRead;
                if (!scale and job.cache_weights) {
                    const i: usize = @intCast(c.user_data >> 1);
                    const id: u64 = @intCast(job.ids[i]);
                    t.sets[id % t.sets.len].put(@intCast(id + 1), job.out_w[i * t.row_w ..][0..t.row_w]);
                }
            }
        }
        job.cache_hits.store(hits, .monotonic);
    }

    fn threaded(p: *Pool, job: *Job, count: usize) void {
        p.mutex.lockUncancelable(p.io);
        p.job = job;
        p.gen += 1;
        // A decode row has only twelve lookups on a TP2 rank.
        if (job.large_prompt and count > p.regular and p.regular < p.threads.len) p.prompt_cond.broadcast(p.io);
        if (count <= p.regular / 2) {
            for (1..count) |_| p.cond.signal(p.io);
        } else p.cond.broadcast(p.io);
        p.mutex.unlock(p.io);
        work(job);
        p.mutex.lockUncancelable(p.io);
        // Close admission before waiting for the last worker's row copies.
        p.job = null;
        while (p.active > 0) p.done_cond.waitUncancelable(p.io, &p.mutex);
        p.mutex.unlock(p.io);
    }

    fn runOpts(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8, direct: bool, weights_direct: bool) !void {
        if (out_w.len != ids.len * t.row_w or out_s.len != ids.len * t.row_s) return error.BadSize;
        if (ids.len == 0) return;
        const large_prompt = !direct and ids.len >= 4096;
        const trace = large_prompt and p.trace_rank != null;
        const before = if (trace) rankReadBytes() else null;
        const start = if (trace) std.Io.Timestamp.now(p.io, .awake).nanoseconds else 0;
        const dedup = large_prompt and p.mode != .baseline;
        if (dedup) try p.plan.prepare(p.allocator, ids);
        const count = if (dedup) p.plan.first.items.len else ids.len;
        var job: Job = .{
            .t = t,
            .ids = ids,
            .out_w = out_w,
            .out_s = out_s,
            .direct = direct,
            .weights_direct = weights_direct,
            .large_prompt = large_prompt,
            .cache_weights = large_prompt and t.sets.len != 0 and !weights_direct,
            .first = if (count < ids.len) p.plan.first.items else &.{},
            .protect = p.mode == .protected,
        };
        var depth: usize = 0;
        if (@import("builtin").os.tag == .linux and large_prompt and !weights_direct) {
            if (p.ring) |*r| {
                depth = r.sq.sqes.len;
                readPrompt(r, &job, count) catch |err| {
                    r.deinit();
                    p.ring = null;
                    depth = 0;
                    std.log.warn("Engram: io_uring failed ({t}); retrying with buffered workers", .{err});
                };
            }
        }
        if (depth == 0) p.threaded(&job, count);
        if (@import("builtin").os.tag == .linux and job.cache_weights) {
            // All workers have published their row copies. One advisory drop
            // per chunk rather than one syscall per scattered page.
            _ = linux.fadvise(t.prompt_fd, 0, 0, linux.POSIX_FADV.DONTNEED);
        }
        if (job.failed.load(.monotonic)) return error.ReadFailed;
        if (count < ids.len) p.plan.scatter(out_w, out_s, t);
        if (trace) {
            const elapsed = std.Io.Timestamp.now(p.io, .awake).nanoseconds - start;
            const storage = if (before) |b| if (rankReadBytes()) |a| a -| b else null else null;
            const hits = job.cache_hits.load(.monotonic);
            std.log.info("Engram prompt rank={s} mode={s} qd={d} rows={d} duplicates={d} hits={d} weight_reads={d} scale_reads={d} rank_read_bytes={?d} us={d}", .{
                p.trace_rank.?, @tagName(p.mode), depth, ids.len, ids.len - count, hits, count - hits, count, storage, @divTrunc(elapsed, 1000),
            });
        }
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
    pool.mode = .protected;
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
    @memset(&ids, 3);
    ids[16] = -1;
    try std.testing.expectError(error.ReadFailed, pool.gather(tab, &ids, &weights, &scales));
    ids[16] = 4;
    try pool.gather(tab, &ids, &weights, &scales);
    try std.testing.expectEqual(@as(u8, 28), scales[16]);
    try std.testing.expectEqual(@as(u8, 27), scales[17]);
    try std.testing.expectEqualSlices(u8, &.{ 12, 13, 14, 15 }, weights[weights.len - 4 ..]);
}

test "buffered ring: wrap, duplicate scatter, short read drains before worker recovery" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var raw: [4096 * 5]u8 = undefined;
    for (&raw, 0..) |*b, i| b.* = @truncate(i * 19 + i / 256);
    try tmp.dir.writeFile(io, .{ .sub_path = "rows", .data = &raw });
    const file = try tmp.dir.openFile(io, "rows", .{});
    defer file.close(io);
    var t: Table = .{ .fd_w = file.handle, .fd_s = file.handle, .base_w = 0, .base_s = 4096 * 4, .row_w = 4, .row_s = 1, .rows = 4096 };
    const pool = try Pool.init(a, io, 2);
    defer pool.deinit(a);
    pool.mode = .protected;
    if (pool.ring == null) pool.ring = std.os.linux.IoUring.init(16, 0) catch |err| switch (err) {
        error.PermissionDenied, error.SystemOutdated => return error.SkipZigTest,
        else => return err,
    };
    var ids: [4096]i64 = undefined;
    var weights: [4096 * 4]u8 = undefined;
    var scales: [4096]u8 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 197) % 3109);
    try pool.gather(t, &ids, &weights, &scales);
    try std.testing.expect(pool.ring != null);
    for (ids, 0..) |id, i| {
        const row: usize = @intCast(id);
        try std.testing.expectEqualSlices(u8, raw[4 * row ..][0..4], weights[4 * i ..][0..4]);
        try std.testing.expectEqual(raw[4096 * 4 + row], scales[i]);
    }
    t.base_s = raw.len;
    try std.testing.expectError(error.ReadFailed, pool.gather(t, &ids, &weights, &scales));
    try std.testing.expect(pool.ring == null);
    t.base_s = 4096 * 4;
    try pool.gather(t, &ids, &weights, &scales);
    try std.testing.expectEqual(raw[4096 * 4 + @as(usize, @intCast(ids[1]))], scales[1]);
}

test "a reused row survives a one-pass scan but yields to a new working set" {
    var set: RowSet = .{};
    var row: [256]u8 = @splat(42);
    set.put(1, &row);
    try std.testing.expect(set.get(1, &row, true));
    for (2..98) |tag| set.put(@intCast(tag), &row);
    try std.testing.expect(set.get(1, &row, true));
    for (98..106) |tag| {
        set.put(@intCast(tag), &row);
        try std.testing.expect(set.get(@intCast(tag), &row, true));
    }
    for (106..170) |tag| set.put(@intCast(tag), &row);
    try std.testing.expect(!set.get(1, &row, true));
    try std.testing.expect(set.get(105, &row, true));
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
    pool.mode = .protected;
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
    try std.testing.expect(!sets[0].get(1, w[0..256], false));
    try std.testing.expect(sets[0].get(2, w[0..256], false));
    sets[0] = .{};
    try std.testing.expectError(error.EndOfFile, t.promptWeight(32, w[0..256], true));
    try std.testing.expect(!sets[0].get(33, w[0..256], false));
    try std.testing.expect(!try t.promptWeight(0, w[0..256], true));
    @memset(w[0..256], 99);
    try std.testing.expect(sets[0].get(1, w[0..256], true));
    try std.testing.expectEqualSlices(u8, contents[7..263], w[0..256]);
    t.prompt_fd = -1;
    try pool.gather(t, &.{23}, w[0..256], s[0..1]);
    try std.testing.expectEqualSlices(u8, contents[5895..6151], w[0..256]);
}
