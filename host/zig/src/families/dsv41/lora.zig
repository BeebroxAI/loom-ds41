//! TinyERC1 is a single-pass control. Mixture88 1214 uses the same core
//! factors on both visits and a learned workspace entry between visits.
const std = @import("std");
const gpu = @import("gpu");
const st = @import("core").safetensors;
const Workspace = @import("workspace.zig").Workspace;

// The SHA-256 of the entire loop.json pins control, round=trainer, scale=2,
// the layer sets, targets and all three tensor digests. Never substitute the
// training checkpoint's source.loop_sha256 or the auxiliary adapter configs.
// Legacy TinyERC1 pilot loop.json (JordiHugging/spark-ds41f-loop-adapter at 84e121c178a6e9f4eb021f259cec765e4ee3d0ac).
// Kept as the Tier-1 rollback pin via TF_DS_TINYERC_PIN.
pub const digest: []const u8 = "44c8253a6fef681b72994b029c0102c208524dc47ef2c04b71f7020b85ce8e47";
// Default L2 loop.json: TinyERC3 mlx_1pass at 43acfdccb245164c7ec072eb13be9502a997c3e8.
pub const tiny3_digest: []const u8 = "1fcc6b480a922debad9ef978449daa6934f5213c04ed54e3a5644505e8044673";
// mixture88/DeepSeek-V4.1-Flash-1214-Loop at 5e234edc344766c26495f7d7dce4173c83219d79.
pub const max_digest: []const u8 = "f7ff424da6069037e3fc8e03f5dd7e62bdff62354fd87cfd13b639bee64fa05a";
const coda = 36;
const end = 38;
const Manifest = struct {
    const Group = struct { adapter_sha256: []const u8 };
    entry_sha256: []const u8,
    adapters: struct { core: Group, coda: Group },
};

pub const Target = enum {
    wq_a,
    wkv,
    wq_b,
    wo_b,
    shexp_w2,
    shexp_w1,
    shexp_w3,
    wo_a,

    fn spec(t: Target) Spec {
        return switch (t) {
            .wq_a => .{ .name = "attn.linears.wq_a", .k = 5120, .n = 1280 },
            .wkv => .{ .name = "attn.linears.wkv", .k = 5120, .n = 512 },
            .wq_b => .{ .name = "attn.linears.wq_b", .k = 1280, .n = 32768, .split = .output },
            .wo_b => .{ .name = "attn.linears.wo_b", .k = 8192, .n = 5120, .split = .input, .out_f32 = true },
            .shexp_w2 => .{ .name = "ffn.shared_experts.w2", .k = 2304, .n = 5120, .split = .input, .out_f32 = true },
            .shexp_w1 => .{ .name = "ffn.shared_experts.w1", .k = 5120, .n = 2304, .split = .output, .out_f32 = true },
            .shexp_w3 => .{ .name = "ffn.shared_experts.w3", .k = 5120, .n = 2304, .split = .output, .out_f32 = true },
            .wo_a => .{ .name = "attn.linears.wo_a", .k = 4096, .n = 1024, .groups = 8 },
        };
    }
};
const Spec = struct {
    name: []const u8,
    k: usize,
    n: usize,
    split: enum { replicated, input, output } = .replicated,
    out_f32: bool = false,
    groups: usize = 1,

    fn localK(s: Spec) usize {
        return if (s.split == .input) s.k / 2 else s.k;
    }
    fn localN(s: Spec) usize {
        return if (s.split == .output) s.n / 2 else s.n;
    }
    fn localGroups(s: Spec) usize {
        return if (s.groups == 1) 1 else s.groups / 2;
    }
    fn localGroup(s: Spec, rank: usize, g: usize) ?usize {
        if (s.groups == 1) return 0;
        if (g / s.localGroups() != rank) return null;
        return g % s.localGroups();
    }
};

const Profile = struct {
    sha: []const u8,
    first: usize,
    r: u32,
    targets: []const Target,

    fn weightBytes(p: Profile) usize {
        var count: usize = 0;
        for (p.targets) |t| {
            const s = t.spec();
            count += (s.localK() + s.localN()) * s.localGroups();
        }
        return (end - p.first) * count * p.r * @sizeOf(f32);
    }

    fn tensorsPerLayer(p: Profile) usize {
        var count: usize = 0;
        for (p.targets) |t| count += t.spec().groups * 2;
        return count;
    }
};
const tiny: Profile = .{ .sha = tiny3_digest, .first = 30, .r = 32, .targets = &.{ .wq_a, .wkv, .wq_b, .wo_b, .shexp_w2 } };
const wide: Profile = .{ .sha = max_digest, .first = 24, .r = 16, .targets = std.enums.values(Target) };

pub fn parsePin(raw: []const u8) ?[]const u8 {
    if (raw.len != 64) return null;
    for (raw) |ch| switch (ch) {
        '0'...'9', 'a'...'f' => {},
        else => return null,
    };
    return raw;
}

fn l2PinFromEnv() ![]const u8 {
    if (std.c.getenv("TF_DS_TINYERC_PIN")) |raw| {
        return parsePin(std.mem.span(raw)) orelse error.BadAdapterPin;
    }
    return tiny3_digest;
}

fn verify(bytes: []const u8, expected: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(hash, .lower), expected)) return error.AdapterDigestMismatch;
}

// Parse and upload the same private snapshot we authenticated, not a second
// open or a mutable mapping. Only one tensor file is resident at a time.
pub fn checked(a: std.mem.Allocator, io: std.Io, dir: []const u8, file: []const u8, expected: []const u8, limit: usize) ![]const u8 {
    const path = try std.fs.path.join(a, &.{ dir, file });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
    try verify(bytes, expected);
    return bytes;
}

pub const Tensors = struct {
    header: st.Header,
    data: []const u8,

    pub fn parse(a: std.mem.Allocator, bytes: []const u8, count: usize) !Tensors {
        if (bytes.len < 8) return error.BadAdapterTensor;
        const len = std.mem.readInt(u64, bytes[0..8], .little);
        if (len > bytes.len - 8) return error.BadAdapterTensor;
        const data = bytes[8 + len ..];
        const header = try st.parseHeader(a, bytes[8..][0..len], data.len);
        if (header.count() != count) return error.BadAdapterTensor;
        return .{ .header = header, .data = data };
    }

    pub fn matrix(f: *const Tensors, name: []const u8, rows: usize, cols: usize) ![]align(1) const f32 {
        const e = f.header.get(name) orelse return error.BadAdapterTensor;
        if (e.dtype != .f32 or e.rank != 2 or e.shape[0] != rows or e.shape[1] != cols) return error.BadAdapterTensor;
        return std.mem.bytesAsSlice(f32, f.data[e.begin..e.end]);
    }
};

fn checkEntry(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, expected: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try checked(a, io, dir, "entry.safetensors", expected, 2 << 20);
    const f = try Tensors.parse(a, bytes, 4);
    _ = try f.matrix("entry.p1.a", 10240, 16);
    _ = try f.matrix("entry.p1.b", 16, 5120);
    _ = try f.matrix("entry.p1.gm", 4, 5120);
    _ = try f.matrix("entry.p1.gs", 4, 5120);
}

// Trainer A [K,R] -> [R,K_local]. For row-parallel targets the rank
// selects *input* rows, so local deltas sum in the existing TP collective.
fn packA(dst: []f32, src: []align(1) const f32, rank: usize, r: usize) void {
    const k = dst.len / r;
    const start = if (dst.len == src.len) 0 else rank * dst.len;
    for (0..k) |i| {
        for (0..r) |j| dst[j * k + i] = src[start + i * r + j];
    }
}

// Column-parallel B [R,N]: cut every row, not half the flattened file.
fn packB(dst: []f32, src: []align(1) const f32, rank: usize, r: usize) void {
    const n = dst.len / r;
    for (0..r) |j| @memcpy(dst[j * n ..][0..n], src[(2 * j + rank) * n ..][0..n]);
}

pub const Adapter = struct {
    const Pair = struct { at: u64 = 0, b: u64 = 0 };
    weights: [end - wide.first][wide.targets.len]Pair = @splat(@splat(.{})),
    workspace: ?Workspace = null,
    profile: *const Profile,
    pin: [64]u8,
    mid: u64,
    storage: gpu.DeviceBuffer,
    max_rows: usize,
    down: gpu.Function,
    up: gpu.Function,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, kit: *const gpu.Kit, rank: usize, dir: []const u8, max_rows: usize) !Adapter {
        return initProfile(&tiny, gpa, io, d, kit, rank, dir, max_rows, try l2PinFromEnv());
    }

    pub fn initMax(gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, kit: *const gpu.Kit, rank: usize, dir: []const u8, max_rows: usize, loop: bool) !Adapter {
        var self = try initProfile(&wide, gpa, io, d, kit, rank, dir, max_rows, max_digest);
        errdefer self.deinit();
        // the entry between passes: only the looped profile (L4) runs a second pass
        if (loop) self.workspace = try Workspace.init(gpa, io, d, kit, dir, max_rows);
        return self;
    }

    fn initProfile(comptime p: *const Profile, gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, kit: *const gpu.Kit, rank: usize, dir: []const u8, max_rows: usize, pin: []const u8) !Adapter {
        const groups = if (p == &wide) Target.wo_a.spec().localGroups() else 1;
        if (rank >= 2 or max_rows == 0 or max_rows > std.math.maxInt(u32) / groups) return error.BadAdapterGeometry;
        if (pin.len != 64) return error.BadAdapterPin;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const json = try checked(a, io, dir, "loop.json", pin, 4096);
        const m = try std.json.parseFromSliceLeaky(Manifest, a, json, .{ .ignore_unknown_fields = true });
        if (p == &tiny) try checkEntry(gpa, io, dir, m.entry_sha256);
        const down = try kit.function("loom.lora_down", &.{});
        const up = try kit.function("loom.lora_up", &.{});
        const weight_bytes = comptime p.weightBytes();
        const storage = try gpu.DeviceBuffer.alloc(d, weight_bytes + max_rows * groups * p.r * @sizeOf(f32));
        var pin_arr: [64]u8 = undefined;
        @memcpy(&pin_arr, pin[0..64]);
        var self: Adapter = .{
            .storage = storage,
            .profile = p,
            .pin = pin_arr,
            .mid = storage.ptr + weight_bytes,
            .max_rows = max_rows,
            .down = down,
            .up = up,
        };
        errdefer self.deinit();
        const temp = try a.alloc(f32, p.r * Target.wq_b.spec().localN());
        var offset: usize = 0;
        try self.load(gpa, io, dir, "core/adapter.safetensors", m.adapters.core.adapter_sha256, p.first, coda, rank, temp, &offset);
        try self.load(gpa, io, dir, "coda/adapter.safetensors", m.adapters.coda.adapter_sha256, coda, end, rank, temp, &offset);
        std.debug.assert(offset == weight_bytes);
        return self;
    }

    fn load(self: *Adapter, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, file: []const u8, expected: []const u8, lo: usize, hi: usize, rank: usize, temp: []f32, offset: *usize) !void {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const bytes = try checked(a, io, dir, file, expected, 96 << 20);
        const p = self.profile;
        const f = try Tensors.parse(a, bytes, (hi - lo) * p.tensorsPerLayer());
        for (lo..hi) |li| for (p.targets) |t| {
            const s = t.spec();
            const a_bytes = p.r * s.localK() * @sizeOf(f32);
            const b_bytes = p.r * s.localN() * @sizeOf(f32);
            // All group A transposes followed by all B matrices. This gives
            // wo_a one launch pair per layer, without gathering activations.
            const b_offset = offset.* + a_bytes * s.localGroups();
            self.weights[li - wide.first][@backingInt(t)] = .{
                .at = self.storage.ptr + offset.*,
                .b = self.storage.ptr + b_offset,
            };
            for (0..s.groups) |g| {
                var buf: [80]u8 = undefined;
                const key = if (s.groups == 1)
                    try std.fmt.bufPrint(&buf, "blocks.{d}.{s}.lora_a", .{ li, s.name })
                else
                    try std.fmt.bufPrint(&buf, "blocks.{d}.{s}.g{d}.lora_a", .{ li, s.name, g });
                const mat_a = try f.matrix(key, s.k, p.r);
                key[key.len - 1] = 'b';
                const mat_b = try f.matrix(key, p.r, s.n);
                // Validate both ranks' tensors, but upload only ours.
                const local_g = s.localGroup(rank, g) orelse continue;
                const at = temp[0 .. p.r * s.localK()];
                packA(at, mat_a, rank, p.r);
                try self.storage.upload(offset.* + local_g * a_bytes, std.mem.sliceAsBytes(at));
                var b = mat_b;
                if (s.split == .output) {
                    const local = temp[0 .. p.r * s.localN()];
                    packB(local, mat_b, rank, p.r);
                    b = local;
                }
                try self.storage.upload(b_offset + local_g * b_bytes, std.mem.sliceAsBytes(b));
            }
            offset.* = b_offset + b_bytes * s.localGroups();
        };
    }

    pub fn deinit(self: *Adapter) void {
        if (self.workspace) |*w| w.deinit();
        self.storage.free();
        self.* = undefined;
    }

    pub fn has(self: *const Adapter, li: usize) bool {
        return li >= self.profile.first and li < end;
    }

    /// Whether the adapter changes every target (the wide one: wo_a, wo_b and the shared expert too), on one pass or two.
    pub fn adaptsAll(self: *const Adapter) bool {
        return self.profile == &wide;
    }

    pub fn applyWoA(self: *const Adapter, stream: gpu.Stream, li: usize, x: u64, y: u64, rows: usize) !void {
        return self.apply(stream, li, .wo_a, x, y, rows);
    }

    /// Add the adapted shared expert projection to the routed sum before TP.
    pub fn applySharedDown(self: *const Adapter, stream: gpu.Stream, li: usize, x: u64, base: u64, out: u64, rows: usize) !void {
        if (!self.adaptsAll() or base == 0) return error.BadAdapterGeometry;
        return self.project(stream, li, .shexp_w2, x, base, out, rows);
    }

    /// All calls share one model stream's scratch. No allocation, copies or
    /// synchronization during capture. X is unrotated contiguous BF16.
    pub fn apply(self: *const Adapter, stream: gpu.Stream, li: usize, target: Target, x: u64, y: u64, rows: usize) !void {
        return self.project(stream, li, target, x, 0, y, rows);
    }

    fn project(self: *const Adapter, stream: gpu.Stream, li: usize, target: Target, x: u64, base: u64, y: u64, rows: usize) !void {
        if (!self.has(li) or rows == 0 or rows > self.max_rows) return error.BadAdapterGeometry;
        const pair = self.weights[li - wide.first][@backingInt(target)];
        if (pair.at == 0) return error.BadAdapterGeometry;
        const s = target.spec();
        const r = self.profile.r;
        const count: u32 = @intCast(rows * s.localGroups());
        const group_mask: u32 = @intCast(s.localGroups() - 1);
        var down: gpu.Args = .{};
        down.add(@as(u32, @intCast(s.localK())));
        down.add(x);
        down.add(pair.at);
        down.add(self.mid);
        down.add(group_mask);
        try gpu.launch.launch(self.down, .{ .grid = .{ .x = r, .y = count }, .block = .{ .x = 256 } }, stream, &down);
        var up: gpu.Args = .{};
        up.add(@as(u32, @intCast(s.localN())));
        up.add(self.mid);
        up.add(pair.b);
        up.add(y);
        up.add(@as(u32, @intFromBool(s.out_f32)));
        up.add(r);
        up.add(group_mask);
        up.add(base);
        try gpu.launch.launch(self.up, .{ .grid = .{ .x = @intCast(s.localN() / 32), .y = count }, .block = .{ .x = 128 } }, stream, &up);
    }
};

test "TP2 picks contiguous A input rows before transposing, and B columns within every rank component" {
    inline for (.{ tiny.r, wide.r }) |r| try checkPacking(r);
}

fn checkPacking(comptime r: usize) !void {
    var full: [4 * r]f32 = undefined;
    for (&full, 0..) |*v, i| v.* = @floatFromInt(i);
    var local: [2 * r]f32 = undefined;
    for (0..2) |rank| {
        packA(&local, &full, rank, r);
        for (0..r) |j| {
            try std.testing.expectEqual(full[rank * 2 * r + j], local[2 * j]);
            try std.testing.expectEqual(full[(rank * 2 + 1) * r + j], local[2 * j + 1]);
        }
        packB(&local, &full, rank, r);
        for (0..r) |j| try std.testing.expectEqualSlices(f32, full[4 * j + 2 * rank ..][0..2], local[2 * j ..][0..2]);
    }
    var replicated: [4 * r]f32 = undefined;
    packA(&replicated, &full, 1, r);
    for (0..r) |j| try std.testing.expectEqual(full[3 * r + j], replicated[4 * j + 3]);
}

test "wo_a keeps four complete contiguous groups per TP rank" {
    const s = Target.wo_a.spec();
    for (0..8) |g| {
        try std.testing.expectEqual(@as(?usize, g % 4), s.localGroup(g / 4, g));
        try std.testing.expectEqual(@as(?usize, null), s.localGroup(1 - g / 4, g));
    }
}

test "LoRA refuses altered bytes, wrong tensor type, transposed matrix and incomplete groups" {
    try std.testing.expectError(error.AdapterDigestMismatch, verify("{\"control\":false}", digest));
    try std.testing.expectError(error.AdapterDigestMismatch, verify("{\"control\":false}", max_digest));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const header =
        \\{"a":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},"b":{"dtype":"F16","shape":[2,1],"data_offsets":[8,12]}}
    ;
    var bytes: [8 + header.len + 12]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    const f = try Tensors.parse(a, &bytes, 2);
    _ = try f.matrix("a", 1, 2);
    try std.testing.expectError(error.BadAdapterTensor, f.matrix("a", 2, 1));
    try std.testing.expectError(error.BadAdapterTensor, f.matrix("b", 2, 1));
    try std.testing.expectError(error.BadAdapterTensor, Tensors.parse(a, &bytes, 4));
}

test "L2 pin parser accepts 64 lowercase hex and rejects uppercase, short or non-hex pins" {
    try std.testing.expectEqualStrings(tiny3_digest, parsePin(tiny3_digest).?);
    try std.testing.expectEqualStrings(digest, parsePin(digest).?);
    try std.testing.expect(parsePin("A" ++ tiny3_digest[1..]) == null);
    try std.testing.expect(parsePin("gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg") == null);
    try std.testing.expect(parsePin(tiny3_digest[0..63]) == null);
    try std.testing.expect(std.mem.eql(u8, tiny.sha, tiny3_digest));
}
