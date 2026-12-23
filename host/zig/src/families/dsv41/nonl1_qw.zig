//! Non-L1 lower-precision prompt weights (W8A16): each prompt EXL3 linear's W_q is unpacked once at startup,
//! its output Hadamard and svh folded into the weights (W_eff = W_q H * HAD_SCALE * svh), and quantized to INT8
//! with group-128 scales per output column. On non-L1 profiles (profile != 0, TF_DS_NONL1_QW=1) prompt GEMMs
//! dequantize W_eff into the existing ws.w scratch and multiply the rotated input through hipBLASLt; profile 0
//! (L1) never touches this path and keeps exact stock exl3.gemm arithmetic.
const std = @import("std");
const gpu = @import("gpu");
const exl3_prefill = @import("exl3_prefill.zig");
const exl3_linear = @import("exl3_linear.zig");
const tri_markov = @import("tri_markov.zig");
const weights = @import("weights.zig");

const LtH = ?*anyopaque;
const AlgoBytes = [24]u8;

const LtHeur = extern struct {
    algo: AlgoBytes align(8),
    workspaceSize: usize,
    state: c_int,
    wavesCount: f32,
    reserved: [4]c_int,
};

const AlgoBox = struct { a: AlgoBytes align(8) = @splat(0) };

const ShapeKey = struct { k: u32, n: u32, m: u32, os: u32, out_f32: bool };

const LtApi = struct {
    lib: std.DynLib,
    create: *const fn (*LtH) callconv(.c) c_int,
    destroy: *const fn (LtH) callconv(.c) c_int,
    descCreate: *const fn (*LtH, c_int, c_int) callconv(.c) c_int,
    descSetAttr: *const fn (LtH, c_int, *const anyopaque, usize) callconv(.c) c_int,
    descDestroy: *const fn (LtH) callconv(.c) c_int,
    layoutCreate: *const fn (*LtH, c_int, u64, u64, i64) callconv(.c) c_int,
    layoutDestroy: *const fn (LtH) callconv(.c) c_int,
    prefCreate: *const fn (*LtH) callconv(.c) c_int,
    prefDestroy: *const fn (LtH) callconv(.c) c_int,
    prefSetAttr: *const fn (LtH, c_int, *const anyopaque, usize) callconv(.c) c_int,
    algoGetHeuristic: *const fn (LtH, LtH, LtH, LtH, LtH, LtH, LtH, c_int, *LtHeur, *c_int) callconv(.c) c_int,
    matmul: *const fn (LtH, LtH, *const f32, ?*anyopaque, LtH, ?*anyopaque, LtH, *const f32, *const anyopaque, LtH, ?*anyopaque, LtH, *const anyopaque, ?*anyopaque, usize, ?*anyopaque) callconv(.c) c_int,

    fn load() !LtApi {
        var lib = std.DynLib.open("libhipblaslt.so.1") catch try std.DynLib.open("libhipblaslt.so");
        errdefer lib.close();
        return .{
            .lib = lib,
            .create = lib.lookup(*const fn (*LtH) callconv(.c) c_int, "hipblasLtCreate") orelse return error.MissingLtSymbol,
            .destroy = lib.lookup(*const fn (LtH) callconv(.c) c_int, "hipblasLtDestroy") orelse return error.MissingLtSymbol,
            .descCreate = lib.lookup(*const fn (*LtH, c_int, c_int) callconv(.c) c_int, "hipblasLtMatmulDescCreate") orelse return error.MissingLtSymbol,
            .descSetAttr = lib.lookup(*const fn (LtH, c_int, *const anyopaque, usize) callconv(.c) c_int, "hipblasLtMatmulDescSetAttribute") orelse return error.MissingLtSymbol,
            .descDestroy = lib.lookup(*const fn (LtH) callconv(.c) c_int, "hipblasLtMatmulDescDestroy") orelse return error.MissingLtSymbol,
            .layoutCreate = lib.lookup(*const fn (*LtH, c_int, u64, u64, i64) callconv(.c) c_int, "hipblasLtMatrixLayoutCreate") orelse return error.MissingLtSymbol,
            .layoutDestroy = lib.lookup(*const fn (LtH) callconv(.c) c_int, "hipblasLtMatrixLayoutDestroy") orelse return error.MissingLtSymbol,
            .prefCreate = lib.lookup(*const fn (*LtH) callconv(.c) c_int, "hipblasLtMatmulPreferenceCreate") orelse return error.MissingLtSymbol,
            .prefDestroy = lib.lookup(*const fn (LtH) callconv(.c) c_int, "hipblasLtMatmulPreferenceDestroy") orelse return error.MissingLtSymbol,
            .prefSetAttr = lib.lookup(*const fn (LtH, c_int, *const anyopaque, usize) callconv(.c) c_int, "hipblasLtMatmulPreferenceSetAttribute") orelse return error.MissingLtSymbol,
            .algoGetHeuristic = lib.lookup(*const fn (LtH, LtH, LtH, LtH, LtH, LtH, LtH, c_int, *LtHeur, *c_int) callconv(.c) c_int, "hipblasLtMatmulAlgoGetHeuristic") orelse return error.MissingLtSymbol,
            .matmul = lib.lookup(*const fn (LtH, LtH, *const f32, ?*anyopaque, LtH, ?*anyopaque, LtH, *const f32, *const anyopaque, LtH, ?*anyopaque, LtH, *const anyopaque, ?*anyopaque, usize, ?*anyopaque) callconv(.c) c_int, "hipblasLtMatmul") orelse return error.MissingLtSymbol,
        };
    }
};

// ABI constants verified against ROCm 10 <hipblaslt/hipblaslt.h> and <hip/hip_runtime_api.h> (printed via C probe).
const COMPUTE_32F: c_int = 2;
const R_32F: c_int = 0;
const R_16F: c_int = 2;
const R_16BF: c_int = 14;
const OP_N: c_int = 111;
const DESC_TRANSA: c_int = 0;
const DESC_TRANSB: c_int = 1;
const PREF_WS: c_int = 1;
const LT_SUCCESS: c_int = 0;

const LtDescs = struct {
    od: LtH = null,
    ad: LtH = null,
    bd: LtH = null,
    cd: LtH = null,
};

fn makeLtDescs(lt: *const LtApi, k: usize, n: usize, m: usize, os: usize, out_f32: bool) !LtDescs {
    var d: LtDescs = .{};
    errdefer descsDeinit(&d, lt);
    if (lt.descCreate(&d.od, COMPUTE_32F, R_32F) != LT_SUCCESS) return error.LtFailed;
    var opn: c_int = OP_N;
    if (lt.descSetAttr(d.od, DESC_TRANSA, &opn, @sizeOf(c_int)) != LT_SUCCESS) return error.LtFailed;
    if (lt.descSetAttr(d.od, DESC_TRANSB, &opn, @sizeOf(c_int)) != LT_SUCCESS) return error.LtFailed;
    const dt: c_int = if (out_f32) R_16F else R_16BF;
    const dtc: c_int = if (out_f32) R_32F else R_16BF;
    if (lt.layoutCreate(&d.ad, dt, n, k, @intCast(n)) != LT_SUCCESS) return error.LtFailed;
    if (lt.layoutCreate(&d.bd, dt, k, m, @intCast(k)) != LT_SUCCESS) return error.LtFailed;
    if (lt.layoutCreate(&d.cd, dtc, n, m, @intCast(os)) != LT_SUCCESS) return error.LtFailed;
    return d;
}

fn descsDeinit(d: *LtDescs, lt: *const LtApi) void {
    if (d.cd) |x| _ = lt.layoutDestroy(x);
    if (d.bd) |x| _ = lt.layoutDestroy(x);
    if (d.ad) |x| _ = lt.layoutDestroy(x);
    if (d.od) |x| _ = lt.descDestroy(x);
    d.* = .{};
}

/// Launch a kernel from this module's own .hsaco (loaded via gpu.Module.load): these kernels are not entries in
/// the TensorFold kit's manifest, so they call hipModuleLaunchKernel directly instead of gpu.launch.launch's
/// kit-metadata strict hook. Kit kernels (rot_in, unpack) still go through exl3_prefill and gpu.launch.launch.
fn rawLaunch(f: gpu.Function, gx: u32, gy: u32, bx: u32, stream: gpu.Stream, args: *gpu.Args) !void {
    try f.d.check(f.d.api.hipModuleLaunchKernel(f.handle, gx, gy, 1, bx, 1, 1, 0, stream.handle, args.pointers(), null), "hipModuleLaunchKernel");
}

fn callLt(d: *const LtDescs, lt: *const LtApi, lh: LtH, ws_ptr: ?*anyopaque, ws_len: usize, stream_h: ?*anyopaque, algo: *const AlgoBytes, a_ptr: u64, b_ptr: u64, c_ptr: u64) c_int {
    var one: f32 = 1.0;
    var zero: f32 = 0.0;
    return lt.matmul(lh, d.od, &one, @ptrFromInt(a_ptr), d.ad, @ptrFromInt(b_ptr), d.bd, &zero, @ptrFromInt(c_ptr), d.cd, @ptrFromInt(c_ptr), d.cd, algo, ws_ptr, ws_len, stream_h);
}

const Entry = struct {
    k: u32,
    n: u32,
    out_f32: bool,
    q8: u64,
    sc: u64,
};

const BufPair = struct { q8: gpu.DeviceBuffer, sc: gpu.DeviceBuffer };

pub const SetMode = enum { all, attn, attn_core };

pub fn parseSetMode(s: []const u8) SetMode {
    if (std.mem.eql(u8, s, "attn")) return .attn;
    if (std.mem.eql(u8, s, "attn_core")) return .attn_core;
    return .all;
}

pub const Table = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    module: gpu.Module,
    k_fold: gpu.Function,
    k_quant: gpu.Function,
    k_deq_f16: gpu.Function,
    k_deq_bf16: gpu.Function,
    k_to_bf16: gpu.Function,
    lt: LtApi,
    lh: LtH = null,
    lt_ws: gpu.DeviceBuffer,
    xh_bf: gpu.DeviceBuffer,
    bufs: std.ArrayList(BufPair) = .empty,
    entries: std.ArrayList(Entry) = .empty,
    by_key: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    algo_cache: std.AutoHashMapUnmanaged(ShapeKey, *AlgoBox) = .empty,
    algos: std.ArrayList(*AlgoBox) = .empty,

    pub fn enabledFromEnv() bool {
        const v = std.c.getenv("TF_DS_NONL1_QW") orelse return false;
        return !std.mem.eql(u8, std.mem.span(v), "0") and std.mem.span(v).len > 0;
    }

    fn keyOf(words: u64, out_f32: bool) u64 {
        return words *% 2 +% @as(u64, @intFromBool(out_f32));
    }

    pub fn deinit(t: *Table) void {
        t.deinitOwned(true, true);
    }

    fn deinitOwned(t: *Table, own_mod: bool, own_lib: bool) void {
        for (t.algos.items) |b| t.gpa.destroy(b);
        t.algos.deinit(t.gpa);
        t.algo_cache.deinit(t.gpa);
        t.by_key.deinit(t.gpa);
        t.entries.deinit(t.gpa);
        for (t.bufs.items) |*b| {
            b.q8.free();
            b.sc.free();
        }
        t.bufs.deinit(t.gpa);
        t.lt_ws.free();
        t.xh_bf.free();
        if (t.lh) |h| _ = t.lt.destroy(h);
        if (own_lib) t.lt.lib.close();
        if (own_mod) t.module.unload();
    }

    /// Unpack each target EXL3 linear once on `stream`, fold H128/svh in place, quantize group-128 INT8 per column
    /// and keep q8 + scales on the device. No collectives run here; both ranks build their own local tables.
    pub fn build(gpa: std.mem.Allocator, io: std.Io, d: *const gpu.Driver, stream: gpu.Stream, pf: *const exl3_prefill.Kernels, w: *const weights.Weights, chunk_cap: usize) !*Table {
        const hsaco_path = if (std.c.getenv("TF_DS_NONL1_QW_HSACO")) |v| std.mem.span(v) else "/tmp/nonl1_qw.hsaco";
        const mode = if (std.c.getenv("TF_DS_NONL1_QW_SET")) |v| parseSetMode(std.mem.span(v)) else .all;

        var t = try gpa.create(Table);
        errdefer gpa.destroy(t);
        const image = try std.Io.Dir.cwd().readFileAllocOptions(io, hsaco_path, gpa, .limited(64 << 20), .@"16", null);
        defer gpa.free(image);
        const mod = try gpu.Module.load(d, image);
        var in_table = false;
        errdefer if (!in_table) { var m2 = mod; m2.unload(); };
        const ltapi = try LtApi.load();
        var lib_in_table = false;
        errdefer if (!lib_in_table) { var l2 = ltapi; l2.lib.close(); };
        t.* = .{
            .gpa = gpa,
            .d = d,
            .module = mod,
            .k_fold = undefined,
            .k_quant = undefined,
            .k_deq_f16 = undefined,
            .k_deq_bf16 = undefined,
            .k_to_bf16 = undefined,
            .lt = ltapi,
            .lt_ws = .{ .d = d, .ptr = 0, .len = 0 },
            .xh_bf = .{ .d = d, .ptr = 0, .len = 0 },
        };
        in_table = true;
        lib_in_table = true;
        var t_ok = false;
        defer if (!t_ok) {
            t.deinit();
        };
        t.k_fold = try t.module.function("tf_ds_nonl1_fold_svh");
        t.k_quant = try t.module.function("tf_ds_nonl1_quant8");
        t.k_deq_f16 = try t.module.function("tf_ds_nonl1_deq8_f16");
        t.k_deq_bf16 = try t.module.function("tf_ds_nonl1_deq8_bf16");
        t.k_to_bf16 = try t.module.function("tf_ds_nonl1_to_bf16");
        if (t.lt.create(&t.lh) != LT_SUCCESS) return error.LtFailed;
        t.lt_ws = try gpu.DeviceBuffer.alloc(d, 32 << 20);
        t.xh_bf = try gpu.DeviceBuffer.alloc(d, @max(32 << 20, chunk_cap * 16384 * 2));

        // Gather requested (Linear, out_f32) pairs from the prompt mm call sites.
        const Want = struct { l: weights.Linear, out_f32: bool };
        var wants: std.ArrayList(Want) = .empty;
        defer wants.deinit(gpa);
        for (w.layers) |lay| {
            if (mode != .attn_core) {
                try wants.append(gpa, .{ .l = lay.wq_a, .out_f32 = false });
                try wants.append(gpa, .{ .l = lay.wkv, .out_f32 = false });
                try wants.append(gpa, .{ .l = lay.wq_b, .out_f32 = false });
            } else {
                try wants.append(gpa, .{ .l = lay.wq_a, .out_f32 = false });
                try wants.append(gpa, .{ .l = lay.wkv, .out_f32 = false });
            }
            if (mode != .attn_core) for (lay.wo_a[0..lay.groups]) |wo| try wants.append(gpa, .{ .l = wo, .out_f32 = false });
            if (mode == .all) {
                if (lay.comp_wkv) |cw| {
                    try wants.append(gpa, .{ .l = cw, .out_f32 = false });
                    try wants.append(gpa, .{ .l = cw, .out_f32 = true });
                }
                if (lay.comp_wgate) |cg| try wants.append(gpa, .{ .l = cg, .out_f32 = true });
                if (lay.idx_wq_b) |iq| try wants.append(gpa, .{ .l = iq, .out_f32 = false });
                if (lay.shared) |sh| {
                    try wants.append(gpa, .{ .l = sh.w1, .out_f32 = true });
                    try wants.append(gpa, .{ .l = sh.w3, .out_f32 = true });
                    try wants.append(gpa, .{ .l = sh.w2, .out_f32 = true });
                }
            }
        }

        // Quantize unique trellis tensors once (keyed by l.words).
        var uidx: std.AutoHashMapUnmanaged(u64, usize) = .empty;
        defer uidx.deinit(gpa);
        var max_kn: usize = 0;
        for (wants.items) |wt| {
            const l = wt.l;
            if (l.dense != 0 or l.dense_f16 != 0 or l.words == 0) continue;
            if (l.k % 128 != 0 or l.n % 16 != 0) continue;
            max_kn = @max(max_kn, @as(usize, l.k) * l.n);
        }
        if (max_kn == 0) return error.NoNonL1Linears;
        var tmp_w = try gpu.DeviceBuffer.alloc(d, max_kn * 2);
        defer tmp_w.free();

        for (wants.items) |wt| {
            const l = wt.l;
            if (l.dense != 0 or l.dense_f16 != 0 or l.words == 0) continue;
            if (l.k % 128 != 0 or l.n % 16 != 0 or l.k2 >= 17 or pf.unpack[l.k2][exl3_linear.codebook_mul1] == null) continue;
            var qi: usize = 0;
            if (uidx.get(l.words)) |existing| {
                qi = existing;
            } else {
                try exl3_prefill.unpack(pf, stream, l, tmp_w.ptr);
                {
                    var args: gpu.Args = .{};
                    args.add(tmp_w.ptr);
                    args.add(l.svh);
                    args.add(@as(c_int, @intCast(l.k)));
                    args.add(@as(c_int, @intCast(l.n)));
                    try rawLaunch(t.k_fold, @intCast(l.n / 128), @intCast((l.k + 7) / 8), 256, stream, &args);
                }
                var q8 = try gpu.DeviceBuffer.alloc(d, @as(usize, l.k) * l.n);
                errdefer q8.free();
                var sc = try gpu.DeviceBuffer.alloc(d, (@as(usize, l.k) / 128) * l.n * 2);
                errdefer sc.free();
                {
                    var args: gpu.Args = .{};
                    args.add(tmp_w.ptr);
                    args.add(q8.ptr);
                    args.add(sc.ptr);
                    args.add(@as(c_int, @intCast(l.k)));
                    args.add(@as(c_int, @intCast(l.n)));
                    try rawLaunch(t.k_quant, @intCast(l.n / 128), @intCast(l.k / 128), 128, stream, &args);
                }
                qi = t.bufs.items.len;
                try t.bufs.append(gpa, .{ .q8 = q8, .sc = sc });
                try uidx.put(gpa, l.words, qi);
            }
            try t.entries.append(gpa, .{
                .k = l.k,
                .n = l.n,
                .out_f32 = wt.out_f32,
                .q8 = t.bufs.items[qi].q8.ptr,
                .sc = t.bufs.items[qi].sc.ptr,
            });
            try t.by_key.put(gpa, keyOf(l.words, wt.out_f32), t.entries.items.len - 1);
        }
        try stream.synchronize();
        t_ok = true;
        std.log.info("dsv41: non-L1 QW8 prefill weights ready: {d} linear entries, {d:.1} MiB packed INT8+scales (profile 0 / L1 untouched)", .{ t.entries.items.len, @as(f64, @floatFromInt(totalPackedBytes(t))) / (1024.0 * 1024.0) });
        return t;
    }

    fn totalPackedBytes(t: *const Table) usize {
        var s: usize = 0;
        for (t.bufs.items) |b| s += b.q8.len + b.sc.len;
        return s;
    }

    fn pickAlgo(t: *Table, stream: gpu.Stream, k: usize, n: usize, m: usize, os: usize, out_f32: bool, ws_w: u64, ws_xh: u64, out: u64) !AlgoBox {
        var ld = try makeLtDescs(&t.lt, k, n, m, os, out_f32);
        defer descsDeinit(&ld, &t.lt);
        var pref: LtH = null;
        if (t.lt.prefCreate(&pref) != LT_SUCCESS) return error.LtFailed;
        defer _ = t.lt.prefDestroy(pref);
        var max_ws: usize = t.lt_ws.len;
        _ = t.lt.prefSetAttr(pref, PREF_WS, &max_ws, @sizeOf(usize));
        var heurs: [64]LtHeur = undefined;
        var got: c_int = 0;
        if (t.lt.algoGetHeuristic(t.lh, ld.od, ld.ad, ld.bd, ld.cd, ld.cd, pref, 64, &heurs[0], &got) != LT_SUCCESS) return error.LtFailed;

        var e0 = try gpu.Event.init(t.d, true);
        defer e0.deinit();
        var e1 = try gpu.Event.init(t.d, true);
        defer e1.deinit();
        try stream.synchronize();

        const dt_ptr: u64 = if (out_f32) ws_xh else t.xh_bf.ptr;
        var best_ms: f64 = std.math.inf(f64);
        var best = AlgoBox{};
        var found = false;
        for (heurs[0..@min(@as(usize, @intCast(@max(got, 0))), 32)]) |h| {
            if (h.state != 0 or h.workspaceSize > t.lt_ws.len) continue;
            // Verify launch validity synchronously first (host-side status; overwrites out only when it succeeds).
            if (callLt(&ld, &t.lt, t.lh, @ptrFromInt(t.lt_ws.ptr), t.lt_ws.len, @as(?*anyopaque, @ptrCast(stream.handle)), &h.algo, ws_w, dt_ptr, out) != LT_SUCCESS) continue;
            if (stream.synchronize()) |_| {} else |_| continue;
            e0.record(stream) catch continue;
            var ok_launch = true;
            for (0..3) |_| {
                if (callLt(&ld, &t.lt, t.lh, @ptrFromInt(t.lt_ws.ptr), t.lt_ws.len, @as(?*anyopaque, @ptrCast(stream.handle)), &h.algo, ws_w, dt_ptr, out) != LT_SUCCESS) {
                    ok_launch = false;
                    break;
                }
            }
            e1.record(stream) catch continue;
            if (!ok_launch) {
                stream.synchronize() catch {};
                continue;
            }
            e1.synchronize() catch continue;
            const ms = gpu.Event.elapsedMs(e0, e1) catch continue;
            if (ms < best_ms) {
                best_ms = ms;
                best.a = h.algo;
                found = true;
            }
        }
        if (!found) return error.LtNoAlgo;
        try stream.synchronize(); // restore out to a clean state after benchmarking (final real GEMM follows)
        return best;
    }

    /// Route a prompt EXL3 mm (m > 128) through QW8 W_eff + hipBLASLt when enabled for this non-L1 profile and
    /// present in the table. Returns true when handled; false to let the caller run stock exl3_prefill.matmul.
    pub fn matmul(t: *Table, pf: *const exl3_prefill.Kernels, stream: gpu.Stream, ws: exl3_prefill.Workspace, l: weights.Linear, x: u64, ldx: usize, out: u64, out_type: tri_markov.OutType, os: usize, m: usize) !bool {
        if (l.dense != 0 or l.dense_f16 != 0 or m == 0 or os % 8 != 0) return false;
        if (@as(usize, m) * @as(usize, l.k) > t.xh_bf.len / 2) return false;
        const out_f32 = out_type == .fp32;
        const idx = t.by_key.get(keyOf(l.words, out_f32)) orelse return false;
        const e = t.entries.items[idx];

        try exl3_prefill.rotIn(pf, stream, x, .bf16, ldx, l.suh, ws.xh, m, l.k);
        const gx: u32 = @intCast((l.k / 4) * (l.n / 16) / 128);
        if (out_f32) {
            var args: gpu.Args = .{};
            args.add(e.q8);
            args.add(e.sc);
            args.add(ws.w);
            args.add(@as(c_int, @intCast(e.k)));
            args.add(@as(c_int, @intCast(e.n)));
            try rawLaunch(t.k_deq_f16, gx, 1, 128, stream, &args);
        } else {
            var args: gpu.Args = .{};
            args.add(e.q8);
            args.add(e.sc);
            args.add(ws.w);
            args.add(@as(c_int, @intCast(e.k)));
            args.add(@as(c_int, @intCast(e.n)));
            try rawLaunch(t.k_deq_bf16, gx, 1, 128, stream, &args);
            // rotIn's FP16 xh -> BF16 input for Lt BF16 (in qh.xh_bf scratch).
            const cnt: usize = m * @as(usize, l.k);
            var carg: gpu.Args = .{};
            carg.add(ws.xh);
            carg.add(t.xh_bf.ptr);
            carg.add(@as(c_int, @intCast(cnt)));
            try rawLaunch(t.k_to_bf16, @intCast((cnt / 2 + 255) / 256), 1, 256, stream, &carg);
        }

        const skey: ShapeKey = .{ .k = e.k, .n = e.n, .m = @intCast(m), .os = @intCast(os), .out_f32 = out_f32 };
        var algo_ptr: *const AlgoBox = undefined;
        if (t.algo_cache.get(skey)) |box| {
            algo_ptr = box;
        } else {
            const box = try t.gpa.create(AlgoBox);
            box.* = try t.pickAlgo(stream, e.k, e.n, m, os, out_f32, ws.w, ws.xh, out);
            try t.algos.append(t.gpa, box);
            try t.algo_cache.put(t.gpa, skey, box);
            algo_ptr = box;
        }

        var ld = try makeLtDescs(&t.lt, e.k, e.n, m, os, out_f32);
        defer descsDeinit(&ld, &t.lt);
        const x_ptr: u64 = if (out_f32) ws.xh else t.xh_bf.ptr;
        if (callLt(&ld, &t.lt, t.lh, @ptrFromInt(t.lt_ws.ptr), t.lt_ws.len, @as(?*anyopaque, @ptrCast(stream.handle)), &algo_ptr.a, ws.w, x_ptr, out) != LT_SUCCESS) return error.LtMatmulFailed;
        return true;
    }
};

test "nonl1_qw ABI layout and key bijectivity" {
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(LtHeur));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(LtHeur));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(LtHeur, "workspaceSize"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(LtHeur, "state"));
    try std.testing.expectEqual(Table.keyOf(0x1000, false), Table.keyOf(0x1000, false));
    try std.testing.expect(Table.keyOf(0x1000, false) != Table.keyOf(0x1000, true));
    try std.testing.expect(Table.keyOf(0x1000, true) != Table.keyOf(0x1001, false));
    try std.testing.expectEqual(SetMode.attn_core, parseSetMode("attn_core"));
}
