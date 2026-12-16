//! Shared coherent slot ABI, monotonic deadlines and proxy progress policy.
const std = @import("std");
const c = std.c;
pub const max_slots = 16;

/// abi.h's tf_ds_coll_slot, field for field (checked below).
pub const Slot = extern struct { ready: u64, done: u64, consumed: u64, bytes: u64, site: u64, pad: [3]u64 };
/// abi.h's tf_ds_coll_shared, field for field (checked below).
pub const Shared = extern struct {
    abort: u32,
    pad0: u32,
    seq: u64,
    staged: u32,
    collected: u32,
    pad1: [5]u64,
    slot: [max_slots]Slot,
};

/// The slab header has one definition for hipcc and Zig: abi.h's structs. Every field must sit where abi.h puts it.
fn sameLayout(comptime Z: type, comptime C: type) void {
    if (@sizeOf(Z) != @sizeOf(C)) @compileError(@typeName(Z) ++ " and abi.h's " ++ @typeName(C) ++ " differ in size");
    for (@typeInfo(Z).@"struct".field_names) |name| {
        if (@offsetOf(Z, name) != @offsetOf(C, name)) @compileError(@typeName(Z) ++ "." ++ name ++ " is not where abi.h puts it");
    }
}

pub fn validate(comptime C: type) void {
    sameLayout(Slot, C.tf_ds_coll_slot);
    sameLayout(Shared, C.tf_ds_coll_shared);
    if (C.TF_DS_COLL_MAX_SLOTS != max_slots) @compileError("abi.h TF_DS_COLL_MAX_SLOTS is not tcp_proxy.max_slots");
}

pub fn monotonicNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// An idle proxy thread spins for `idle_spin_ns`, then sleeps `idle_sleep_ns` per check, past `idle_deep_ns` longer.
pub const idle_spin_ns: u64 = 20 * std.time.ns_per_ms;
pub const idle_sleep_ns: u64 = 50 * std.time.ns_per_us;
pub const idle_deep_ns: u64 = std.time.ns_per_s;
pub const idle_deep_sleep_ns: u64 = 2 * std.time.ns_per_ms;

/// One check's wait of a proxy thread that found no work; `idle_since` is 0 until the first idle check.
pub fn idleWait(idle_since: *u64) void {
    const now = monotonicNs();
    if (idle_since.* == 0) idle_since.* = now;
    const idle = now - idle_since.*;
    if (idle <= idle_spin_ns) return std.atomic.spinLoopHint();
    // a real sleep: sched_yield keeps the thread runnable and burns a core while idle
    const ns = if (idle > idle_deep_ns) idle_deep_sleep_ns else idle_sleep_ns;
    var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(ns) };
    _ = std.c.nanosleep(&ts, null);
}

/// Sets the abort word to 1 unless it is set: a device wait's 2 (coll.hip tf_ds_coll_fail) stays for deviceGaveUp.
pub fn raiseAbort(shared: *Shared) void {
    _ = @cmpxchgStrong(u32, &shared.abort, 0, 1, .acq_rel, .acquire);
}

/// When a device wait set the abort word (2: past its deadline, TF_COLL_GPU_WAIT_S, or a slot's done past its own
/// gather), the first proxy thread to see it logs one line with the slot's words and marks it logged (3); 1 (the host
/// raised it) was logged where it was raised. coll.stage waits for consumed + nslot >= its gather, coll.collect for
/// done == seq.
pub fn deviceGaveUp(shared: *Shared, rank: u32, q: u64, nslot: u32, what: []const u8, phaseName: *const fn (u32) []const u8) void {
    if (@cmpxchgStrong(u32, &shared.abort, 2, 3, .acq_rel, .acquire) != null) return;
    const slot: usize = @intCast(q % nslot);
    const w = &shared.slot[slot];
    const last = @atomicLoad(u64, &shared.seq, .acquire);
    const lw = &shared.slot[@intCast(last % nslot)];
    const site: u32 = @truncate(lw.site);
    std.log.warn("collectives: rank {d}: a device wait gave up (past TF_COLL_GPU_WAIT_S, or a done past its gather) while the proxy was {s} {d}: last staged {d} ({s} layer {d}, {d} bytes); slot {d} ready {d} done {d} consumed {d}", .{
        rank, what, q, last, phaseName(site), site & 0xffff, lw.bytes,
        slot, @atomicLoad(u64, &w.ready, .acquire), @atomicLoad(u64, &w.done, .acquire), @atomicLoad(u64, &w.consumed, .acquire),
    });
}
