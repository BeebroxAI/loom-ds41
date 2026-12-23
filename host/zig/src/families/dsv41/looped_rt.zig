//! Runtime helpers for Slider's Looped 1214 adapter on profile 3 (replacing retired L4 `-max`).
//! Implements `<think>` Phase-Gating (inclusive automaton over 128821/128822/128803/EOS), LoopCD-Hidden
//! (omega = 0.30, ref = prev = pass-0 s_0 at T=2), row-masked coda LoRA and SWA mirror from pass-0 rings
//! into loop_rings for rows that did not loop. Both TP ranks compute identical masks on the host from
//! mirrored committed stream sequences and round ids, with zero extra collective or sync.
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const round = @import("round.zig");
const depth = @import("depth.zig");

pub const think_start_id: i64 = 128821; // <think>
pub const think_end_id: i64 = 128822; // </think>
pub const user_token_id: i64 = 128803; // <｜User｜>
pub const eos_token_id: i64 = 1; // <｜end▁of▁sentence｜>

/// One step of phase_gate.py's advance_think_phase (inclusive of the input token `id`).
pub inline fn advanceThinkPhase(state: *bool, id: i64) void {
    if (id == think_start_id) {
        state.* = true;
    } else if (id == think_end_id or id == user_token_id or id == eos_token_id) {
        state.* = false;
    }
}

/// Committed in_think state after `ids` by scanning backward to the last automaton-relevant token.
/// Exact stateless equivalent of running advance_think_phase from index 0 with initial state false.
pub fn committedPhase(ids: []const i32) bool {
    var i: usize = ids.len;
    while (i > 0) {
        i -= 1;
        const t: i64 = ids[i];
        if (t == think_start_id or t == think_end_id or t == user_token_id or t == eos_token_id) {
            return t == think_start_id;
        }
    }
    return false;
}

/// Workspace hook at virtual-visit boundaries (called after engramPost materializes the HC post).
pub fn boundaryWork(m: anytype, ch: *prompt.Chunk, visit: depth.Visit) !void {
    const ws = &m.eng.lora.?.workspace.?;
    switch (visit.boundary) {
        .save => try ws.save(m.eng.s, ch.h, ch.pre, ch.n),
        .enter => {
            if (m.eng.looped_pg) try ws.saveFirst(m.eng.s, ch.h, ch.pre, ch.n);
            try ws.enter(m.eng.s, ch.h, ch.pre, ch.n);
        },
        .exit => if (m.eng.looped_pg) try ws.exit(m.eng.s, ch.h, ch.pre, m.eng.loop_mask, ch.n, m.eng.loop_omega),
        .none => unreachable,
    }
}

/// Prefill chunk setup on profile 3: prefill policy "t1" runs stock pass-0 layers without LoRA (reference
/// prefill_mode="t1" where active_depth=1 and effective_control=false) and mirrors pass-0 SWA into loop_rings.
/// Policy "loop" keeps 52 visits with pass-2 core LoRA and coda LoRA and uploads took_loop=1 for all rows.
pub fn prefillSetup(m: anytype, profile: u8, n: usize) !void {
    m.prefill_mirror_rings = false;
    if (profile != 3 or m.looped_adapter == null) return;
    if (m.looped_mode != 2 and !m.looped_prefill_loop) {
        m.eng.lora = null;
        m.eng.lora_schedule = false;
        m.eng.looped_pg = false;
        m.eng.lora_visit = 0;
        m.eng.lora_row_mask = 0;
        m.prefill_mirror_rings = true;
    } else if (m.eng.looped_pg) {
        try gpu.copyD2DAsync(m.eng.d, m.eng.s.handle, m.loop_mask_buf.?.ptr, m.loop_ones_buf.?.ptr, n * @sizeOf(u32));
    }
}

/// Called from visitPrompt before layer execution: once all pass-0 core layers 24..35 of this chunk have
/// been enqueued on m.stream, mirror their pass-0 ring slots into loop_rings for prefill policy "t1".
pub fn maybeMirrorPrompt(m: anytype, ch: *prompt.Chunk, layer: usize) void {
    if (!m.prefill_mirror_rings or layer != 36) return;
    mirrorRange(m, ch.start, ch.n);
}

fn mirrorRange(m: anytype, start_pos: usize, n: usize) void {
    if (n == 0) return;
    const e = &m.eng;
    const row_bytes: u32 = @intCast(e.c.head_dim * 2);
    const rs: u32 = @intCast(e.ringBytes() / @as(usize, row_bytes));
    const slot: u32 = @intCast(m.fill_slot);
    const pos0: u32 = @intCast(start_pos);
    const cnt: u32 = @intCast(n);
    for (depth.first..depth.coda) |li| {
        var args: gpu.Args = .{};
        args.add(m.rings[li]);
        args.add(e.loop_rings[li]);
        args.add(slot);
        args.add(pos0);
        args.add(rs);
        args.add(row_bytes);
        gpu.launch.launch(m.mirror_pos_fn, .{ .grid = .{ .x = cnt }, .block = .{ .x = 256 } }, e.s, &args) catch unreachable;
    }
}

fn mirrorNonLoopRings(m: anytype, rows_count: usize) !void {
    if (rows_count == 0) return;
    const e = &m.eng;
    const row_bytes: u32 = @intCast(e.c.head_dim * 2);
    const wslot = m.rd.wslotPtr();
    const mask = m.loop_mask_buf.?.ptr;
    for (depth.first..depth.coda) |li| {
        var args: gpu.Args = .{};
        args.add(wslot);
        args.add(mask);
        args.add(m.rings[li]);
        args.add(e.loop_rings[li]);
        args.add(row_bytes);
        args.add(@as(u32, 0));
        try gpu.launch.launch(m.mirror_fn, .{ .grid = .{ .x = @intCast(rows_count) }, .block = .{ .x = 256 } }, e.s, &args);
    }
}

fn runFwd(m: anytype, rows: round.Rows, graphs: ?*round.Graphs) !void {
    try round.forward(&m.eng, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*x| x else null, &.{}, rows, m.context_cap, null, graphs);
}

/// Round dispatch for verify: stock profiles unchanged; profile 3 dispatches on looped_mode.
pub fn forwardVerify(m: anytype, rows: round.Rows, profile: u8) !void {
    if (profile != 3 or m.looped_adapter == null) return runFwd(m, rows, m.graphsFor(profile));
    const e = &m.eng;
    if (m.looped_mode == 2) {
        // T=1 same adapter (control_t1): 40 visits with LoRA on 24..39, no workspace entry.
        return runFwd(m, rows, if (m.looped_t1_graphs) |*g| g else null);
    }
    if (m.looped_mode == 1) {
        // Fixed T=2 without phase gate: every row loops (target_depth=2) with LoopCD and coda LoRA.
        try gpu.copyD2DAsync(e.d, e.s.handle, m.loop_mask_buf.?.ptr, m.loop_ones_buf.?.ptr, rows.ids.len * @sizeOf(u32));
        e.looped_pg = true;
        try runFwd(m, rows, if (m.looped_graphs) |*g| g else null);
        return;
    }
    // Phase-gated <think> recipe (loop_t2_pg). Compute per-row took_loop on host from committed prefix and
    // this round's input ids (both mirrored identically on rank 0 and rank 1 by Built.build).
    const wins = rows.windows orelse return error.BadRound;
    var mask: [round.max_rows]u32 = undefined;
    var r_fill: usize = 0;
    var any_loop = false;
    for (wins) |w| {
        if (w.seq.len < w.n or w.row + w.n > rows.ids.len or r_fill + w.n > round.max_rows) return error.BadRound;
        const committed_len = w.seq.len - w.n;
        var in_think = committedPhase(w.seq[0..committed_len]);
        for (0..w.n) |j| {
            advanceThinkPhase(&in_think, rows.ids[w.row + j]);
            mask[r_fill] = if (in_think) 1 else 0;
            if (in_think) any_loop = true;
            r_fill += 1;
        }
    }
    if (r_fill != rows.ids.len) return error.BadRound;
    try prompt.upload(e, m.loop_mask_buf.?.ptr, &mask, r_fill * @sizeOf(u32));
    if (!any_loop) {
        // FAST_T1: every row outside <think>. Target is bitwise stock on L1's own graph bank, so DSpark
        // acceptance and decode speed equal L1 here. Pass-0 SWA mirror after forward keeps loop_rings fresh.
        e.lora = null;
        e.lora_schedule = false;
        e.looped_pg = false;
        e.lora_visit = 0;
        e.lora_row_mask = 0;
        try runFwd(m, rows, if (m.graphs) |*g| g else null);
    } else {
        e.looped_pg = true;
        e.lora_row_mask = m.loop_mask_buf.?.ptr;
        try runFwd(m, rows, if (m.looped_graphs) |*g| g else null);
    }
    try mirrorNonLoopRings(m, r_fill);
}

test "<think> phase automaton matches phase_gate.py inclusive semantics and stateless backward scan" {
    const prompt_ids = [_]i32{ 10, 11, 128803, 20, think_start_id, 30, 31 };
    try std.testing.expect(committedPhase(&prompt_ids));
    // Row of <think> itself predicts first reasoning token -> in_think = true.
    var st = committedPhase(prompt_ids[0..4]);
    advanceThinkPhase(&st, think_start_id);
    try std.testing.expect(st);
    // </think> row already predicts first post-think answer token -> in_think = false (FAST_T1 for that row).
    advanceThinkPhase(&st, think_end_id);
    try std.testing.expect(!st);
    // A fresh <think> after user turn re-enters; user turn resets out.
    st = true;
    advanceThinkPhase(&st, user_token_id);
    try std.testing.expect(!st);
    try std.testing.expect(!committedPhase(&.{ 1, 2, 3 }));
    try std.testing.expect(!committedPhase(&.{ 128821, 40, 1, 50 }));
}
