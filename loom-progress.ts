import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";

const widget = "loom-progress";
const health = "http://192.168.88.240:18091/health";

function applies({ model, agent }: ExtensionContext) {
  return agent.kind === "main" &&
    model?.provider === "ds41-1214-loom-ab" &&
    model.baseUrl === "http://192.168.88.240:18091/v1";
}

function elapsed(ms: number) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m${String(s % 60).padStart(2, "0")}s`;
}

function toolName(name: string) {
  return name.replace(/[^a-zA-Z0-9_.:-]/g, "").slice(0, 24) || "tool";
}

function todoStatus(details: unknown) {
  if (!details || typeof details !== "object" || !("phases" in details)) return undefined;
  const phases = details.phases;
  if (!Array.isArray(phases)) return undefined;
  let done = 0, total = 0;
  for (const phase of phases) {
    if (!Array.isArray(phase?.tasks)) continue;
    for (const task of phase.tasks) {
      if (task.status === "abandoned") continue;
      if (task.status === "completed") done++;
      total++;
    }
  }
  return total ? ` | todo ${done}/${total}` : "";
}

// Include restored sessions and earlier submissions on this branch, not other branches or clients.
function sessionStats(manager: ExtensionContext["sessionManager"]) {
  let ok = 0, errors = 0, todo: string | undefined;
  let entry = manager.getLeafEntry();
  while (entry && entry.type !== "reset_boundary") {
    if (entry.type === "message" && entry.message.role === "toolResult") {
      const message = entry.message;
      if (message.isError) errors++;
      else {
        ok++;
        if (message.toolName === "todo") todo ??= todoStatus(message.details);
      }
    } else if (entry.type === "custom" && entry.customType === "user_todo_edit") {
      todo ??= todoStatus(entry.data);
    }
    entry = entry.parentId ? manager.getEntry(entry.parentId) : undefined;
  }
  return { ok, errors, todo: todo ?? "" };
}

function serverStatus(data: unknown, run: Run) {
  if (!data || typeof data !== "object") return "health unavailable";
  const live = Reflect.get(data, "live");
  if (![live?.connections, live?.waiting, live?.prefilling, live?.decoding].every(Number.isFinite)) {
    return "health unavailable";
  }
  const rate = (n: number) => Number.isFinite(n) && n > 0 ? ` ${n.toFixed(1)} t/s` : "";
  const parts: string[] = [];
  if (live.prefilling) {
    const { prefill_processed_tokens: processed, prefill_total_tokens: total, prefill_cached_tokens: cached } = live;
    // The processed count already includes prefix hits. Older servers only expose the rate.
    const known = Number.isFinite(total) && total > 0 && Number.isFinite(processed);
    const progress = known ? ` ${Math.floor(100 * processed / total)}% ${processed}/${total}` : "";
    const hits = Number.isFinite(cached) && cached > 0 ? ` (${cached} cached)` : "";
    // The engine's prefill rate describes the last completed pass. Measure the live one instead.
    const prev = run.prefill;
    const now = Date.now();
    const fresh = processed - cached;
    if (!prev || prev.total !== total || prev.cached !== cached || fresh < prev.fresh) {
      run.prefill = { total, cached, fresh, at: now, speed: 0 };
    } else if (fresh > prev.fresh && now > prev.at) {
      run.prefill = { total, cached, fresh, at: now, speed: (fresh - prev.fresh) * 1000 / (now - prev.at) };
    }
    const speed = run.prefill && now - run.prefill.at < 4000 ? run.prefill.speed : 0;
    parts.push(`prefill${progress}${hits}${rate(known ? speed : live.prefill_tokens_per_second)}`);
  } else {
    run.prefill = undefined;
  }
  if (live.decoding) parts.push(`decode${rate(live.decode_tokens_per_second)}`);
  if (live.waiting) parts.push(`${live.waiting} queued`);
  return `${parts.join(" | ") || "idle"} | ${live.connections} conn`;
}

class Run {
  readonly ctx: ExtensionContext;
  readonly started = Date.now();
  readonly stats;
  readonly running = new Map<string, { name: string; started: number }>();
  readonly bytes = new Map<number, number>();
  turn = 0;
  turnStarted = this.started;
  activity = this.started;
  phase = "starting";
  previous = "";
  streak = 0;
  lastResult = "";
  cacheRead?: number;
  inferring = false;
  server = "sampling";
  prefill?: { total: number; cached: number; fresh: number; at: number; speed: number };
  request?: AbortController;
  cancelTimer?: () => void;
  repaint?: () => void;
  finished = 0;

  constructor(ctx: ExtensionContext) {
    this.ctx = ctx;
    this.stats = sessionStats(ctx.sessionManager);
  }
}

function rows(run: Run) {
  const now = run.finished || Date.now();
  const { ok, errors, todo } = run.stats;
  const count = ok + errors + run.running.size;
  const cache = run.cacheRead === undefined ? "" : ` | cache read ${run.cacheRead} tok`;
  const session = `Session: ${count} tools (${ok} ok, ${errors} err)${todo}`;
  const title = `Loom ${elapsed(now - run.started)} | T${run.turn}`;
  if (run.finished) return [`${title} ${run.phase}${cache}`, session];

  const active: string[] = [];
  for (const tool of run.running.values()) {
    if (active.length === 2) break;
    active.push(`${tool.name} ${elapsed(now - tool.started)}`);
  }
  const more = run.running.size > 2 ? ` +${run.running.size - 2}` : "";
  const phase = active.length ? `running ${active.join(", ")}${more}` : run.phase;
  const quiet = now - run.activity;
  const age = quiet >= 30_000 ? `! no OMP update ${elapsed(quiet)}` : `updated ${elapsed(quiet)} ago`;
  const repeat = run.streak >= 4 ? `! ${run.previous} x${run.streak} in a row | ` : "";
  const lines = [
    `${title} ${elapsed(now - run.turnStarted)} | ${phase} | ${age}`,
    `${repeat}${session}${run.lastResult}`,
  ];
  if (run.inferring) lines.push(`Server (all): ${run.server}`);
  else if (cache) lines[1] += cache;
  return lines;
}

function stopInference(run: Run) {
  run.inferring = false;
  run.prefill = undefined;
  run.request?.abort();
  run.request = undefined;
  run.bytes.clear();
}

async function sample(run: Run) {
  if (!run.inferring || run.request) return;
  const controller = new AbortController();
  run.request = controller;
  let status = "health unavailable";
  try {
    const response = await fetch(health, {
      credentials: "omit", redirect: "error",
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(900)]),
    });
    if (response.ok) {
      const data = await response.json();
      if (run.request === controller) status = serverStatus(data, run);
    }
    else await response.body?.cancel();
  } catch {
    // Health is optional. Do not retain a stale rate or report network errors in the transcript.
  }
  if (run.request !== controller) return;
  run.request = undefined;
  run.server = status;
  run.repaint?.();
}

export default function (pi: ExtensionAPI) {
  let run: Run | undefined;
  let focusedChild = false;

  function clear() {
    if (!run) return;
    stopInference(run);
    run.cancelTimer?.();
    run.ctx.ui.setWidget(widget, undefined);
    run = undefined;
  }

  function mount(task: Run) {
    if (focusedChild) return;
    task.ctx.ui.setWidget(widget, ui => {
      task.repaint = () => ui.requestRender();
      return { render: () => applies(task.ctx) ? rows(task) : [] };
    }, { placement: "aboveEditor" });
  }

  pi.on("agent_start", (_event, ctx) => {
    if (!ctx.hasUI || ctx.mode !== "tui" || !applies(ctx)) return clear();
    if (run && !run.finished) return; // Resuming an automatic continuation or background wait.
    clear();
    const task = new Run(ctx);
    run = task;
    mount(task);
    const timer = ctx.setInterval(async () => {
      if (run !== task || task.finished) return;
      if (!applies(ctx)) return clear();
      task.repaint?.();
      if (!focusedChild) await sample(task);
    }, 1000);
    task.cancelTimer = () => ctx.clearTimer(timer);
  });

  pi.on("turn_start", (_event, ctx) => {
    if (!run || run.finished) return;
    if (!applies(ctx)) return clear();
    stopInference(run);
    run.turn++;
    run.turnStarted = run.activity = Date.now();
    run.phase = "waiting for model";
    run.inferring = true;
    run.server = "sampling";
    run.repaint?.();
  });

  pi.on("message_update", ({ assistantMessageEvent: event }) => {
    if (!run?.inferring) return;
    run.activity = Date.now();
    if (event.type === "toolcall_start" || event.type === "toolcall_delta" || event.type === "toolcall_end") {
      const index = event.contentIndex;
      const block = event.type === "toolcall_end" ? event.toolCall : event.partial.content[index];
      const name = block?.type === "toolCall" && block.name ? toolName(block.name) : "tool";
      let bytes = run.bytes.get(index) ?? 0;
      if (event.type === "toolcall_start") bytes = 0;
      if (event.type === "toolcall_delta") bytes += Buffer.byteLength(event.delta);
      run.bytes.set(index, bytes);
      run.phase = `writing ${name} args ${bytes} B`;
      if (event.type !== "toolcall_delta") run.repaint?.();
    } else if (event.type === "thinking_delta") run.phase = "thinking";
    else if (event.type === "text_delta") run.phase = "responding";
    else if (event.type === "start") run.bytes.clear();
  });

  pi.on("message_end", ({ message }) => {
    if (!run || run.finished || message.role !== "assistant") return;
    stopInference(run);
    run.activity = Date.now();
    run.phase = message.stopReason === "stop" ? "done" : message.stopReason === "toolUse" ? "dispatching" : message.stopReason;
    run.cacheRead = Number.isFinite(message.usage?.cacheRead) ? message.usage.cacheRead : undefined;
    run.repaint?.();
  });

  pi.on("tool_execution_start", ({ toolCallId, toolName: name }) => {
    if (!run || run.finished) return;
    stopInference(run);
    run.activity = Date.now();
    const label = toolName(name);
    run.running.set(toolCallId, { name: label, started: run.activity });
    run.streak = run.previous === label ? run.streak + 1 : 1;
    run.previous = label;
    run.repaint?.();
  });

  pi.on("tool_execution_update", ({ toolCallId }) => {
    if (run?.running.has(toolCallId)) run.activity = Date.now();
  });

  pi.on("tool_execution_end", ({ toolCallId, toolName: name, isError, result }) => {
    if (!run || run.finished) return;
    const tool = run.running.get(toolCallId);
    if (!tool) return;
    run.activity = Date.now();
    run.running.delete(toolCallId);
    if (isError) run.stats.errors++;
    else run.stats.ok++;
    if (name === "todo" && !isError && result && typeof result === "object" && "details" in result) {
      run.stats.todo = todoStatus(result.details) ?? "";
    }
    run.lastResult = ` | last ${tool.name} ${isError ? "error" : "ok"} ${elapsed(run.activity - tool.started)}`;
    run.repaint?.();
  });

  pi.on("agent_end", (event, ctx) => {
    if (!run || run.finished) return;
    if (!applies(ctx)) return clear();
    stopInference(run);
    run.running.clear();
    run.activity = Date.now();
    if (event.willContinue) {
      run.phase = event.awaitingAsyncWork ? "waiting for background work" : "continuing";
    } else {
      run.finished = run.activity;
      run.cancelTimer?.();
      const timer = ctx.setTimeout(clear, 15_000);
      run.cancelTimer = () => ctx.clearTimer(timer);
    }
    run.repaint?.();
  });

  pi.on("agent_view_changed", ({ agentId }) => {
    focusedChild = agentId !== undefined;
    if (!run) return;
    if (!focusedChild) mount(run);
    else {
      run.repaint = undefined;
      run.ctx.ui.setWidget(widget, undefined);
    }
  });
  pi.on("session_switch", clear);
  pi.on("session_clear", clear);
  pi.on("session_branch", clear);
  pi.on("session_tree", clear);
  pi.on("session_shutdown", clear);
}
