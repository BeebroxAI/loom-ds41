import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

const MiB = 1024 * 1024;
const python = process.platform === "win32"
  ? join(homedir(), "AppData", "Local", "Programs", "Python", "Python313", "python.exe")
  : "/usr/bin/python3";
const worker = join(homedir(), ".omp", "agent", "extensions", "loom-tiles.py");
type Plan = {
  pixels: number; width: number; height: number; rows: number; cols: number;
  tiles: { box: number[]; png: string }[];
};
type Part = { type: string; text?: string; image_url?: string | { url: string; detail?: string } };
type Message = { content?: string | Part[] };

function prepare(bytes: Buffer): Promise<Plan> {
  const { promise, resolve, reject } = Promise.withResolvers<Plan>();
  const child = execFile(python, ["-I", worker], {
    timeout: process.platform === "win32" ? 60000 : 15000, windowsHide: true, maxBuffer: 44 * MiB, encoding: "utf8",
  }, (error, stdout) => {
    if (error) return reject(error);
    try { resolve(JSON.parse(stdout)); } catch (e) { reject(e); }
  });
  child.stdin!.on("error", reject);
  child.stdin!.end(bytes);
  return promise;
}

export default function (pi: ExtensionAPI) {
  // Hold no source images or disk cache. Unchanged tiles yield identical PNGs and
  // hit the engine's image memo and embedding cache even if another tile changes.
  const cache = new Map<string, { plan: Plan; size: number }>();
  let held = 0;
  async function lookup(url: string) {
    const key = createHash("sha256").update(url).digest("hex");
    const hit = cache.get(key);
    if (hit) {
      cache.delete(key);
      cache.set(key, hit);
      return hit.plan;
    }
    const plan = await prepare(Buffer.from(url.slice(url.indexOf(",") + 1), "base64"));
    const size = plan.tiles.reduce((n, t) => n + t.png.length, 0);
    if (!cache.has(key)) {
      while (cache.size >= 64 || held + size > 48 * MiB) {
        const oldest = cache.keys().next().value!;
        held -= cache.get(oldest)!.size;
        cache.delete(oldest);
      }
      held += size;
      cache.set(key, { plan, size });
    }
    return plan;
  }
  pi.on("session_shutdown", () => { cache.clear(); held = 0; });
  pi.on("before_provider_request", async ({ payload }, ctx) => {
    const model = ctx.model;
    if (model?.provider !== "ds41-1214-loom-ab" ||
        model.baseUrl !== "http://192.168.88.240:18091/v1") return;
    const request = payload as { messages?: Message[] };
    if (!Array.isArray(request?.messages)) return;
    const images: Part[] = [];
    for (const msg of request.messages) {
      if (Array.isArray(msg.content)) for (const p of msg.content) if (p.type === "image_url") images.push(p);
    }
    // Reserve all original images (including history). 32 spans at the native
    // maximum of 1,024 tokens fit the 32,768-row allocation on both ranks.
    let slots = 32 - images.length;
    if (!images.length || slots < 2) return;
    let pixels = 134217728;
    let bytes = 128 * MiB - 65536 - Buffer.byteLength(JSON.stringify(request));
    if (bytes <= 0) return;
    // Occurrence, not object identity: a client may reuse one part in several messages.
    const additions = new Map<number, Part[]>();
    // Newest images get first choice. Never discard an original to fit a crop.
    const candidates: { index: number; plan: Plan }[] = [];
    let remainingBytes = bytes;
    try {
      for (let i = images.length - 1; i >= 0; --i) {
        const part = images[i];
        const source = part.image_url;
        const url = typeof source === "string" ? source : source?.url;
        if (!url || !/^data:image\/[^;,]+;base64,/i.test(url)) return;
        const plan = await lookup(url);
        pixels -= plan.pixels;
        if (pixels <= 0) return;
        if (typeof source !== "string" && source?.detail === "low") continue;
        const encoded = plan.tiles.reduce((n, t) => n + t.png.length, 0);
        if (plan.tiles.length && plan.tiles.length <= slots && encoded < remainingBytes) {
          remainingBytes -= encoded;
          candidates.push({ index: i, plan });
          slots -= plan.tiles.length;
        }
      }
    } catch (e) {
      const error = e as NodeJS.ErrnoException & { killed?: boolean };
      const reason = error.killed ? "worker timeout" : error.code ?? error.name;
      ctx.ui.notify(`Loom tiling unavailable; sending originals (${reason}).`, "warning");
      return;
    }
    for (const { index, plan } of candidates) {
      const area = plan.tiles.reduce((n, { box: [x, y, r, b] }) => n + (r - x) * (b - y), 0);
      if (area > pixels) continue;
      const detail: Part[] = [{ type: "text", text: `Detail crops of the preceding ${plan.width}x${plan.height} image, ${plan.cols} columns by ${plan.rows} rows, row-major from top left. Adjacent crops overlap; count shared features once.` }];
      for (const { png } of plan.tiles) detail.push({ type: "image_url", image_url: { url: `data:image/png;base64,${png}` } });
      const cost = Buffer.byteLength(JSON.stringify(detail));
      if (cost > bytes) continue;
      pixels -= area;
      bytes -= cost;
      additions.set(index, detail);
    }
    if (!additions.size) return;
    let index = 0;
    const messages = request.messages.map(msg => {
      if (!Array.isArray(msg.content) || !msg.content.some(p => p.type === "image_url")) return msg;
      const content: Part[] = [];
      for (const p of msg.content) {
        content.push(p);
        if (p.type !== "image_url") continue;
        const extra = additions.get(index++);
        if (extra) content.push(...extra);
      }
      return { ...msg, content };
    });
    return { ...request, messages };
  });
}
