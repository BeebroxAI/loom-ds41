import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { lookup } from "@oh-my-pi/pi-coding-agent/config/registry";

// OMP normalizes positional @files before session_start. A provider payload
// hook alone would only ever see a downsized WebP, too late to make crops.
export default function (pi: ExtensionAPI) {
  const resize = lookup("images.noAutoResize");
  const settings = pi.pi.settings;
  if (!resize || resize.isConfigured(settings)) return;
  const isLoom = (provider?: string) => provider === "ds41-1214-loom-ab";
  let pinned = false;
  function select(enabled: boolean) {
    if (enabled === pinned) return;
    if (enabled) resize!.override(settings, true);
    else resize!.clearOverride(settings);
    pinned = enabled;
  }
  const flag = process.argv.findIndex(s => s === "--model" || s.startsWith("--model="));
  const roles = lookup("modelRoles")?.get(settings) as Record<string, string> | undefined;
  const initial = flag < 0 ? roles?.default : process.argv[flag] === "--model" ? process.argv[flag + 1] : process.argv[flag].slice(8);
  select(isLoom(initial?.split("/")[0]));
  function update(_: unknown, ctx: ExtensionContext) {
    if (ctx.agent.kind !== "main") return;
    select(ctx.model?.baseUrl === "http://192.168.88.240:18091/v1" && isLoom(ctx.model.provider));
  }
  pi.on("session_start", update);
  pi.on("session_switch", update);
  pi.on("input", update);
  pi.on("before_agent_start", update);
  pi.on("session_shutdown", () => select(false));
}
