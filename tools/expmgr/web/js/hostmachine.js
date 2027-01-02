/* expmgr web UI: The machine behind a host, where expmgr can switch it on and off: a Colab runtime or the machine of a
   plugin. What its card shows of it, its start and stop, and the plugin's fields in the host dialog */
import { $, api, badge, dur, esc, now, toast } from "./core.js";

/** `plugin:NAME` of the dialog's kind, as the plugin's name ("" for the other kinds) */
export const pluginOf = (kind) => (kind.startsWith("plugin:") ? kind.slice(7) : "");
/** The dialog's kind of a host */
export const kindOfHost = (h) => (h?.kind === "plugin" ? `plugin:${h.provider}` : h?.kind || "ssh");

/** The badge of a machine that does not simply run ("": it does, or expmgr does not switch it) */
export function machineBadge(h) {
  const state = h.machine?.state;
  // Before the Colab CLI's answer, which is the one from before the start or stop
  if (state === "starting" || state === "stopping") return badge(state);
  if (h.colab) {
    if (h.colab.session_running === false) return `<span class="badge draft" title="Its Colab session is not running: start it to train there">runtime off</span>`;
    if (!h.unreachable_since && typeof h.colab.session_running !== "boolean") return `<span class="badge draft" title="The Colab CLI has not said yet whether the session runs (a read-only preview never asks)">runtime not known</span>`;
    return "";
  }
  if (!state || state === "running") return "";
  if (state === "stopped") return `<span class="badge draft" title="The machine is off: start it to train there">off</span>`;
  return h.unreachable_since ? "" : `<span class="badge draft" title="The plugin could not say whether the machine runs">state not known</span>`;
}

/* A colab host: its session and the account's compute units, as the Colab CLI said last */
function colabLines(h) {
  const c = h.colab, state = h.machine?.state;
  const session = state === "starting" || state === "stopping" ? state
    : c.session_running === null || c.session_running === undefined ? `<span class="faint">not asked yet</span>`
    : c.session_running ? `running${c.running_since ? ` for ${dur(now() - c.running_since)}` : ""}${h.colab_gpu ? ` · ${esc(h.colab_gpu)}` : ""}` : `<span class="faint">not running</span>`;
  const u = c.usage || {};
  const units = Number.isFinite(u.balance) ? `${esc(u.balance)} units left${Number.isFinite(u.rate_per_hour) ? ` · <b>${esc(u.rate_per_hour)}/h</b> now` : ""}` : `<span class="faint">${c.error ? esc(c.error.slice(0, 200)) : "not asked yet"}</span>`;
  return `<dt>Colab</dt><dd>session <span class="mono">${esc(h.colab_session)}</span> ${session}</dd>
      <dt>Units</dt><dd>${units}</dd>`;
}

/** The card's lines on the machine: its state, the values of the plugin's fields and its details, each value once */
export function machineLines(h) {
  if (h.colab) return colabLines(h);
  const m = h.machine;
  if (!m) return "";
  const said = Object.values(m.details || {});
  const fields = Object.entries(h.provider_fields || {}).filter(([, v]) => !said.includes(v));
  const line = (pairs) => pairs.map(([k, v]) => `${esc(k)} <b>${esc(v)}</b>`).join(" · ");
  const since = m.state === "running" && m.since ? ` for ${dur(now() - m.since)}` : "";
  const state = m.state === "stopped" ? "off" : m.state === "unknown" ? "state not known" : m.state;
  const lines = [line(fields), line(Object.entries(m.details || {}))].filter(Boolean).map((l) => `<div class="small muted">${l}</div>`).join("");
  return `<dt>Machine</dt><dd>${esc(state)}${since} <span class="faint">by the plugin ${esc(h.provider)}</span>${lines}</dd>`;
}

/** What keeps an idle machine running, and why its state is not known */
export function machineNotes(h) {
  const m = h.colab ? null : h.machine;
  if (!m) return "";
  return `${m.note ? `<div class="msg warn small">${esc(m.note)}</div>` : ""}${m.error ? `<div class="msg err small">${esc(m.error.slice(0, 400))}</div>` : ""}`;
}

/** When an idle machine is stopped; one without that limit runs, and costs, until somebody stops it */
export function idleStopLine(h) {
  const what = h.colab ? "runtime" : "machine";
  return h.idle_shutdown_min ? `${what} stopped after ${esc(h.idle_shutdown_min)} min idle` : `no idle stop: the ${what} runs until you stop it`;
}

/** The card's Start and Stop (both while a plugin's machine is in no known state, none while it stops) */
export function machineButtons(h) {
  if (!h.machine) return "";
  const a = esc(h.alias), what = h.colab ? "runtime" : "machine", state = h.machine.state;
  const start = h.colab ? "Start a runtime (colab new: billed per hour)" : "Start the machine; its provider may bill it from then on";
  const stop = h.colab ? "Stop the runtime (ends its billing); its R2 credentials are deleted there first" : "Stop the machine (refused while trainings run on it)";
  const button = (act, title) => `<button class="icon" data-host-act="${act}" data-alias="${a}" title="${title}">${act === "start" ? "Start" : "Stop"} ${what}</button>`;
  if (state === "starting" && h.colab) return `<button class="icon" disabled>Starting…</button>`;
  if (state === "stopping") return `<button class="icon" disabled>Stopping…</button>`;
  return `${state === "stopped" || state === "unknown" ? button("start", start) : ""}${state !== "stopped" && !(state === "unknown" && h.colab) ? button("stop", stop) : ""}`;
}

/** Start or stop the machine after asking; `redraw` shows that it is under way, which can take minutes */
export async function switchMachine(act, h, redraw) {
  const what = h.colab ? "runtime" : "machine", a = h.alias;
  const disk = h.machine.disk === "ephemeral" ? "Its disk is gone after it (the stream cache, checkpoints not pulled here)." : "Its disk stays, and its provider may go on billing it.";
  const ask = act === "stop" ? `Stop the ${h.colab ? "Colab runtime" : "machine"} of ${a}? ${disk}`
    : h.colab ? `Start a Colab runtime for ${a}${h.colab_gpu ? ` (${h.colab_gpu})` : ""}? It spends compute units until it is stopped.`
      : `Start the machine of ${a}? Its provider may bill it until it is stopped${h.idle_shutdown_min ? ` (after ${h.idle_shutdown_min} min idle)` : ", and no idle stop is set"}.`;
  if (!confirm(ask)) return;
  toast(`${act === "stop" ? "Stopping" : "Starting"} ${a}…`);
  const done = api(`/hosts/${encodeURIComponent(a)}/${act}`, { method: "POST" });
  const shown = setTimeout(redraw, 400);
  try {
    const r = await done;
    toast(`${a}: ${what} ${act === "stop" ? (r.stopped ? "stopped" : "was off already") : r.started ? "started" : "already running"}`);
  } finally { clearTimeout(shown); }
}

/** The choices of the dialog's kind: `own` names a machine without a plugin; one that cannot be read cannot be chosen */
export function kindOptions(plugins, kind, own, colab) {
  const opt = (value, label, off = false) => `<option value="${esc(value)}"${value === kind ? " selected" : ""}${off ? " disabled" : ""}>${esc(label)}</option>`;
  const plugged = plugins.map((p) => opt(`plugin:${p.name}`, p.error ? `${p.name}: this plugin cannot be used` : `${p.name}: a machine this plugin starts and stops`, Boolean(p.error)));
  return [opt("ssh", own), colab ? opt("colab", "colab: a Colab runtime") : "", ...plugged].join("");
}

/** What plugins are, where none is there; else what is wrong with one */
export function pluginHint(plugins) {
  const broken = plugins.filter((p) => p.error).map((p) => `<div class="err-ink">${esc(p.name)}: ${esc(p.error)}</div>`).join("");
  return broken || (plugins.length ? "" : `expmgr can also start and stop a cloud VM, with a plugin for its provider or your own commands: install one with <span class="mono">expmgr plugin add FOLDER</span> on the server's machine.`);
}

/** The inputs for a plugin's fields, filled with the host's values */
export function pluginFields(plugin, values) {
  return (plugin?.fields || []).map((f) => `<label class="field"><span>${esc(f.label)}${f.required ? "" : ` <span class="faint">(optional)</span>`}</span>
      <input data-field="${esc(f.name)}" value="${esc(values[f.name] ?? "")}"${f.required ? " required" : ""} autocomplete="off" autocapitalize="off" spellcheck="false"></label>
      ${f.help ? `<div class="small faint">${esc(f.help).replace(/`([^`]+)`/g, '<span class="mono">$1</span>')}</div>` : ""}`).join("");
}

/** Their values as the API takes them: of a host that has the plugin only what changed ("" removes one) */
export function pluginValues(root, h) {
  const typed = [...root.querySelectorAll("[data-field]")].map((el) => [el.dataset.field, el.value.trim()]);
  const before = h?.provider_fields || {};
  return Object.fromEntries(typed.filter(([k, v]) => v !== (before[k] ?? "")));
}

/** What the idle shutdown does, by the host's kind and, for a plugin, by what a shutdown from inside ends */
export function idleHelp(kind, plugin) {
  if (kind === "colab") return `Idle shutdown: this server stops the runtime (<span class="mono">colab stop</span>, which ends its billing) after this many minutes without a training of expmgr on it or queued for it.`;
  if (pluginOf(kind) && !plugin) return `Idle shutdown: this server stops the machine after this many minutes without a training, once its plugin can be used again.`;
  if (!plugin) return `Idle shutdown: the host shuts itself down once both have passed: this many minutes without a training of expmgr, and the hours without a poll of this server. So 30 min alone means about 2 h. It needs <span class="mono">sudo</span> without a password there (<span class="mono">expmgr host set --shutdown-cmd</span> names another command).`;
  const offline = plugin.machine.guest_shutdown_ends_billing
    ? "While this server is offline the machine shuts itself down, once the hours without a poll have passed too."
    : "While this server is offline nothing stops the machine.";
  return `Idle shutdown: this server stops the machine after this many minutes without a training of expmgr on it or queued for it. It waits while another program uses the GPU. ${offline}`;
}

/** Whether a stop wipes the machine's disk; the stream cache is then `<workdir>/cache` unless the host names another */
export const isEphemeral = (kind, plugin) => kind === "colab" || plugin?.machine.disk === "ephemeral";

/** Whether the hours without a poll count: where a watchdog on the host shuts it down */
export const hasWatchdog = (kind, plugin) => kind === "ssh" || Boolean(plugin?.machine.guest_shutdown_ends_billing);

/** Put the plugin's fields into the dialog when its kind changed; values typed for the same plugin stay */
export function showPluginFields(d, plugin, values) {
  const root = $("#hf-plugin", d), name = plugin?.name || "";
  if (root.dataset.plugin === name) return;
  root.dataset.plugin = name;
  root.innerHTML = pluginFields(plugin, values);
}
