/* expmgr web UI: Shared helpers, the API client, the page state (current project, cleanups, unsaved-config check) */
import { route } from "./main.js";


// --- utilities ------------------------------------------------------------------------------------------------------
export const $ = (sel, root = document) => root.querySelector(sel);
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
export const safeHref = (u) => (/^https?:\/\//i.test(String(u ?? "").trim()) ? String(u).trim() : null);
export const enc = encodeURIComponent;
// Experiment ids are <group>/<name>: in URL paths each part is encoded
export const ep = (id) => String(id).split("/").map(enc).join("/");
export const groupOf = (id) => String(id).split("/")[0];
export const shortOf = (id) => String(id).split("/").slice(1).join("/");
export const behindText = (e) => (e.behind && e.behind.commits > 0 ? `base is ${e.behind.commits} commits behind ${e.behind.ref}` : "");
export const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];
export const color = (i) => getComputedStyle(document.documentElement).getPropertyValue(SERIES[i % SERIES.length]).trim();

export async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.json !== undefined) { init.body = JSON.stringify(opts.json); init.headers["Content-Type"] = "application/json"; }
  if (opts.text !== undefined) { init.body = opts.text; init.headers["Content-Type"] = "text/plain"; }
  const res = await fetch("/api" + path, init);
  if (res.status === 401) { location.href = "/login"; throw new Error("unauthorized"); }
  if (opts.raw) { if (!res.ok) throw new Error(res.status + ""); return res; }
  const type = res.headers.get("content-type") || "";
  const body = type.includes("json") ? await res.json() : await res.text();
  // The guard: it belongs to another user. The server decides this, so every action asks, also one from a stale page
  if (res.status === 423) {
    if (!(await askForce(body.error))) throw new Error(KEPT);
    return api(`${path}${path.includes("?") ? "&" : "?"}force=1`, opts);
  }
  if (!res.ok) throw new Error(body && body.error ? body.error : res.status + " " + body);
  return body;
}

/* What an action ends with that was not forced after all */
export const KEPT = "Nothing was changed";
/* Whether to do it although it is somebody else's. `error`: whose it is, then "to <do it> anyway: <how in the CLI>" */
function askForce(error) {
  const [whose, how = ""] = error.split("\n");
  const act = how.match(/^to (.+) anyway/)?.[1] || "do it";
  return new Promise((resolve) => {
    const d = document.createElement("dialog");
    d.innerHTML = `<div class="dlg-head"><b>Not your experiment</b></div><div class="dlg-body" style="overflow-wrap:anywhere">${esc(whose)}.</div>
      <div class="dlg-foot"><button id="force-no" title="Change nothing">Cancel</button><button id="force-yes" class="danger solid" title="The owner is not asked">${esc(act[0].toUpperCase() + act.slice(1))} anyway</button></div>`;
    document.body.append(d);
    let force = false;
    $("#force-no", d).onclick = () => d.close();
    $("#force-yes", d).onclick = () => { force = true; d.close(); };
    d.addEventListener("close", () => { d.remove(); resolve(force); });
    d.showModal();
  });
}
/* The owner of an experiment (nothing if it has none) */
export const ownerTag = (e) => (e.owner ? `<span class="tag owner" title="Belongs to ${esc(e.owner)}">${esc(e.owner)}</span>` : "");

export function toast(msg, ms = 3500) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.body.append(t);
  setTimeout(() => t.remove(), ms);
}

export async function waitJob(id, onTick) {
  for (;;) {
    const job = await api("/jobs/" + id);
    if (job.status !== "running") return job;
    if (onTick) onTick(job);
    await new Promise((r) => setTimeout(r, 800));
  }
}

// Whether nothing checked the config of a validation (its `valid` is null): not the same as a valid one
export const unchecked = (job) => job.result?.valid === null;
export const queuedText = (name, job) => `${name} is queued${unchecked(job) ? " (its config was not checked)" : ""}`;

export const now = () => Date.now() / 1000;
export function dur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.max(0, s);
  if (s < 60) return Math.round(s) + "s";
  const m = Math.floor(s / 60), h = Math.floor(m / 60), d = Math.floor(h / 24);
  if (d > 0) return `${d}d ${h % 24}h`;
  if (h > 0) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
  return `${m}m`;
}
/* A size in bytes, short: "940 kB", "12 MB", "8.4 GB" */
export const size = (n) => {
  const [v, u] = n >= 1e9 ? [n / 1e9, "GB"] : n >= 1e6 ? [n / 1e6, "MB"] : [n / 1e3, "kB"];
  return `${v >= 100 ? v.toFixed(0) : v.toFixed(1)} ${u}`;
};
/* The progress of a running job (the server's job.progress): waiting for its turn (or for the pre-start check), running,
   or a bar with the units done, the time per unit and the time left (what the job reports through EXPMGR_PROGRESS) */
export function jobProgress(j) {
  if (j.status !== "running") return "";
  const p = j.progress;
  if (!p || p.started === null || p.started === undefined) return `<span class="small faint">${p && p.waiting ? `waiting: ${esc(p.waiting)}` : "waiting for its turn"}</span>`;
  const what = [p.phase, p.message].filter(Boolean).map(esc).join(" · ");
  if (!p.total) return `<span class="small faint">running for ${dur(now() - p.started)}${p.done ? ` · ${esc(p.done)} ${esc(p.unit || "")}` : ""}${what ? ` · ${what}` : ""}</span>`;
  const rawF = (p.done || 0) / p.total, f = Number.isFinite(rawF) ? Math.max(0, Math.min(1, rawF)) : 0, unit = esc(p.unit || "");
  // Bytes (a sync, a build) as sizes and a throughput: "8.4 / 9.4 GB · 12 MB/s · 2m left"
  const bytes = /^(bytes|B)$/.test(p.unit || "");
  const counts = bytes ? `${size(p.done || 0)} / ${size(p.total)}` : `${esc(p.done || 0)}/${esc(p.total)} ${unit}`;
  const rate = bytes ? `${size((p.done || 0) / Math.max(1, now() - p.started))}/s` : `${esc(p.seconds_per_unit)} s/${unit.replace(/s$/, "")}`;
  const info = p.done ? `${counts} · ${rate} · ${dur(p.eta)} left` : `${bytes ? `0 / ${size(p.total)}` : `0/${esc(p.total)} ${unit}`} · loading`;
  return `<div class="pbar" style="min-width:180px"><div class="head"><span class="i">${info}${what ? ` · ${what}` : ""}</span></div>
    <div class="progress"><div style="width:${(100 * f).toFixed(1)}%"></div></div></div>`;
}
/* A detached job that waits for its slot (or its pre-start check) is queued, not running */
export const jobBadge = (j) => badge({ done: "finished", failed: "failed", cancelled: "stopped" }[j.status]
  || (j.progress && (j.progress.started === null || j.progress.started === undefined) ? "queued" : "running"));

/* The code choice of an analysis job: `info` = GET render-info, `type` = the data type the job produces. The first option
   (empty value) is the default code; where that cannot run the job it asks for a choice, and `why` names what is missing */
export function codeChoice(info, type) {
  const { lacks, worktrees } = info.jobs?.[type] || { lacks: null, worktrees: [] };
  const label = (w) => (w === info.main ? "main checkout" : w.replace(/^.*[\\/]training_logs[\\/]/, ""));
  const must = !info.code || !!lacks;
  const why = info.error ? `The code this job can run with could not be loaded (${info.error}): reload the page.` : !must ? "" : (info.code ? `Its own code has no ${lacks}. ` : "The code of this run is unknown. ")
    + (worktrees.length ? "Choose the worktree to run this job with." : "No worktree of the repository can run this job.");
  const options = `<option value="">${must ? "choose a worktree…" : `default: ${esc(label(info.code))}`}</option>`
    + worktrees.map((w, i) => `<option value="${esc(w)}">${esc(label(w))}${must && i === 0 ? " (suggested)" : ""}</option>`).join("");
  return { must, why, options };
}
/* Where an analysis job reads the data of a run that trained from a bucket (`info` = GET render-info; empty for the others) */
export function dataLine(info, split) {
  const d = info.data;
  if (!d) return "";
  if (d.error) return `<span class="err-ink">${esc(d.error)}</span>`;
  if (d.source === "local") return `<span title="${esc(d.uri)}">Data: local copy, the same as in the run's bucket</span>`;
  const bytes = d.bytes?.[split];
  return `<span title="${esc(d.root)}: no local copy has the same data">Data: the run's bucket${bytes ? `, downloads up to ${size(bytes)}` : ""}</span>`;
}
/* Why a job failed, in one line: the last one of its log, or the exception before it (a warning can follow a traceback).
   A line in parentheses is expmgr's own reason */
export function failureOf(j) {
  const lines = (j.log || "").split("\n").map((l) => l.trim()).filter((l) => l && !/^\(exit code -?\d+\)$/.test(l));
  const last = lines.at(-1) || "no output";
  return last.startsWith("(") ? last : lines.findLast((l) => /^[\w.]*(Error|Exception|Interrupt|Exit)\b/.test(l)) || last;
}
/* The code that made a result (`code` of a frame's or ledger's meta; none in results from before it was recorded) */
export const codeText = (code) => (code ? `code ${code.version}` : "code not recorded");

/* The form of a job of the manifest ([[jobs]]): its parameters, a checkpoint for the checkpoint scope; Check runs the
   project's check (or shows the command), Run queues it. `preset`: values that replace the defaults, and notes per
   choice of a multi parameter, and a line of text above the parameters (`{values: {parts: ["3"]}, notes: {parts:
   {"1": "built: local"}}, intro: "..."}`) */
export async function jobForm(kind, experiment, preset = {}) {
  const d = document.createElement("dialog");
  const ckpts = kind.scope === "checkpoint" ? await api(`/experiments/${ep(experiment)}/checkpoints`).catch(() => []) : [];
  const field = (p) => {
    const label = esc(p.label || p.name), help = p.help ? ` title="${esc(p.help)}"` : "", dv = preset.values?.[p.name] ?? p.default ?? "";
    const note = (c) => { const n = preset.notes?.[p.name]?.[c]; return n ? ` <span class="faint small">${esc(n)}</span>` : ""; };
    if (p.type === "bool") return `<label class="check"${help}><input type="checkbox" data-p="${esc(p.name)}" ${dv === true ? "checked" : ""}> ${label}</label>`;
    if (p.type === "enum") return `<label class="field"${help}>${label} <select data-p="${esc(p.name)}">${p.choices.map((c) => `<option value="${esc(c)}" ${c === dv ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
    if (p.type === "multi" && p.choices.length) return `<div class="field"${help}>${label}<div class="multi">${p.choices.map((c) => `<label class="check"><input type="checkbox" data-m="${esc(p.name)}" value="${esc(c)}" ${(dv || []).includes(c) ? "checked" : ""}> ${esc(c)}${note(c)}</label>`).join("")}</div></div>`;
    const num = p.type === "int" || p.type === "float";
    const range = [p.min !== null && p.min !== undefined ? `min ${p.min}` : "", p.max !== null && p.max !== undefined ? `max ${p.max}` : ""].filter(Boolean).join(", ");
    return `<label class="field"${help}>${label}${range ? ` <span class="faint small">(${range})</span>` : ""} <input data-p="${esc(p.name)}" value="${esc(Array.isArray(dv) ? dv.join(",") : dv)}" ${num ? 'inputmode="decimal"' : ""}></label>`;
  };
  d.innerHTML = `<div class="dlg-head"><b>${esc(kind.title || kind.kind)}</b> <span class="faint small mono" style="margin-left:8px">${esc(kind.kind)}</span></div>
    <form class="dlg-body" id="jf">
      ${preset.intro ? `<div class="small">${esc(preset.intro)}</div>` : ""}
      ${experiment ? `<div class="small">Experiment <b>${esc(experiment)}</b></div>` : ""}
      ${kind.scope === "checkpoint" ? `<label class="field">Checkpoint <select id="jf-ckpt">${ckpts.map((c) => `<option>${esc(c.path)}</option>`).join("")}</select></label>` : ""}
      ${kind.params.map(field).join("")}
      <div class="small faint">${kind.slot ? `Runs in the slot <b>${esc(kind.slot)}</b> (waits for its turn). ` : ""}Cancel stops it (SIGTERM, then SIGKILL after ${kind.kill_after_s} s).</div>
      <div id="jf-msg"></div></form>
    <div class="dlg-foot"><button type="button" id="jf-close">Close</button><button type="button" id="jf-check" title="Validate the parameters and run the project's check, without starting the job">Check</button><button class="primary" type="submit" form="jf" id="jf-run" title="Queue the job">Run</button></div>`;
  document.body.append(d);
  d.addEventListener("close", () => d.remove());
  $("#jf-close", d).onclick = () => d.close();
  const body = () => {
    const params = {};
    d.querySelectorAll("[data-p]").forEach((x) => { if (x.type === "checkbox") params[x.dataset.p] = x.checked; else if (x.value.trim() !== "") params[x.dataset.p] = x.value.trim(); });
    for (const p of kind.params.filter((p) => p.type === "multi" && p.choices.length)) params[p.name] = [...d.querySelectorAll(`[data-m="${p.name}"]:checked`)].map((x) => x.value);
    const b = { kind: kind.kind, params };
    if (experiment) b.experiment = experiment;
    if ($("#jf-ckpt", d)) b.ckpt = $("#jf-ckpt", d).value;
    return b;
  };
  const msg = $("#jf-msg", d);
  $("#jf", d).addEventListener("input", () => { $("#jf-run", d).disabled = false; });
  $("#jf-check", d).onclick = async () => {
    msg.innerHTML = `<div class="msg info">Checking…</div>`;
    try {
      const r = await api(`/job-kinds/${encodeURIComponent(kind.kind)}/check`, { method: "POST", json: body() });
      const list = (xs) => xs.map((x) => `<div>${esc(x)}</div>`).join("");
      const gb = (b) => `${(b / 1e9).toFixed(1)} GB`;
      // The locks only make it wait; missing disk space refuses it (then Run is off until the next change)
      const waits = (r.blocked_by || []).length ? `<div class="small">will wait for: ${r.blocked_by.map((b) => esc(b.reason)).join("; ")}</div>` : "";
      const disk = (r.disk_check || []).map((c) => `<div class="small">disk ${esc(c.path)}: ${gb(c.need)} + ${gb(c.reserved)} reserved + ${gb(c.margin)} margin of ${c.free === null ? "?" : gb(c.free)} free ${c.ok ? "✓" : "✗"}</div>`).join("");
      msg.innerHTML = `<div class="msg ${r.ok ? "ok" : "err"}">${r.ok ? "OK" : "Refused"}${list(r.errors || [])}${list(r.warnings || [])}
        ${r.argv ? `<pre class="small">${esc(r.argv.join(" "))}</pre>` : ""}${(r.reads || []).length ? `<div class="small">reads ${r.reads.map(esc).join(", ")}</div>` : ""}${(r.writes || []).length ? `<div class="small">writes ${r.writes.map(esc).join(", ")}</div>` : ""}${waits}${disk}</div>`;
      $("#jf-run", d).disabled = !r.ok;
    } catch (e) { msg.innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
  };
  $("#jf", d).onsubmit = async (ev) => {
    ev.preventDefault();
    try {
      const r = await api("/jobs", { method: "POST", json: body() });
      d.close();
      toast(`Job ${r.job} queued`);
      route();
    } catch (e) { msg.innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
  };
  d.showModal();
}
export function clock(t) {
  if (!t) return "–";
  const d = new Date(t * 1000), today = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (d.toDateString() === today.toDateString()) return time;
  return d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" }) + " " + time;
}
export const ago = (t) => (t ? dur(now() - t) + " ago" : "–");
export const num = (v, d = 4) => (v === null || v === undefined || !isFinite(v) ? "–" : Number(v).toFixed(d));

export function phaseOf(e) {
  if (e.kind === "imported") return (e.progress && e.progress.phase) || "imported";
  if (e.status === "running" && e.progress) return e.progress.phase === "starting" ? "running" : e.progress.phase;
  return e.status;
}
/* A value of a config, as HTML */
export function fmtVal(v) {
  if (v === undefined) return "";
  if (v === null) return `<span class="faint">null</span>`;
  if (typeof v === "string") return esc(v === "" ? "''" : v);
  return esc(JSON.stringify(v));
}
export const badge = (state) => `<span class="badge ${esc(state)}">${esc(state)}</span>`;

/* Update the content of `target` to `html` in place (periodic refreshes): unchanged nodes stay, so nothing flashes and
   scroll position, focus, open <details> and typed text survive. Handlers must be set as properties (onclick = …),
   not with addEventListener, because the elements are reused. */
export function morph(target, html) {
  const next = document.createElement(target.tagName);
  next.innerHTML = html;
  morphChildren(target, next);
}
/* A text field the user changed since it was last drawn (its value differs from the value it was drawn with) */
const typed = (x) => (x.tagName === "TEXTAREA" || (x.tagName === "INPUT" && ["text", "search", "number", "url", "email"].includes(x.type))) && x.value !== x.defaultValue;
/* Whether any text field under `root` holds typed, unsaved input (a redraw keeps it, a new page would not) */
export const hasTypedInput = (root) => [...root.querySelectorAll("input, textarea")].some(typed);
export function morphChildren(a, b) {
  const want = [...b.childNodes];
  want.forEach((y, i) => {
    const x = a.childNodes[i];
    if (!x) { a.appendChild(y); return; }
    const same = x.nodeType === y.nodeType && x.nodeName === y.nodeName &&
      (x.nodeType !== 1 || (x.id === y.id && x.getAttribute("data-name") === y.getAttribute("data-name")));
    if (!same) { a.replaceChild(y, x); return; }
    // Typed input survives the redraw (a refresh must never discard what the user wrote): only its attributes change
    const keep = x.nodeType === 1 && typed(x);
    if (x.nodeType !== 1) { if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue; return; }
    for (const { name, value } of [...y.attributes]) {
      if (x.tagName === "DETAILS" && name === "open") continue;
      if (x.getAttribute(name) !== value) x.setAttribute(name, value);
    }
    for (const { name } of [...x.attributes]) {
      if (x.tagName === "DETAILS" && name === "open") continue;
      if (!y.hasAttribute(name)) x.removeAttribute(name);
    }
    // The drawn value moves on (the attribute above for an input), so a saved field counts as typed no longer
    if (keep && x.tagName === "TEXTAREA" && x.defaultValue !== y.textContent) x.defaultValue = y.textContent;
    if (keep || (x === document.activeElement && ["INPUT", "TEXTAREA", "SELECT"].includes(x.tagName))) return;
    if (x.tagName === "INPUT") {
      if (x.type === "checkbox" || x.type === "radio") x.checked = y.hasAttribute("checked");
      else if (x.value !== (y.getAttribute("value") ?? "")) x.value = y.getAttribute("value") ?? "";
    }
    morphChildren(x, y);
    if (x.tagName === "TEXTAREA" && x.value !== x.defaultValue) x.value = x.defaultValue;
  });
  while (a.childNodes.length > want.length) a.removeChild(a.lastChild);
}

// --- routing ----------------------------------------------------------------------------------------------------------
export let cleanups = [];
export let dirtyCheck = null;
export const onCleanup = (f) => cleanups.push(f);
/* For a page: a check that is true once the route left it (its cleanups ran), so that an answer arriving late (a
   refresh in flight at the navigation) does not draw the old page over the new one */
export function leftPage() {
  let left = false;
  onCleanup(() => { left = true; });
  return () => left;
}

export function every(ms, f) {
  const id = setInterval(() => { if (document.visibilityState === "visible") f(); }, ms);
  onCleanup(() => clearInterval(id));
}

export function parseHash() {
  const h = location.hash.replace(/^#/, "") || "/";
  const [path, query] = h.split("?");
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), query: new URLSearchParams(query || "") };
}

/* The project as GET /system describes it (manifest), loaded once per page load: the key metrics ([[summary]]) and what
   the charts show ([[charts]]) */
export let project = null;
export const summaryDefs = () => (project && project.summary) || [];
export const chartDefs = () => (project && project.charts) || [];
export const summaryLabel = (d) => d.label || d.key;


/* Reassigned only here (an import is read-only): setters for the other modules */
export function setProject(p) { project = p; }
export function setDirtyCheck(f) { dirtyCheck = f; }
export function runCleanups() {
  cleanups.forEach((f) => { try { f(); } catch (e) { /* ignore */ } });
  cleanups = [];
}
