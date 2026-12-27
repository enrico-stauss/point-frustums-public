/* expmgr web UI: The Experiments page: running, queue, drafts and history; actions on experiments */
import { $, ago, api, badge, behindText, clock, color, dur, enc, ep, esc, every, KEPT, leftPage, morph, now, num, ownerTag, phaseOf, queuedText, shortOf, summaryDefs, summaryLabel, toast, waitJob } from "./core.js";
import { bindPlacement, hostBadge, placementPicker, unreachableNote } from "./hosts.js";
import { refreshSched } from "./main.js";
import { newExperimentDialog } from "./newexp.js";

// --- experiments overview ---------------------------------------------------------------------------------------------
export async function experimentsPage(main) {
  main.innerHTML = `<div class="empty">Loading…</div>`;
  const left = leftPage();
  const state = { sort: "ended", dir: -1, filter: "", selected: new Set(), group: new URLSearchParams(location.hash.split("?")[1] || "").get("group") || "", closed: new Set() };
  const draw = async () => {
    const [list, sys, groups, hosts] = await Promise.all([api("/experiments"), api("/system"), api("/groups"), api("/hosts")]);
    if (left()) return;
    const running = list.filter(isRunning);
    const queue = list.filter((e) => e.status === "queued").sort((a, b) => a.queue_pos - b.queue_pos);
    const drafts = list.filter((e) => ["draft", "error", "creating"].includes(e.status));
    const history = list.filter((e) => !running.includes(e) && !queue.includes(e) && !drafts.includes(e));
    const focused = document.activeElement && document.activeElement.id === "hist-filter";
    morph(main, `
      <div class="row section"><h1 class="grow">Experiments</h1>
        <button title="Create an experiment: fork one, or start from config files or the base config" class="primary" id="new-exp">＋ New experiment</button></div>
      ${recoveryBanner(sys, queue)}
      <div class="section"><div class="section-head"><h2>Running</h2></div>
        <div class="grid2" id="running">${running.map(runningCard).join("") || `<div class="empty">Nothing is running.</div>`}</div></div>
      <div class="section"><div class="section-head"><h2>Queue</h2><span class="hint grow">${queueHint(sys, queue)}${turnsHint(sys, queue)}</span>
        ${sys.queue_hold ? `<button class="icon" data-act="release" data-name="" title="Start queued experiments again">▶ Continue</button>` : queue.length ? `<button class="icon" data-act="hold" data-name="" title="Start nothing new until you continue (the running training goes on)">⏸ Hold</button>` : ""}</div>
        <ol class="queue" id="queue">${queue.map((e, i) => queueItem(e, i, hosts)).join("") || `<div class="empty">Empty. Queue a draft to add it.</div>`}</ol></div>
      <div class="section"><div class="section-head"><h2>Drafts</h2><span class="hint">Edit config and code in the worktree, then start.</span></div>
        <div class="grid2">${drafts.map((e) => draftCard(e, hosts)).join("") || `<div class="empty">No drafts.</div>`}</div></div>
      <div class="section"><div class="section-head row"><h2>History</h2>
        <select id="hist-group" aria-label="Group"><option value="">All groups</option>${groups.map((g) => `<option ${g.name === state.group ? "selected" : ""}>${esc(g.name)}</option>`).join("")}</select>
        <input id="hist-filter" placeholder="Filter…" value="${esc(state.filter)}" style="max-width:200px">
        <button title="Compare the selected runs (metrics overlaid)" id="cmp-btn" ${state.selected.size < 1 ? "disabled" : ""}>Compare ${state.selected.size || ""}</button></div>
        ${historyGroups(history, list, groups, state)}</div>`);
    if (focused) { const f = $("#hist-filter"); f.focus(); f.setSelectionRange(f.value.length, f.value.length); }
    $("#new-exp").onclick = () => newExperimentDialog({});
    bindQueue($("#queue"), queue.map((e) => e.name), draw);
    bindPlacement(main, draw);
    main.querySelectorAll("[data-act]").forEach((b) => (b.onclick = (ev) => { ev.preventDefault(); action(b.dataset.act, b.dataset.name, draw); }));
    $("#hist-filter").oninput = (ev) => { state.filter = ev.target.value; draw(); };
    $("#hist-group").onchange = (ev) => { state.group = ev.target.value; draw(); };
    main.querySelectorAll("details[data-hgroup]").forEach((d) => (d.ontoggle = () => {
      d.open ? state.closed.delete(d.dataset.hgroup) : state.closed.add(d.dataset.hgroup);
    }));
    main.querySelectorAll("th[data-sort]").forEach((th) => th.onclick = () => {
      state.dir = state.sort === th.dataset.sort ? -state.dir : -1; state.sort = th.dataset.sort; draw();
    });
    main.querySelectorAll("input[data-sel]").forEach((cb) => cb.onchange = () => {
      cb.checked ? state.selected.add(cb.dataset.sel) : state.selected.delete(cb.dataset.sel); draw();
    });
    $("#cmp-btn").onclick = () => { location.hash = "#/compare?names=" + [...state.selected].map(enc).join(","); };
  };
  await draw();
  if (left()) return;
  refreshSched();
  every(5000, () => { if (!document.querySelector(".queue li.dragging") && !document.querySelector("dialog[open]")) draw(); });
}

/* Why a later experiment may start first; only if the queue has experiments of several users (src/app/fair.rs) */
const TURNS = {
  time: "Next is the user who used the least training time lately (it halves every 24 hours).",
  turns: "Users take turns: next is the one with the fewest active trainings, then the one whose last start is longest ago.",
};
const turnsHint = (sys, queue) => (!TURNS[sys.queue_policy] || new Set(queue.map((e) => e.owner)).size < 2 ? ""
  : ` ${TURNS[sys.queue_policy]} The order here counts among each user's own.`);

export function queueHint(sys, queue) {
  if (!queue.length) return "";
  if (sys.queue_hold) return "On hold: nothing new starts until you continue. Drag to reorder.";
  if (sys.blocked_by_external) return `Waiting for ${sys.external_processes.map((p) => `${p.kind} ${p.pid}`).join(", ")} outside of expmgr (see System). Drag to reorder.`;
  if (sys.queue_waiting) return `${esc(sys.queue_waiting.experiment)}: ${esc(sys.queue_waiting.reason)}. Drag to reorder.`;
  if (sys.active.length) return "Each starts when the place it runs on has a free slot. Drag to reorder.";
  return "Starting… Drag to reorder.";
}

/* Trainings that ended without shutting down (crash, reboot, killed): resume them from their newest checkpoint. After
   a restart that found such trainings, the queue waits for this decision. */
export function recoveryBanner(sys, queue) {
  const items = sys.interrupted || [];
  const held = sys.queue_hold && sys.queue_hold.reason === "interrupted";
  if (!items.length && !held) return "";
  const list = items.map((i) => `<li><a href="#/exp/${ep(i.name)}">${esc(i.name)}</a>
      <span class="faint small">${i.checkpoint ? `from <span class="mono">${esc(i.checkpoint)}</span> (saved ${ago(i.checkpoint_time)})` : "no checkpoint: start a fork instead"}</span>
      ${i.checkpoint && !held ? `<button title="Continue this training from its newest checkpoint, first in the queue" class="icon" data-act="resume" data-name="${esc(i.name)}">⟳ Resume</button>` : ""}</li>`).join("");
  const waiting = queue.length ? `The queue (${queue.length}) waits.` : "";
  return `<div class="card section recovery">
    <h3>${held ? "Interrupted by a crash or reboot" : "Interrupted trainings"}</h3>
    <div class="small muted">${held ? `These trainings ended without shutting down while expmgr was not running. ${waiting}` : "These trainings ended without shutting down (crash, reboot or killed)."}</div>
    <ul>${list}</ul>
    ${held ? `<div class="row"><button title="Resume the interrupted trainings first, then start the queue again" class="primary" data-act="release-resume" data-name="">⟳ Resume and continue the queue</button>
      <button title="Start the queue again; the interrupted trainings stay interrupted (resume them later)" data-act="release" data-name="">Continue the queue without resuming</button></div>` : ""}</div>`;
}

/* An active experiment, or an imported run whose process is alive */
export const isRunning = (e) => (e.kind === "managed" ? ["preparing", "running", "stopping"].includes(e.status) : !!e.alive);

/* How far a run is: its epochs ("3/12"), or its steps if it trains without epochs */
const withoutEpochs = (p) => p.step != null && p.epoch == null && p.max_epochs == null;
export function howFar(p) {
  if (p?.epoch == null && p?.max_epochs == null) return p?.step == null ? "–" : `${p.step.toLocaleString()} steps`;
  return `${p.epoch == null ? "–" : p.epoch + 1}/${p.max_epochs ?? "–"}`;
}

export function progressBlock(e) {
  const p = e.progress || {};
  const frac = p.fraction ?? 0;
  const epoch = p.epoch !== null && p.epoch !== undefined ? `${p.epoch + 1}/${p.max_epochs ?? "?"}` : "–";
  const etaLeft = p.eta ? p.eta - now() : null;
  // Two bars as in the old dashboard: the current epoch (or validation) and the whole run
  const live = ["training", "validating", "stalled"].includes(p.phase);
  const bars = [];
  if (live && p.phase === "validating" && p.batches) {
    bars.push(["Validation", "", p.batch / p.batches, `${p.batch ?? 0}/${p.batches} batches`]);
  } else if (live && p.steps_per_epoch && p.step !== null && p.step !== undefined && p.epoch !== null && p.epoch !== undefined) {
    const inEpoch = Math.min(1, Math.max(0, (p.step - p.epoch * p.steps_per_epoch) / p.steps_per_epoch));
    const ends = p.s_per_step ? ` · ends ${clock(now() + (1 - inEpoch) * p.steps_per_epoch * p.s_per_step)}` : "";
    bars.push([`Epoch ${p.epoch + 1}`, "", inEpoch, `${Math.floor(100 * inEpoch)} %${ends}`]);
  }
  bars.push(["Run", phaseOf(e) === "finished" ? "done" : "", frac, `${Math.floor(100 * frac)} %${live && p.eta ? " · ends " + clock(p.eta) : ""}`]);
  return `
    <div class="pbars">${bars.map(([label, cls, f, info]) => `<div class="pbar">
      <div class="head"><span class="l">${esc(label)}</span><span class="i">${info}</span></div>
      <div class="progress ${cls}"><div style="width:${(100 * Math.min(1, f)).toFixed(1)}%"></div></div></div>`).join("")}</div>
    <div class="stats">
      <div class="stat"><div class="v">${(frac * 100).toFixed(1)}%</div><div class="l">done</div></div>
      ${withoutEpochs(p) ? "" : `<div class="stat"><div class="v">${epoch}</div><div class="l">epoch</div></div>`}
      <div class="stat"><div class="v">${p.step ?? "–"}<span class="faint small">/${p.total_steps ?? "?"}</span></div><div class="l">step</div></div>
      <div class="stat"><div class="v">${p.s_per_step ? p.s_per_step.toFixed(2) : "–"}</div><div class="l">s / step</div></div>
      <div class="stat"><div class="v">${etaLeft !== null ? dur(etaLeft) : "–"}</div><div class="l">left${p.eta ? " · " + clock(p.eta) : ""}</div></div>
      ${p.val_duration ? `<div class="stat"><div class="v">${dur(p.val_duration)}</div><div class="l">validation</div></div>` : ""}
    </div>`;
}

/* Why a run with a metrics store shows no progress and metrics (the store of a newer expmgr, an unreadable file) */
export function metricsErrorNote(e) {
  return e.metrics_error ? `<div class="msg warn small"><b>Metrics not shown:</b> ${esc(e.metrics_error)}</div>` : "";
}

export function metricLine(e) {
  const s = e.summary || {};
  const parts = summaryDefs().filter((d) => s[d.key]).map((d) => `${esc(summaryLabel(d))} <b class="num">${num(s[d.key].last, d.digits)}</b>`);
  return parts.length ? `<div class="small muted">${parts.join(" · ")}</div>` : "";
}

/* What the Stop button of an active experiment does in its status */
export function stopTitle(e) {
  return e.status === "preparing" ? "Stop the preparation: its running step is ended and no training starts"
    : "Stop the training: it is asked to end by itself, and can be resumed from its checkpoint";
}

export function runningCard(e) {
  const stop = e.kind === "managed" ? `<button class="icon danger" data-act="stop" data-name="${esc(e.name)}" title="${stopTitle(e)}">Stop</button>` : `<span class="tag">external</span>`;
  return runCard(e, badge(phaseOf(e)), stop);
}

/* The state of a run: progress, ETA, host and key metrics, with the HTML of its title before and after the name */
export function runCard(e, before, after = "") {
  return `<div class="card exp-card" data-name="${esc(e.name)}">
    <div class="title">${before}<a href="#/exp/${ep(e.name)}">${esc(e.name)}</a><span class="grow"></span>${after}</div>
    ${e.owner || hostBadge(e) ? `<div class="small faint wrap">${[esc(e.owner || ""), hostBadge(e) && "on " + hostBadge(e)].filter(Boolean).join(" · ")}</div>` : ""}${e.description ? `<div class="desc">${esc(e.description)}</div>` : ""}
    ${unreachableNote(e)}${metricsErrorNote(e) || progressBlock(e) + metricLine(e)}</div>`;
}

export function queueItem(e, i, hosts = []) {
  return `<li data-name="${esc(e.name)}">
    <span class="handle" title="Drag to reorder" aria-label="Drag to reorder">⠿</span>
    <span class="pos">${i + 1}</span>
    <a class="name" href="#/exp/${ep(e.name)}">${esc(e.name)}</a>${ownerTag(e)}${hosts.length ? "" : hostBadge(e)}
    <span class="qdesc faint small hide-phone" title="${esc(e.description || "")}">${esc(e.description || "")}</span>
    ${behindText(e) ? `<span class="faint small hide-phone">${esc(behindText(e))}</span>` : ""}
    ${hosts.length ? `<span class="qbreak"></span>${placementPicker(e, hosts)}` : ""}
    <button class="icon" data-act="up" data-name="${esc(e.name)}" title="Move up" aria-label="Move up">↑</button>
    <button class="icon" data-act="down" data-name="${esc(e.name)}" title="Move down" aria-label="Move down">↓</button>
    <button class="icon" data-act="unqueue" data-name="${esc(e.name)}" title="Back to drafts">Unqueue</button></li>`;
}

export function draftCard(e, hosts = []) {
  const err = e.status === "error" ? `<div class="msg err small">${esc((e.error || "").slice(0, 400))}</div>` : "";
  const busy = e.status === "creating" || e.busy;
  return `<div class="card exp-card">
    <div class="title">${badge(e.busy && e.status === "draft" ? "validating" : e.status)}<a href="#/exp/${ep(e.name)}">${esc(e.name)}</a></div>
    ${e.description ? `<div class="desc">${esc(e.description)}</div>` : ""}
    <div class="small faint wrap">${e.owner ? esc(e.owner) + " · " : ""}${e.parent ? "fork of " + esc(e.parent) + " · " : ""}${esc(e.branch || "")} · created ${ago(e.created)}${behindText(e) ? " · " + esc(behindText(e)) : ""}</div>${err}
    <div class="row"><a class="btn" href="#/exp/${ep(e.name)}/config">Config</a>
      <button title="Validate the config, then add the experiment to the end of the queue (it starts when its turn comes)" class="primary" data-act="start" data-name="${esc(e.name)}" ${busy || e.status === "error" ? "disabled" : ""}>▶ Queue</button>
      ${placementPicker(e, hosts)}<span class="grow"></span>
      <button title="Delete the draft (asks first)" class="icon danger" data-act="delete" data-name="${esc(e.name)}" ${busy ? "disabled" : ""}>Delete</button></div></div>`;
}

const VERSUS_HINT = "@ep: the last epoch in which a run and the baseline both have a value (@step where one of them has no epochs); the difference is taken there (n/a: there is none). It is between single runs, so a small one may be noise.";

/* The history per group: the baseline marked with a star, the metrics of the others with their difference to it */
export function historyGroups(history, all, groups, state) {
  const f = state.filter.toLowerCase();
  const versus = (e) => Object.values(e.summary || {}).some((m) => m.vs_baseline);
  const rows = history.filter((e) => (!state.group || e.group === state.group) && (!f || e.name.toLowerCase().includes(f) || (e.description || "").toLowerCase().includes(f)));
  if (!rows.length) return `<div class="card empty">No runs.</div>`;
  const byGroup = new Map();
  for (const e of rows) { if (!byGroup.has(e.group)) byGroup.set(e.group, []); byGroup.get(e.group).push(e); }
  const last = (e) => e.ended || (e.progress && e.progress.last_beat) || e.created;
  const order = [...byGroup.keys()].sort((a, b) => Math.max(...byGroup.get(b).map(last)) - Math.max(...byGroup.get(a).map(last)));
  return order.map((g) => {
    const info = groups.find((x) => x.name === g) || {};
    const baseline = info.baseline;
    return `<details class="card hgroup" data-hgroup="${esc(g)}" ${state.closed.has(g) ? "" : "open"} style="padding:0">
      <summary class="hgroup-head"><b>${esc(g)}</b><span class="faint small">${byGroup.get(g).length} runs</span>
        ${baseline ? `<span class="small">★ baseline <a href="#/exp/${ep(baseline)}">${esc(shortOf(baseline))}</a></span>` : `<span class="faint small">no baseline</span>`}
        ${info.description ? `<span class="faint small">${esc(info.description)}</span>` : ""}
        <span class="grow"></span>${all.some((e) => e.group === g && e.behind && e.behind.commits > 0) ? `<button class="icon" data-act="rebase-group" data-name="${esc(g)}" title="Rebase every draft and queued experiment of the group onto main (a report per experiment)">Rebase drafts onto main</button>` : ""}<button class="icon" data-act="archive-group" data-name="${esc(g)}" title="Archive every finished run of the group (hidden from the lists; unarchive on the System page or the experiment)">Archive group</button></summary>
      ${byGroup.get(g).some(versus) ? `<div class="hgroup-hint">${VERSUS_HINT}</div>` : ""}
      ${historyTable(byGroup.get(g), state, baseline)}</details>`;
  }).join("");
}

/* The difference of a key metric to the group's baseline, as the server compared them (`vs_baseline`, src/summary.rs),
   in text ink with a sign glyph (never color alone) */
export function delta(vs, def) {
  if (!vs) return "";
  if (vs.reason) return `<span class="delta" title="No difference to the baseline: ${esc(vs.reason)}">n/a</span>`;
  const d = vs.value - vs.baseline;
  const [at, unit, short] = vs.step === undefined ? [vs.epoch + 1, "Epoch", "ep"] : [vs.step, "Step", "step"];
  const same = Math.abs(d) < Math.pow(10, -def.digits) / 2;
  const better = def.better === "min" ? d < 0 : d > 0;
  const title = `${unit} ${at}, the last with a value in both runs: ${num(vs.value, def.digits)}, baseline ${num(vs.baseline, def.digits)}`;
  const shown = same ? "±0" : (d > 0 ? "▲" : "▼") + Math.abs(d).toFixed(def.digits);
  return `<span class="delta ${same ? "" : better ? "better" : "worse"}" title="${title}">${shown} <span class="faint">@${short} ${at}</span></span>`;
}

export function historyTable(list, state, baseline) {
  const rows = list.slice();
  const defs = summaryDefs();
  const keys = {
    name: (e) => e.name,
    ended: (e) => e.ended || (e.progress && e.progress.last_beat) || e.created,
    epochs: (e) => e.progress?.epoch ?? -1,
  };
  // Summary columns sort as s:<key>; runs without the metric go last when sorted best first
  for (const d of defs) keys["s:" + d.key] = (e) => e.summary?.[d.key]?.last ?? (d.better === "min" ? Infinity : -Infinity);
  const key = keys[state.sort] || keys.ended;
  rows.sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * state.dir; });
  const at = rows.findIndex((e) => e.name === baseline);
  if (at > 0) rows.unshift(...rows.splice(at, 1));
  const th = (k, label, cls = "") => `<th class="sortable ${cls}" data-sort="${k}">${label}${state.sort === k ? (state.dir < 0 ? " ↓" : " ↑") : ""}</th>`;
  return `<div class="table-wrap"><table><thead><tr><th></th>${th("name", "Name")}<th>Status</th>${th("ended", "Ended")}${th("epochs", "Epochs", "n")}
    ${defs.map((d) => th("s:" + d.key, esc(summaryLabel(d)), "n")).join("")}</tr></thead><tbody>
    ${rows.map((e) => {
      const s = e.summary || {};
      const isBase = e.name === baseline;
      return `<tr class="${isBase ? "baseline" : ""}"><td><input type="checkbox" data-sel="${esc(e.name)}" ${state.selected.has(e.name) ? "checked" : ""} aria-label="Select ${esc(e.name)}"></td>
        <td>${isBase ? `<span title="group baseline">★</span> ` : ""}<a href="#/exp/${ep(e.name)}">${esc(shortOf(e.name))}</a>${e.kind === "imported" ? ` <span class="tag">tb</span>` : ""}${hostBadge(e)}${ownerTag(e)}</td>
        <td>${badge(phaseOf(e))}</td><td class="small muted">${clock(e.ended || e.progress?.last_beat)}</td>
        <td class="n">${howFar(e.progress)}</td>
        ${defs.map((m) => `<td class="n">${num(s[m.key]?.last, m.digits)} ${delta(s[m.key]?.vs_baseline, m)}</td>`).join("")}</tr>`;
    }).join("")}</tbody></table></div>`;
}

export async function action(act, name, after) {
  try {
    if (act === "start") {
      const r = await api(`/experiments/${ep(name)}/start`, { method: "POST" });
      toast(`Validating the config of ${name}, then queueing it…`);
      if (after) after();
      const job = await waitJob(r.job);
      if (job.status === "done") toast(queuedText(name, job));
      else showError(`The config of ${name} is invalid — not started`, job.log);
    } else if (act === "rebase" || act === "rebase-group") {
      const what = act === "rebase" ? name : `the drafts and queued experiments of ${name}`;
      if (!confirm(`Rebase ${what} onto main? Uncommitted code changes and the config are kept; on a conflict nothing changes.`)) return;
      const r = await api(act === "rebase" ? `/experiments/${ep(name)}/rebase` : `/groups/${enc(name)}/rebase`, { method: "POST", json: { onto: "main" } });
      toast(`Rebasing ${what} onto main…`);
      if (after) after();
      const job = await waitJob(r.job);
      showError(job.status === "done" ? `Rebased ${what} onto main` : `Rebase of ${what}: not (all) done`, job.log);
    } else if (act === "stop") {
      const { status } = await api(`/experiments/${ep(name)}`);
      if (!confirm(status === "preparing" ? `Stop the preparation of ${name}? No training starts.` : `Stop ${name}? The training is asked to end by itself.`)) return;
      const r = await api(`/experiments/${ep(name)}/stop`, { method: "POST" });
      toast(`${name}: ${r.result}`);
    } else if (act === "archive-group") {
      const list = (await api("/experiments")).filter((e) => e.group === name && !e.archived && !["running", "preparing", "stopping", "queued", "creating"].includes(e.status) && !e.alive);
      if (!list.length) return toast("Nothing to archive");
      if (!confirm(`Archive the ${list.length} runs of ${name}? They are hidden from the lists and kept (unarchive them on the System page).`)) return;
      for (const e of list) await api(`/experiments/${ep(e.name)}`, { method: "PATCH", json: { archived: true } });
      toast(`${list.length} runs of ${name} archived`);
    } else if (act === "restart") {
      if (!confirm(`Start ${name} over? Its run is kept aside (renamed), and the experiment becomes a draft again: edit its config if you like, then queue it.`)) return;
      const r = await api(`/experiments/${ep(name)}/restart`, { method: "POST" });
      toast(r.old_run ? `${name} is a draft again; the old run is in ${r.old_run.split("/").pop()}` : `${name} is a draft again`);
    } else if (act === "resume") {
      const r = await api(`/experiments/${ep(name)}/resume`, { method: "POST" });
      toast(`${name} resumes from ${r.checkpoint} (first in the queue)`);
    } else if (act === "release-resume") {
      const r = await api("/queue/hold?resume=1", { method: "DELETE" });
      for (const e of r.errors) showError(`${e.name} cannot be resumed`, e.error);
      toast(r.resumed.length ? `Resuming ${r.resumed.map((x) => x.name).join(", ")}; the queue continues after` : "The queue continues");
    } else if (act === "release") {
      await api("/queue/hold", { method: "DELETE" });
      toast("The queue continues");
    } else if (act === "hold") {
      await api("/queue/hold", { method: "POST" });
      toast("The queue is on hold");
    } else if (act === "unqueue") {
      const r = await api(`/experiments/${ep(name)}/stop`, { method: "POST" });
      toast(r.result === "resume cancelled" ? `${name}: resume cancelled` : `${name} is a draft again`);
    } else if (act === "delete") {
      const choice = await deleteDialog(name);
      if (!choice) return;
      await api(`/experiments/${ep(name)}${choice.withRun ? "?run=1" : ""}`, { method: "DELETE" });
      toast(`${name} deleted`);
      if (location.hash.startsWith("#/exp/")) location.hash = "#/";
    } else if (act === "up" || act === "down") {
      const items = [...document.querySelectorAll("#queue li")].map((li) => li.dataset.name);
      const i = items.indexOf(name), j = act === "up" ? i - 1 : i + 1;
      if (j < 0 || j >= items.length) return;
      [items[i], items[j]] = [items[j], items[i]];
      await api("/queue", { method: "PUT", json: { order: items } });
    }
    if (after) await after();
    refreshSched();
  } catch (e) {
    showError(e.message);
  }
}

export async function deleteDialog(name) {
  const e = await api(`/experiments/${ep(name)}`);
  const body = e.kind === "imported"
    ? `<p style="margin:0">This removes the TensorBoard run from expmgr; it is not imported again (restore it on the System page). Its files stay unless you tick:</p>
        <label class="check"><input type="checkbox" id="del-run"> Also delete the run's files: <span class="mono small">${esc(e.run_dir || "")}</span> (TensorBoard logs, checkpoints, ledgers)</label>`
    : `<p style="margin:0">This removes its worktree, <b>including uncommitted code changes</b>. The branch <code>${esc(e.branch || "")}</code> is kept if it holds snapshots of code that ran; an empty run directory goes.</p>
        <label class="check"><input type="checkbox" id="del-run"> Also delete the run directory (logs, checkpoints, metrics)</label>`;
  return new Promise((resolve) => {
    const d = document.createElement("dialog");
    d.innerHTML = `<div class="dlg-head"><b>Delete ${esc(name)}?</b></div>
      <div class="dlg-body">${body}</div>
      <div class="dlg-foot"><button title="Keep it" id="del-no">Cancel</button><button title="Delete for good" class="danger solid" id="del-yes">Delete</button></div>`;
    document.body.append(d);
    let result = null;
    d.querySelector("#del-no").onclick = () => d.close();
    d.querySelector("#del-yes").onclick = () => { result = { withRun: d.querySelector("#del-run").checked }; d.close(); };
    d.addEventListener("close", () => { d.remove(); resolve(result); });
    d.showModal();
  });
}

/* Text with a Copy button (error messages, job logs). Over plain http (phone in the LAN) the Clipboard API is not
   available: then a selected textarea is copied with execCommand. */
export const copyBlock = (text, cls = "", style = "") =>
  `<div class="copyable"><button type="button" class="icon copy" data-copy title="Copy to the clipboard">Copy</button><pre class="${cls}" style="${style}">${esc(text)}</pre></div>`;
export async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try { await navigator.clipboard.writeText(text); return; } catch (err) { /* denied: the fallback below */ }
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;";
  (document.querySelector("dialog[open]") || document.body).append(ta);
  ta.select();
  ta.setSelectionRange(0, text.length);
  const ok = document.execCommand("copy");
  ta.remove();
  if (!ok) throw new Error("copy failed");
}
// (i) buttons of charts and panels: the explanation, toggled below the heading (tooltips do not work on touch)
document.addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-help]");
  if (!b) return;
  ev.preventDefault();
  const head = b.closest(".chart-title, h3, h2") || b.parentElement;
  const next = head.nextElementSibling;
  if (next && next.classList.contains("chart-help")) { next.remove(); return; }
  head.insertAdjacentHTML("afterend", `<div class="chart-help">${esc(b.dataset.help)}</div>`);
});
document.addEventListener("click", async (ev) => {
  const b = ev.target.closest("[data-copy]");
  if (!b) return;
  ev.preventDefault();
  const pre = b.parentElement.querySelector("pre");
  try { await copyText(pre.textContent); b.textContent = "Copied"; }
  catch (err) { b.textContent = "Copy failed"; }
  setTimeout(() => (b.textContent = "Copy"), 1500);
});

export function showError(title, detail) {
  if (title === KEPT) return toast(title);
  let style = "max-height:50vh";
  // A long message without details: copyable as the detail, but no log, so its lines wrap (beside the Copy button)
  if (!detail && String(title).length > 80) {
    [title, detail] = ["Error", title];
    style += "; white-space:pre-wrap; overflow-wrap:anywhere; padding-right:64px";
  }
  const d = document.createElement("dialog");
  d.innerHTML = `<div class="dlg-head"><b>${esc(title)}</b></div><div class="dlg-body">${detail ? copyBlock(detail, "log", style) : ""}</div>
    <div class="dlg-foot"><button class="primary">Close</button></div>`;
  document.body.append(d);
  d.querySelector(".dlg-foot button").onclick = () => d.close();
  d.addEventListener("close", () => d.remove());
  d.showModal();
}

/* Drag to reorder with pointer events (works with touch, unlike HTML5 drag and drop on iOS) */
export function bindQueue(ol, names, after) {
  if (!ol) return;
  ol.querySelectorAll(".handle").forEach((handle) => {
    handle.onpointerdown = (ev) => {
      ev.preventDefault();
      const li = handle.closest("li");
      const items = [...ol.children];
      const rects = items.map((x) => x.getBoundingClientRect());
      const startY = ev.clientY;
      const from = items.indexOf(li);
      let to = from;
      li.classList.add("dragging");
      handle.setPointerCapture(ev.pointerId);
      const move = (e) => {
        const dy = e.clientY - startY;
        li.style.transform = `translateY(${dy}px)`;
        const center = rects[from].top + rects[from].height / 2 + dy;
        to = rects.findIndex((r) => center < r.top + r.height / 2);
        if (to < 0) to = items.length - 1;
        const h = rects[from].height + 6;
        items.forEach((x, k) => {
          if (x === li) return;
          let shift = 0;
          if (from < to && k > from && k <= to) shift = -h;
          if (from > to && k >= to && k < from) shift = h;
          x.style.transform = shift ? `translateY(${shift}px)` : "";
          x.style.transition = "transform .12s";
        });
      };
      const up = async () => {
        handle.removeEventListener("pointermove", move);
        handle.removeEventListener("pointerup", up);
        handle.removeEventListener("pointercancel", up);
        items.forEach((x) => { x.style.transform = ""; x.style.transition = ""; });
        li.classList.remove("dragging");
        if (to === from) return;
        const order = names.slice();
        const [moved] = order.splice(from, 1);
        order.splice(to, 0, moved);
        try {
          await api("/queue", { method: "PUT", json: { order } });
          toast(`Queue: ${order.join(" → ")}`);
        } catch (e) { showError(e.message); }
        after();
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up);
      handle.addEventListener("pointercancel", up);
    };
  });
}
