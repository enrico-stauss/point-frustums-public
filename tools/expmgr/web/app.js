/* expmgr web UI: hash routes #/, #/exp/<name>/<tab>, #/compare?names=..., #/data[/<family>/<version>], #/system */
(function () {
  "use strict";

  // --- utilities ------------------------------------------------------------------------------------------------------
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const enc = encodeURIComponent;
  // Experiment ids are <group>/<name>: in URL paths each part is encoded
  const ep = (id) => String(id).split("/").map(enc).join("/");
  const groupOf = (id) => String(id).split("/")[0];
  const shortOf = (id) => String(id).split("/").slice(1).join("/");
  const behindText = (e) => (e.behind && e.behind.commits > 0 ? `base is ${e.behind.commits} commits behind ${e.behind.ref}` : "");
  const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];
  const color = (i) => getComputedStyle(document.documentElement).getPropertyValue(SERIES[i % SERIES.length]).trim();

  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.json !== undefined) { init.body = JSON.stringify(opts.json); init.headers["Content-Type"] = "application/json"; }
    if (opts.text !== undefined) { init.body = opts.text; init.headers["Content-Type"] = "text/plain"; }
    const res = await fetch("/api" + path, init);
    if (res.status === 401) { location.href = "/login"; throw new Error("unauthorized"); }
    if (opts.raw) { if (!res.ok) throw new Error(res.status + ""); return res; }
    const type = res.headers.get("content-type") || "";
    const body = type.includes("json") ? await res.json() : await res.text();
    if (!res.ok) throw new Error(body && body.error ? body.error : res.status + " " + body);
    return body;
  }

  function toast(msg, ms = 3500) {
    const t = document.createElement("div");
    t.className = "toast";
    t.textContent = msg;
    document.body.append(t);
    setTimeout(() => t.remove(), ms);
  }

  async function waitJob(id, onTick) {
    for (;;) {
      const job = await api("/jobs/" + id);
      if (job.status !== "running") return job;
      if (onTick) onTick(job);
      await new Promise((r) => setTimeout(r, 800));
    }
  }

  const now = () => Date.now() / 1000;
  function dur(s) {
    if (s === null || s === undefined || !isFinite(s)) return "–";
    s = Math.max(0, s);
    if (s < 60) return Math.round(s) + "s";
    const m = Math.floor(s / 60), h = Math.floor(m / 60), d = Math.floor(h / 24);
    if (d > 0) return `${d}d ${h % 24}h`;
    if (h > 0) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
    return `${m}m`;
  }
  /* The progress of a running job (the server's job.progress): waiting for its turn (or for the pre-start check), running,
     or a bar with the units done, the time per unit and the time left (what the job reports through EXPMGR_PROGRESS) */
  function jobProgress(j) {
    if (j.status !== "running") return "";
    const p = j.progress;
    if (!p || p.started === null || p.started === undefined) return `<span class="small faint">${p && p.waiting ? `waiting: ${esc(p.waiting)}` : "waiting for its turn"}</span>`;
    const what = [p.phase, p.message].filter(Boolean).map(esc).join(" · ");
    if (!p.total) return `<span class="small faint">running for ${dur(now() - p.started)}${p.done ? ` · ${p.done} ${esc(p.unit || "")}` : ""}${what ? ` · ${what}` : ""}</span>`;
    const f = Math.min(1, (p.done || 0) / p.total), unit = esc(p.unit || "");
    const info = p.done ? `${p.done}/${p.total} ${unit} · ${p.seconds_per_unit} s/${unit.replace(/s$/, "")} · ${dur(p.eta)} left` : `0/${p.total} ${unit} · loading`;
    return `<div class="pbar" style="min-width:180px"><div class="head"><span class="i">${info}${what ? ` · ${what}` : ""}</span></div>
      <div class="progress"><div style="width:${(100 * f).toFixed(1)}%"></div></div></div>`;
  }
  const jobBadge = (j) => badge({ done: "finished", failed: "failed", cancelled: "stopped" }[j.status] || "running");

  /* The form of a job of the manifest ([[jobs]]): its parameters, a checkpoint for the checkpoint scope; Check runs the
     project's check (or shows the command), Run queues it */
  async function jobForm(kind, experiment) {
    const d = document.createElement("dialog");
    const ckpts = kind.scope === "checkpoint" ? await api(`/experiments/${ep(experiment)}/checkpoints`).catch(() => []) : [];
    const field = (p) => {
      const label = esc(p.label || p.name), help = p.help ? ` title="${esc(p.help)}"` : "", dv = p.default ?? "";
      if (p.type === "bool") return `<label class="check"${help}><input type="checkbox" data-p="${esc(p.name)}" ${dv === true ? "checked" : ""}> ${label}</label>`;
      if (p.type === "enum") return `<label class="field"${help}>${label} <select data-p="${esc(p.name)}">${p.choices.map((c) => `<option ${c === dv ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
      if (p.type === "multi" && p.choices.length) return `<div class="field"${help}>${label}<div class="multi">${p.choices.map((c) => `<label class="check"><input type="checkbox" data-m="${esc(p.name)}" value="${esc(c)}" ${(dv || []).includes(c) ? "checked" : ""}> ${esc(c)}</label>`).join("")}</div></div>`;
      const num = p.type === "int" || p.type === "float";
      const range = [p.min !== null && p.min !== undefined ? `min ${p.min}` : "", p.max !== null && p.max !== undefined ? `max ${p.max}` : ""].filter(Boolean).join(", ");
      return `<label class="field"${help}>${label}${range ? ` <span class="faint small">(${range})</span>` : ""} <input data-p="${esc(p.name)}" value="${esc(Array.isArray(dv) ? dv.join(",") : dv)}" ${num ? 'inputmode="decimal"' : ""}></label>`;
    };
    d.innerHTML = `<div class="dlg-head"><b>${esc(kind.title || kind.kind)}</b> <span class="faint small mono" style="margin-left:8px">${esc(kind.kind)}</span></div>
      <form class="dlg-body" id="jf">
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
  function clock(t) {
    if (!t) return "–";
    const d = new Date(t * 1000), today = new Date();
    const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    if (d.toDateString() === today.toDateString()) return time;
    return d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" }) + " " + time;
  }
  const ago = (t) => (t ? dur(now() - t) + " ago" : "–");
  const num = (v, d = 4) => (v === null || v === undefined || !isFinite(v) ? "–" : Number(v).toFixed(d));

  function phaseOf(e) {
    if (e.kind === "imported") return (e.progress && e.progress.phase) || "imported";
    if (e.status === "running" && e.progress) return e.progress.phase === "starting" ? "running" : e.progress.phase;
    return e.status;
  }
  const badge = (state) => `<span class="badge ${esc(state)}">${esc(state)}</span>`;

  /* Update the content of `target` to `html` in place (periodic refreshes): unchanged nodes stay, so nothing flashes and
     scroll position, focus, open <details> and typed text survive. Handlers must be set as properties (onclick = …),
     not with addEventListener, because the elements are reused. */
  function morph(target, html) {
    const next = document.createElement(target.tagName);
    next.innerHTML = html;
    morphChildren(target, next);
  }
  function morphChildren(a, b) {
    const want = [...b.childNodes];
    want.forEach((y, i) => {
      const x = a.childNodes[i];
      if (!x) { a.appendChild(y); return; }
      const same = x.nodeType === y.nodeType && x.nodeName === y.nodeName &&
        (x.nodeType !== 1 || (x.id === y.id && x.getAttribute("data-name") === y.getAttribute("data-name")));
      if (!same) { a.replaceChild(y, x); return; }
      if (x.nodeType !== 1) { if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue; return; }
      for (const { name, value } of [...y.attributes]) {
        if (x.tagName === "DETAILS" && name === "open") continue;
        if (x.getAttribute(name) !== value) x.setAttribute(name, value);
      }
      for (const { name } of [...x.attributes]) {
        if (x.tagName === "DETAILS" && name === "open") continue;
        if (!y.hasAttribute(name)) x.removeAttribute(name);
      }
      if (x === document.activeElement && ["INPUT", "TEXTAREA", "SELECT"].includes(x.tagName)) return;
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
  let cleanups = [];
  let dirtyCheck = null;
  const onCleanup = (f) => cleanups.push(f);
  function every(ms, f) {
    const id = setInterval(() => { if (document.visibilityState === "visible") f(); }, ms);
    onCleanup(() => clearInterval(id));
  }

  function parseHash() {
    const h = location.hash.replace(/^#/, "") || "/";
    const [path, query] = h.split("?");
    return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), query: new URLSearchParams(query || "") };
  }

  /* The project as GET /system describes it (manifest), loaded once per page load: the key metrics ([[summary]]) */
  let project = null;
  const summaryDefs = () => (project && project.summary) || [];
  const summaryLabel = (d) => d.label || d.key;

  let lastHash = location.hash;
  async function route() {
    if (dirtyCheck && dirtyCheck() && !confirm("Discard unsaved changes to the config?")) {
      history.replaceState(null, "", lastHash || "#/");
      return;
    }
    lastHash = location.hash;
    dirtyCheck = null;
    cleanups.forEach((f) => { try { f(); } catch (e) { /* ignore */ } });
    cleanups = [];
    const { parts, query } = parseHash();
    const main = $("#main");
    if (!project) try { project = (await api("/system")).project; } catch (e) { /* the page reports it */ }
    document.querySelectorAll("header nav a").forEach((a) => a.classList.toggle("active",
      a.dataset.nav === (["compare", "system", "duel", "data"].includes(parts[0]) ? parts[0] : "experiments")));
    try {
      if (parts[0] === "exp" && parts[1] && parts[2]) await experimentPage(main, `${parts[1]}/${parts[2]}`, parts[3] || "overview");
      else if (parts[0] === "compare") await comparePage(main, query);
      else if (parts[0] === "system") await systemPage(main);
      else if (parts[0] === "data") await dataPage(main, parts);
      else if (parts[0] === "duel") await window.DuelPage(main, query, { api, esc, ep, color, toast, waitJob, onCleanup, $, jobProgress, every });
      else await experimentsPage(main);
    } catch (e) {
      main.innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
    }
  }
  window.addEventListener("hashchange", route);
  window.addEventListener("beforeunload", (e) => { if (dirtyCheck && dirtyCheck()) { e.preventDefault(); e.returnValue = ""; } });

  // --- header: scheduler state ------------------------------------------------------------------------------------------
  async function refreshSched() {
    try {
      const s = await api("/system");
      const el = $("#sched");
      if (s.queue_hold && !s.active.length) morph(el, `<span class="badge stalled">on hold</span>${s.queue.length ? ` · ${s.queue.length} queued` : ""}${s.interrupted.length ? ` · <a href="#/">${s.interrupted.length} interrupted</a>` : ""}`);
      else if (s.active.length) morph(el, `${badge("running")} <a href="#/exp/${ep(s.active[0])}">${esc(s.active[0])}</a>${s.queue.length ? ` · ${s.queue.length} queued` : ""}`);
      else if (s.blocked_by_external) morph(el, `<span class="badge stalled">waiting</span> for an external training to finish${s.queue.length ? ` · ${s.queue.length} queued` : ""}`);
      else if (s.queue_waiting) morph(el, `<span class="badge stalled">waiting</span> <span title="${esc(s.queue_waiting.reason)}">for a job that writes its data</span> · ${s.queue.length} queued`);
      else morph(el, `<span class="faint">idle${s.queue.length ? ` · ${s.queue.length} queued` : ""}</span>`);
      if (s.external_processes.length && s.active.length === 0 && !s.blocked_by_external) el.innerHTML += ` <span class="faint">· external training running</span>`;
    } catch (e) { /* offline */ }
  }
  setInterval(() => { if (document.visibilityState === "visible") refreshSched(); }, 10000);

  // --- experiments overview ---------------------------------------------------------------------------------------------
  async function experimentsPage(main) {
    main.innerHTML = `<div class="empty">Loading…</div>`;
    const state = { sort: "ended", dir: -1, filter: "", selected: new Set(), group: new URLSearchParams(location.hash.split("?")[1] || "").get("group") || "", closed: new Set() };
    const draw = async () => {
      const [list, sys, groups] = await Promise.all([api("/experiments"), api("/system"), api("/groups")]);
      const running = list.filter((e) => (e.kind === "managed" && ["preparing", "running", "stopping"].includes(e.status)) || (e.kind === "imported" && e.alive));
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
        <div class="section"><div class="section-head"><h2>Queue</h2><span class="hint grow">${queueHint(sys, queue)}</span>
          ${sys.queue_hold ? `<button class="icon" data-act="release" data-name="" title="Start queued experiments again">▶ Continue</button>` : queue.length ? `<button class="icon" data-act="hold" data-name="" title="Start nothing new until you continue (the running training goes on)">⏸ Hold</button>` : ""}</div>
          <ol class="queue" id="queue">${queue.map(queueItem).join("") || `<div class="empty">Empty. Queue a draft to add it.</div>`}</ol></div>
        <div class="section"><div class="section-head"><h2>Drafts</h2><span class="hint">Edit config and code in the worktree, then start.</span></div>
          <div class="grid2">${drafts.map(draftCard).join("") || `<div class="empty">No drafts.</div>`}</div></div>
        <div class="section"><div class="section-head row"><h2>History</h2>
          <select id="hist-group" aria-label="Group"><option value="">All groups</option>${groups.map((g) => `<option ${g.name === state.group ? "selected" : ""}>${esc(g.name)}</option>`).join("")}</select>
          <input id="hist-filter" placeholder="Filter…" value="${esc(state.filter)}" style="max-width:200px">
          <button title="Compare the selected runs (metrics overlaid)" id="cmp-btn" ${state.selected.size < 1 ? "disabled" : ""}>Compare ${state.selected.size || ""}</button></div>
          ${historyGroups(history, list, groups, state)}</div>`);
      if (focused) { const f = $("#hist-filter"); f.focus(); f.setSelectionRange(f.value.length, f.value.length); }
      $("#new-exp").onclick = () => newExperimentDialog({});
      bindQueue($("#queue"), queue.map((e) => e.name), draw);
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
    refreshSched();
    every(5000, () => { if (!document.querySelector(".queue li.dragging") && !document.querySelector("dialog[open]")) draw(); });
  }

  function queueHint(sys, queue) {
    if (!queue.length) return "";
    if (sys.queue_hold) return "On hold: nothing new starts until you continue. Drag to reorder.";
    if (sys.active.length) return `Starts after ${esc(sys.active[0])}. Drag to reorder.`;
    if (sys.blocked_by_external) return `Waiting for ${sys.external_processes.map((p) => `${p.kind} ${p.pid}`).join(", ")} outside of expmgr (see System). Drag to reorder.`;
    if (sys.queue_waiting) return `${esc(sys.queue_waiting.experiment)}: ${esc(sys.queue_waiting.reason)}. Drag to reorder.`;
    return "Starting… Drag to reorder.";
  }

  /* Trainings that ended without shutting down (crash, reboot, killed): resume them from their newest checkpoint. After
     a restart that found such trainings, the queue waits for this decision. */
  function recoveryBanner(sys, queue) {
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

  function progressBlock(e) {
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
        <div class="stat"><div class="v">${epoch}</div><div class="l">epoch</div></div>
        <div class="stat"><div class="v">${p.step ?? "–"}<span class="faint small">/${p.total_steps ?? "?"}</span></div><div class="l">step</div></div>
        <div class="stat"><div class="v">${p.s_per_step ? p.s_per_step.toFixed(2) : "–"}</div><div class="l">s / step</div></div>
        <div class="stat"><div class="v">${etaLeft !== null ? dur(etaLeft) : "–"}</div><div class="l">left${p.eta ? " · " + clock(p.eta) : ""}</div></div>
        ${p.val_duration ? `<div class="stat"><div class="v">${dur(p.val_duration)}</div><div class="l">validation</div></div>` : ""}
      </div>`;
  }

  function metricLine(e) {
    const s = e.summary || {};
    const parts = summaryDefs().filter((d) => s[d.key]).map((d) => `${esc(summaryLabel(d))} <b class="num">${num(s[d.key].last, d.digits)}</b>`);
    return parts.length ? `<div class="small muted">${parts.join(" · ")}</div>` : "";
  }

  function runningCard(e) {
    const stop = e.kind === "managed" ? `<button class="icon danger" data-act="stop" data-name="${esc(e.name)}" title="Stop (SIGINT)">Stop</button>` : `<span class="tag">external</span>`;
    return `<div class="card exp-card">
      <div class="title">${badge(phaseOf(e))}<a href="#/exp/${ep(e.name)}">${esc(e.name)}</a><span class="grow"></span>${stop}</div>
      ${e.description ? `<div class="desc">${esc(e.description)}</div>` : ""}
      ${progressBlock(e)}${metricLine(e)}</div>`;
  }

  function queueItem(e, i) {
    return `<li data-name="${esc(e.name)}">
      <span class="handle" title="Drag to reorder" aria-label="Drag to reorder">⠿</span>
      <span class="pos">${i + 1}</span>
      <a class="name" href="#/exp/${ep(e.name)}">${esc(e.name)}</a>
      <span class="qdesc faint small hide-phone" title="${esc(e.description || "")}">${esc(e.description || "")}</span>
      ${behindText(e) ? `<span class="faint small hide-phone">${esc(behindText(e))}</span>` : ""}
      <button class="icon" data-act="up" data-name="${esc(e.name)}" title="Move up" aria-label="Move up">↑</button>
      <button class="icon" data-act="down" data-name="${esc(e.name)}" title="Move down" aria-label="Move down">↓</button>
      <button class="icon" data-act="unqueue" data-name="${esc(e.name)}" title="Back to drafts">Unqueue</button></li>`;
  }

  function draftCard(e) {
    const err = e.status === "error" ? `<div class="msg err small">${esc((e.error || "").slice(0, 400))}</div>` : "";
    const busy = e.status === "creating" || e.busy;
    return `<div class="card exp-card">
      <div class="title">${badge(e.busy && e.status === "draft" ? "validating" : e.status)}<a href="#/exp/${ep(e.name)}">${esc(e.name)}</a></div>
      ${e.description ? `<div class="desc">${esc(e.description)}</div>` : ""}
      <div class="small faint">${e.parent ? "fork of " + esc(e.parent) + " · " : ""}${esc(e.branch || "")} · created ${ago(e.created)}${behindText(e) ? " · " + esc(behindText(e)) : ""}</div>${err}
      <div class="row"><a class="btn" href="#/exp/${ep(e.name)}/config">Config</a>
        <button title="Validate the config, then add the experiment to the end of the queue (it starts when its turn comes)" class="primary" data-act="start" data-name="${esc(e.name)}" ${busy || e.status === "error" ? "disabled" : ""}>▶ Queue</button>
        <span class="grow"></span>
        <button title="Delete the draft (asks first)" class="icon danger" data-act="delete" data-name="${esc(e.name)}" ${busy ? "disabled" : ""}>Delete</button></div></div>`;
  }

  /* The history per group: the baseline marked with a star, the metrics of the others with their difference to it */
  function historyGroups(history, all, groups, state) {
    const f = state.filter.toLowerCase();
    const rows = history.filter((e) => (!state.group || e.group === state.group) && (!f || e.name.toLowerCase().includes(f) || (e.description || "").toLowerCase().includes(f)));
    if (!rows.length) return `<div class="card empty">No runs.</div>`;
    const byGroup = new Map();
    for (const e of rows) { if (!byGroup.has(e.group)) byGroup.set(e.group, []); byGroup.get(e.group).push(e); }
    const last = (e) => e.ended || (e.progress && e.progress.last_beat) || e.created;
    const order = [...byGroup.keys()].sort((a, b) => Math.max(...byGroup.get(b).map(last)) - Math.max(...byGroup.get(a).map(last)));
    return order.map((g) => {
      const info = groups.find((x) => x.name === g) || {};
      const baseline = all.find((e) => e.name === info.baseline);
      return `<details class="card hgroup" data-hgroup="${esc(g)}" ${state.closed.has(g) ? "" : "open"} style="padding:0">
        <summary class="hgroup-head"><b>${esc(g)}</b><span class="faint small">${byGroup.get(g).length} runs</span>
          ${baseline ? `<span class="small">★ baseline <a href="#/exp/${ep(baseline.name)}">${esc(shortOf(baseline.name))}</a></span>` : `<span class="faint small">no baseline</span>`}
          ${info.description ? `<span class="faint small">${esc(info.description)}</span>` : ""}
          <span class="grow"></span>${all.some((e) => e.group === g && e.behind && e.behind.commits > 0) ? `<button class="icon" data-act="rebase-group" data-name="${esc(g)}" title="Rebase every draft and queued experiment of the group onto main (a report per experiment)">Rebase drafts onto main</button>` : ""}<button class="icon" data-act="archive-group" data-name="${esc(g)}" title="Archive every finished run of the group (hidden from the lists; unarchive on the System page or the experiment)">Archive group</button></summary>
        ${historyTable(byGroup.get(g), state, baseline)}</details>`;
    }).join("");
  }

  /* A delta against the baseline in text ink with a sign glyph (never color alone) */
  function delta(v, b, higherIsBetter, digits) {
    if (v === null || v === undefined || b === null || b === undefined || !isFinite(v) || !isFinite(b)) return "";
    const d = v - b;
    if (Math.abs(d) < Math.pow(10, -digits) / 2) return `<span class="delta">±0</span>`;
    const better = higherIsBetter ? d > 0 : d < 0;
    return `<span class="delta ${better ? "better" : "worse"}">${d > 0 ? "▲" : "▼"}${Math.abs(d).toFixed(digits)}</span>`;
  }

  function historyTable(list, state, baseline) {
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
    if (baseline && rows.includes(baseline)) { rows.splice(rows.indexOf(baseline), 1); rows.unshift(baseline); }
    const b = baseline ? baseline.summary || {} : {};
    const th = (k, label, cls = "") => `<th class="sortable ${cls}" data-sort="${k}">${label}${state.sort === k ? (state.dir < 0 ? " ↓" : " ↑") : ""}</th>`;
    return `<div class="table-wrap"><table><thead><tr><th></th>${th("name", "Name")}<th>Status</th>${th("ended", "Ended")}${th("epochs", "Epochs", "n")}
      ${defs.map((d) => th("s:" + d.key, esc(summaryLabel(d)), "n")).join("")}</tr></thead><tbody>
      ${rows.map((e) => {
        const s = e.summary || {}, p = e.progress || {};
        const isBase = baseline && e.name === baseline.name;
        const d = (v, bv, hi, dg) => (isBase ? "" : delta(v, bv, hi, dg));
        return `<tr class="${isBase ? "baseline" : ""}"><td><input type="checkbox" data-sel="${esc(e.name)}" ${state.selected.has(e.name) ? "checked" : ""} aria-label="Select ${esc(e.name)}"></td>
          <td>${isBase ? `<span title="group baseline">★</span> ` : ""}<a href="#/exp/${ep(e.name)}">${esc(shortOf(e.name))}</a>${e.kind === "imported" ? ` <span class="tag">tb</span>` : ""}</td>
          <td>${badge(phaseOf(e))}</td><td class="small muted">${clock(e.ended || p.last_beat)}</td>
          <td class="n">${p.epoch !== null && p.epoch !== undefined ? p.epoch + 1 : "–"}/${p.max_epochs ?? "–"}</td>
          ${defs.map((m) => `<td class="n">${num(s[m.key]?.last, m.digits)} ${d(s[m.key]?.last, b[m.key]?.last, m.better !== "min", m.digits)}</td>`).join("")}</tr>`;
      }).join("")}</tbody></table></div>`;
  }

  async function action(act, name, after) {
    try {
      if (act === "start") {
        const r = await api(`/experiments/${ep(name)}/start`, { method: "POST" });
        toast(`Validating the config of ${name}, then queueing it…`);
        if (after) after();
        const job = await waitJob(r.job);
        if (job.status === "done") toast(`${name} is queued`);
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
        if (!confirm(`Stop ${name}? Lightning shuts down gracefully (SIGINT).`)) return;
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

  async function deleteDialog(name) {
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
        <div class="dlg-foot"><button title="Keep it" id="del-no">Cancel</button><button title="Delete for good" class="primary danger" id="del-yes" style="background:var(--critical);border-color:var(--critical);color:#fff">Delete</button></div>`;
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
  const copyBlock = (text, cls = "", style = "") =>
    `<div class="copyable"><button class="icon copy" data-copy title="Copy to the clipboard">Copy</button><pre class="${cls}" style="${style}">${esc(text)}</pre></div>`;
  async function copyText(text) {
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

  function showError(title, detail) {
    // A long message without details: copyable as the detail
    if (!detail && String(title).length > 80) [title, detail] = ["Error", title];
    const d = document.createElement("dialog");
    d.innerHTML = `<div class="dlg-head"><b>${esc(title)}</b></div><div class="dlg-body">${detail ? copyBlock(detail, "log", "max-height:50vh") : ""}</div>
      <div class="dlg-foot"><button class="primary">Close</button></div>`;
    document.body.append(d);
    d.querySelector(".dlg-foot button").onclick = () => d.close();
    d.addEventListener("close", () => d.remove());
    d.showModal();
  }

  /* Drag to reorder with pointer events (works with touch, unlike HTML5 drag and drop on iOS) */
  function bindQueue(ol, names, after) {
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

  // --- new experiment dialog ----------------------------------------------------------------------------------------------
  /* <option>s of all experiments, grouped (<optgroup> per group) */
  function experimentOptions(list, selected, exclude) {
    const groups = [...new Set(list.map((e) => e.group))].sort();
    return groups.map((g) => `<optgroup label="${esc(g)}">${list.filter((e) => e.group === g && e.name !== exclude)
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((e) => `<option value="${esc(e.name)}" ${e.name === selected ? "selected" : ""}>${esc(shortOf(e.name))}${e.kind === "imported" ? " (TensorBoard: config only)" : ""}</option>`).join("")}</optgroup>`).join("");
  }

  async function newExperimentDialog({ parent, group }) {
    const [list, files, refs, groups, sys] = await Promise.all([api("/experiments"), api("/config-files"), api("/refs"), api("/groups"), api("/system")]);
    const baseConfig = sys.project.train.base_config, experimentsDir = sys.project.experiments;
    const defaultGroup = group || (parent ? groupOf(parent) : "");
    const d = document.createElement("dialog");
    const mode = { v: parent ? "fork" : "fork" };
    d.innerHTML = `
      <div class="dlg-head"><b>New experiment</b></div>
      <form class="dlg-body" id="nf" autocomplete="off">
        <div class="row" style="align-items:flex-start">
          <label class="field" style="flex:1">Group <input name="group" list="groups" required pattern="[A-Za-z0-9][A-Za-z0-9._\\-]{0,79}" placeholder="e.g. cmp" value="${esc(defaultGroup)}">
            <datalist id="groups">${groups.map((g) => `<option value="${esc(g.name)}">${esc(g.description || "")}</option>`).join("")}</datalist></label>
          <label class="field" style="flex:2">Name <input name="name" required pattern="[A-Za-z0-9][A-Za-z0-9._\\-]{0,79}" placeholder="e.g. max-ub4-lb2" autofocus></label></div>
        <span class="faint small" id="nf-paths"></span>
        <div class="field">Start from
          <div class="seg" id="mode"><button title="Copy the code and config of an existing experiment" type="button" data-m="fork">Fork an experiment</button><button title="Resolve overlay config files onto the base config" type="button" data-m="files">Config files</button><button title="Start from ${esc(baseConfig)}" type="button" data-m="base">Base config</button></div></div>
        <div data-show="fork"><label class="field">Experiment (its config; its code if it is managed)
          <select name="parent">${experimentOptions(list, parent)}</select></label></div>
        <div data-show="files"><div class="field">Overlays on <code>${esc(baseConfig)}</code> (in this order)
          <input id="file-filter" placeholder="Filter…"><div class="multi" id="files">${files.map((f) => `<label class="check"><input type="checkbox" value="${esc(f)}"> <span class="mono">${esc(f)}</span></label>`).join("")}</div></div></div>
        <label class="field">Code: branch or commit to start from
          <input name="base" list="refs" placeholder="default: the parent's code, else main"><datalist id="refs">${refs.map((r) => `<option value="${esc(r.name)}">${esc(r.commit)} ${esc(r.subject)}</option>`).join("")}</datalist></label>
        <label class="field">Description <textarea name="description" rows="2" placeholder="What does this experiment test?"></textarea></label>
        <details><summary class="small muted">Point cloud logging</summary>
          <div class="row" style="margin-top:8px">
            <label class="field">Validation samples <input name="val" placeholder="0,1000,2000"></label>
            <label class="field">Train frame every n steps <input name="train" placeholder="2000" inputmode="numeric"></label>
            <label class="field">Max points <input name="maxp" placeholder="60000" inputmode="numeric"></label></div></details>
        <div id="nf-msg"></div>
      </form>
      <div class="dlg-foot"><button title="Close without creating" type="button" id="nf-cancel">Cancel</button><button title="Create the worktree, branch and config (a draft: edit, then queue it)" class="primary" type="submit" form="nf" id="nf-ok">Create</button></div>`;
    document.body.append(d);
    const setMode = (m) => {
      mode.v = m;
      d.querySelectorAll("#mode button").forEach((b) => b.classList.toggle("on", b.dataset.m === m));
      d.querySelectorAll("[data-show]").forEach((x) => (x.hidden = x.dataset.show !== m));
    };
    setMode(parent || list.length ? "fork" : "base");
    d.querySelectorAll("#mode button").forEach((b) => (b.onclick = () => setMode(b.dataset.m)));
    $("#file-filter", d).oninput = (e) => d.querySelectorAll("#files label").forEach((l) => (l.hidden = !l.textContent.toLowerCase().includes(e.target.value.toLowerCase())));
    $("#nf-cancel", d).onclick = () => d.close();
    d.addEventListener("close", () => d.remove());
    const form = $("#nf", d);
    let groupTouched = !!group;
    const paths = () => {
      const id = `${form.group.value.trim() || "<group>"}/${form.name.value.trim() || "<name>"}`;
      $("#nf-paths", d).innerHTML = `Branch <code>exp/${esc(id)}</code>, config <code>experiments/${esc(id)}/config.yaml</code>, worktree and run in <code>${esc(experimentsDir)}/${esc(id)}/</code>.`;
    };
    form.group.addEventListener("input", () => { groupTouched = true; paths(); });
    form.name.addEventListener("input", paths);
    form.parent.addEventListener("change", () => { if (!groupTouched) { form.group.value = groupOf(form.parent.value); paths(); } });
    if (!form.group.value && mode.v === "fork" && form.parent.value) form.group.value = groupOf(form.parent.value);
    paths();
    $("#nf", d).onsubmit = async (ev) => {
      ev.preventDefault();
      const f = ev.target, msg = $("#nf-msg", d), ok = $("#nf-ok", d);
      const options = {};
      if (f.val.value.trim()) options.EXPMGR_VAL_SAMPLES = f.val.value.trim();
      if (f.train.value.trim()) options.EXPMGR_TRAIN_PC_EVERY = f.train.value.trim();
      if (f.maxp.value.trim()) options.EXPMGR_MAX_POINTS = f.maxp.value.trim();
      const body = { group: f.group.value.trim(), name: f.name.value.trim(), description: f.description.value.trim(), options };
      const id = `${body.group}/${body.name}`;
      if (f.base.value.trim()) body.base_ref = f.base.value.trim();
      if (mode.v === "fork") body.parent = f.parent.value;
      if (mode.v === "files") body.config_files = [...d.querySelectorAll("#files input:checked")].map((x) => x.value);
      ok.disabled = true;
      msg.innerHTML = `<div class="msg info">Creating the worktree and resolving the config…</div>`;
      try {
        const r = await api("/experiments", { method: "POST", json: body });
        const job = await waitJob(r.job);
        if (job.status === "done") {
          d.close();
          toast(`${id} created — edit its config and code, then start`);
          location.hash = `#/exp/${ep(id)}/config`;
        } else {
          msg.innerHTML = `<div class="msg err">Creation failed<pre>${esc(job.log)}</pre></div>`;
          ok.disabled = false;
        }
      } catch (e) {
        msg.innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
        ok.disabled = false;
      }
    };
    d.showModal();
  }

  // --- experiment page ----------------------------------------------------------------------------------------------------
  const TABS = [["overview", "Overview"], ["config", "Config"], ["metrics", "Metrics"], ["pointclouds", "Point clouds"], ["images", "Images"], ["log", "Log"], ["code", "Code"]];

  async function experimentPage(main, name, tab) {
    const [e, groups] = await Promise.all([api(`/experiments/${ep(name)}`), api("/groups")]);
    const managed = e.kind === "managed";
    const tabs = TABS.filter(([t]) => managed || !["code"].includes(t));
    const group = groups.find((g) => g.name === e.group) || {};
    const isBaseline = group.baseline === e.name;
    main.innerHTML = `
      <div class="exp-head"><h1><a class="crumb" href="#/?group=${enc(e.group)}">${esc(e.group)}</a> <span class="crumb">/</span> ${esc(shortOf(e.name))}</h1>${badge(phaseOf(e))}
        ${isBaseline ? `<span class="tag" title="The group's baseline: other experiments of the group are compared with it">★ baseline</span>` : ""}${e.kind === "imported" ? `<span class="tag">TensorBoard import</span>` : `<span class="tag mono">${esc(e.branch || "")}</span>`}
        <div class="actions" id="actions"></div></div>
      ${e.description ? `<div class="muted small" style="margin-top:4px">${esc(e.description)}</div>` : ""}
      <nav class="tabs">${tabs.map(([t, l]) => `<a href="#/exp/${ep(name)}/${t}" class="${t === tab ? "active" : ""}">${l}</a>`).join("")}</nav>
      <div id="tab"></div>`;
    const actions = $("#actions");
    const btns = [];
    if (managed && ["draft"].includes(e.status)) btns.push(`<button title="Validate the config, then add the experiment to the end of the queue (it starts when its turn comes)" class="primary" data-act="start" data-name="${esc(name)}" ${e.busy ? "disabled" : ""}>▶ Queue</button>`);
    if (e.status === "queued") btns.push(`<button title="Take it out of the queue (back to a draft)" data-act="unqueue" data-name="${esc(name)}">Unqueue</button>`);
    if (managed && ["draft", "queued"].includes(e.status) && !e.snapshot_commit) btns.push(`<button title="Move the base to the newest main, keeping the uncommitted code changes and the config${behindText(e) ? " (" + esc(behindText(e)) + ")" : ""}" data-act="rebase" data-name="${esc(name)}" ${e.busy ? "disabled" : ""}>Rebase onto main</button>`);
    if (managed && ["interrupted", "failed", "stopped"].includes(e.status)) {
      if (e.resumable) btns.push(`<button class="primary" data-act="resume" data-name="${esc(name)}" title="Continue from the newest checkpoint of the run, first in the queue">⟳ Resume</button>`);
      btns.push(`<button ${e.resumable ? "" : 'class="primary" '}data-act="restart" data-name="${esc(name)}" title="Start over: the run is kept aside, the experiment becomes a draft again (same code), to edit its config and queue it">↺ Restart</button>`);
    }
    if (["running", "preparing", "stopping"].includes(e.status)) btns.push(`<button title="Stop the training (SIGINT: Lightning shuts down gracefully; resumable from its checkpoint)" class="danger" data-act="stop" data-name="${esc(name)}">Stop</button>`);
    btns.push(`<button title="New experiment from this one: its code (the commit it ran) and its config, to change and run again" id="fork">Fork…</button>`);
    btns.push(isBaseline ? `<button id="baseline" title="Unset the group's baseline">★ Unset baseline</button>` : `<button id="baseline" title="Compare the group's experiments with this one">☆ Set as baseline</button>`);
    if (!managed) btns.push(`<button title="Move this imported run into another group" id="move">Move to group…</button>`);
    if (!["running", "preparing", "stopping", "creating"].includes(e.status)) {
      btns.push(`<button title="Hide it from the lists (nothing is deleted; unarchive any time)" id="archive">${e.archived ? "Unarchive" : "Archive"}</button>`);
      if (managed || !e.alive) btns.push(`<button title="Delete it (asks what to remove)" class="danger" data-act="delete" data-name="${esc(name)}">Delete</button>`);
    }
    actions.innerHTML = btns.join("");
    actions.querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => action(b.dataset.act, name, () => route())));
    $("#fork").onclick = () => newExperimentDialog({ parent: name });
    $("#baseline").onclick = async () => {
      try {
        await api(`/groups/${enc(e.group)}`, { method: "PATCH", json: { baseline: isBaseline ? "" : name } });
        toast(isBaseline ? `${e.group} has no baseline now` : `${shortOf(name)} is the baseline of ${e.group}`);
        route();
      } catch (err) { showError(err.message); }
    };
    const mv = $("#move");
    if (mv) mv.onclick = async () => {
      const g = prompt(`Move ${name} to which group?`, e.group);
      if (!g || g === e.group) return;
      try {
        const r = await api(`/experiments/${ep(name)}`, { method: "PATCH", json: { group: g.trim() } });
        location.hash = `#/exp/${ep(r.id)}`;
      } catch (err) { showError(err.message); }
    };
    const arch = $("#archive");
    if (arch) arch.onclick = async () => { await api(`/experiments/${ep(name)}`, { method: "PATCH", json: { archived: !e.archived } }); toast(e.archived ? "Unarchived" : "Archived (hidden from the list)"); route(); };
    const el = $("#tab");
    const pages = { overview: overviewTab, config: configTab, metrics: metricsTab, pointclouds: pointcloudsTab, images: imagesTab, log: logTab, code: codeTab };
    await (pages[tab] || overviewTab)(el, e);
  }

  // Overview
  async function overviewTab(el, e) {
    // The project's jobs that run on an experiment or one of its checkpoints
    const kinds = (await api("/job-kinds").catch(() => [])).filter((k) => k.scope !== "global");
    const draw = (e) => {
      const p = e.progress;
      const failed = e.error ? `<div class="msg err"><b>Error</b><pre>${esc(e.error)}</pre></div>` : "";
      const opts = e.options || {};
      const editable = e.kind === "managed" && !["running", "preparing", "stopping"].includes(e.status);
      morph(el, `
        ${failed}
        ${p ? `<div class="card section">${progressBlock(e)}${metricLine(e) ? `<div style="margin-top:8px">${metricLine(e)}</div>` : ""}</div>` : ""}
        <div class="grid2 section">
          <div class="card"><h3>Details</h3><dl class="kv">
            <dt>Kind</dt><dd>${esc(e.kind)}</dd>
            ${e.parent ? `<dt>Parent</dt><dd><a href="#/exp/${ep(e.parent)}">${esc(e.parent)}</a></dd>` : ""}
            ${e.base_ref ? `<dt>Base</dt><dd><span class="mono">${esc(e.base_ref)}</span> <span class="faint mono">${esc((e.base_commit || "").slice(0, 10))}</span>${behindText(e) ? ` <span class="small">· ${esc(behindText(e))}</span>` : ""}</dd>` : ""}
            ${e.snapshot_commit ? `<dt>Ran commit</dt><dd class="mono">${esc(e.snapshot_commit.slice(0, 10))}</dd>` : ""}
            ${e.worktree ? `<dt>Worktree</dt><dd class="mono small">${esc(e.worktree)}</dd>` : ""}
            ${e.run_dir ? `<dt>Run dir</dt><dd class="mono small">${esc(e.run_dir)}</dd>` : ""}
            <dt>Created</dt><dd>${clock(e.created)}</dd>
            ${e.started ? `<dt>Started</dt><dd>${clock(e.started)}</dd>` : ""}
            ${e.ended ? `<dt>Ended</dt><dd>${clock(e.ended)} (${dur(e.ended - e.started)})</dd>` : ""}
            ${e.pid ? `<dt>PID</dt><dd class="mono">${e.pid}${e.alive ? "" : " (gone)"}</dd>` : ""}
          </dl></div>
          <div class="card"><h3>Notes</h3>
            <textarea id="desc" rows="4" style="width:100%" placeholder="Hypothesis, changes, results…">${esc(e.description)}</textarea>
            <div class="row" style="margin-top:6px"><button title="Save the notes" id="save-desc">Save notes</button></div>
            ${e.kind === "managed" ? `<h3 style="margin-top:14px">Options</h3>
            <div class="row">
              <label class="field">Val samples <input id="o-val" value="${esc(opts.EXPMGR_VAL_SAMPLES ?? "")}" placeholder="0,1000,2000" ${editable ? "" : "disabled"}></label>
              <label class="field">Train every n steps <input id="o-train" value="${esc(opts.EXPMGR_TRAIN_PC_EVERY ?? "")}" placeholder="2000" ${editable ? "" : "disabled"}></label>
              <label class="field">Max points <input id="o-max" value="${esc(opts.EXPMGR_MAX_POINTS ?? "")}" placeholder="60000" ${editable ? "" : "disabled"}></label></div>
            <label class="check small" style="margin-top:8px"><input type="checkbox" id="o-ignore" ${opts.ignore_external ? "checked" : ""} ${editable ? "" : "disabled"}> Start even while a training outside of expmgr runs (e.g. a small CPU debug run)</label>
            ${editable ? `<div class="row" style="margin-top:6px"><button title="Save the launcher options (apply to the next start)" id="save-opts">Save options</button></div>` : ""}` : ""}
          </div></div>
        ${kinds.length ? `<div class="card section"><h3>Run a job</h3><div class="row">${kinds.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}">${esc(k.title || k.kind)}…</button>`).join("")}</div></div>` : ""}
        ${e.jobs && e.jobs.length ? `<div class="card section"><h3>Jobs</h3>${e.jobs.map((j) => `<details><summary>${jobBadge(j)} ${esc(j.kind)} <span class="faint small">${clock(j.created)}</span>${jobProgress(j)}${j.status === "running" && j.detached ? ` <button class="icon" data-cancel="${j.id}" title="Stop this job (a waiting one never starts)">Cancel</button>` : ""}</summary>${copyBlock(j.log, "log", "margin-top:6px")}</details>`).join("")}</div>` : ""}`);
      el.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(kinds[+b.dataset.kind], e.name)));
      el.querySelectorAll("[data-cancel]").forEach((b) => (b.onclick = async (ev) => {
        ev.preventDefault();
        try { await api(`/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); toast(`Cancelling job ${b.dataset.cancel}`); } catch (err) { showError(err.message); }
      }));
      $("#save-desc").onclick = async () => {
        await api(`/experiments/${ep(e.name)}`, { method: "PATCH", json: { description: $("#desc").value } });
        toast("Notes saved");
      };
      const so = $("#save-opts");
      if (so) so.onclick = async () => {
        const o = {};
        // Only the fields shown here; an empty field removes its option (the server keeps the others)
        for (const [id, k] of [["o-val", "EXPMGR_VAL_SAMPLES"], ["o-train", "EXPMGR_TRAIN_PC_EVERY"], ["o-max", "EXPMGR_MAX_POINTS"]]) o[k] = $("#" + id).value.trim() || null;
        o.ignore_external = $("#o-ignore").checked || null;
        try { await api(`/experiments/${ep(e.name)}`, { method: "PATCH", json: { options: o } }); toast("Saved"); } catch (err) { showError(err.message); }
      };
    };
    draw(e);
    if (["running", "preparing", "stopping", "queued", "creating"].includes(e.status) || e.alive || (e.jobs || []).some((j) => j.status === "running")) {
      every(5000, async () => {
        if (document.activeElement && ["desc", "o-val", "o-train", "o-max"].includes(document.activeElement.id)) return;
        const fresh = await api(`/experiments/${ep(e.name)}`);
        if (fresh.status !== e.status) route(); else draw(fresh);
      });
    }
  }

  // Config: a foldable tree compared with the group's baseline (or any experiment), and the editor
  async function configTab(el, e) {
    const [text, groups, all] = await Promise.all([api(`/experiments/${ep(e.name)}/config`), api("/groups"), api("/experiments")]);
    const editable = e.kind === "managed" && ["draft", "queued", "error"].includes(e.status) && !e.busy;
    const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
    const st = {
      view: "tree", text, saved: text, docs: null, onlyDiff: false, toggled: new Map(),
      against: baseline && baseline !== e.name ? baseline : e.parent || "",
    };
    const againstOptions = () => {
      const special = [];
      if (baseline && baseline !== e.name) special.push(`<option value="${esc(baseline)}">★ baseline · ${esc(baseline)}</option>`);
      if (e.parent && e.parent !== baseline) special.push(`<option value="${esc(e.parent)}">parent · ${esc(e.parent)}</option>`);
      return `<option value="">nothing</option>${special.join("")}${experimentOptions(all, null, e.name)}`;
    };
    el.innerHTML = `
      <div class="row section cfg-bar">
        <div class="seg" id="cfg-view"><button title="The config as a foldable tree, compared with another config" data-v="tree" class="on">Tree</button><button title="The YAML: foldable, with the differences colored" data-v="edit">${editable ? "Edit" : "YAML"}</button></div>
        <label class="check small">Compare with <select id="cfg-against" style="max-width:280px">${againstOptions()}</select></label>
        <span class="grow"></span>
        <span id="dirty" class="badge stalled" hidden>unsaved</span>
        ${editable ? `<select id="cfg-load" style="max-width:220px" aria-label="Load config from"><option value="">Load config from…</option>
            <optgroup label="Experiments">${all.filter((x) => x.name !== e.name).sort((a, b) => a.name.localeCompare(b.name)).map((x) => `<option value="exp:${esc(x.name)}">${esc(x.name)}</option>`).join("")}</optgroup>
            <optgroup label="Config files (overlays on the base config)" id="cfg-files"></optgroup></select>
          <button title="Save the config (Cmd/Ctrl+S)" class="primary" id="save">Save</button><button title="Save, then check the config with LightningCLI" id="validate">Validate</button>
          ${e.status === "draft" ? `<button title="Save, validate and add to the queue" id="save-start">Save &amp; queue</button>` : ""}<button title="Discard the unsaved edits" id="revert">Revert</button>` : ""}
      </div>
      ${editable ? "" : `<div class="muted small section">${e.kind === "imported" ? "The config this TensorBoard run was started with (read-only). Fork it to run it again." : "Read-only: the experiment has been started. Fork it to change the config."}</div>`}
      <div id="cfg-msg"></div>
      <div id="tree-view">
        <div class="row small section"><span id="tree-summary" class="muted"></span><span class="grow"></span>
          <label class="check"><input type="checkbox" id="only-diff"> Only differences</label>
          <button title="Open every node" class="icon" id="expand">Expand all</button><button title="Close every node" class="icon" id="collapse">Collapse all</button></div>
        <div class="card ctree" id="tree"></div></div>
      <div id="edit-view" hidden>
        <div class="row small section"><span class="muted" id="edit-legend"></span><span class="grow"></span>
          <button class="icon" id="fold-changes" title="Fold everything except the parts that differ from the compared config">Fold to changes</button>
          <button class="icon" id="unfold-all" title="Unfold every section">Unfold all</button>
          <button class="icon" id="fold-all" title="Fold every section">Fold all</button></div>
        <div class="card cfg-editor" id="cfg-cm"></div></div>`;
    $("#cfg-against").value = st.against;
    const dirty = $("#dirty");
    const setDirty = () => { dirty.hidden = st.text === st.saved; };
    // The editor (CodeMirror 5, see web/vendor): created when the edit view is first shown (it measures its box)
    let cm = null;
    const setText = (t) => { st.text = t; if (cm && cm.getValue() !== t) cm.setValue(t); };
    let decorateTimer = null;
    const ensureEditor = () => {
      if (cm) { cm.refresh(); return; }
      cm = CodeMirror($("#cfg-cm"), {
        value: st.text, mode: "yaml", lineNumbers: true, readOnly: !editable, indentUnit: 2, tabSize: 2, lineWrapping: false,
        viewportMargin: 50, foldGutter: { rangeFinder: yamlFold }, foldOptions: { rangeFinder: yamlFold, widget: "⋯" },
        gutters: ["CodeMirror-linenumbers", "CodeMirror-foldgutter"],
        extraKeys: { Tab: (c) => c.replaceSelection("  "), "Cmd-S": () => save(), "Ctrl-S": () => save() },
      });
      cm.on("change", () => {
        st.text = cm.getValue(); setDirty();
        clearTimeout(decorateTimer);
        decorateTimer = setTimeout(async () => { await renderTree(); decorate(); }, 600);
      });
      decorate();
    };
    // The YAML path of every line (`a.b[1].c`, as the config tree names nodes); null for blank/comment lines
    const linePaths = (lines) => {
      const out = new Array(lines.length).fill(null), stack = [], counters = new Map();
      lines.forEach((line, n) => {
        const m = /^(\s*)(- )?(.*)$/.exec(line);
        const rest = m[3];
        if (!rest.trim() || (!m[2] && rest.trimStart().startsWith("#"))) return;
        const ind = m[1].length;
        const keyOf = (t) => { const k = /^("[^"]*"|'[^']*'|[^\s:#][^:#]*?)\s*:(\s|$)/.exec(t); return k ? k[1].replace(/^["']|["']$/g, "") : null; };
        if (m[2]) {
          while (stack.length && (stack[stack.length - 1].ind > ind || (stack[stack.length - 1].ind === ind && stack[stack.length - 1].item))) stack.pop();
          const parent = stack.length ? stack[stack.length - 1].path : "";
          const i = counters.get(parent) || 0;
          counters.set(parent, i + 1);
          const item = `${parent}[${i}]`;
          stack.push({ ind, path: item, item: true });
          const k = keyOf(rest);
          if (k !== null) { stack.push({ ind: ind + 2, path: `${item}.${k}` }); out[n] = { path: `${item}.${k}`, item, ind }; }
          else out[n] = { path: item, item, ind };
        } else {
          const k = keyOf(rest);
          if (k === null) return; // a continuation (multi-line value)
          while (stack.length && stack[stack.length - 1].ind >= ind) stack.pop();
          const path = stack.length ? `${stack[stack.length - 1].path}.${k}` : k;
          stack.push({ ind, path });
          out[n] = { path, ind };
        }
      });
      return out;
    };
    let decorations = { lines: [], widgets: [] };
    const fmtPlain = (v) => (v === null || v === undefined ? "null" : typeof v === "string" ? (v === "" ? "''" : v) : JSON.stringify(v));
    // Diff colors: orange = a change at or below the line, green = inserted, red = deleted (shown, not editable)
    const decorate = () => {
      if (!cm) return;
      const nodes = new Map();
      const walk = (n) => { nodes.set(n.p, n); (n.c || []).forEach(walk); };
      if (st.tree && st.against) walk(st.tree);
      const text = cm.getValue().split("\n");
      const paths = linePaths(text);
      cm.operation(() => {
        decorations.lines.forEach((h) => { cm.removeLineClass(h, "background", "dl-changed"); cm.removeLineClass(h, "background", "dl-added"); });
        decorations.widgets.forEach((w) => w.clear());
        decorations = { lines: [], widgets: [] };
        if (!nodes.size) { $("#edit-legend").textContent = st.against ? "" : "Choose a config to compare with to see the differences."; return; }
        paths.forEach((info, n) => {
          if (!info) return;
          const node = nodes.get(info.path) || nodes.get(info.item);
          const itemNode = info.item ? nodes.get(info.item) : null;
          const cls = (node && node.s === "added") || (itemNode && itemNode.s === "added") ? "dl-added" : node && (node.s === "changed" || node.n > 0) ? "dl-changed" : null;
          if (cls) decorations.lines.push(cm.addLineClass(n, "background", cls));
        });
        // Deleted entries: below the last line of their parent's block
        const removed = [];
        const collect = (n) => { if (n.s === "removed") { removed.push(n); return; } (n.c || []).forEach(collect); };
        collect(st.tree);
        for (const r of removed) {
          const parent = r.p.replace(/(\.[^.[\]]+|\[[^\]]*\])$/, "");
          let at = -1, ind = 0;
          paths.forEach((info, n) => {
            if (!info) return;
            if (info.path === parent || info.item === parent) { at = Math.max(at, n); ind = info.ind + 2; }
            else if (parent && (info.path.startsWith(parent + ".") || info.path.startsWith(parent + "["))) at = Math.max(at, n);
          });
          if (at < 0) at = text.length - 1;
          const label = r.k.startsWith("[") ? `- ${r.k.replace(/^\[[^\]]*\]\s*/, "") || "(entry)"}` : `${r.k}:`;
          const value = r.t === "val" ? ` ${fmtPlain(r.o)}` : ` … (${r.n} value${r.n === 1 ? "" : "s"})`;
          const div = document.createElement("div");
          div.className = "dl-removed";
          div.textContent = `${label}${value}`;
          div.style.paddingLeft = `calc(4px + ${ind}ch)`;
          div.title = `Only in ${st.against}`;
          decorations.widgets.push(cm.addLineWidget(at, div));
        }
        $("#edit-legend").innerHTML = `Against <b>${esc(st.against)}</b>: <span class="dl-key dl-changed">changed (or below)</span> <span class="dl-key dl-added">inserted</span> <span class="dl-key dl-removed-key">deleted</span>`;
      });
    };
    // Folding: a key folds its block (list items at the key's own indent included), a list item folds its entry
    function yamlFold(c, start) {
      const line = c.getLine(start.line);
      if (!line.trim() || line.trim().startsWith("#")) return;
      const ind = line.search(/\S/), item = /^\s*- /.test(line);
      if (!item && !/:\s*(#.*)?$/.test(line)) return;
      let end = start.line;
      for (let i = start.line + 1; i < c.lineCount(); i++) {
        const l = c.getLine(i);
        if (!l.trim()) continue;
        const li = l.search(/\S/);
        if (li > ind || (!item && li === ind && /^\s*- /.test(l))) end = i;
        else break;
      }
      if (end === start.line) return;
      return { from: CodeMirror.Pos(start.line, line.length), to: CodeMirror.Pos(end, c.getLine(end).length) };
    }
    const foldEach = (mode) => cm && cm.operation(() => { for (let i = cm.lineCount() - 1; i >= 0; i--) cm.foldCode(CodeMirror.Pos(i, 0), null, mode); });
    $("#fold-all").onclick = () => foldEach("fold");
    $("#unfold-all").onclick = () => foldEach("unfold");
    $("#fold-changes").onclick = () => {
      if (!cm) return;
      const nodes = new Map();
      const walk = (n) => { nodes.set(n.p, n); (n.c || []).forEach(walk); };
      if (st.tree) walk(st.tree);
      const paths = linePaths(cm.getValue().split("\n"));
      cm.operation(() => {
        foldEach("unfold");
        for (let i = paths.length - 1; i >= 0; i--) {
          const info = paths[i];
          if (!info) continue;
          const node = nodes.get(info.path) || nodes.get(info.item);
          if (!node || !(node.n > 0 || node.s !== "same")) cm.foldCode(CodeMirror.Pos(i, 0), null, "fold");
        }
      });
    };
    dirtyCheck = () => st.text !== st.saved;
    const msg = (cls, html) => ($("#cfg-msg").innerHTML = html ? `<div class="msg ${cls}">${html}</div>` : "");

    // --- tree ---
    const fmtVal = (v) => {
      if (v === undefined) return "";
      if (v === null) return `<span class="faint">null</span>`;
      if (typeof v === "string") return esc(v === "" ? "''" : v);
      return esc(JSON.stringify(v));
    };
    const glyph = { changed: "~", added: "+", removed: "−" };
    const nodeHtml = (n, depth) => {
      if (st.onlyDiff && st.against && n.n === 0) return "";
      const doc = st.docs ? st.docs[n.p] : null;
      const key = `<span class="ck" ${doc ? `title="${esc(doc)}"` : ""}>${esc(n.k)}</span>${doc ? `<button class="ci" data-doc="${esc(n.p)}" aria-label="Description" title="${esc(doc)}">i</button>` : ""}`;
      const mark = n.s !== "same" ? `<span class="cm" title="${n.s}">${glyph[n.s]}</span>` : "";
      if (n.c && n.c.length) {
        // Open: every node with differences below it (at any depth); without a comparison the top level
        const dflt = st.against ? n.n > 0 : depth === 0;
        const open = st.toggled.has(n.p) ? st.toggled.get(n.p) : dflt;
        const count = n.n ? `<span class="cnt" title="${n.n} difference${n.n > 1 ? "s" : ""} below">${n.n}</span>` : "";
        return `<details class="cn s-${n.s} ${n.n ? "has" : ""}" data-p="${esc(n.p)}" ${open ? "open" : ""}><summary>${mark}${key}${count}${n.t === "seq" ? `<span class="faint small">[${n.c.length}]</span>` : ""}</summary>
          <div class="cc">${n.c.map((c) => nodeHtml(c, depth + 1)).join("")}</div></details>`;
      }
      let value;
      if (n.s === "changed") value = `<span class="cv new">${fmtVal(n.v)}</span><span class="cv old" title="${esc(st.against)}">${fmtVal(n.o)}</span>`;
      else if (n.s === "removed") value = `<span class="cv old">${fmtVal(n.o)}</span>`;
      else value = `<span class="cv">${n.t === "map" ? "{}" : n.t === "seq" ? "[]" : fmtVal(n.v)}</span>`;
      return `<div class="cn leaf s-${n.s}" data-p="${esc(n.p)}">${mark}${key}<span class="sep">:</span>${value}</div>`;
    };
    let treeSeq = 0;
    const renderTree = async () => {
      if (!document.body.contains(el) || !$("#tree")) return; // the tab was left (e.g. the descriptions arrived late)
      const seq = ++treeSeq;
      let r;
      try {
        r = await api("/config-tree", { method: "POST", json: { text: st.text, against: st.against || null } });
      } catch (err) { $("#tree").innerHTML = `<div class="msg err">${esc(err.message)}</div>`; return; }
      if (seq !== treeSeq || !$("#tree")) return;
      st.tree = r.tree;
      $("#tree-summary").innerHTML = st.against
        ? `<b class="num">${r.tree.n}</b> difference${r.tree.n === 1 ? "" : "s"} against <a href="#/exp/${ep(st.against)}/config">${esc(st.against)}</a>${st.text !== st.saved ? " (unsaved edits included)" : ""}`
        : "No comparison";
      $("#tree").innerHTML = r.tree.c.map((c) => nodeHtml(c, 0)).join("") || `<div class="empty">Empty config.</div>`;
    };
    $("#tree").addEventListener("toggle", (ev) => { const d = ev.target; if (d.dataset && d.dataset.p !== undefined) st.toggled.set(d.dataset.p, d.open); }, true);
    $("#tree").addEventListener("click", (ev) => {
      const b = ev.target.closest(".ci");
      if (!b) return;
      ev.preventDefault();
      const row = b.closest(".leaf") || b.closest("summary");
      const next = row.nextElementSibling;
      if (next && next.classList.contains("cdoc")) next.remove();
      else row.insertAdjacentHTML("afterend", `<div class="cdoc">${esc(st.docs[b.dataset.doc])}</div>`);
    });
    const setAll = (open) => { const walk = (n) => { if (n.c && n.c.length) { st.toggled.set(n.p, open); n.c.forEach(walk); } }; (st.tree?.c || []).forEach(walk); renderTree(); };
    $("#expand").onclick = () => setAll(true);
    $("#collapse").onclick = () => setAll(false);
    $("#only-diff").onchange = (ev) => { st.onlyDiff = ev.target.checked; renderTree(); };
    $("#cfg-against").onchange = (ev) => { st.against = ev.target.value; st.toggled.clear(); renderTree().then(decorate); };
    el.querySelectorAll("#cfg-view button").forEach((b) => (b.onclick = () => {
      st.view = b.dataset.v;
      el.querySelectorAll("#cfg-view button").forEach((x) => x.classList.toggle("on", x === b));
      $("#tree-view").hidden = st.view !== "tree";
      $("#edit-view").hidden = st.view !== "edit";
      if (st.view === "tree") renderTree();
      else renderTree().then(() => { ensureEditor(); decorate(); });
    }));
    await renderTree();
    // Parameter descriptions, derived from the experiment's code (slow the first time: imports the model)
    api(`/experiments/${ep(e.name)}/config-docs`).then((docs) => { st.docs = docs; if (st.view === "tree") renderTree(); }).catch(() => {});

    // --- editing ---
    const save = async () => {
      try {
        await api(`/experiments/${ep(e.name)}/config`, { method: "PUT", text: st.text });
        st.saved = st.text; setDirty(); msg("ok", "Saved."); return true;
      } catch (err) { msg("err", esc(err.message)); return false; }
    };
    if (!editable) return;
    api("/config-files").then((files) => { $("#cfg-files").innerHTML = files.map((f) => `<option value="file:${esc(f)}">${esc(f)}</option>`).join(""); }).catch(() => {});
    $("#cfg-load").onchange = async (ev) => {
      const v = ev.target.value;
      ev.target.value = "";
      if (!v) return;
      if (st.text !== st.saved && !confirm("Replace the unsaved edits?")) return;
      const [kind, source] = [v.slice(0, v.indexOf(":")), v.slice(v.indexOf(":") + 1)];
      msg("info", `Loading the config of ${esc(source)}…`);
      try {
        const q = kind === "exp" ? `source=${enc(source)}` : `file=${enc(source)}`;
        const r = await api(`/experiments/${ep(e.name)}/config-from?${q}`);
        setText(r.text); setDirty();
        msg("info", `Loaded from <b>${esc(source)}</b> (not saved yet): review the differences, refine, then Save.`);
        renderTree();
      } catch (err) { msg("err", esc(err.message)); }
    };
    $("#save").onclick = async () => { if (await save()) renderTree(); };
    $("#revert").onclick = () => { setText(st.saved); setDirty(); renderTree().then(decorate); };
    $("#validate").onclick = async () => {
      if (!(await save())) return;
      msg("info", "Validating with LightningCLI (--print_config)…");
      try {
        const r = await api(`/experiments/${ep(e.name)}/validate`, { method: "POST" });
        const job = await waitJob(r.job);
        job.status === "done" ? msg("ok", "The config is valid.") : msg("err", `Invalid config${copyBlock(job.log)}`);
      } catch (err) { msg("err", esc(err.message)); }
    };
    const ss = $("#save-start");
    if (ss) ss.onclick = async () => {
      if (!(await save())) return;
      msg("info", "Validating, then queueing…");
      try {
        const r = await api(`/experiments/${ep(e.name)}/start`, { method: "POST" });
        const job = await waitJob(r.job);
        if (job.status === "done") { toast(`${e.name} is queued`); dirtyCheck = null; location.hash = "#/"; }
        else msg("err", `Invalid config — not started${copyBlock(job.log)}`);
      } catch (err) { msg("err", esc(err.message)); }
    };
  }

  function diffHtml(text) {
    return text.split("\n").map((l) => {
      const cls = l.startsWith("+++") || l.startsWith("---") || l.startsWith("diff ") ? "file" : l.startsWith("+") ? "add" : l.startsWith("-") ? "del" : l.startsWith("@@") ? "hunk" : "";
      return cls ? `<span class="${cls}">${esc(l)}</span>` : esc(l);
    }).join("\n");
  }

  function showDiff(title, text) {
    const d = document.createElement("dialog");
    d.style.width = "min(1100px, 96vw)";
    d.innerHTML = `<div class="dlg-head"><b>${esc(title)}</b></div><div class="dlg-body"><pre class="diff">${diffHtml(text)}</pre></div><div class="dlg-foot"><button class="primary">Close</button></div>`;
    document.body.append(d);
    d.querySelector(".dlg-foot button").onclick = () => d.close();
    d.addEventListener("close", () => d.remove());
    d.showModal();
  }

  // Metrics
  /* What a metrics chart shows (by its title), for the (i) next to the title */
  const ERR = { ATE: "translation error: centre distance in the ground plane (m)", ASE: "scale error: 1 − IoU of the aligned boxes",
    AOE: "orientation error: yaw difference (rad)", AVE: "velocity error: L2 of the velocity difference (m/s)", AAE: "attribute error: 1 − attribute accuracy" };
  function chartHelp(title) {
    let m;
    if (title === "Metric/NDS") return "nuScenes detection score, the main metric (higher is better): ½·mAP + ½·mean over the five true-positive errors of (1 − min(1, error)). Train: on the training batches (augmented), val: on the validation set.";
    if (title === "Metric/mAP") return "Mean average precision over the 10 classes (higher is better). A detection matches an annotation by the distance of their centres in the ground plane (averaged over 0.5, 1, 2 and 4 m), not by IoU.";
    if ((m = title.match(/^Metric\/m(ATE|ASE|AOE|AVE|AAE)$/))) return `Mean ${ERR[m[1]]} over the classes, measured on the matched detections (lower is better; part of the NDS).`;
    if ((m = title.match(/^Metric\/(ATE|ASE|AOE|AVE|AAE)$/))) return `Per class: ${ERR[m[1]]} (lower is better), on the validation set.`;
    if (title === "Metric/AP") return "Average precision per class on the validation set (higher is better; centre-distance matching as in mAP).";
    if (title === "Loss/sum") return "The weighted sum of all loss terms that is optimized (lower is better). Train: smoothed over the steps; val: the mean over the validation set. A val loss rising while train falls means overfitting.";
    if ((m = title.match(/^Loss\/(.+)$/))) return ({
      class: "Classification loss of the class scores.", vfl: "Varifocal loss: the class score trained towards the IoU of the box (quality-aware score).",
      attribute: "Attribute classification loss (moving, parked, with rider, …).", center_radial: "Box centre error along the ray (distance from the sensor).",
      center_polar: "Box centre error in the polar (vertical) angle.", center_azimuthal: "Box centre error in the azimuth (horizontal) angle.",
      wlh: "Box size error (width, length, height).", orientation: "Yaw error of the box.", velocity: "Velocity error (m/s).",
    }[m[1]] || "A loss term (lower is better)") + " Train and validation are overlaid.";
    if (title === "Learning rate") return "The learning rate per optimizer parameter group, as the scheduler sets it.";
    if (title === "TargetAssignments/Positives per level (share)") return "Of all positive anchors assigned so far, the share on each feature-pyramid level (level 0 is the finest).";
    if ((m = title.match(/^TargetAssignments\/(.+)$/))) return ({
      "Dynamic k": "Mean number of anchors assigned to a target (dynamic k of the optimal transport assignment).",
      "IoU of Positives": "Mean IoU between the boxes predicted at the positive anchors and their targets.",
      "Positives per Target": "Mean number of positive anchors per target.",
      "Missed Targets": "Targets that received no positive anchor.",
      "Number of Outflows": "Outflows counted by the optimal transport assignment (see its implementation).",
    }[m[1]] || "A statistic of the target assignment.");
    if (title === "Sampling/Targets per class (share)") return "The class mix of the targets in the training batches, stacked to 100 %.";
    if (title === "Sampling/targets_per_frame") return "Mean number of annotated targets per training frame.";
    return "";
  }

  function groupTags(tags) {
    const names = tags.map((t) => t.name);
    const set = new Set(names);
    const charts = new Map(); // key -> {title, tags: [{tag, split}]}
    const add = (key, title, kind, tag, split) => {
      if (!charts.has(key)) charts.set(key, { key, title, kind, tags: [] });
      charts.get(key).tags.push({ tag, split });
    };
    for (const n of names) {
      if (n === "epoch") continue;
      let m;
      if (n.startsWith("lr-")) {
        // LearningRateMonitor: lr-<optimizer>[/pg<i>] (the optimizers differ between runs)
        add("lr", "Learning rate", "line", n, n.slice(3));
      } else if ((m = n.match(/^TargetAssignments\/Level (\d+)$/))) {
        // Cumulative positives per featuremap level: their share, all levels in one chart
        add("TargetAssignments/Level", "TargetAssignments/Positives per level (share)", "levels", n, `level ${m[1]}`);
      } else if ((m = n.match(/^(.*)\/class_share\/([^/]+)$/))) {
        // Share of the targets per class: stacked to 100 %
        add(`${m[1]}/class_share`, `${m[1]}/Targets per class (share)`, "stack", n, m[2]);
      } else if ((m = n.match(/^(.*)\/(train|val)$/))) {
        add(m[1], m[1], "line", n, m[2]);
      } else if ((m = n.match(/^(.*)_(step|epoch)$/)) && set.has(`${m[1]}_${m[2] === "step" ? "epoch" : "step"}`)) {
        // Lightning's on_step/on_epoch pair of the same value
        add(m[1], m[1], "line", n, m[2]);
      } else {
        add(n, n, "line", n, null);
      }
    }
    for (const c of charts.values()) if (c.kind === "levels") c.tags.sort((a, b) => parseInt(a.split.slice(6)) - parseInt(b.split.slice(6)));
    const key = [];
    // The charts of the key metrics first, in the order of the manifest
    for (const d of summaryDefs()) for (const c of charts.values()) if (!key.includes(c) && c.tags.some((t) => t.tag === d.tag)) key.push(c);
    if (charts.has("lr")) key.push(charts.get("lr"));
    const used = new Set(key.map((c) => c.key));
    const groups = new Map();
    const perClass = /^Metric\/(AP|ATE|ASE|AOE|AVE|AAE)\/[^/]+$/;
    for (const c of charts.values()) {
      if (used.has(c.key) || perClass.test(c.key)) continue;
      const g = c.key.includes("/") ? c.key.split("/")[0] : "Other";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(c);
    }
    const classes = [...new Set(names.filter((n) => perClass.test(n)).map((n) => n.split("/")[2]))].sort();
    return { key, groups, classes, has: (t) => set.has(t) };
  }

  /* The share of the positives per featuremap level from the cumulative counters (a counter restarts at 0 when a
     run is resumed): per logged interval, the increment of each level over the sum of the increments */
  function levelShares(c, d, x) {
    const levels = c.tags.map(({ tag, split }) => ({ split, pts: d.series[tag] || [] }));
    const steps = [...new Set(levels.flatMap((l) => l.pts.map((p) => p[0])))].sort((a, b) => a - b);
    const incr = levels.map((l) => {
      const out = new Map();
      let prev = null;
      for (const [step, , v] of l.pts) {
        if (v === null || !isFinite(v)) continue;
        out.set(step, prev !== null && v >= prev ? v - prev : v);
        prev = v;
      }
      return out;
    });
    const total = steps.map((s) => incr.reduce((a, m) => a + (m.get(s) || 0), 0));
    return levels.map((l, k) => ({
      split: l.split,
      points: steps.map((s, i) => [x(s), total[i] > 0 && incr[k].has(s) ? incr[k].get(s) / total[i] : null]).filter((p, i) => i > 0 || total.length === 1),
    }));
  }

  /* Per-class shares stacked to 100 %: the 7 classes with the largest mean share get a color each, the rest is
     folded into "other" (itemized in the tooltip) */
  function stackSeries(c, d, x) {
    const classes = c.tags.map(({ tag, split }) => ({ label: split.replace(/_/g, " "), pts: d.series[tag] || [] })).filter((k) => k.pts.length);
    if (!classes.length) return [];
    const steps = [...new Set(classes.flatMap((k) => k.pts.map((p) => p[0])))].sort((a, b) => a - b);
    const aligned = classes.map((k) => {
      const m = new Map(k.pts.map((p) => [p[0], p[2]]));
      return { label: k.label, points: steps.map((s) => [x(s), m.get(s) ?? null]) };
    });
    const mean = (k) => { const v = k.points.map((p) => p[1]).filter((v) => v !== null); return v.reduce((a, b) => a + b, 0) / (v.length || 1); };
    aligned.sort((a, b) => mean(b) - mean(a));
    const head = aligned.length > 8 ? aligned.slice(0, 7) : aligned;
    const series = head.map((k, i) => ({ label: k.label, color: color(i), points: k.points }));
    if (aligned.length > 8) {
      const rest = aligned.slice(7);
      series.push({
        label: "other", color: getComputedStyle(document.documentElement).getPropertyValue("--ink-3").trim(), members: rest,
        points: steps.map((s, i) => [x(s), rest.reduce((a, k) => a + (k.points[i][1] || 0), 0)]),
      });
    }
    return series;
  }

  const PAIR_SPLITS = ["train", "val", "step", "epoch", null];

  /* Draw the charts (from groupTags) of the runs `names` into container, the first run is the primary one; charts are
     added to `instances` (destroyed by the caller). st: {x: epoch|step, smooth, robust, log?: {chart key: true},
     setLog?: (chart key, on) => … (keeps the log scale of a chart for other run sets and x axes)} */
  async function fillCharts(container, charts, names, st, instances) {
    const tagList = [...new Set(charts.flatMap((c) => c.tags.map((t) => t.tag)))];
    const data = await api(`/compare?names=${names.map(enc).join(",")}&tags=${tagList.map(enc).join(",")}`);
    // A refresh updates the existing charts in place (same title): no flashing, the page keeps its height and scroll
    //   position; charts that are gone are removed at the end
    const oldCards = new Map([...container.querySelectorAll(".chart-card")].map((card) => [card.dataset.title, card]));
    const made = [];
    // Zoom and log scale of a chart are kept per page, run set and x axis (the charts are re-created on refresh)
    const key = (k) => `${location.hash.split("?")[0]}|${names.join(",")}|${st.x}|${k}`;
    const xOf = (d) => (s) => (st.x === "epoch" && d.steps_per_epoch ? s / d.steps_per_epoch : s);
    // Cards are moved only if they are out of order: moving a node (e.g. under the pointer or with focus) can make the
    //   browser lose its scroll anchor and jump
    let pos = 0;
    const place = (card) => {
      const at = container.children[pos++] || null;
      if (at !== card) container.insertBefore(card, at);
      return card;
    };
    const newCard = (title) => {
      const old = oldCards.get(title);
      if (old) {
        oldCards.delete(title);
        return place(old);
      }
      const card = document.createElement("div");
      card.className = "card chart-card";
      card.dataset.title = title;
      const help = chartHelp(title);
      card.innerHTML = `<div class="chart-title">${esc(title)}${help ? ` <button class="ci chart-info" data-help="${esc(help)}" title="${esc(help)}" aria-label="What this shows">i</button>` : ""}</div><div></div>`;
      return place(card);
    };
    const logOf = (k) => (st.log ? { logY: !!st.log[k], onLog: (on) => st.setLog(k, on) } : {});
    const chartIn = (card, opts) => {
      if (card._chart) card._chart.set(opts);
      else {
        card._chart = new Charts.LineChart(card.querySelector(".chart-title").nextElementSibling, opts);
        instances.push(card._chart);
      }
      made.push(card._chart);
      return card._chart;
    };
    const pct = (v) => (v === null || v === undefined || !isFinite(v) ? "–" : `${+(100 * v).toFixed(1)} %`);
    for (const c of charts) {
      if (c.kind === "stack") {
        // One stacked chart per run (stacks of several runs cannot overlay)
        names.forEach((n) => {
          const d = data[n];
          if (!d) return;
          const series = stackSeries(c, d, xOf(d));
          if (!series.length) return;
          const card = newCard(names.length > 1 ? `${c.title} · ${n}` : c.title);
          chartIn(card, { series, stacked: true, yRange: [0, 1], yFormat: pct, xLabel: st.x === "epoch" ? "epoch" : "step", stateKey: key(`${c.key}|${n}`), sync: key(`zoom|${st.x}`) });
        });
        continue;
      }
      if (c.kind === "levels") {
        const shares = names.map((n) => (data[n] ? levelShares(c, data[n], xOf(data[n])) : []));
        const opts = { yFormat: pct, xLabel: st.x === "epoch" ? "epoch" : "step", robust: false, sync: key(`zoom|${st.x}`) };
        const show = (card, series) => {
          chartIn(card, { ...opts, ...logOf(`${c.key}|${card.dataset.title}`), series, stateKey: key(`${c.key}|${card.dataset.title}`) });
        };
        if (names.length === 1) {
          // All levels of this run in one chart
          show(newCard(c.title), shares[0].map(({ split, points }, k) => ({
            label: split, color: color(k), points: Charts.smooth(points, st.smooth), noMarkers: true,
          })));
        } else {
          // Compared runs: a chart per level, the runs in their colors as in the other charts
          c.tags.forEach(({ split }, k) => {
            const series = [];
            names.forEach((n, ni) => {
              const level = shares[ni].find((l) => l.split === split);
              if (level) series.push({ label: n, tip: `${n} · ${split}`, color: color(ni), points: Charts.smooth(level.points, st.smooth), noMarkers: true });
            });
            if (series.length) show(newCard(`${c.title.replace(" (share)", "")}: ${split} (share)`), series);
          });
        }
        continue;
      }
      const card = newCard(c.title);
      const series = [];
      names.forEach((n, ni) => {
        const d = data[n];
        if (!d) return;
        const spe = d.steps_per_epoch;
        for (const { tag, split } of c.tags) {
          const raw = d.series[tag];
          if (!raw || !raw.length) continue;
          let pts = raw.map(([s, , v]) => [st.x === "epoch" && spe ? s / spe : s, v]);
          // train / step: the noisy per-step curve; val / epoch: the evaluation or epoch aggregate
          const thin = split === "train" || split === "step";
          if (thin) pts = Charts.smooth(pts, st.smooth);
          const single = names.length === 1;
          series.push({
            label: single ? (split || tag) : n,
            tip: single ? (split || tag) : `${n}${split ? " · " + split : ""}`,
            color: single ? color(PAIR_SPLITS.includes(split) ? (thin ? 1 : 0) : c.tags.findIndex((t) => t.tag === tag)) : color(ni),
            dash: !single && thin,
            width: thin ? 1.5 : 2,
            alpha: thin && !single ? 0.75 : 1,
            noMarkers: thin,
            points: pts,
          });
        }
      });
      const pair = names.length < 2 ? "" : c.tags.some((t) => t.split === "step") ? "epoch solid · step dashed" : c.tags.some((t) => t.split === "train") ? "val solid · train dashed" : "";
      card.querySelector(".chart-title .sub")?.remove();
      if (pair) card.querySelector(".chart-title").insertAdjacentHTML("beforeend", `<span class="sub">${pair}</span>`);
      chartIn(card, { series, xLabel: st.x === "epoch" ? "epoch" : "step", robust: st.robust, ...logOf(c.key), stateKey: key(c.key), sync: key(`zoom|${st.x}`) });
    }
    for (const card of oldCards.values()) {
      const i = instances.indexOf(card._chart);
      if (i >= 0) instances.splice(i, 1);
      card._chart?.destroy();
      card.remove();
    }
    return made;
  }

  /* View settings of an experiment's tabs, kept by the server per experiment (GET/PUT …/view) so that they survive a
     reload and are the same on every device: the compared runs (shared by the Metrics and Images tabs), the x axis,
     smoothing, "Ignore outliers", the log axes and open groups of the Metrics tab, the point cloud display. The object
     is sent whole (the last write wins) and keys this version does not know are kept. Without the server the compared
     runs are kept for the browser session, as before. */
  const views = new Map(); // name -> settings object
  const viewSaves = new Map(); // name -> timer of a change not sent yet
  async function loadView(name) {
    // A change not sent yet is newer than what the server has
    if (viewSaves.has(name) && views.has(name)) return views.get(name);
    let v = null;
    try { v = await api(`/experiments/${ep(name)}/view`); } catch (err) { /* the server's view is unavailable */ }
    if (!v || typeof v !== "object" || Array.isArray(v)) v = views.get(name) || {};
    if (!Array.isArray(v.compare)) {
      try { const c = JSON.parse(sessionStorage.getItem(`expmgr-compare:${name}`) || "null"); if (Array.isArray(c)) v.compare = c; } catch (err) { /* no storage */ }
    }
    views.set(name, v);
    return v;
  }
  const viewOf = (name) => { if (!views.has(name)) views.set(name, {}); return views.get(name); };
  function sendView(name) {
    clearTimeout(viewSaves.get(name));
    viewSaves.delete(name);
    return fetch(`/api/experiments/${ep(name)}/view`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(viewOf(name)), keepalive: true })
      .catch(() => { /* kept in this page (and the compared runs for the session) */ });
  }
  /* Change settings of `name` (an object of keys, merged) and send them after a pause */
  function setView(name, changes) {
    const v = Object.assign(viewOf(name), changes);
    if (changes.compare) {
      try { sessionStorage.setItem(`expmgr-compare:${name}`, JSON.stringify(v.compare)); } catch (err) { /* no storage */ }
    }
    clearTimeout(viewSaves.get(name));
    viewSaves.set(name, setTimeout(() => sendView(name), 500));
  }
  // Leaving the page (reload, closing the tab) sends what is still waiting
  addEventListener("pagehide", () => [...viewSaves.keys()].forEach(sendView));

  const COMPARE_MAX = 7;
  const comparedWith = (name) => (Array.isArray(viewOf(name).compare) ? viewOf(name).compare : []);

  /* "Compare with…": the runs with metrics, per group (the experiment's own group first, then by their latest run),
     collapsible: only the experiment's group is open at first, a folded group says how many of its runs are selected,
     the filter opens every group with a match. On a phone the list is a sheet over the page; on a desktop a panel under
     the button, kept inside the window. At most COMPARE_MAX runs. */
  function compareControlsHtml(all, baseline, selected, group) {
    const base = baseline && all.some((x) => x.name === baseline) ? baseline : null;
    const groups = new Map(group && all.some((x) => x.group === group) ? [[group, []]] : []);
    for (const x of all) { if (!groups.has(x.group)) groups.set(x.group, []); groups.get(x.group).push(x); }
    const hint = (x) => { const d = summaryDefs()[0], v = d && x.summary?.[d.key]; return v ? `${esc(summaryLabel(d))} ${num(v.last, d.digits)}` : ""; };
    return `${base ? `<label class="check small"><input type="checkbox" id="cmp-base" ${selected.includes(base) ? "checked" : ""}> ★ baseline ${esc(shortOf(base))}</label>` : ""}
        <details class="cmp-pick"><summary class="btn">Compare with… <span id="cmp-n" class="faint">${selected.length ? `(${selected.length})` : ""}</span></summary>
          <div class="card cmp-panel" role="dialog" aria-label="Runs to compare with">
            <div class="cmp-head"><input id="cmp-filter" type="search" placeholder="Filter…" autocapitalize="off" autocomplete="off" spellcheck="false">
              <span class="small faint nowrap" id="cmp-limit"></span><button type="button" class="icon" id="cmp-done">Done</button></div>
            <div class="multi grouped" id="cmp-list">${[...groups.entries()].map(([g, xs]) => `<details data-group="${esc(g)}" ${g === group ? "open" : ""}>
              <summary><b>${esc(g)}</b> <span class="faint small" data-count></span></summary>
              ${xs.map((x) => `<label class="check" data-name="${esc(x.name)}"><input type="checkbox" value="${esc(x.name)}" ${selected.includes(x.name) ? "checked" : ""}><span class="cmp-run">${esc(shortOf(x.name))}</span> <span class="faint small nowrap">${hint(x)}</span></label>`).join("")}</details>`).join("")}</div></div></details>`;
  }
  function bindCompareControls(root, name, baseline, onChange) {
    const pick = root.querySelector(".cmp-pick"), panel = pick.querySelector(".cmp-panel"), filter = pick.querySelector("#cmp-filter");
    const boxes = () => [...pick.querySelectorAll("#cmp-list input")];
    const folds = [...pick.querySelectorAll("#cmp-list details")];
    const userOpen = new Set(folds.filter((d) => d.open).map((d) => d.dataset.group)); // the folding without a filter
    const counts = () => {
      const sel = comparedWith(name), full = sel.length >= COMPARE_MAX;
      folds.forEach((d) => {
        const n = [...d.querySelectorAll("input")].filter((x) => x.checked).length;
        d.querySelector("[data-count]").textContent = `${d.querySelectorAll("label").length}${n ? ` · ${n} selected` : ""}`;
      });
      boxes().forEach((x) => (x.disabled = full && !x.checked));
      pick.querySelector("#cmp-limit").textContent = full ? `${COMPARE_MAX} at most` : `${sel.length} / ${COMPARE_MAX}`;
      pick.querySelector("#cmp-n").textContent = sel.length ? `(${sel.length})` : "";
      place(); // the button's width changed with the count
    };
    // Desktop: under the button, right-aligned, moved left or right as far as needed to stay inside the window (on a
    //   phone the stylesheet makes it a sheet at the bottom of the screen)
    const place = () => {
      panel.style.left = "";
      if (!pick.open || matchMedia("(max-width: 600px)").matches) return;
      const r = pick.getBoundingClientRect(), w = panel.offsetWidth, vw = document.documentElement.clientWidth;
      const left = Math.max(8, Math.min(r.right - w, vw - w - 8));
      panel.style.left = `${left - r.left}px`;
    };
    pick.addEventListener("toggle", () => {
      place();
      if (pick.open && !matchMedia("(pointer: coarse)").matches) filter.focus({ preventScroll: true });
    });
    addEventListener("resize", place);
    onCleanup(() => removeEventListener("resize", place));
    pick.querySelector("#cmp-done").onclick = () => { pick.open = false; };
    const onKey = (ev) => { if (ev.key === "Escape" && pick.open) pick.open = false; };
    pick.addEventListener("keydown", onKey);
    folds.forEach((d) => d.addEventListener("toggle", () => {
      if (filter.value) return;
      d.open ? userOpen.add(d.dataset.group) : userOpen.delete(d.dataset.group);
    }));
    // Filter: the matching runs, their groups opened; cleared, the groups fold back as they were
    filter.oninput = () => {
      const f = filter.value.toLowerCase();
      folds.forEach((d) => {
        let any = false;
        d.querySelectorAll("label").forEach((l) => { l.hidden = !!f && !l.dataset.name.toLowerCase().includes(f); any ||= !l.hidden; });
        d.hidden = !any;
        d.open = f ? true : userOpen.has(d.dataset.group);
      });
    };
    const sync = () => {
      // In the order of selection: runs selected earlier keep their colour/position
      const checked = boxes().filter((x) => x.checked).map((x) => x.value);
      const prev = comparedWith(name).filter((n) => checked.includes(n));
      const sel = [...prev, ...checked.filter((n) => !prev.includes(n))].slice(0, COMPARE_MAX);
      boxes().forEach((x) => (x.checked = sel.includes(x.value)));
      setView(name, { compare: sel });
      counts();
      const cb = root.querySelector("#cmp-base");
      if (cb) cb.checked = sel.includes(baseline);
      onChange(sel);
    };
    boxes().forEach((cb) => (cb.onchange = sync));
    const cbBase = root.querySelector("#cmp-base");
    if (cbBase) cbBase.onchange = () => {
      const box = boxes().find((x) => x.value === baseline);
      if (!box) return;
      if (cbBase.checked && !box.checked && comparedWith(name).length >= COMPARE_MAX) { cbBase.checked = false; toast(`At most ${COMPARE_MAX} runs`); return; }
      box.checked = cbBase.checked; sync();
    };
    counts();
  }

  async function metricsTab(el, e) {
    let tags;
    try { tags = await api(`/experiments/${ep(e.name)}/tags`); } catch (err) { el.innerHTML = `<div class="empty">No metrics yet.</div>`; return; }
    if (!tags.length) { el.innerHTML = `<div class="empty">No metrics yet.</div>`; return; }
    // The train / val sibling of each tag: a run without a validation yet still shows the validation of the runs it
    //   is compared with (their series are fetched by tag; a run without the tag has no points)
    const own = new Set(tags.map((t) => t.name));
    const siblings = tags.flatMap((t) => { const m = t.name.match(/^(.*)\/(train|val)$/); return m ? [`${m[1]}/${m[2] === "train" ? "val" : "train"}`] : []; });
    const g = groupTags([...tags, ...[...new Set(siblings)].filter((n) => !own.has(n)).map((name) => ({ name }))]);
    const [allList, groups, vs] = await Promise.all([api("/experiments"), api("/groups"), loadView(e.name)]);
    const all = allList.filter((x) => x.name !== e.name && x.metrics_db);
    const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
    const smooth = typeof vs.smooth === "number" && vs.smooth >= 0 && vs.smooth <= 0.95 ? vs.smooth : 0.6;
    const log = vs.log && typeof vs.log === "object" ? { ...vs.log } : {};
    const st = {
      x: vs.x === "step" ? "step" : "epoch", smooth, compare: comparedWith(e.name).filter((n) => all.some((x) => x.name === n)), robust: vs.robust !== false,
      // The log scale of a chart (by its key), for every run set and x axis
      log, setLog: (k, on) => { on ? (log[k] = true) : delete log[k]; setView(e.name, { log: { ...log } }); },
    };
    const open = new Set(Array.isArray(vs.open) ? vs.open : []);
    el.innerHTML = `
      <div class="row section">
        <div class="seg" id="xaxis"><button data-x="epoch" class="${st.x === "epoch" ? "on" : ""}">Epochs</button><button data-x="step" class="${st.x === "step" ? "on" : ""}">Steps</button></div>
        <label class="check small">Smoothing (train) <input type="range" id="smooth" min="0" max="0.95" step="0.05" value="${st.smooth}" style="width:110px"></label>
        <label class="check small"><input type="checkbox" id="robust" ${st.robust ? "checked" : ""}> Ignore outliers</label>
        <span class="grow"></span>
        ${compareControlsHtml(all, baseline !== e.name ? baseline : null, st.compare, e.group)}
      </div>
      <div class="charts" id="key"></div>
      ${g.classes.length ? `<details class="group" id="perclass" ${open.has("Per class") ? "open" : ""}><summary>Per class <span class="faint">(last validation)</span></summary><div class="card" style="padding:0" id="perclass-body"></div></details>` : ""}
      ${[...g.groups.entries()].map(([name, charts]) => `<details class="group" data-group="${esc(name)}" ${open.has(name) ? "open" : ""}><summary>${esc(name)} <span class="faint">(${charts.length})</span></summary><div class="charts"></div></details>`).join("")}`;
    const instances = [];
    onCleanup(() => instances.forEach((c) => c.destroy()));
    const loaded = new Map(); // container -> charts

    async function fill(container, charts) {
      // Marked first: a group opened again while its charts load is not filled twice
      loaded.set(container, { charts, made: [] });
      const made = await fillCharts(container, charts, [e.name, ...st.compare], st, instances);
      loaded.set(container, { charts, made });
    }

    async function perClass() {
      const body = $("#perclass-body");
      if (!body) return;
      const metrics = ["AP", "ATE", "ASE", "AOE", "AVE", "AAE"];
      const tagsWanted = g.classes.flatMap((c) => metrics.map((m) => `Metric/${m}/${c}`)).filter(g.has);
      const data = await api(`/experiments/${ep(e.name)}/scalars?tags=${tagsWanted.map(enc).join(",")}&max_points=0`);
      const last = (t) => { const s = data[t]; return s && s.length ? s[s.length - 1][2] : null; };
      body.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Class</th>${metrics.map((m) => `<th class="n">${m}</th>`).join("")}</tr></thead><tbody>
        ${g.classes.map((c) => `<tr><td>${esc(c)}</td>${metrics.map((m) => `<td class="n">${num(last(`Metric/${m}/${c}`), 3)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    }

    const keyEl = $("#key");
    await fill(keyEl, g.key);
    // The open groups are kept (by name) with the view settings
    const keepOpen = (key, isOpen) => {
      if (isOpen === open.has(key)) return;
      isOpen ? open.add(key) : open.delete(key);
      setView(e.name, { open: [...open] });
    };
    const fillGroup = (det) => { if (det.open && !loaded.has(det.lastElementChild)) fill(det.lastElementChild, g.groups.get(det.dataset.group)); };
    el.querySelectorAll("details.group[data-group]").forEach((det) => {
      det.addEventListener("toggle", () => { keepOpen(det.dataset.group, det.open); fillGroup(det); });
      fillGroup(det);
    });
    const pc = $("#perclass");
    if (pc) {
      pc.addEventListener("toggle", () => { keepOpen("Per class", pc.open); if (pc.open) perClass(); });
      if (pc.open) perClass();
    }

    const refill = async () => {
      const containers = [...loaded.keys()];
      loaded.clear();
      for (const c of containers) {
        const charts = c === keyEl ? g.key : g.groups.get(c.parentElement.dataset.group);
        await fill(c, charts);
      }
    };
    el.querySelectorAll("#xaxis button").forEach((b) => (b.onclick = () => {
      st.x = b.dataset.x; el.querySelectorAll("#xaxis button").forEach((x) => x.classList.toggle("on", x === b));
      setView(e.name, { x: st.x }); refill();
    }));
    let t = null;
    $("#smooth").oninput = (ev) => { st.smooth = +ev.target.value; setView(e.name, { smooth: st.smooth }); clearTimeout(t); t = setTimeout(refill, 150); };
    $("#robust").onchange = (ev) => { st.robust = ev.target.checked; setView(e.name, { robust: st.robust }); refill(); };
    bindCompareControls(el, e.name, baseline, (names) => { st.compare = names; refill(); });
    if (e.alive) every(30000, refill);
  }

  // Point clouds
  const frameCache = new Map();
  async function loadFrame(name, id) {
    const key = name + "/" + id;
    if (frameCache.has(key)) { const v = frameCache.get(key); frameCache.delete(key); frameCache.set(key, v); return v; }
    const [res, boxes] = await Promise.all([
      api(`/experiments/${ep(name)}/pointclouds/${id}/points`, { raw: true }),
      api(`/experiments/${ep(name)}/pointclouds/${id}/boxes`),
    ]);
    const frame = { points: await res.arrayBuffer(), boxes: boxes.boxes || {}, meta: boxes.meta || {}, n: boxes.n_points };
    frameCache.set(key, frame);
    while (frameCache.size > 8) frameCache.delete(frameCache.keys().next().value);
    return frame;
  }

  async function pointcloudsTab(el, e) {
    const list = await api(`/experiments/${ep(e.name)}/pointclouds`);
    const byTag = new Map();
    for (const f of list) { if (!byTag.has(f.tag)) byTag.set(f.tag, []); byTag.get(f.tag).push(f); }
    const tags = [...byTag.keys()].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const [ckpts, info, vs] = await Promise.all([
      api(`/experiments/${ep(e.name)}/checkpoints`).catch(() => []),
      api(`/experiments/${ep(e.name)}/render-info`).catch(() => ({ code: null, worktrees: [] })),
      loadView(e.name),
    ]);
    // The display settings (view settings "pc"; the viewer's defaults for what is missing or invalid)
    const PC = { mode: 1, size: 2, gt: true, det: true, velocity: true, minScore: 0.3 };
    const pcSaved = vs.pc && typeof vs.pc === "object" ? vs.pc : {};
    const pc = Object.fromEntries(Object.entries(PC).map(([k, d]) => [k, typeof pcSaved[k] === typeof d ? pcSaved[k] : d]));
    const keepPc = (changes) => setView(e.name, { pc: { ...pcSaved, ...Object.assign(pc, changes) } });
    ckpts.sort((a, b) => (b.modified || 0) - (a.modified || 0)); // newest first
    const canRender = ckpts.length > 0;
    const rel = (p) => String(p).replace(/^.*\/training_logs\//, "training_logs/");
    // Imported runs: the worktree the run's code is in (guessed from the queue scripts; selectable)
    const codeSel = e.kind === "managed" ? "" : `<label class="field" style="margin-top:6px">Code <select id="r-code">
        ${info.code ? "" : `<option value="">unknown, choose the worktree</option>`}
        ${info.worktrees.map((w) => `<option value="${esc(w)}" ${w === info.code ? "selected" : ""}>${esc(rel(w))}</option>`).join("")}</select></label>`;
    el.innerHTML = `
      <div class="viewer-wrap">
        <div class="viewer" id="viewer"><div class="overlay" id="ov"></div>
          <div class="hud"><button title="Perspective view (drag to orbit)" class="icon" id="v-3d">3D</button><button title="Bird's-eye view from above" class="icon" id="v-bev">BEV</button></div>
          ${list.length ? "" : `<div class="loading">No point clouds logged yet. Validation samples are logged at every validation, training frames every n steps (Overview → logging options); or render one from a checkpoint.</div>`}</div>
        <div class="side">
          <div class="card"><h3>Frame</h3>
            <select id="pc-tag" style="width:100%">${tags.map((t) => `<option>${esc(t)}</option>`).join("")}</select>
            <div style="margin-top:8px"><input type="range" id="pc-step" min="0" max="0" value="0"></div>
            <div class="small muted num" id="pc-step-label"></div>
            <div class="small faint" id="pc-info" style="margin-top:6px"></div>
            ${list.length ? `<div class="row" style="margin-top:8px"><button class="icon" id="pc-del" title="Delete this frame">Delete frame</button><button class="icon" id="pc-del-tag" title="Delete every frame of this tag">Delete all of this tag</button></div>` : ""}</div>
          <div class="card"><h3>Display</h3>
            <label class="field">Color by <select id="pc-mode">${[[1, "Intensity"], [0, "Height"], [2, "Range"], [3, "Gray"]].map(([v, l]) => `<option value="${v}" ${pc.mode === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>
            <label class="field" style="margin-top:6px">Point size <input type="range" id="pc-size" min="1" max="6" step="0.5" value="${pc.size}"></label>
            <div class="row" style="margin-top:6px"><label class="check"><input type="checkbox" id="pc-gt" ${pc.gt ? "checked" : ""}><span class="swatch" style="background:#2fd65a"></span>Targets</label>
              <label class="check"><input type="checkbox" id="pc-det" ${pc.det ? "checked" : ""}><span class="swatch" style="background:#ff8a3d"></span>Detections</label>
              <label class="check" title="An arrow per box from its centre to where it is in 1 s (from 0.2 m/s; frames logged before the velocities were stored have none)"><input type="checkbox" id="pc-vel" ${pc.velocity ? "checked" : ""}>Velocity</label></div>
            <label class="field" style="margin-top:6px">Min. score <span class="num" id="pc-score-v">${pc.minScore.toFixed(2)}</span><input type="range" id="pc-score" min="0" max="1" step="0.05" value="${pc.minScore}"></label>
            <div id="pc-classes" class="row small" style="margin-top:6px"></div>
            <div class="small faint" id="pc-counts" style="margin-top:6px"></div></div>
          ${canRender ? `<div class="card"><h3>Render from checkpoint</h3>
            <label class="field">Checkpoint <select id="r-ckpt">${ckpts.map((c) => `<option value="${esc(c.path)}">${esc(c.path)}</option>`).join("")}</select></label>
            ${codeSel}
            <div class="row" style="margin-top:6px"><label class="field grow">Samples <input id="r-idx" value="" placeholder="empty: a random sample" autocapitalize="off" autocomplete="off" spellcheck="false" title="Dataset indices, nuScenes sample tokens or 'random', separated by spaces (empty: one random sample)"></label>
              <label class="field">Split <select id="r-split"><option>val</option><option>train</option></select></label></div>
            <div class="small faint" style="margin-top:4px">Indices, sample tokens or <span class="mono">random</span>, separated by spaces</div>
            <div class="row" style="margin-top:8px"><button title="Run the checkpoint on these samples (CPU) and add the frames here" id="r-go">Render (CPU)</button><span class="small faint" id="r-msg"></span></div></div>` : ""}
        </div></div>
      <div id="pc-cams" hidden></div>`;
    if (!list.length && !canRender) return;
    let viewer;
    try { viewer = new PointViewer($("#viewer")); } catch (err) { $("#viewer").innerHTML = `<div class="loading">${esc(err.message)}</div>`; return; }
    onCleanup(() => viewer.destroy());
    viewer.update({ ...pc });
    // The camera images of the frame (if its sample's images are on disk) follow the viewer's box settings
    const cams = new CameraViews($("#pc-cams"));
    onCleanup(() => cams.destroy());
    const viewerUpdate = viewer.update.bind(viewer);
    viewer.update = (settings) => { viewerUpdate(settings); cams.update({ ...viewer.settings }); };
    $("#v-3d").onclick = () => viewer.setView("3d");
    $("#v-bev").onclick = () => viewer.setView("bev");
    const ov = $("#ov");
    let classesShown = null, frame = null;
    const counts = () => { const c = viewer.counts(); $("#pc-counts").textContent = `${c.gt} targets · ${c.det} detections shown`; };
    const show = async () => {
      const tag = $("#pc-tag").value;
      const frames = byTag.get(tag) || [];
      if (!frames.length) return;
      const slider = $("#pc-step");
      slider.max = frames.length - 1;
      const f = frames[Math.min(+slider.value, frames.length - 1)];
      $("#pc-step-label").textContent = `step ${f.step}${f.epoch !== null ? " · epoch " + (f.epoch + 1) : ""} · ${frames.indexOf(f) + 1}/${frames.length}`;
      ov.textContent = "loading…";
      frame = await loadFrame(e.name, f.id);
      viewer.setFrame(frame);
      cams.set({ cameras: frame.meta.cameras || [], boxes: frame.boxes, points: frame.points }, { ...viewer.settings });
      const classes = frame.meta.classes || [];
      if (!classesShown) classesShown = new Set(classes.map((_, i) => i));
      $("#pc-classes").innerHTML = classes.map((c, i) => `<label class="check"><input type="checkbox" data-c="${i}" ${classesShown.has(i) ? "checked" : ""}>${esc(c)}</label>`).join("");
      $("#pc-classes").querySelectorAll("input").forEach((cb) => (cb.onchange = () => {
        cb.checked ? classesShown.add(+cb.dataset.c) : classesShown.delete(+cb.dataset.c);
        viewer.update({ classes: classesShown }); counts();
      }));
      viewer.update({ classes: classes.length ? classesShown : null });
      ov.textContent = `${f.n_points.toLocaleString()} points · ${(f.bytes / 1024).toFixed(0)} kB · ${f.source}`;
      $("#pc-info").innerHTML = `${frame.meta.scene ? esc(frame.meta.scene) + " · " : ""}<span class="mono">${esc((f.sample || "").slice(0, 16))}</span>${frame.meta.n_points_raw ? ` · ${frame.meta.n_points_raw.toLocaleString()} points before subsampling` : ""}`;
      counts();
    };
    $("#pc-tag").onchange = () => { const n = (byTag.get($("#pc-tag").value) || []).length; $("#pc-step").value = n - 1; show(); };
    $("#pc-step").oninput = show;
    $("#pc-mode").onchange = (ev) => { viewer.update({ mode: +ev.target.value }); keepPc({ mode: +ev.target.value }); };
    const current = () => { const frames = byTag.get($("#pc-tag").value) || []; return frames[Math.min(+$("#pc-step").value, frames.length - 1)]; };
    if ($("#pc-del")) $("#pc-del").onclick = async () => {
      const f = current();
      if (!f || !confirm(`Delete the frame ${f.tag} (step ${f.step})?`)) return;
      await api(`/experiments/${ep(e.name)}/pointclouds/${f.id}`, { method: "DELETE" });
      toast("Frame deleted"); route();
    };
    if ($("#pc-del-tag")) $("#pc-del-tag").onclick = async () => {
      const tag = $("#pc-tag").value, n = (byTag.get(tag) || []).length;
      if (!confirm(`Delete all ${n} frames of ${tag}?`)) return;
      await api(`/experiments/${ep(e.name)}/pointclouds?tag=${enc(tag)}`, { method: "DELETE" });
      toast(`${n} frames deleted`); route();
    };
    $("#pc-size").oninput = (ev) => { viewer.update({ size: +ev.target.value }); keepPc({ size: +ev.target.value }); };
    $("#pc-gt").onchange = (ev) => { viewer.update({ gt: ev.target.checked }); keepPc({ gt: ev.target.checked }); counts(); };
    $("#pc-det").onchange = (ev) => { viewer.update({ det: ev.target.checked }); keepPc({ det: ev.target.checked }); counts(); };
    $("#pc-vel").onchange = (ev) => { viewer.update({ velocity: ev.target.checked }); keepPc({ velocity: ev.target.checked }); };
    $("#pc-score").oninput = (ev) => { $("#pc-score-v").textContent = (+ev.target.value).toFixed(2); viewer.update({ minScore: +ev.target.value }); keepPc({ minScore: +ev.target.value }); counts(); };
    const go = $("#r-go");
    if (go) go.onclick = async () => {
      go.disabled = true;
      $("#r-msg").textContent = "rendering on the CPU…";
      try {
        const body = { ckpt: $("#r-ckpt").value, indices: $("#r-idx").value, split: $("#r-split").value };
        if ($("#r-code")) body.code = $("#r-code").value;
        const r = await api(`/experiments/${ep(e.name)}/render`, { method: "POST", json: body });
        const job = await waitJob(r.job);
        if (job.status === "done") { toast("Rendered"); route(); } else showError("Rendering failed", job.log);
      } catch (err) { showError(err.message); }
      go.disabled = false;
      $("#r-msg").textContent = "";
    };
    if (tags.length) {
      $("#pc-step").max = byTag.get(tags[0]).length - 1;
      $("#pc-step").value = byTag.get(tags[0]).length - 1;
      await show();
    }
  }

  // Images
  /* Images: all images stacked in training order (step, then sample), one shown at a time and selected with a
     slider, like the old dashboard's gallery. The runs compared with the experiment (shared with the Metrics tab) are
     shown beside it: the slider drives this experiment, each other run shows its image closest in training progress (by
     epoch if all shown runs know their steps per epoch, else by step). An image is loaded before it replaces the
     current one. */
  async function imagesTab(el, e) {
    const sortImages = (l) => l.sort((a, b) => a.step - b.step || a.tag.localeCompare(b.tag) || a.id - b.id);
    const load = async (name) => sortImages(await api(`/experiments/${ep(name)}/images`));
    const kindOf = (i) => i.tag.split(":")[0];
    const sampleOf = (i) => (i.tag.includes(":") ? i.tag.split(":").slice(1).join(":").trim() : i.tag);
    let list = await load(e.name);
    if (!list.length) { el.innerHTML = `<div class="empty">No images.</div>`; return; }
    const [allList, groups] = await Promise.all([api("/experiments"), api("/groups"), loadView(e.name)]);
    const all = allList.filter((x) => x.name !== e.name && x.metrics_db);
    const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
    const selected = comparedWith(e.name).filter((n) => all.some((x) => x.name === n));
    el.innerHTML = `<div class="gallery">
      <div class="row section gallery-controls">
        <select id="img-tag" aria-label="Kind"></select>
        <button id="img-prev" aria-label="Previous image">‹</button>
        <input type="range" id="img-slider" min="0" value="0" aria-label="Training progress">
        <button id="img-next" aria-label="Next image">›</button>
      </div>
      <div class="row section"><span class="grow"></span>${compareControlsHtml(all, baseline !== e.name ? baseline : null, selected, e.group)}</div>
      <div class="gal-panels" id="gal-panels"></div></div>`;
    const sel = $("#img-tag"), slider = $("#img-slider");
    const panels = [{ name: e.name, list, spe: e.progress?.steps_per_epoch }];
    let shown = [], pos = 0;
    const panelHtml = (p, k) => `<div class="gal-panel"><div class="gal-head"><b>${esc(shortOf(p.name))}</b>${k ? ` <span class="faint small">${esc(p.group || "")}</span>` : ""}</div>
      <div class="small muted gal-cap" id="gal-cap${k}"></div><a id="gal-link${k}" target="_blank" rel="noopener"><img id="gal-img${k}" alt=""></a></div>`;
    const layout = () => {
      $("#gal-panels").innerHTML = panels.map(panelHtml).join("");
      $("#gal-panels").classList.toggle("two", panels.length === 2);
      $("#gal-panels").classList.toggle("many", panels.length > 2);
    };
    const fill = () => {
      const kinds = [...new Set(list.map(kindOf))].sort();
      const cur = sel.value;
      sel.innerHTML = (kinds.length > 1 ? `<option value="">All (${list.length})</option>` : "") +
        kinds.map((x) => `<option value="${esc(x)}">${esc(x)} (${list.filter((i) => kindOf(i) === x).length})</option>`).join("");
      if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
    };
    const ofKind = (l) => l.filter((i) => !sel.value || kindOf(i) === sel.value);
    // Training progress of an image: epochs if every shown run knows its steps per epoch, else steps
    const byEpoch = () => panels.every((p) => p.spe);
    const progressOf = (p, i) => (byEpoch() ? i.step / p.spe : i.step);
    const fmt = (p, i) => `step ${i.step.toLocaleString()}` + (p.spe ? ` · epoch ${(i.step / p.spe).toFixed(2)}` : "");
    const put = (k, src, alt) => {
      const img = $(`#gal-img${k}`);
      if (!img) return;
      img.dataset.want = src;
      const pre = new Image();
      pre.onload = () => { if (img.dataset.want === src) { img.src = src; img.alt = alt; $(`#gal-link${k}`).href = src; } };
      pre.src = src;
    };
    const srcOf = (p, i) => `/api/experiments/${ep(p.name)}/images/${i.id}`;
    const show = (k) => {
      if (!shown.length) return;
      pos = Math.max(0, Math.min(shown.length - 1, k));
      slider.value = pos;
      const lead = panels[0], it = shown[pos];
      $("#gal-cap0").textContent = `${pos + 1} / ${shown.length} · ${fmt(lead, it)} · ${sampleOf(it)}`;
      put(0, srcOf(lead, it), it.tag);
      [pos - 1, pos + 1].filter((x) => x >= 0 && x < shown.length).forEach((x) => { new Image().src = srcOf(lead, shown[x]); });
      panels.slice(1).forEach((p, n) => {
        const k2 = n + 1, l = ofKind(p.list);
        if (!l.length) { $(`#gal-cap${k2}`).textContent = "No images of this kind."; $(`#gal-img${k2}`).removeAttribute("src"); return; }
        const target = progressOf(lead, it);
        const best = l.reduce((b, i) => (Math.abs(progressOf(p, i) - target) < Math.abs(progressOf(p, b) - target) ? i : b), l[0]);
        const unit = byEpoch() ? "epochs" : "steps";
        const off = progressOf(p, best) - target;
        $(`#gal-cap${k2}`).textContent = `${l.indexOf(best) + 1} / ${l.length} · ${fmt(p, best)} · ${sampleOf(best)} · ` +
          (Math.abs(off) < 1e-9 ? "same progress" : `${off > 0 ? "+" : "−"}${byEpoch() ? Math.abs(off).toFixed(2) : Math.round(Math.abs(off)).toLocaleString()} ${unit}`);
        put(k2, srcOf(p, best), best.tag);
      });
    };
    const select = (keepPosition) => {
      const atEnd = !shown.length || pos === shown.length - 1;
      const current = shown[pos]?.id;
      shown = ofKind(list);
      slider.max = Math.max(0, shown.length - 1);
      slider.disabled = shown.length < 2;
      const k = keepPosition && !atEnd ? shown.findIndex((i) => i.id === current) : -1;
      show(k >= 0 ? k : shown.length - 1);
    };
    const compareWith = async (names) => {
      const loaded = await Promise.all(names.map(async (name) => {
        const x = all.find((o) => o.name === name);
        let l = [];
        try { l = await load(name); } catch (err) { /* no images */ }
        return { name, group: x?.group, list: l, spe: x?.progress?.steps_per_epoch };
      }));
      panels.length = 1;
      panels.push(...loaded);
      layout();
      select(true);
    };
    fill();
    sel.onchange = () => select(false);
    slider.oninput = () => show(+slider.value);
    $("#img-prev").onclick = () => show(pos - 1);
    $("#img-next").onclick = () => show(pos + 1);
    bindCompareControls(el, e.name, baseline, (names) => compareWith(names));
    const key = (ev) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName) && document.activeElement !== slider) return;
      if (ev.key === "ArrowLeft") { show(pos - 1); ev.preventDefault(); }
      if (ev.key === "ArrowRight") { show(pos + 1); ev.preventDefault(); }
    };
    document.addEventListener("keydown", key);
    onCleanup(() => document.removeEventListener("keydown", key));
    if (selected.length) await compareWith(selected);
    else { layout(); select(false); }
    // Running experiments get new images (any panel); the slider follows them while it is at the newest image
    every(60000, async () => {
      if (!e.alive && !panels.slice(1).some((p) => all.find((o) => o.name === p.name)?.alive)) return;
      const fresh = await Promise.all(panels.map((p) => load(p.name).catch(() => p.list)));
      if (fresh.every((l, k) => l.length === panels[k].list.length)) return;
      fresh.forEach((l, k) => (panels[k].list = l));
      list = panels[0].list;
      fill();
      select(true);
    });
  }

  // Log
  async function logTab(el, e) {
    let bytes = 60000;
    el.innerHTML = `<div class="row section"><button title="Load older log lines" id="more">Load more</button><label class="check"><input type="checkbox" id="follow" ${e.alive ? "checked" : ""}> Follow</label><span class="grow"></span><span class="small faint mono" id="log-path"></span></div><pre class="log" id="log"></pre>`;
    const pre = $("#log");
    const load = async () => {
      const r = await api(`/experiments/${ep(e.name)}/log?bytes=${bytes}`).catch(() => ({ text: "" }));
      const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
      pre.textContent = r.text || "(empty)";
      $("#log-path").textContent = r.path || "";
      if (atBottom || $("#follow").checked) pre.scrollTop = pre.scrollHeight;
    };
    $("#more").onclick = () => { bytes *= 4; load(); };
    await load();
    pre.scrollTop = pre.scrollHeight;
    every(4000, () => { if ($("#follow").checked) load(); });
  }

  // Code
  async function codeTab(el, e) {
    const d = await api(`/experiments/${ep(e.name)}/diff`);
    el.innerHTML = `
      <p class="muted small">Changes against the base <span class="mono">${esc(e.base_ref || "")} ${esc((d.base_commit || "").slice(0, 10))}</span>, including uncommitted work in <span class="mono">${esc(e.worktree || "")}</span>. ${e.snapshot_commit ? "At start, everything was committed to the experiment branch." : "Everything is committed to the experiment branch when it starts."}</p>
      <pre class="diff">${d.code ? diffHtml(d.code) : "(no code changes)"}</pre>
      ${d.config ? `<h2 style="margin-top:18px">Config against ${esc(d.parent)}</h2><pre class="diff">${diffHtml(d.config)}</pre>` : ""}`;
  }

  // --- compare ------------------------------------------------------------------------------------------------------------
  const CMP_CLOSED = () => new Set(JSON.parse(localStorage.getItem("cmpClosed") || "[]"));

  /* The runs to compare, per group (groups in the order of their latest run), collapsible; a group with a selected run
     starts open */
  function compareList(all, names) {
    const groups = new Map();
    for (const x of all) { if (!groups.has(x.group)) groups.set(x.group, []); groups.get(x.group).push(x); }
    const closed = CMP_CLOSED();
    return [...groups.entries()].map(([g, xs]) => {
      const selected = xs.filter((x) => names.includes(x.name)).length;
      return `<details data-group="${esc(g)}" ${closed.has(g) && !selected ? "" : "open"}>
        <summary><b>${esc(g)}</b> <span class="faint small">${xs.length}${selected ? ` · ${selected} selected` : ""}</span></summary>
        ${xs.map((x) => `<label class="check" data-name="${esc(x.name)}"><input type="checkbox" value="${esc(x.name)}" ${names.includes(x.name) ? "checked" : ""}>${esc(shortOf(x.name))}${x.archived ? ` <span class="faint small">archived</span>` : ""}</label>`).join("")}</details>`;
    }).join("");
  }
  async function comparePage(main, query) {
    const all = (await api("/experiments")).filter((x) => x.metrics_db);
    let names = (query.get("names") || "").split(",").filter(Boolean);
    const st = { x: "epoch", smooth: 0.6, robust: true };
    main.innerHTML = `
      <div class="row section"><h1 class="grow">Compare</h1></div>
      <div class="grid2 section" style="grid-template-columns: minmax(260px, 340px) 1fr">
        <div class="card"><h3>Experiments</h3><input id="c-filter" placeholder="Filter…" style="width:100%;margin-bottom:6px">
          <div class="multi grouped" id="c-list" style="max-height:340px">${compareList(all, names)}</div></div>
        <div class="card" style="padding:0" id="c-table"></div></div>
      <div class="row section">
        <div class="seg" id="xaxis"><button data-x="epoch" class="on">Epochs</button><button data-x="step">Steps</button></div>
        <label class="check small">Smoothing (train) <input type="range" id="smooth" min="0" max="0.95" step="0.05" value="0.6" style="width:110px"></label>
        <label class="check small"><input type="checkbox" id="robust" checked> Ignore outliers</label>
        <span class="grow"></span><span class="small faint">Drag over a chart to zoom, double-click to reset</span>
      </div>
      <div id="c-charts"></div>`;
    const instances = [];
    onCleanup(() => instances.forEach((c) => c.destroy()));
    let loaded = new Map(); // container -> charts
    let token = 0;
    const draw = async () => {
      const my = ++token;
      instances.splice(0).forEach((c) => c.destroy());
      loaded = new Map();
      const box = $("#c-charts");
      box.innerHTML = "";
      const sel = names.map((n) => all.find((x) => x.name === n)).filter(Boolean);
      $("#c-table").innerHTML = sel.length ? `<div class="table-wrap"><table><thead><tr><th>Experiment</th><th>Status</th><th class="n">Epochs</th>${summaryDefs().map((d, k) => `<th class="n">${esc(summaryLabel(d))}</th>${k ? "" : `<th class="n">best</th>`}`).join("")}</tr></thead><tbody>
        ${sel.map((x, i) => `<tr><td><span class="swatch" style="background:${color(i)}"></span><a href="#/exp/${ep(x.name)}/metrics">${esc(x.name)}</a></td><td>${badge(phaseOf(x))}</td>
          <td class="n">${x.progress?.epoch !== undefined && x.progress?.epoch !== null ? x.progress.epoch + 1 : "–"}/${x.progress?.max_epochs ?? "–"}</td>
          ${summaryDefs().map((d, k) => `<td class="n">${num(x.summary?.[d.key]?.last, d.digits)}</td>${k ? "" : `<td class="n muted">${num(x.summary?.[d.key]?.best, d.digits)}</td>`}`).join("")}</tr>`).join("")}</tbody></table></div>` : `<div class="empty" style="padding:14px">Select experiments on the left.</div>`;
      if (!sel.length) return;
      // Every chart of any of the runs (the tags differ, e.g. the learning rate of other optimizers)
      const tagLists = await Promise.all(sel.map((x) => api(`/experiments/${ep(x.name)}/tags`).catch(() => [])));
      if (my !== token) return;
      const byName = new Map(tagLists.flat().map((t) => [t.name, t]));
      const g = groupTags([...byName.values()]);
      const ids = sel.map((x) => x.name);
      box.innerHTML = `<div class="charts" id="c-key"></div>
        ${[...g.groups.entries()].map(([name, charts]) => `<details class="group" data-group="${esc(name)}"><summary>${esc(name)} <span class="faint">(${charts.length})</span></summary><div class="charts"></div></details>`).join("")}`;
      const fill = async (container, charts) => {
        loaded.set(container, charts);
        await fillCharts(container, charts, ids, st, instances);
      };
      box.querySelectorAll("details[data-group]").forEach((det) => det.addEventListener("toggle", () => {
        if (det.open && !loaded.has(det.lastElementChild)) fill(det.lastElementChild, g.groups.get(det.dataset.group));
      }));
      await fill($("#c-key"), g.key);
    };
    const refill = async () => {
      for (const [container, charts] of loaded) await fillCharts(container, charts, names.filter((n) => all.some((x) => x.name === n)), st, instances);
    };
    const sync = () => { history.replaceState(null, "", "#/compare?names=" + names.map(enc).join(",")); lastHash = location.hash; };
    // Filter: matching runs only, their groups opened (the collapsed state returns when the filter is cleared)
    $("#c-filter").oninput = (ev) => {
      const f = ev.target.value.toLowerCase();
      main.querySelectorAll("#c-list details").forEach((d) => {
        let any = false;
        d.querySelectorAll("label").forEach((l) => { l.hidden = !!f && !l.dataset.name.toLowerCase().includes(f); any ||= !l.hidden; });
        d.hidden = !any;
        d.open = f ? true : !CMP_CLOSED().has(d.dataset.group);
      });
    };
    main.querySelectorAll("#c-list details").forEach((d) => (d.ontoggle = () => {
      if ($("#c-filter").value) return;
      const closed = CMP_CLOSED();
      d.open ? closed.delete(d.dataset.group) : closed.add(d.dataset.group);
      localStorage.setItem("cmpClosed", JSON.stringify([...closed]));
    }));
    main.querySelectorAll("#c-list input").forEach((cb) => (cb.onchange = () => {
      // In the order of selection (the first one is the primary run: its colors come first)
      if (cb.checked) names = [...names.filter((n) => n !== cb.value), cb.value].slice(0, 8);
      else names = names.filter((n) => n !== cb.value);
      sync(); draw();
    }));
    main.querySelectorAll("#xaxis button").forEach((b) => (b.onclick = () => {
      st.x = b.dataset.x; main.querySelectorAll("#xaxis button").forEach((x) => x.classList.toggle("on", x === b)); refill();
    }));
    let t = null;
    $("#smooth").oninput = (ev) => { st.smooth = +ev.target.value; clearTimeout(t); t = setTimeout(refill, 150); };
    $("#robust").onchange = (ev) => { st.robust = ev.target.checked; refill(); };
    await draw();
  }

  // --- data ----------------------------------------------------------------------------------------------------------------
  /* The datasets (descriptors expmgr.dataset/1 that the project's describe command writes): #/data lists them with what
     is built of each split, #/data/<family>/<version> shows one. Values come from the producer; nothing is computed
     here but shares and spans */
  const LOC_STATE = { ok: "finished", unreachable: "stalled", absent: "draft" };
  const locBadge = (l) => `<span class="badge ${LOC_STATE[l.status] || "unknown"}">${esc(l.status || "unknown")}</span>`;
  const isoAgo = (t) => { const s = Date.parse(t); return isFinite(s) ? ago(s / 1000) : "–"; };
  const int = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString("en-US"));
  const shortFp = (f) => esc(String(f || "").replace(/^sha1:/, "").slice(0, 10));
  /* A copy that a job writes or waits to write: the page warns (values change while it runs), the locks decide */
  const lockBadges = (l) => (l.locks || []).map((k) => `<span class="badge ${k.started ? "running" : "queued"}" title="${k.started ? "being written by" : "waits to write it:"} job ${k.job} (${esc(k.kind)})">${k.started ? "being written" : "write queued"} · job ${k.job}</span>`).join(" ");
  const lockWarning = (d) => {
    const ls = d.locations.flatMap((l) => (l.locks || []).filter((k) => k.started).map((k) => `${esc(l.id)} is being written by job ${k.job} (${esc(k.kind)})`));
    return ls.length ? `<div class="msg info">${ls.join("; ")}: its values change while the job runs; trainings that read it wait for it.</div>` : "";
  };
  /* Refresh (the project's describe command as job datasets.describe) and the state of the last one */
  const canDescribe = () => !!(project && project.datasets && project.datasets.describe);
  function refreshBar(jobs) {
    if (!canDescribe()) return "";
    const j = jobs.find((x) => x.kind === "datasets.describe");
    const last = !j ? "" : j.status === "running" ? `${jobBadge(j)}${jobProgress(j)}` : `<span class="small faint">last refresh ${ago(j.ended)}</span> ${jobBadge(j)}${j.status === "failed" ? ` <button class="icon" data-dlog="${j.id}">Log</button>` : ""}`;
    return `<span class="row" style="gap:8px; flex-wrap:wrap">${last}<button data-refresh="0" title="Run the project's describe command (reads the copies again)">Refresh</button>${(project.datasets.describe_full || []).length ? `<button data-refresh="1" title="Also the statistics from the dataset's metadata (slow: minutes)">Full refresh</button>` : ""}</span>`;
  }
  function wireRefresh(root, jobs, redraw) {
    root.querySelectorAll("[data-refresh]").forEach((b) => (b.onclick = async () => {
      try { const r = await api(`/datasets/refresh${b.dataset.refresh === "1" ? "?full=1" : ""}`, { method: "POST" }); toast(`Describe queued (job ${r.job})`); redraw(); } catch (e) { showError(e.message); }
    }));
    root.querySelectorAll("[data-dlog]").forEach((b) => (b.onclick = async () => showError("datasets.describe", (await api(`/jobs/${b.dataset.dlog}/log`).catch(() => ({ text: "" }))).text || "(empty)")));
  }
  const locName = (l) => `${esc(l.id)}${l.kind && l.kind !== l.id ? ` <span class="faint small">${esc(l.kind)}</span>` : ""}`;

  /* One bar per stream and split: built in a local copy, only in a remote one (hatched while it is unreachable), missing
     of the whole split (the producer's totals; without them the bar ends at what is built) */
  function coverage(d) {
    const streams = [...new Set(d.locations.map((l) => l.stream))];
    const rows = [];
    for (const s of streams) {
      const locs = d.locations.filter((l) => l.stream === s);
      const splits = [...new Set(locs.flatMap((l) => Object.keys(l.splits || {})))];
      for (const split of splits) {
        const items = (kind) => Math.max(0, ...locs.filter((l) => (l.kind === "local") === (kind === "local")).map((l) => l.splits?.[split]?.items || 0));
        const local = items("local"), remote = items("remote");
        const unreachable = locs.some((l) => l.kind !== "local" && l.status === "unreachable");
        const total = d.splits?.[split]?.frames;
        const scale = Math.max(total || 0, local, remote) || 1;
        const pct = (n) => (100 * n / scale).toFixed(2) + "%";
        const extra = Math.max(0, remote - local);
        rows.push(`<div class="cov-row"><div class="small"><b>${esc(split)}</b>${streams.length > 1 ? ` <span class="faint">${esc(s)}</span>` : ""}
            <span class="num">${int(local)}</span> local${extra ? ` · <span class="num">+${int(extra)}</span> remote only${unreachable ? " (unreachable)" : ""}` : ""}
            ${total ? ` of <span class="num">${int(total)}</span> frames (${(100 * Math.max(local, remote) / total).toFixed(0)}%)` : ` <span class="faint">(whole split unknown)</span>`}</div>
          <div class="cov" title="${esc(split)}: built locally / remote only / missing"><div class="l" style="width:${pct(local)}"></div><div class="r${unreachable ? " hatch" : ""}" style="width:${pct(extra)}"></div></div></div>`);
      }
    }
    return rows.join("") || `<div class="faint small">Nothing built.</div>`;
  }

  function datasetCard(d) {
    if (!d.locations) return `<div class="card"><div class="row"><b class="grow">Invalid descriptor</b><span class="badge failed">not read</span></div><div class="mono small faint" style="overflow-wrap:anywhere">${esc(d.path)}</div><div class="msg err">${esc(d.error)}</div></div>`;
    const [family, version] = String(d.id).split("/");
    return `<div class="card"><div class="row" style="flex-wrap:wrap"><a class="grow" href="#/data/${enc(family)}/${enc(version)}"><b>${esc(d.title)}</b></a>
        ${d.locations.map((l) => `<span class="small">${esc(l.id)} ${locBadge(l)} ${lockBadges(l)}</span>`).join(" ")}</div>
      <div class="small faint" style="margin:2px 0 8px">${esc(d.id)} · described ${isoAgo(d.generated?.at)}${d.generated?.mode ? ` (${esc(d.generated.mode)})` : ""}${d.parts ? ` · ${d.parts.length} parts` : ""}</div>
      ${d.error ? `<div class="msg err">${esc(d.error)} (showing the last valid content)</div>` : ""}
      ${(d.warnings || []).map((w) => `<div class="msg info">${esc(w)}</div>`).join("")}${lockWarning(d)}
      ${coverage(d)}</div>`;
  }

  async function dataPage(main, parts) {
    if (parts[1] && parts[2]) return datasetPage(main, `${parts[1]}/${parts[2]}`);
    main.innerHTML = `<div class="row section" style="flex-wrap:wrap"><h1 class="grow">Data</h1><span id="ds-refresh"></span></div><div id="ds"></div>`;
    const draw = async () => {
      const jobs = canDescribe() ? await api("/jobs?limit=50").catch(() => []) : [];
      if ($("#ds-refresh")) { morph($("#ds-refresh"), refreshBar(jobs)); wireRefresh($("#ds-refresh"), jobs, draw); }
      // The ones that cannot be read last
      const list = (await api("/datasets")).sort((a, b) => !a.locations - !b.locations || String(a.title).localeCompare(String(b.title)));
      const el = $("#ds");
      if (!el) return;
      morph(el, list.length ? `<div class="grid2">${list.map(datasetCard).join("")}</div>`
        : `<div class="empty">No dataset descriptors. The project's describe command writes them (expmgr.dataset/1); expmgr looks for ${((project && project.datasets && project.datasets.descriptors) || []).map((p) => `<span class="mono">${esc(p)}</span>`).join(", ")}.</div>`);
    };
    await draw();
    every(10000, draw);
  }

  /* The parts of a dataset per copy: done or not; an entry of the build bookkeeping that covers several parts ("1-3")
     spans their columns */
  function partsGrid(desc, locs) {
    const ids = desc.parts.map((p) => String(p.id));
    const rows = locs.map((l) => {
      const done = new Set((l.parts || []).map(String));
      const entries = desc.streams.find((x) => x.id === l.stream)?.locations.find((x) => x.id === l.id)?.part_entries || {};
      const cells = [];
      for (let i = 0; i < ids.length;) {
        const key = Object.keys(entries).find((k) => { const [a, b] = k.split("-"); return b !== undefined && a === ids[i] && ids.indexOf(b) > i; });
        const span = key ? ids.indexOf(key.split("-")[1]) - i + 1 : 1;
        const entry = entries[key || ids[i]];
        const isDone = ids.slice(i, i + span).every((p) => done.has(p));
        const info = entry ? Object.entries(entry).filter(([, v]) => v && typeof v === "object" && "items" in v).map(([s, v]) => `${s} ${int(v.items)}`).join(", ") : "";
        cells.push(`<td colspan="${span}" class="part ${isDone ? "done" : ""}" title="${esc((key || ids[i]) + (info ? ": " + info : ""))}">${isDone ? (span > 1 ? esc(key) : "✓") : "–"}</td>`);
        i += span;
      }
      return `<tr><td>${locName(l)}</td>${cells.join("")}</tr>`;
    });
    return `<div class="table-wrap"><table class="parts"><thead><tr><th>Copy</th>${desc.parts.map((p) => `<th class="n" title="${esc(p.label || "")}">${esc(p.id)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  }

  /* A panel of the descriptor, drawn by its kind; stale if computed for another fingerprint than the current one of its
     scope (<stream>@<location>/<split>) */
  function panel(p, current) {
    const stale = p.scope && p.fingerprint && current[p.scope] && current[p.scope] !== p.fingerprint;
    const head = `<div class="row"><h3 class="grow">${esc(p.title)}</h3>${stale ? `<span class="tag" title="computed for ${shortFp(p.fingerprint)}, the stream is at ${shortFp(current[p.scope])} now">stale</span>` : ""}</div>`;
    const unit = p.unit ? ` ${esc(p.unit)}` : "";
    const table = (cols, rows) => `<div class="table-wrap"><table class="small"><thead><tr>${cols.map((c, i) => `<th class="${i ? "n" : ""}">${c}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((v, i) => `<td class="${i ? "n num" : ""}">${typeof v === "number" ? int(v) : esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    let body = "";
    if (p.kind === "value") body = `<div style="font-size:22px" class="num">${typeof p.value === "number" ? int(p.value) : esc(p.value)}${unit}</div>`;
    else if (p.kind === "table") body = table((p.columns || []).map(esc), p.rows || []);
    else if (p.kind === "histogram") {
      const e = p.edges || [], bin = (i) => `${e[i]}${e[i + 1] >= 1e8 ? "+" : `–${e[i + 1]}`}`;
      body = table(["", ...e.slice(0, -1).map((_, i) => esc(bin(i)) + unit)], Object.entries(p.series || {}).map(([k, v]) => [k, ...v]));
    } else if (p.kind === "quantiles") body = table(["", ...(p.q || []).map((q) => `p${Math.round(q * 100)}`)], Object.entries(p.series || {}).map(([k, v]) => [k, ...v]));
    else body = `<div class="faint small">Unknown panel kind ${esc(p.kind)}.</div>`;
    return `<div class="card">${head}${body}</div>`;
  }

  async function datasetPage(main, id) {
    main.innerHTML = `<div id="ds"></div>`;
    const draw = async () => {
      const [d, jobs] = await Promise.all([api(`/datasets/${ep(id)}`), canDescribe() ? api("/jobs?limit=50").catch(() => []) : []]);
      const desc = d.descriptor, el = $("#ds");
      if (!el) return;
      const locs = d.locations;
      const splits = [...new Set([...Object.keys(desc.splits || {}), ...locs.flatMap((l) => Object.keys(l.splits || {}))])];
      const current = {};
      locs.forEach((l) => Object.entries(l.splits || {}).forEach(([s, x]) => { current[`${l.stream}@${l.id}/${s}`] = x.fingerprint; }));
      const g = desc.generated || {};
      const classes = desc.taxonomy?.classes || [];
      const kinds = ((project && project.jobs) || []).filter((k) => k.group === id && k.scope === "global");
      const full = (l, s) => desc.streams.find((x) => x.id === l.stream)?.locations.find((x) => x.id === l.id)?.splits?.[s] || {};
      morph(el, `
        <div class="row section" style="flex-wrap:wrap"><h1 class="grow"><a class="crumb" href="#/data">Data</a> <span class="crumb">/</span> ${esc(desc.title)}</h1>${refreshBar(jobs)}</div>
        <div class="small faint section">${esc(desc.id)} · described ${isoAgo(g.at)} (${esc(g.mode || "?")}) by <span class="mono">${esc(g.by || "?")}</span>${g.commit ? ` at <span class="mono">${esc(String(g.commit).slice(0, 8))}</span>` : ""}
          · <span class="mono" style="overflow-wrap:anywhere">${esc(d.path)}</span></div>
        ${d.error ? `<div class="msg err">${esc(d.error)} (showing the last valid content)</div>` : ""}
        ${(d.warnings || []).map((w) => `<div class="msg info">${esc(w)}</div>`).join("")}${lockWarning(d)}
        <div class="grid2 section">
          <div class="card"><h3>Coverage</h3>${coverage(d)}</div>
          <div class="card"><h3>Copies</h3>${locs.map((l) => `<div style="margin-bottom:8px"><div class="row" style="flex-wrap:wrap">${locName(l)} ${locBadge(l)} ${lockBadges(l)}${l.prefix_of ? ` <span class="tag" title="the producer checked that this copy holds a prefix of the parts and chunks of ${esc(l.prefix_of)}">prefix of ${esc(l.prefix_of)}</span>` : ""}</div>
              <div class="mono small" style="overflow-wrap:anywhere">${esc(l.uri)}</div>
              <div class="small faint">${l.status === "unreachable" ? `unreachable (${esc(l.error || "?")}), last seen ${isoAgo(l.as_of)}` : l.as_of ? `read ${isoAgo(l.as_of)}` : "not checked yet"}${l.in_progress ? ` · build in progress: ${esc(JSON.stringify(l.in_progress))}` : ""}</div></div>`).join("")}</div></div>
        <div class="card section" style="padding:0"><div class="table-wrap"><table><thead><tr><th>Split</th><th class="n">Scenes</th><th class="n">Frames</th>${locs.map((l) => `<th class="n">${locName(l)}</th>`).join("")}</tr></thead><tbody>
          ${splits.map((s) => `<tr><td>${esc(s)}</td><td class="n num">${int(desc.splits?.[s]?.scenes)}</td><td class="n num">${int(desc.splits?.[s]?.frames)}</td>
            ${locs.map((l) => { const x = l.splits?.[s]; return `<td class="n num">${x ? `${int(x.items)}${x.scenes !== null && x.scenes !== undefined ? ` <span class="faint">(${int(x.scenes)} sc.)</span>` : ""}` : "–"}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></div>
        ${desc.parts?.length ? `<div class="card section"><h3>Parts</h3>${partsGrid(desc, locs)}</div>` : ""}
        ${classes.length ? `<div class="card section"><h3>Objects per class (local copy / whole split)</h3><div class="table-wrap"><table class="small"><thead><tr><th>Class</th>${splits.map((s) => `<th class="n">${esc(s)}</th>`).join("")}</tr></thead><tbody>
          ${classes.map((c, i) => `<tr><td>${esc(c)}</td>${splits.map((s) => { const l = locs.find((x) => x.kind === "local" && full(x, s).objects); const have = l ? full(l, s).objects[i] : null, all = desc.splits?.[s]?.objects?.[i];
            return `<td class="n num">${int(have)}${all !== undefined ? ` <span class="faint">/ ${int(all)}</span>` : ""}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></div>` : ""}
        <div class="card section"><h3>Sizes</h3><div class="table-wrap"><table class="small"><thead><tr><th>Copy</th><th>Split</th><th class="n">Size</th><th class="n">Chunks</th><th class="n">Items per chunk</th><th class="n">Mean chunk</th></tr></thead><tbody>
          ${locs.flatMap((l) => Object.keys(l.splits || {}).map((s) => { const x = full(l, s), c = x.chunks || {};
            return `<tr><td>${locName(l)}</td><td>${esc(s)}</td><td class="n num">${gb(x.bytes)}</td><td class="n num">${int(c.n)}</td><td class="n num">${c.n ? `${c.items_min}–${c.items_max}` : "–"}</td><td class="n num">${gb(c.bytes_mean)}</td></tr>`; })).join("")}</tbody></table></div>
          ${desc.storage ? `<dl class="kv" style="margin-top:8px">${desc.storage.volume_free_bytes !== undefined ? `<dt>Free on the volume</dt><dd>${gb(desc.storage.volume_free_bytes)}</dd>` : ""}${desc.storage.raw_root ? `<dt>Raw data</dt><dd>${gb(desc.storage.raw_root.bytes)} <span class="mono small">${esc(desc.storage.raw_root.path)}</span></dd>` : ""}</dl>` : ""}</div>
        ${(desc.panels || []).length ? `<div class="grid2 section">${desc.panels.map((p) => panel(p, current)).join("")}</div>` : ""}
        <div class="card section" style="padding:0"><div style="padding:12px 16px 0"><h3>Snapshots</h3><div class="small faint">Every state of a split a descriptor reported (the sha1 of its index.json); kept as the stream grows.</div></div>
          <div class="table-wrap"><table class="small"><thead><tr><th>Fingerprint</th><th>Copy</th><th>Split</th><th class="n">Frames</th><th>Parts</th><th>First seen</th><th>Last seen</th></tr></thead><tbody>
          ${d.snapshots.map((s) => `<tr><td class="mono" title="${esc(s.fingerprint)}">${shortFp(s.fingerprint)}</td><td>${esc(s.location)}${d.locations.some((l) => l.stream !== s.stream) ? ` <span class="faint">${esc(s.stream)}</span>` : ""}</td><td>${esc(s.split)}</td><td class="n num">${int(s.items)}</td>
            <td>${esc(s.parts.join(", ")) || "–"}</td><td>${clock(s.first_seen)}</td><td>${clock(s.last_seen)}</td></tr>`).join("") || `<tr><td colspan="7" class="faint">None yet.</td></tr>`}</tbody></table></div></div>
        ${kinds.length ? `<div class="card section"><h3>Actions</h3><div class="row" style="flex-wrap:wrap">${kinds.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}">${esc(k.title || k.kind)}…</button>`).join("")}</div></div>` : ""}
        ${d.also_at.length ? `<div class="small faint section">Also described in ${d.also_at.map((p) => `<span class="mono">${esc(p)}</span>`).join(", ")}</div>` : ""}`);
      el.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(kinds[+b.dataset.kind])));
      wireRefresh(el, jobs, draw);
    };
    await draw();
    every(10000, draw);
  }

  // --- system --------------------------------------------------------------------------------------------------------------
  async function systemPage(main) {
    const draw = async () => {
      const [s, jobs, sess] = await Promise.all([api("/system"), api("/jobs?limit=30"), api("/sessions")]);
      const globalKinds = (s.project.jobs || []).filter((k) => k.scope === "global");
      if ($("#pairing")?.childElementCount) return; // keep a shown pairing code
      const root = $("#sys");
      root.innerHTML = `
        <div class="grid2 section">
          <div class="card"><h3>Scheduler</h3><dl class="kv">
            <dt>Running</dt><dd>${s.active.map((n) => `<a href="#/exp/${ep(n)}">${esc(n)}</a>`).join(", ") || "–"}</dd>
            <dt>Queue</dt><dd>${s.queue.map(esc).join(" → ") || "–"}</dd>
            <dt>External</dt><dd>${s.block_on_external ? "a training not started by expmgr blocks the queue" : "ignored"}${s.blocked_by_external ? " — <b>blocking now</b>" : ""}</dd>
            <dt>Disk free</dt><dd>${s.disk_free ? (s.disk_free / 1e9).toFixed(1) + " GB" : "–"}</dd>
            <dt>Repository</dt><dd class="mono small">${esc(s.repo)}</dd>
            <dt>Version</dt><dd>${esc(s.version)}</dd></dl></div>
          <div class="card"><h3>Trainings and queue scripts outside of expmgr</h3>
            ${s.external_processes.length ? s.external_processes.map((p) => `<div class="small" style="margin-bottom:4px; overflow-wrap:anywhere"><span class="tag">${esc(p.kind)}</span> <b class="mono">${p.pid}</b> <span class="mono faint">${esc(p.command.slice(0, 220))}</span></div>`).join("") : `<div class="empty">None.</div>`}
            <div class="small faint" style="margin-top:6px">While any of these run, queued experiments wait (unless marked to ignore them).</div>
            ${s.legacy_running.length ? `<div class="small" style="margin-top:8px">Shown as: ${s.legacy_running.map((n) => `<a href="#/exp/${ep(n)}">${esc(n)}</a>`).join(", ")} (re-imported every 5 min)</div>` : ""}</div></div>
        <div class="card section"><div class="row"><h3 class="grow">Devices</h3>${sess.can_pair ? `<button title="Show a one-time code to log in another device" id="pair">Pair a device</button>` : ""}</div>
          <div id="pairing"></div>
          <div class="table-wrap"><table><thead><tr><th>Device</th><th>Paired</th><th>Last used</th><th>From</th><th></th></tr></thead><tbody>
          ${sess.sessions.map((d) => `<tr><td>${esc(d.label)}${d.current ? ` <span class="tag">this one</span>` : ""}</td><td class="small">${clock(d.created)}</td><td class="small">${clock(d.last_seen)}</td>
            <td class="small mono">${esc(d.last_ip || (d.kind === "cli" ? "this machine" : "–"))}</td><td>${d.kind === "device" ? `<button class="icon" data-revoke="${esc(d.id)}">${d.current ? "Log out" : "Revoke"}</button>` : ""}</td></tr>`).join("")}</tbody></table></div>
          <div class="small faint" style="margin-top:6px">Other devices may connect from: ${sess.allow.length ? sess.allow.map((n) => `<span class="mono">${esc(n)}</span>`).join(", ") : "none (the server listens on this machine only)"}. A session ends 90 days after its last use.</div></div>
        ${globalKinds.length ? `<div class="card section"><h3>Jobs of the project</h3><div class="row">${globalKinds.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}${k.slot ? ` (slot ${esc(k.slot)})` : ""}">${esc(k.title || k.kind)}…</button>`).join("")}</div></div>` : ""}
        <div class="card" style="padding:0"><div class="table-wrap"><table><thead><tr><th>Job</th><th>Experiment</th><th>Status</th><th>Started</th><th>Took</th><th></th></tr></thead><tbody>
          ${jobs.map((j) => `<tr><td>${esc(j.kind)}</td><td>${j.experiment ? `<a href="#/exp/${ep(j.experiment)}">${esc(j.experiment)}</a>` : "–"}</td><td>${jobBadge(j)}${jobProgress(j)}</td>
            <td class="small">${clock(j.created)}</td><td class="small num">${j.ended ? dur(j.ended - j.created) : "…"}</td><td style="white-space:nowrap">${j.log || j.detached ? `<button title="Show the output of this job" class="icon" data-log="${j.id}">Log</button>` : ""}${j.status === "running" && j.detached ? ` <button class="icon" data-cancel="${j.id}" title="Stop this job (a waiting one never starts)">Cancel</button>` : ""}</td></tr>`).join("")}</tbody></table></div></div>`;
      root.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(globalKinds[+b.dataset.kind])));
      root.querySelectorAll("[data-log]").forEach((b) => (b.onclick = async () => {
        const j = jobs.find((x) => x.id === +b.dataset.log);
        const log = j.detached ? (await api(`/jobs/${j.id}/log`).catch(() => ({ text: j.log }))).text : j.log;
        showError(`${j.kind} ${j.experiment || ""}`, log || "(empty)");
      }));
      root.querySelectorAll("[data-cancel]").forEach((b) => (b.onclick = async () => {
        try { await api(`/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); toast(`Cancelling job ${b.dataset.cancel}`); draw(); } catch (err) { showError(err.message); }
      }));
      root.querySelectorAll("[data-revoke]").forEach((b) => (b.onclick = async () => {
        const d = sess.sessions.find((x) => x.id === b.dataset.revoke);
        if (d.current) { location.href = "/logout"; return; }
        if (!confirm(`End the session of ${d.label}? It has to be paired again.`)) return;
        await api(`/sessions/${encodeURIComponent(d.id)}`, { method: "DELETE" }); toast("Revoked"); draw();
      }));
      if ($("#pair")) $("#pair").onclick = async () => {
        let p;
        try { p = await api("/pair", { method: "POST", json: {} }); } catch (e) { toast(e.message || String(e)); return; }
        const box = $("#pairing");
        box.innerHTML = `<div class="pairing">
          <div class="qr">${p.qr_svg.replace(/^<\?xml[^>]*>/, "")}</div>
          <div><div class="small muted">Scan with the phone's camera, or open the link, or enter the code on its login page. One device, valid for 10 minutes.</div>
            <div class="mono" style="font-size:22px; letter-spacing:.08em; margin:8px 0">${esc(p.code)}</div>
            ${p.urls.map((u) => `<div class="small"><span class="faint">${esc(u.kind)}:</span> <span class="mono" style="overflow-wrap:anywhere">${esc(u.url)}</span></div>`).join("")}
            <button title="Hide the code" id="pair-done" style="margin-top:8px">Done</button></div></div>`;
        $("#pair-done").onclick = () => { box.innerHTML = ""; draw(); };
      };
    };
    main.innerHTML = `<div class="row section"><h1 class="grow">System</h1><button id="import" title="Import new and changed TensorBoard runs from training_logs">Re-import TensorBoard runs</button></div>
      <div id="disk" class="section"></div><div id="sys"></div><div id="storage" class="section"></div>`;
    $("#import").onclick = async () => { await api("/import", { method: "POST", json: {} }); toast("Import started (takes ~15 s per run)"); setTimeout(draw, 1500); };
    await draw();
    every(8000, draw);
    storageViews($("#disk"), $("#storage"));
  }

  const gb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(0) + " MB" : b ? (b / 1e3).toFixed(0) + " kB" : "–");

  /* Disk use: a donut (inner ring: groups, one colour each; outer ring: their experiments in the group's colour) with
     a panel for the hovered/tapped slice (sizes, paths, actions), and the table of all experiments below. Measured on
     demand (walks the run directories), not with the periodic refresh. */
  async function storageViews(top, bottom) {
    top.innerHTML = `<div class="card"><h3>Disk use</h3><div class="empty">Measuring…</div></div>`;
    bottom.innerHTML = "";
    const [st, groups] = await Promise.all([api("/storage"), api("/groups")]);
    const refresh = () => storageViews(top, bottom);
    const rows = st.experiments.filter((r) => r.total > 0);
    const total = rows.reduce((a, r) => a + r.total, 0);
    // Groups by size; colours in that fixed order (beyond 8 groups the rest share the last colour)
    const byGroup = new Map();
    for (const r of rows) { if (!byGroup.has(r.group)) byGroup.set(r.group, []); byGroup.get(r.group).push(r); }
    const gs = [...byGroup.entries()].map(([name, xs]) => ({ name, xs: xs.sort((a, b) => b.total - a.total), total: xs.reduce((a, r) => a + r.total, 0) }))
      .sort((a, b) => b.total - a.total);
    gs.forEach((g, i) => (g.color = `var(--s${Math.min(i, 7) + 1})`));
    const counts = new Map();
    for (const r of st.experiments) counts.set(r.group, (counts.get(r.group) || 0) + 1);
    const empty = groups.filter((g) => !counts.get(g.name));

    // Geometry
    const C = 170, R0 = 70, R1 = 112, R2 = 116, R3 = 162;
    const pt = (r, a) => [C + r * Math.sin(a), C - r * Math.cos(a)];
    const arc = (r0, r1, a0, a1) => {
      if (a1 - a0 >= Math.PI * 2 - 1e-6) a1 = a0 + Math.PI * 2 - 1e-4;
      const large = a1 - a0 > Math.PI ? 1 : 0;
      const [x0, y0] = pt(r1, a0), [x1, y1] = pt(r1, a1), [x2, y2] = pt(r0, a1), [x3, y3] = pt(r0, a0);
      return `M${x0} ${y0}A${r1} ${r1} 0 ${large} 1 ${x1} ${y1}L${x2} ${y2}A${r0} ${r0} 0 ${large} 0 ${x3} ${y3}Z`;
    };
    let a = 0;
    const slices = [];
    for (const g of gs) {
      const ga = (g.total / total) * Math.PI * 2;
      slices.push(`<path class="slice" d="${arc(R0, R1, a, a + ga)}" style="fill:${g.color}" data-g="${esc(g.name)}"></path>`);
      let b = a;
      for (const r of g.xs) {
        const ra = (r.total / total) * Math.PI * 2;
        slices.push(`<path class="slice exp${r.archived ? " archived" : ""}" d="${arc(R2, R3, b, b + ra)}" style="fill:${g.color}" data-e="${esc(r.name)}"></path>`);
        b += ra;
      }
      a += ga;
    }
    const legend = () => `<div class="small muted" style="margin-bottom:6px">Hover or tap a slice: inner ring groups, outer ring their experiments.</div>
      <table class="small disk-legend"><tbody>${gs.map((g) => `<tr data-g="${esc(g.name)}"><td><span class="swatch" style="background:${g.color}"></span>${esc(g.name)}</td>
        <td class="n num">${gb(g.total)}</td><td class="n faint">${g.xs.length} exp.</td></tr>`).join("")}</tbody></table>
      ${empty.length ? `<div class="small" style="margin-top:10px">Empty groups: ${empty.map((g) => `<span class="nowrap">${esc(g.name)} <button class="icon danger" data-delgroup="${esc(g.name)}" title="Delete the empty group">Delete</button></span>`).join(" ")}</div>` : ""}
      ${st.ignored_runs.length ? `<div class="small" style="margin-top:10px">Removed from expmgr (files kept, not imported again): ${st.ignored_runs.map((r) => `<span class="nowrap mono">${esc(r)} <button class="icon" data-restore="${esc(r)}" title="Import this TensorBoard run again">Import again</button></span>`).join(" ")}</div>` : ""}`;
    const pathRow = (label, path) => path ? `<div class="disk-path"><span class="faint">${label}</span>${copyBlock(path, "mono")}</div>` : "";
    const expPanel = (r) => {
      const other = Math.max(0, r.run - r.checkpoints - r.ledgers);
      return `<div class="row"><a href="#/exp/${ep(r.name)}"><b>${esc(r.name)}</b></a>${badge(r.status)}${r.archived ? `<span class="tag">archived</span>` : ""}</div>
        <div class="disk-big num">${gb(r.total)} <span class="faint small">${((r.total / total) * 100).toFixed(1)} % of all</span></div>
        <table class="small"><tbody>
          <tr><td>Checkpoints</td><td class="n num">${gb(r.checkpoints)}</td><td class="faint">${r.n_checkpoints || 0}</td></tr>
          <tr><td>Ledgers</td><td class="n num">${gb(r.ledgers)}</td><td class="faint">${r.n_ledgers || 0}</td></tr>
          <tr><td>Logs, metrics, renders</td><td class="n num">${gb(other)}</td><td></td></tr>
          ${r.store ? `<tr><td>Import (metrics store)</td><td class="n num">${gb(r.store)}</td><td></td></tr>` : ""}
          ${r.worktree ? `<tr><td>Code (worktree)</td><td class="n num">${gb(r.worktree)}</td><td></td></tr>` : ""}</tbody></table>
        ${pathRow("Run directory", r.run_dir)}${pathRow("Code", r.kind === "managed" ? r.worktree_dir : null)}${pathRow("Import", r.store_dir)}
        <div class="row" style="margin-top:8px">${["running", "preparing", "stopping", "creating"].includes(r.status) ? `<span class="faint small">running: stop it before deleting</span>` : `
          <button class="icon" data-arch="${esc(r.name)}" data-to="${r.archived ? 0 : 1}" title="Hide it from the lists (nothing is deleted) / show it again">${r.archived ? "Unarchive" : "Archive"}</button>
          <button class="icon danger" data-del="${esc(r.name)}" title="Delete it (asks what to remove)">Delete…</button>`}</div>`;
    };
    const groupPanel = (g) => `<div class="row"><span class="swatch" style="background:${g.color}"></span><b>${esc(g.name)}</b><span class="faint small">${g.xs.length} experiments</span></div>
      <div class="disk-big num">${gb(g.total)} <span class="faint small">${((g.total / total) * 100).toFixed(1)} % of all</span></div>
      <table class="small"><tbody>${g.xs.slice(0, 8).map((r) => `<tr data-e="${esc(r.name)}" class="click"><td>${esc(shortOf(r.name))}${r.archived ? ` <span class="faint">archived</span>` : ""}</td><td class="n num">${gb(r.total)}</td></tr>`).join("")}
        ${g.xs.length > 8 ? `<tr><td class="faint" colspan="2">${g.xs.length - 8} more</td></tr>` : ""}</tbody></table>
      <div class="row" style="margin-top:8px"><button class="icon" data-act="archive-group" data-name="${esc(g.name)}" title="Archive every finished run of the group (hidden, nothing deleted)">Archive group</button>
        <span class="small faint">To free space, delete experiments (outer ring).</span></div>`;

    top.innerHTML = `<div class="card disk">
      <div class="row"><h3 class="grow" style="margin:0">Disk use</h3><span class="small faint">${gb(total)} in ${rows.length} experiments · ${gb(st.disk_free)} free on the disk</span>
        <button class="icon" id="st-refresh" title="Measure the disk use again">Measure again</button></div>
      <div class="disk-body">
        <svg viewBox="0 0 ${2 * C} ${2 * C}" class="disk-pie" role="img" aria-label="Disk use per group and experiment">${slices.join("")}
          <text x="${C}" y="${C - 4}" class="disk-total">${gb(total)}</text><text x="${C}" y="${C + 16}" class="disk-sub">${gs.length} groups</text></svg>
        <div class="disk-panel" id="disk-panel">${legend()}</div></div></div>`;
    const panel = $("#disk-panel");
    const bindPanel = () => {
      panel.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => action("delete", b.dataset.del, refresh)));
      panel.querySelectorAll("[data-act]").forEach((b) => (b.onclick = (ev) => { ev.preventDefault(); action(b.dataset.act, b.dataset.name, refresh); }));
      panel.querySelectorAll("[data-arch]").forEach((b) => (b.onclick = async () => { await api(`/experiments/${ep(b.dataset.arch)}`, { method: "PATCH", json: { archived: b.dataset.to === "1" } }); refresh(); }));
      panel.querySelectorAll("tr[data-e]").forEach((tr) => (tr.onclick = () => show(tr.dataset.e, null)));
      panel.querySelectorAll("tr[data-g]").forEach((tr) => (tr.onclick = () => show(null, tr.dataset.g)));
      panel.querySelectorAll("[data-delgroup]").forEach((b) => (b.onclick = async () => {
        try { await api(`/groups/${enc(b.dataset.delgroup)}`, { method: "DELETE" }); toast(`Group ${b.dataset.delgroup} deleted`); refresh(); } catch (err) { showError(err.message); }
      }));
      panel.querySelectorAll("[data-restore]").forEach((b) => (b.onclick = async () => {
        b.disabled = true; b.textContent = "importing…";
        try { await api(`/ignored-runs/${enc(b.dataset.restore)}`, { method: "DELETE" }); toast(`${b.dataset.restore} imported again`); } catch (err) { showError(err.message); }
        refresh();
      }));
    };
    // The panel keeps the last hovered slice (so its buttons can be reached); a click on the background resets it
    let shown = null;
    const show = (e, g) => {
      const key = e ? `e:${e}` : g ? `g:${g}` : null;
      if (key === shown) return;
      shown = key;
      top.querySelectorAll(".slice").forEach((p) => p.classList.toggle("on", (e && p.dataset.e === e) || (g && p.dataset.g === g) || (e && p.dataset.g === (rows.find((r) => r.name === e) || {}).group)));
      panel.innerHTML = e ? expPanel(rows.find((r) => r.name === e)) : g ? groupPanel(gs.find((x) => x.name === g)) : legend();
      bindPanel();
    };
    top.querySelectorAll(".slice").forEach((p) => {
      p.onpointerenter = () => show(p.dataset.e || null, p.dataset.e ? null : p.dataset.g);
      p.onclick = (ev) => { ev.stopPropagation(); show(p.dataset.e || null, p.dataset.e ? null : p.dataset.g); };
    });
    top.querySelector(".disk-pie").onclick = () => show(null, null);
    bindPanel();
    $("#st-refresh").onclick = refresh;

    // The table (all experiments, largest first)
    const busy = (r) => ["running", "preparing", "stopping", "creating"].includes(r.status);
    const colorOf = new Map(gs.map((g) => [g.name, g.color]));
    bottom.innerHTML = `<div class="card" style="padding:0">
        <div class="row" style="padding:14px 16px 6px"><h3 class="grow" style="margin:0">All experiments by size</h3></div>
        <div class="table-wrap" style="max-height:480px"><table><thead><tr><th>Experiment</th><th>Status</th><th class="n">Total</th><th class="n">Checkpoints</th><th class="n">Ledgers</th><th class="n">Code</th><th></th></tr></thead><tbody>
        ${st.experiments.map((r) => `<tr class="${r.archived ? "faint" : ""}"><td><span class="swatch" style="background:${colorOf.get(r.group) || "var(--axis)"}"></span><a href="#/exp/${ep(r.name)}">${esc(r.name)}</a>${r.kind === "imported" ? ` <span class="tag">import</span>` : ""}${r.archived ? ` <span class="small">archived</span>` : ""}</td>
          <td>${badge(r.status)}</td><td class="n num">${gb(r.total)}</td><td class="n num">${gb(r.checkpoints)}${r.n_checkpoints ? ` <span class="faint small">(${r.n_checkpoints})</span>` : ""}</td>
          <td class="n num">${gb(r.ledgers)}${r.n_ledgers ? ` <span class="faint small">(${r.n_ledgers})</span>` : ""}</td><td class="n num">${gb(r.worktree)}</td>
          <td style="white-space:nowrap">${busy(r) ? "" : `<button class="icon" title="Hide it from the lists (nothing is deleted) / show it again" data-arch="${esc(r.name)}" data-to="${r.archived ? 0 : 1}">${r.archived ? "Unarchive" : "Archive"}</button>
            <button class="icon danger" title="Delete it (asks what to remove)" data-del="${esc(r.name)}">Delete…</button>`}</td></tr>`).join("")}</tbody></table></div></div>`;
    bottom.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => action("delete", b.dataset.del, refresh)));
    bottom.querySelectorAll("[data-arch]").forEach((b) => (b.onclick = async () => {
      await api(`/experiments/${ep(b.dataset.arch)}`, { method: "PATCH", json: { archived: b.dataset.to === "1" } });
      refresh();
    }));
  }

  // --- start -------------------------------------------------------------------------------------------------------------
  refreshSched();
  route();
  window.expmgr = { api, route };
})();
