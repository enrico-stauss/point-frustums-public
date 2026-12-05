/* expmgr web UI: hash routes #/, #/exp/<name>/<tab>, #/compare?names=..., #/system */
(function () {
  "use strict";

  // --- utilities ------------------------------------------------------------------------------------------------------
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const enc = encodeURIComponent;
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
    document.querySelectorAll("header nav a").forEach((a) => a.classList.toggle("active",
      a.dataset.nav === (parts[0] === "compare" ? "compare" : parts[0] === "system" ? "system" : "experiments")));
    try {
      if (parts[0] === "exp" && parts[1]) await experimentPage(main, parts[1], parts[2] || "overview");
      else if (parts[0] === "compare") await comparePage(main, query);
      else if (parts[0] === "system") await systemPage(main);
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
      if (s.active.length) el.innerHTML = `${badge("running")} <a href="#/exp/${enc(s.active[0])}">${esc(s.active[0])}</a>${s.queue.length ? ` · ${s.queue.length} queued` : ""}`;
      else if (s.blocked_by_external) el.innerHTML = `<span class="badge stalled">waiting</span> for an external training to finish${s.queue.length ? ` · ${s.queue.length} queued` : ""}`;
      else el.innerHTML = `<span class="faint">idle${s.queue.length ? ` · ${s.queue.length} queued` : ""}</span>`;
      if (s.external_processes.length && s.active.length === 0 && !s.blocked_by_external) el.innerHTML += ` <span class="faint">· external training running</span>`;
    } catch (e) { /* offline */ }
  }
  setInterval(() => { if (document.visibilityState === "visible") refreshSched(); }, 10000);

  // --- experiments overview ---------------------------------------------------------------------------------------------
  async function experimentsPage(main) {
    main.innerHTML = `<div class="empty">Loading…</div>`;
    const state = { sort: "ended", dir: -1, filter: "", selected: new Set() };
    const draw = async () => {
      const [list, sys] = await Promise.all([api("/experiments"), api("/system")]);
      const running = list.filter((e) => (e.kind === "managed" && ["preparing", "running", "stopping"].includes(e.status)) || (e.kind === "imported" && e.alive));
      const queue = list.filter((e) => e.status === "queued").sort((a, b) => a.queue_pos - b.queue_pos);
      const drafts = list.filter((e) => ["draft", "error", "creating"].includes(e.status));
      const history = list.filter((e) => !running.includes(e) && !queue.includes(e) && !drafts.includes(e));
      const focused = document.activeElement && document.activeElement.id === "hist-filter";
      main.innerHTML = `
        <div class="row section"><h1 class="grow">Experiments</h1>
          <button class="primary" id="new-exp">＋ New experiment</button></div>
        <div class="section"><div class="section-head"><h2>Running</h2></div>
          <div class="grid2" id="running">${running.map(runningCard).join("") || `<div class="empty">Nothing is running.</div>`}</div></div>
        <div class="section"><div class="section-head"><h2>Queue</h2><span class="hint">${queueHint(sys, queue)}</span></div>
          <ol class="queue" id="queue">${queue.map(queueItem).join("") || `<div class="empty">Empty. Start a draft to queue it.</div>`}</ol></div>
        <div class="section"><div class="section-head"><h2>Drafts</h2><span class="hint">Edit config and code in the worktree, then start.</span></div>
          <div class="grid2">${drafts.map(draftCard).join("") || `<div class="empty">No drafts.</div>`}</div></div>
        <div class="section"><div class="section-head"><h2>History</h2>
          <input id="hist-filter" placeholder="Filter…" value="${esc(state.filter)}" style="max-width:220px">
          <button id="cmp-btn" ${state.selected.size < 1 ? "disabled" : ""}>Compare ${state.selected.size || ""}</button></div>
          <div class="card" style="padding:0">${historyTable(history, state)}</div></div>`;
      if (focused) { const f = $("#hist-filter"); f.focus(); f.setSelectionRange(f.value.length, f.value.length); }
      $("#new-exp").onclick = () => newExperimentDialog({});
      bindQueue($("#queue"), queue.map((e) => e.name), draw);
      main.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", (ev) => { ev.preventDefault(); action(b.dataset.act, b.dataset.name, draw); }));
      $("#hist-filter").oninput = (ev) => { state.filter = ev.target.value; draw(); };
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
    if (sys.active.length) return `Starts after ${esc(sys.active[0])}. Drag to reorder.`;
    if (sys.blocked_by_external) return `Waiting for ${sys.external_processes.map((p) => `${p.kind} ${p.pid}`).join(", ")} outside of expmgr (see System). Drag to reorder.`;
    return "Starting… Drag to reorder.";
  }

  function progressBlock(e) {
    const p = e.progress || {};
    const frac = p.fraction ?? 0;
    const epoch = p.epoch !== null && p.epoch !== undefined ? `${p.epoch + 1}/${p.max_epochs ?? "?"}` : "–";
    const etaLeft = p.eta ? p.eta - now() : null;
    return `
      <div class="progress ${phaseOf(e) === "finished" ? "done" : ""}"><div style="width:${(frac * 100).toFixed(1)}%"></div></div>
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
    const parts = [];
    if (s.nds) parts.push(`NDS <b class="num">${num(s.nds.last)}</b>`);
    if (s.map) parts.push(`mAP <b class="num">${num(s.map.last)}</b>`);
    if (s.val_loss) parts.push(`val loss <b class="num">${num(s.val_loss.last, 3)}</b>`);
    return parts.length ? `<div class="small muted">${parts.join(" · ")}</div>` : "";
  }

  function runningCard(e) {
    const stop = e.kind === "managed" ? `<button class="icon danger" data-act="stop" data-name="${esc(e.name)}" title="Stop (SIGINT)">Stop</button>` : `<span class="tag">external</span>`;
    return `<div class="card exp-card">
      <div class="title">${badge(phaseOf(e))}<a href="#/exp/${enc(e.name)}">${esc(e.name)}</a><span class="grow"></span>${stop}</div>
      ${e.description ? `<div class="desc">${esc(e.description)}</div>` : ""}
      ${progressBlock(e)}${metricLine(e)}</div>`;
  }

  function queueItem(e, i) {
    return `<li data-name="${esc(e.name)}">
      <span class="handle" title="Drag to reorder" aria-label="Drag to reorder">⠿</span>
      <span class="pos">${i + 1}</span>
      <a class="name grow" href="#/exp/${enc(e.name)}">${esc(e.name)}</a>
      <span class="faint small hide-phone">${esc(e.description || "")}</span>
      <button class="icon" data-act="up" data-name="${esc(e.name)}" title="Move up" aria-label="Move up">↑</button>
      <button class="icon" data-act="down" data-name="${esc(e.name)}" title="Move down" aria-label="Move down">↓</button>
      <button class="icon" data-act="unqueue" data-name="${esc(e.name)}" title="Back to drafts">Unqueue</button></li>`;
  }

  function draftCard(e) {
    const err = e.status === "error" ? `<div class="msg err small">${esc((e.error || "").slice(0, 400))}</div>` : "";
    const busy = e.status === "creating" || e.busy;
    return `<div class="card exp-card">
      <div class="title">${badge(e.busy && e.status === "draft" ? "validating" : e.status)}<a href="#/exp/${enc(e.name)}">${esc(e.name)}</a></div>
      ${e.description ? `<div class="desc">${esc(e.description)}</div>` : ""}
      <div class="small faint">${e.parent ? "fork of " + esc(e.parent) + " · " : ""}${esc(e.branch || "")} · created ${ago(e.created)}</div>${err}
      <div class="row"><a class="btn" href="#/exp/${enc(e.name)}/config">Config</a>
        <button class="primary" data-act="start" data-name="${esc(e.name)}" ${busy || e.status === "error" ? "disabled" : ""}>▶ Start</button>
        <span class="grow"></span>
        <button class="icon danger" data-act="delete" data-name="${esc(e.name)}" ${busy ? "disabled" : ""}>Delete</button></div></div>`;
  }

  function historyTable(list, state) {
    const f = state.filter.toLowerCase();
    const rows = list.filter((e) => !f || e.name.toLowerCase().includes(f) || (e.description || "").toLowerCase().includes(f));
    const key = {
      name: (e) => e.name,
      ended: (e) => e.ended || (e.progress && e.progress.last_beat) || e.created,
      nds: (e) => e.summary?.nds?.last ?? -1,
      map: (e) => e.summary?.map?.last ?? -1,
      loss: (e) => e.summary?.val_loss?.last ?? 1e9,
      epochs: (e) => e.progress?.epoch ?? -1,
    }[state.sort];
    rows.sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * state.dir; });
    const bestNds = Math.max(...rows.map((e) => e.summary?.nds?.last ?? -1));
    const th = (k, label, cls = "") => `<th class="sortable ${cls}" data-sort="${k}">${label}${state.sort === k ? (state.dir < 0 ? " ↓" : " ↑") : ""}</th>`;
    if (!rows.length) return `<div class="empty" style="padding:14px">No runs.</div>`;
    return `<div class="table-wrap"><table><thead><tr><th></th>${th("name", "Name")}<th>Status</th>${th("ended", "Ended")}${th("epochs", "Epochs", "n")}
      ${th("nds", "NDS", "n")}<th class="n">best</th>${th("map", "mAP", "n")}${th("loss", "Val loss", "n")}</tr></thead><tbody>
      ${rows.map((e) => {
        const s = e.summary || {}, p = e.progress || {};
        return `<tr><td><input type="checkbox" data-sel="${esc(e.name)}" ${state.selected.has(e.name) ? "checked" : ""} aria-label="Select ${esc(e.name)}"></td>
          <td><a href="#/exp/${enc(e.name)}">${esc(e.name)}</a>${e.kind === "imported" ? ` <span class="tag">tb</span>` : ""}</td>
          <td>${badge(phaseOf(e))}</td><td class="small muted">${clock(e.ended || p.last_beat)}</td>
          <td class="n">${p.epoch !== null && p.epoch !== undefined ? p.epoch + 1 : "–"}/${p.max_epochs ?? "–"}</td>
          <td class="n ${s.nds && s.nds.last === bestNds ? "best" : ""}">${num(s.nds?.last)}</td><td class="n muted">${num(s.nds?.best)}</td>
          <td class="n">${num(s.map?.last)}</td><td class="n">${num(s.val_loss?.last, 3)}</td></tr>`;
      }).join("")}</tbody></table></div>`;
  }

  async function action(act, name, after) {
    try {
      if (act === "start") {
        const r = await api(`/experiments/${enc(name)}/start`, { method: "POST" });
        toast(`Validating the config of ${name}…`);
        if (after) after();
        const job = await waitJob(r.job);
        if (job.status === "done") toast(`${name} is queued`);
        else showError(`The config of ${name} is invalid — not started`, job.log);
      } else if (act === "stop") {
        if (!confirm(`Stop ${name}? Lightning shuts down gracefully (SIGINT).`)) return;
        const r = await api(`/experiments/${enc(name)}/stop`, { method: "POST" });
        toast(`${name}: ${r.result}`);
      } else if (act === "unqueue") {
        await api(`/experiments/${enc(name)}/stop`, { method: "POST" });
        toast(`${name} is a draft again`);
      } else if (act === "delete") {
        const choice = await deleteDialog(name);
        if (!choice) return;
        await api(`/experiments/${enc(name)}${choice.withRun ? "?run=1" : ""}`, { method: "DELETE" });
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

  function deleteDialog(name) {
    return new Promise((resolve) => {
      const d = document.createElement("dialog");
      d.innerHTML = `<div class="dlg-head"><b>Delete ${esc(name)}?</b></div>
        <div class="dlg-body"><p style="margin:0">This removes its worktree, <b>including uncommitted code changes</b>. The branch <code>exp/${esc(name)}</code> is kept.</p>
          <label class="check"><input type="checkbox" id="del-run"> Also delete the run directory (logs, checkpoints, metrics)</label></div>
        <div class="dlg-foot"><button id="del-no">Cancel</button><button class="primary danger" id="del-yes" style="background:var(--critical);border-color:var(--critical);color:#fff">Delete</button></div>`;
      document.body.append(d);
      let result = null;
      d.querySelector("#del-no").onclick = () => d.close();
      d.querySelector("#del-yes").onclick = () => { result = { withRun: d.querySelector("#del-run").checked }; d.close(); };
      d.addEventListener("close", () => { d.remove(); resolve(result); });
      d.showModal();
    });
  }

  function showError(title, detail) {
    const d = document.createElement("dialog");
    d.innerHTML = `<div class="dlg-head"><b>${esc(title)}</b></div><div class="dlg-body">${detail ? `<pre class="log" style="max-height:50vh">${esc(detail)}</pre>` : ""}</div>
      <div class="dlg-foot"><button class="primary">Close</button></div>`;
    document.body.append(d);
    d.querySelector("button").onclick = () => d.close();
    d.addEventListener("close", () => d.remove());
    d.showModal();
  }

  /* Drag to reorder with pointer events (works with touch, unlike HTML5 drag and drop on iOS) */
  function bindQueue(ol, names, after) {
    if (!ol) return;
    ol.querySelectorAll(".handle").forEach((handle) => {
      handle.addEventListener("pointerdown", (ev) => {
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
      });
    });
  }

  // --- new experiment dialog ----------------------------------------------------------------------------------------------
  async function newExperimentDialog({ parent }) {
    const [list, files, refs] = await Promise.all([api("/experiments"), api("/config-files"), api("/refs")]);
    const d = document.createElement("dialog");
    const mode = { v: parent ? "fork" : "fork" };
    d.innerHTML = `
      <div class="dlg-head"><b>New experiment</b></div>
      <form class="dlg-body" id="nf" autocomplete="off">
        <label class="field">Name <input name="name" required pattern="[A-Za-z0-9][A-Za-z0-9._\\-]{0,79}" placeholder="e.g. cmp-max-ub4-lb2" autofocus>
          <span class="faint">The branch becomes <code>exp/&lt;name&gt;</code>, the worktree <code>training_logs/experiments/&lt;name&gt;/code</code>.</span></label>
        <div class="field">Start from
          <div class="seg" id="mode"><button type="button" data-m="fork">Fork an experiment</button><button type="button" data-m="files">Config files</button><button type="button" data-m="base">Base config</button></div></div>
        <div data-show="fork"><label class="field">Experiment (its config; its code if it is managed)
          <select name="parent">${list.map((e) => `<option value="${esc(e.name)}" ${e.name === parent ? "selected" : ""}>${esc(e.name)}${e.kind === "imported" ? " (TensorBoard run: config only)" : ""}</option>`).join("")}</select></label></div>
        <div data-show="files"><div class="field">Overlays on <code>configs/point_frustums.yaml</code> (in this order)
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
      <div class="dlg-foot"><button type="button" id="nf-cancel">Cancel</button><button class="primary" type="submit" form="nf" id="nf-ok">Create</button></div>`;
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
    $("#nf", d).onsubmit = async (ev) => {
      ev.preventDefault();
      const f = ev.target, msg = $("#nf-msg", d), ok = $("#nf-ok", d);
      const options = {};
      if (f.val.value.trim()) options.EXPMGR_VAL_SAMPLES = f.val.value.trim();
      if (f.train.value.trim()) options.EXPMGR_TRAIN_PC_EVERY = f.train.value.trim();
      if (f.maxp.value.trim()) options.EXPMGR_MAX_POINTS = f.maxp.value.trim();
      const body = { name: f.name.value.trim(), description: f.description.value.trim(), options };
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
          toast(`${body.name} created — edit its config and code, then start`);
          location.hash = `#/exp/${enc(body.name)}/config`;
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
    const e = await api(`/experiments/${enc(name)}`);
    const managed = e.kind === "managed";
    const tabs = TABS.filter(([t]) => managed || !["code"].includes(t));
    main.innerHTML = `
      <div class="exp-head"><h1>${esc(e.name)}</h1>${badge(phaseOf(e))}${e.kind === "imported" ? `<span class="tag">TensorBoard import</span>` : `<span class="tag mono">${esc(e.branch || "")}</span>`}
        <div class="actions" id="actions"></div></div>
      ${e.description ? `<div class="muted small" style="margin-top:4px">${esc(e.description)}</div>` : ""}
      <nav class="tabs">${tabs.map(([t, l]) => `<a href="#/exp/${enc(name)}/${t}" class="${t === tab ? "active" : ""}">${l}</a>`).join("")}</nav>
      <div id="tab"></div>`;
    const actions = $("#actions");
    const btns = [];
    if (managed && ["draft"].includes(e.status)) btns.push(`<button class="primary" data-act="start" data-name="${esc(name)}" ${e.busy ? "disabled" : ""}>▶ Start</button>`);
    if (e.status === "queued") btns.push(`<button data-act="unqueue" data-name="${esc(name)}">Unqueue</button>`);
    if (["running", "preparing", "stopping"].includes(e.status)) btns.push(`<button class="danger" data-act="stop" data-name="${esc(name)}">Stop</button>`);
    btns.push(`<button id="fork">Fork…</button>`);
    if (!["running", "preparing", "stopping", "creating"].includes(e.status)) {
      btns.push(`<button id="archive">${e.archived ? "Unarchive" : "Archive"}</button>`);
      if (managed) btns.push(`<button class="danger" data-act="delete" data-name="${esc(name)}">Delete</button>`);
    }
    actions.innerHTML = btns.join("");
    actions.querySelectorAll("[data-act]").forEach((b) => (b.onclick = () => action(b.dataset.act, name, () => route())));
    $("#fork").onclick = () => newExperimentDialog({ parent: name });
    const arch = $("#archive");
    if (arch) arch.onclick = async () => { await api(`/experiments/${enc(name)}`, { method: "PATCH", json: { archived: !e.archived } }); toast(e.archived ? "Unarchived" : "Archived (hidden from the list)"); route(); };
    const el = $("#tab");
    const pages = { overview: overviewTab, config: configTab, metrics: metricsTab, pointclouds: pointcloudsTab, images: imagesTab, log: logTab, code: codeTab };
    await (pages[tab] || overviewTab)(el, e);
  }

  // Overview
  async function overviewTab(el, e) {
    const draw = (e) => {
      const p = e.progress;
      const failed = e.error ? `<div class="msg err"><b>Error</b><pre>${esc(e.error)}</pre></div>` : "";
      const opts = e.options || {};
      const editable = e.kind === "managed" && !["running", "preparing", "stopping"].includes(e.status);
      el.innerHTML = `
        ${failed}
        ${p ? `<div class="card section">${progressBlock(e)}${metricLine(e) ? `<div style="margin-top:8px">${metricLine(e)}</div>` : ""}</div>` : ""}
        <div class="grid2 section">
          <div class="card"><h3>Details</h3><dl class="kv">
            <dt>Kind</dt><dd>${esc(e.kind)}</dd>
            ${e.parent ? `<dt>Parent</dt><dd><a href="#/exp/${enc(e.parent)}">${esc(e.parent)}</a></dd>` : ""}
            ${e.base_ref ? `<dt>Base</dt><dd><span class="mono">${esc(e.base_ref)}</span> <span class="faint mono">${esc((e.base_commit || "").slice(0, 10))}</span></dd>` : ""}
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
            <div class="row" style="margin-top:6px"><button id="save-desc">Save notes</button></div>
            ${e.kind === "managed" ? `<h3 style="margin-top:14px">Options</h3>
            <div class="row">
              <label class="field">Val samples <input id="o-val" value="${esc(opts.EXPMGR_VAL_SAMPLES ?? "")}" placeholder="0,1000,2000" ${editable ? "" : "disabled"}></label>
              <label class="field">Train every n steps <input id="o-train" value="${esc(opts.EXPMGR_TRAIN_PC_EVERY ?? "")}" placeholder="2000" ${editable ? "" : "disabled"}></label>
              <label class="field">Max points <input id="o-max" value="${esc(opts.EXPMGR_MAX_POINTS ?? "")}" placeholder="60000" ${editable ? "" : "disabled"}></label></div>
            <label class="check small" style="margin-top:8px"><input type="checkbox" id="o-ignore" ${opts.ignore_external ? "checked" : ""} ${editable ? "" : "disabled"}> Start even while a training outside of expmgr runs (e.g. a small CPU debug run)</label>
            ${editable ? `<div class="row" style="margin-top:6px"><button id="save-opts">Save options</button></div>` : ""}` : ""}
          </div></div>
        ${e.jobs && e.jobs.length ? `<div class="card section"><h3>Jobs</h3>${e.jobs.map((j) => `<details><summary>${badge(j.status === "done" ? "finished" : j.status === "failed" ? "failed" : "running")} ${esc(j.kind)} <span class="faint small">${clock(j.created)}</span></summary><pre class="log" style="margin-top:6px">${esc(j.log)}</pre></details>`).join("")}</div>` : ""}`;
      $("#save-desc").onclick = async () => {
        await api(`/experiments/${enc(e.name)}`, { method: "PATCH", json: { description: $("#desc").value } });
        toast("Notes saved");
      };
      const so = $("#save-opts");
      if (so) so.onclick = async () => {
        const o = {};
        for (const [id, k] of [["o-val", "EXPMGR_VAL_SAMPLES"], ["o-train", "EXPMGR_TRAIN_PC_EVERY"], ["o-max", "EXPMGR_MAX_POINTS"]]) if ($("#" + id).value.trim()) o[k] = $("#" + id).value.trim();
        if ($("#o-ignore").checked) o.ignore_external = true;
        try { await api(`/experiments/${enc(e.name)}`, { method: "PATCH", json: { options: o } }); toast("Saved"); } catch (err) { showError(err.message); }
      };
    };
    draw(e);
    if (["running", "preparing", "stopping", "queued", "creating"].includes(e.status) || e.alive) {
      every(5000, async () => {
        if (document.activeElement && ["desc", "o-val", "o-train", "o-max"].includes(document.activeElement.id)) return;
        const fresh = await api(`/experiments/${enc(e.name)}`);
        if (fresh.status !== e.status) route(); else draw(fresh);
      });
    }
  }

  // Config editor
  async function configTab(el, e) {
    const text = await api(`/experiments/${enc(e.name)}/config`);
    const editable = e.kind === "managed" && ["draft", "queued", "error"].includes(e.status) && !e.busy;
    el.innerHTML = `
      <div class="row section">
        ${editable ? `<button class="primary" id="save">Save</button><button id="validate">Validate</button>${e.status === "draft" ? `<button id="save-start">Save &amp; start</button>` : ""}<button id="revert">Revert</button>` : `<span class="muted small">${e.kind === "imported" ? "The config this TensorBoard run was started with (read-only). Fork it to run it again." : "Read-only: the experiment has been started. Fork it to change the config."}</span>`}
        <span id="dirty" class="badge stalled" hidden>unsaved</span><span class="grow"></span>
        ${e.parent && e.kind === "managed" ? `<button id="show-diff">Diff to ${esc(e.parent)}</button>` : ""}</div>
      <div id="cfg-msg"></div>
      <div class="editor"><div class="gutter" id="gutter"></div><textarea id="cfg" spellcheck="false" autocapitalize="off" autocomplete="off" ${editable ? "" : "readonly"}></textarea></div>`;
    const ta = $("#cfg"), gutter = $("#gutter"), dirty = $("#dirty");
    ta.value = text;
    let saved = text;
    const lines = () => { gutter.textContent = Array.from({ length: ta.value.split("\n").length }, (_, i) => i + 1).join("\n"); };
    lines();
    ta.addEventListener("scroll", () => (gutter.scrollTop = ta.scrollTop));
    ta.addEventListener("input", () => { lines(); dirty.hidden = ta.value === saved; });
    ta.addEventListener("keydown", (ev) => {
      if (ev.key === "Tab" && !ta.readOnly) {
        ev.preventDefault();
        const s = ta.selectionStart, en = ta.selectionEnd;
        ta.setRangeText("  ", s, en, "end");
        ta.dispatchEvent(new Event("input"));
      }
      if ((ev.metaKey || ev.ctrlKey) && ev.key === "s") { ev.preventDefault(); save(); }
    });
    dirtyCheck = () => ta.value !== saved;
    const msg = (cls, html) => ($("#cfg-msg").innerHTML = html ? `<div class="msg ${cls}">${html}</div>` : "");
    const save = async () => {
      try {
        await api(`/experiments/${enc(e.name)}/config`, { method: "PUT", text: ta.value });
        saved = ta.value; dirty.hidden = true; msg("ok", "Saved."); return true;
      } catch (err) { msg("err", esc(err.message)); return false; }
    };
    if (editable) {
      $("#save").onclick = save;
      $("#revert").onclick = () => { ta.value = saved; ta.dispatchEvent(new Event("input")); };
      $("#validate").onclick = async () => {
        if (!(await save())) return;
        msg("info", "Validating with LightningCLI (--print_config)…");
        try {
          const r = await api(`/experiments/${enc(e.name)}/validate`, { method: "POST" });
          const job = await waitJob(r.job);
          job.status === "done" ? msg("ok", "The config is valid.") : msg("err", `Invalid config<pre>${esc(job.log)}</pre>`);
        } catch (err) { msg("err", esc(err.message)); }
      };
      const ss = $("#save-start");
      if (ss) ss.onclick = async () => {
        if (!(await save())) return;
        msg("info", "Validating, then queueing…");
        try {
          const r = await api(`/experiments/${enc(e.name)}/start`, { method: "POST" });
          const job = await waitJob(r.job);
          if (job.status === "done") { toast(`${e.name} is queued`); dirtyCheck = null; location.hash = "#/"; }
          else msg("err", `Invalid config — not started<pre>${esc(job.log)}</pre>`);
        } catch (err) { msg("err", esc(err.message)); }
      };
    }
    const sd = $("#show-diff");
    if (sd) sd.onclick = async () => {
      const d = await api(`/experiments/${enc(e.name)}/diff`);
      showDiff(`Config: ${e.parent} → ${e.name}`, d.config || "(identical)");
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
  function groupTags(tags) {
    const names = tags.map((t) => t.name);
    const set = new Set(names);
    const charts = new Map(); // key -> {title, tags: [{tag, split}]}
    for (const n of names) {
      if (n === "epoch") continue;
      const m = n.match(/^(.*)\/(train|val)$/);
      const base = m ? m[1] : n;
      if (!charts.has(base)) charts.set(base, { key: base, title: base, tags: [] });
      charts.get(base).tags.push({ tag: n, split: m ? m[2] : null });
    }
    const key = [];
    for (const k of ["Metric/NDS", "Metric/mAP", "Loss/sum"]) if (charts.has(k)) key.push(charts.get(k));
    const lr = [...charts.keys()].find((k) => k.startsWith("lr-"));
    if (lr) key.push(charts.get(lr));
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

  async function metricsTab(el, e) {
    let tags;
    try { tags = await api(`/experiments/${enc(e.name)}/tags`); } catch (err) { el.innerHTML = `<div class="empty">No metrics yet.</div>`; return; }
    if (!tags.length) { el.innerHTML = `<div class="empty">No metrics yet.</div>`; return; }
    const g = groupTags(tags);
    const all = (await api("/experiments")).filter((x) => x.name !== e.name && x.metrics_db);
    const st = { x: "epoch", smooth: 0.6, compare: [], robust: true };
    el.innerHTML = `
      <div class="row section">
        <div class="seg" id="xaxis"><button data-x="epoch" class="on">Epochs</button><button data-x="step">Steps</button></div>
        <label class="check small">Smoothing (train) <input type="range" id="smooth" min="0" max="0.95" step="0.05" value="0.6" style="width:110px"></label>
        <label class="check small"><input type="checkbox" id="robust" checked> Ignore outliers</label>
        <span class="grow"></span>
        <details style="position:relative"><summary class="btn" style="list-style:none">Compare with… <span id="cmp-n" class="faint"></span></summary>
          <div class="card" style="position:absolute; right:0; z-index:10; width:min(360px, 90vw); margin-top:4px">
            <input id="cmp-filter" placeholder="Filter…" style="width:100%; margin-bottom:6px">
            <div class="multi" id="cmp-list" style="max-height:300px">${all.map((x) => `<label class="check"><input type="checkbox" value="${esc(x.name)}"> ${esc(x.name)} <span class="faint small">${x.summary?.nds ? "NDS " + num(x.summary.nds.last) : ""}</span></label>`).join("")}</div></div></details>
      </div>
      <div class="charts" id="key"></div>
      ${g.classes.length ? `<details class="group" id="perclass"><summary>Per class <span class="faint">(last validation)</span></summary><div class="card" style="padding:0" id="perclass-body"></div></details>` : ""}
      ${[...g.groups.entries()].map(([name, charts]) => `<details class="group" data-group="${esc(name)}"><summary>${esc(name)} <span class="faint">(${charts.length})</span></summary><div class="charts"></div></details>`).join("")}`;
    const instances = [];
    onCleanup(() => instances.forEach((c) => c.destroy()));
    const loaded = new Map(); // container -> charts

    async function fill(container, charts) {
      const names = [e.name, ...st.compare];
      const tagList = [...new Set(charts.flatMap((c) => c.tags.map((t) => t.tag)))];
      const data = await api(`/compare?names=${names.map(enc).join(",")}&tags=${tagList.map(enc).join(",")}`);
      container.querySelectorAll(".chart-card").forEach((n) => n.remove());
      const made = [];
      for (const c of charts) {
        const card = document.createElement("div");
        card.className = "card chart-card";
        card.innerHTML = `<div class="chart-title">${esc(c.title)}</div><div></div>`;
        container.append(card);
        const series = [];
        names.forEach((n, ni) => {
          const d = data[n];
          if (!d) return;
          const spe = d.steps_per_epoch;
          for (const { tag, split } of c.tags) {
            const raw = d.series[tag];
            if (!raw || !raw.length) continue;
            let pts = raw.map(([s, , v]) => [st.x === "epoch" && spe ? s / spe : s, v]);
            if (split === "train") pts = Charts.smooth(pts, st.smooth);
            const single = names.length === 1;
            series.push({
              label: single ? (split || tag) : n,
              tip: single ? (split || tag) : `${n}${split ? " · " + split : ""}`,
              color: single ? color(split === "train" ? 1 : 0) : color(ni),
              dash: !single && split === "train",
              width: split === "train" ? 1.5 : 2,
              alpha: split === "train" && !single ? 0.75 : 1,
              noMarkers: split === "train",
              points: pts,
            });
          }
        });
        if (names.length > 1) card.querySelector(".chart-title").insertAdjacentHTML("beforeend", `<span class="sub">val solid · train dashed</span>`);
        const chart = new Charts.LineChart(card.lastElementChild, { series, xLabel: st.x === "epoch" ? "epoch" : "step", robust: st.robust });
        made.push(chart);
        instances.push(chart);
      }
      loaded.set(container, { charts, made });
    }

    async function perClass() {
      const body = $("#perclass-body");
      if (!body) return;
      const metrics = ["AP", "ATE", "ASE", "AOE", "AVE", "AAE"];
      const tagsWanted = g.classes.flatMap((c) => metrics.map((m) => `Metric/${m}/${c}`)).filter(g.has);
      const data = await api(`/experiments/${enc(e.name)}/scalars?tags=${tagsWanted.map(enc).join(",")}&max_points=0`);
      const last = (t) => { const s = data[t]; return s && s.length ? s[s.length - 1][2] : null; };
      body.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Class</th>${metrics.map((m) => `<th class="n">${m}</th>`).join("")}</tr></thead><tbody>
        ${g.classes.map((c) => `<tr><td>${esc(c)}</td>${metrics.map((m) => `<td class="n">${num(last(`Metric/${m}/${c}`), 3)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    }

    const keyEl = $("#key");
    await fill(keyEl, g.key);
    el.querySelectorAll("details[data-group]").forEach((det) => det.addEventListener("toggle", () => {
      if (det.open && !loaded.has(det.lastElementChild)) fill(det.lastElementChild, g.groups.get(det.dataset.group));
    }));
    const pc = $("#perclass");
    if (pc) pc.addEventListener("toggle", () => { if (pc.open) perClass(); });

    const refill = async () => {
      instances.splice(0).forEach((c) => c.destroy());
      const containers = [...loaded.keys()];
      loaded.clear();
      for (const c of containers) {
        const charts = c === keyEl ? g.key : g.groups.get(c.parentElement.dataset.group);
        await fill(c, charts);
      }
    };
    el.querySelectorAll("#xaxis button").forEach((b) => (b.onclick = () => {
      st.x = b.dataset.x; el.querySelectorAll("#xaxis button").forEach((x) => x.classList.toggle("on", x === b)); refill();
    }));
    let t = null;
    $("#smooth").oninput = (ev) => { st.smooth = +ev.target.value; clearTimeout(t); t = setTimeout(refill, 150); };
    $("#robust").onchange = (ev) => { st.robust = ev.target.checked; refill(); };
    $("#cmp-filter").oninput = (ev) => el.querySelectorAll("#cmp-list label").forEach((l) => (l.hidden = !l.textContent.toLowerCase().includes(ev.target.value.toLowerCase())));
    el.querySelectorAll("#cmp-list input").forEach((cb) => (cb.onchange = () => {
      st.compare = [...el.querySelectorAll("#cmp-list input:checked")].map((x) => x.value).slice(0, 7);
      $("#cmp-n").textContent = st.compare.length ? `(${st.compare.length})` : "";
      refill();
    }));
    if (e.alive) every(30000, refill);
  }

  // Point clouds
  const frameCache = new Map();
  async function loadFrame(name, id) {
    const key = name + "/" + id;
    if (frameCache.has(key)) { const v = frameCache.get(key); frameCache.delete(key); frameCache.set(key, v); return v; }
    const [res, boxes] = await Promise.all([
      api(`/experiments/${enc(name)}/pointclouds/${id}/points`, { raw: true }),
      api(`/experiments/${enc(name)}/pointclouds/${id}/boxes`),
    ]);
    const frame = { points: await res.arrayBuffer(), boxes: boxes.boxes || {}, meta: boxes.meta || {}, n: boxes.n_points };
    frameCache.set(key, frame);
    while (frameCache.size > 8) frameCache.delete(frameCache.keys().next().value);
    return frame;
  }

  async function pointcloudsTab(el, e) {
    const list = await api(`/experiments/${enc(e.name)}/pointclouds`);
    const byTag = new Map();
    for (const f of list) { if (!byTag.has(f.tag)) byTag.set(f.tag, []); byTag.get(f.tag).push(f); }
    const tags = [...byTag.keys()].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const ckpts = e.kind === "managed" ? await api(`/experiments/${enc(e.name)}/checkpoints`).catch(() => []) : [];
    el.innerHTML = `
      <div class="viewer-wrap">
        <div class="viewer" id="viewer"><div class="overlay" id="ov"></div>
          <div class="hud"><button class="icon" id="v-3d">3D</button><button class="icon" id="v-bev">BEV</button></div>
          ${list.length ? "" : `<div class="loading">No point clouds logged yet. Validation samples are logged at every validation, training frames every n steps (Overview → logging options); or render one from a checkpoint.</div>`}</div>
        <div class="side">
          <div class="card"><h3>Frame</h3>
            <select id="pc-tag" style="width:100%">${tags.map((t) => `<option>${esc(t)}</option>`).join("")}</select>
            <div style="margin-top:8px"><input type="range" id="pc-step" min="0" max="0" value="0"></div>
            <div class="small muted num" id="pc-step-label"></div>
            <div class="small faint" id="pc-info" style="margin-top:6px"></div></div>
          <div class="card"><h3>Display</h3>
            <label class="field">Color by <select id="pc-mode"><option value="0">Height</option><option value="1">Intensity</option><option value="2">Range</option><option value="3">Gray</option></select></label>
            <label class="field" style="margin-top:6px">Point size <input type="range" id="pc-size" min="1" max="6" step="0.5" value="2"></label>
            <div class="row" style="margin-top:6px"><label class="check"><input type="checkbox" id="pc-gt" checked><span class="swatch" style="background:#2fd65a"></span>Targets</label>
              <label class="check"><input type="checkbox" id="pc-det" checked><span class="swatch" style="background:#ff8a3d"></span>Detections</label></div>
            <label class="field" style="margin-top:6px">Min. score <span class="num" id="pc-score-v">0.30</span><input type="range" id="pc-score" min="0" max="1" step="0.05" value="0.3"></label>
            <div id="pc-classes" class="row small" style="margin-top:6px"></div>
            <div class="small faint" id="pc-counts" style="margin-top:6px"></div></div>
          ${e.kind === "managed" ? `<div class="card"><h3>Render from checkpoint</h3>
            <label class="field">Checkpoint <select id="r-ckpt">${ckpts.map((c) => `<option value="${esc(c.path)}">${esc(c.path)}</option>`).join("") || "<option value=''>none yet</option>"}</select></label>
            <div class="row" style="margin-top:6px"><label class="field grow">Samples <input id="r-idx" value="0,1000" inputmode="numeric"></label>
              <label class="field">Split <select id="r-split"><option>val</option><option>train</option></select></label></div>
            <div class="row" style="margin-top:8px"><button id="r-go" ${ckpts.length ? "" : "disabled"}>Render (CPU)</button><span class="small faint" id="r-msg"></span></div></div>` : ""}
        </div></div>`;
    if (!list.length && e.kind !== "managed") return;
    let viewer;
    try { viewer = new PointViewer($("#viewer")); } catch (err) { $("#viewer").innerHTML = `<div class="loading">${esc(err.message)}</div>`; return; }
    onCleanup(() => viewer.destroy());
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
    $("#pc-mode").onchange = (ev) => viewer.update({ mode: +ev.target.value });
    $("#pc-size").oninput = (ev) => viewer.update({ size: +ev.target.value });
    $("#pc-gt").onchange = (ev) => { viewer.update({ gt: ev.target.checked }); counts(); };
    $("#pc-det").onchange = (ev) => { viewer.update({ det: ev.target.checked }); counts(); };
    $("#pc-score").oninput = (ev) => { $("#pc-score-v").textContent = (+ev.target.value).toFixed(2); viewer.update({ minScore: +ev.target.value }); counts(); };
    const go = $("#r-go");
    if (go) go.onclick = async () => {
      go.disabled = true;
      $("#r-msg").textContent = "rendering on the CPU…";
      try {
        const r = await api(`/experiments/${enc(e.name)}/render`, { method: "POST", json: { ckpt: $("#r-ckpt").value, indices: $("#r-idx").value, split: $("#r-split").value } });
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
  async function imagesTab(el, e) {
    const list = await api(`/experiments/${enc(e.name)}/images`);
    if (!list.length) { el.innerHTML = `<div class="empty">No images.</div>`; return; }
    const tags = [...new Set(list.map((i) => i.tag))].sort();
    el.innerHTML = `<div class="row section"><select id="img-tag"><option value="">All tags (${list.length})</option>${tags.map((t) => `<option>${esc(t)}</option>`).join("")}</select></div><div class="images" id="imgs"></div>`;
    const draw = () => {
      const t = $("#img-tag").value;
      $("#imgs").innerHTML = list.filter((i) => !t || i.tag === t).slice(0, 60).map((i) => `<figure><img loading="lazy" src="/api/experiments/${enc(e.name)}/images/${i.id}" alt="${esc(i.tag)}"><figcaption>${esc(i.tag)} · step ${i.step}</figcaption></figure>`).join("");
    };
    $("#img-tag").onchange = draw;
    draw();
  }

  // Log
  async function logTab(el, e) {
    let bytes = 60000;
    el.innerHTML = `<div class="row section"><button id="more">Load more</button><label class="check"><input type="checkbox" id="follow" ${e.alive ? "checked" : ""}> Follow</label><span class="grow"></span><span class="small faint mono" id="log-path"></span></div><pre class="log" id="log"></pre>`;
    const pre = $("#log");
    const load = async () => {
      const r = await api(`/experiments/${enc(e.name)}/log?bytes=${bytes}`).catch(() => ({ text: "" }));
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
    const d = await api(`/experiments/${enc(e.name)}/diff`);
    el.innerHTML = `
      <p class="muted small">Changes against the base <span class="mono">${esc(e.base_ref || "")} ${esc((d.base_commit || "").slice(0, 10))}</span>, including uncommitted work in <span class="mono">${esc(e.worktree || "")}</span>. ${e.snapshot_commit ? "At start, everything was committed to the experiment branch." : "Everything is committed to the experiment branch when it starts."}</p>
      <pre class="diff">${d.code ? diffHtml(d.code) : "(no code changes)"}</pre>
      ${d.config ? `<h2 style="margin-top:18px">Config against ${esc(d.parent)}</h2><pre class="diff">${diffHtml(d.config)}</pre>` : ""}`;
  }

  // --- compare ------------------------------------------------------------------------------------------------------------
  async function comparePage(main, query) {
    const all = (await api("/experiments")).filter((x) => x.metrics_db);
    let names = (query.get("names") || "").split(",").filter(Boolean);
    main.innerHTML = `
      <div class="row section"><h1 class="grow">Compare</h1></div>
      <div class="grid2 section" style="grid-template-columns: minmax(260px, 340px) 1fr">
        <div class="card"><h3>Experiments</h3><input id="c-filter" placeholder="Filter…" style="width:100%;margin-bottom:6px">
          <div class="multi" id="c-list" style="max-height:340px">${all.map((x) => `<label class="check"><input type="checkbox" value="${esc(x.name)}" ${names.includes(x.name) ? "checked" : ""}>${esc(x.name)}</label>`).join("")}</div>
          <label class="field" style="margin-top:10px">Metric <select id="c-tag"></select></label></div>
        <div class="card" style="padding:0" id="c-table"></div></div>
      <div class="charts" id="c-charts"></div>`;
    const charts = [];
    onCleanup(() => charts.forEach((c) => c.destroy()));
    const draw = async () => {
      charts.splice(0).forEach((c) => c.destroy());
      $("#c-charts").innerHTML = "";
      const sel = all.filter((x) => names.includes(x.name));
      $("#c-table").innerHTML = sel.length ? `<div class="table-wrap"><table><thead><tr><th>Experiment</th><th>Status</th><th class="n">Epochs</th><th class="n">NDS</th><th class="n">best</th><th class="n">mAP</th><th class="n">Val loss</th></tr></thead><tbody>
        ${sel.map((x, i) => `<tr><td><span class="swatch" style="background:${color(i)}"></span><a href="#/exp/${enc(x.name)}/metrics">${esc(x.name)}</a></td><td>${badge(phaseOf(x))}</td>
          <td class="n">${x.progress?.epoch !== undefined && x.progress?.epoch !== null ? x.progress.epoch + 1 : "–"}/${x.progress?.max_epochs ?? "–"}</td>
          <td class="n">${num(x.summary?.nds?.last)}</td><td class="n muted">${num(x.summary?.nds?.best)}</td><td class="n">${num(x.summary?.map?.last)}</td><td class="n">${num(x.summary?.val_loss?.last, 3)}</td></tr>`).join("")}</tbody></table></div>` : `<div class="empty" style="padding:14px">Select experiments on the left.</div>`;
      if (!sel.length) return;
      const tags = await api(`/experiments/${enc(sel[0].name)}/tags`).catch(() => []);
      const g = groupTags(tags);
      const tagSel = $("#c-tag");
      const current = tagSel.value;
      const options = [...g.key, ...[...g.groups.values()].flat()];
      tagSel.innerHTML = options.map((c) => `<option value="${esc(c.key)}">${esc(c.title)}</option>`).join("");
      if (current && options.some((c) => c.key === current)) tagSel.value = current;
      const chosen = [...g.key];
      const extra = options.find((c) => c.key === tagSel.value);
      if (extra && !chosen.includes(extra)) chosen.unshift(extra);
      const tagList = [...new Set(chosen.flatMap((c) => c.tags.map((t) => t.tag)))];
      const data = await api(`/compare?names=${sel.map((x) => enc(x.name)).join(",")}&tags=${tagList.map(enc).join(",")}`);
      for (const c of chosen) {
        const card = document.createElement("div");
        card.className = "card chart-card";
        card.innerHTML = `<div class="chart-title">${esc(c.title)}<span class="sub">val solid · train dashed</span></div><div></div>`;
        $("#c-charts").append(card);
        const series = [];
        sel.forEach((x, i) => {
          const d = data[x.name];
          if (!d) return;
          for (const { tag, split } of c.tags) {
            const raw = d.series[tag];
            if (!raw || !raw.length) continue;
            let pts = raw.map(([s, , v]) => [d.steps_per_epoch ? s / d.steps_per_epoch : s, v]);
            if (split === "train") pts = Charts.smooth(pts, 0.6);
            series.push({ label: x.name, tip: `${x.name}${split ? " · " + split : ""}`, color: color(i), dash: split === "train", width: split === "train" ? 1.5 : 2, noMarkers: split === "train", points: pts });
          }
        });
        charts.push(new Charts.LineChart(card.lastElementChild, { series, xLabel: "epoch" }));
      }
    };
    const sync = () => { history.replaceState(null, "", "#/compare?names=" + names.map(enc).join(",")); lastHash = location.hash; };
    $("#c-filter").oninput = (ev) => main.querySelectorAll("#c-list label").forEach((l) => (l.hidden = !l.textContent.toLowerCase().includes(ev.target.value.toLowerCase())));
    main.querySelectorAll("#c-list input").forEach((cb) => (cb.onchange = () => {
      names = [...main.querySelectorAll("#c-list input:checked")].map((x) => x.value).slice(0, 8);
      sync(); draw();
    }));
    $("#c-tag").onchange = draw;
    await draw();
  }

  // --- system --------------------------------------------------------------------------------------------------------------
  async function systemPage(main) {
    const draw = async () => {
      const [s, jobs] = await Promise.all([api("/system"), api("/jobs?limit=30")]);
      main.innerHTML = `
        <div class="row section"><h1 class="grow">System</h1><button id="import">Re-import TensorBoard runs</button></div>
        <div class="grid2 section">
          <div class="card"><h3>Scheduler</h3><dl class="kv">
            <dt>Running</dt><dd>${s.active.map((n) => `<a href="#/exp/${enc(n)}">${esc(n)}</a>`).join(", ") || "–"}</dd>
            <dt>Queue</dt><dd>${s.queue.map(esc).join(" → ") || "–"}</dd>
            <dt>External</dt><dd>${s.block_on_external ? "a training not started by expmgr blocks the queue" : "ignored"}${s.blocked_by_external ? " — <b>blocking now</b>" : ""}</dd>
            <dt>Disk free</dt><dd>${s.disk_free ? (s.disk_free / 1e9).toFixed(1) + " GB" : "–"}</dd>
            <dt>Repository</dt><dd class="mono small">${esc(s.repo)}</dd>
            <dt>Version</dt><dd>${esc(s.version)}</dd></dl></div>
          <div class="card"><h3>Trainings and queue scripts outside of expmgr</h3>
            ${s.external_processes.length ? s.external_processes.map((p) => `<div class="small" style="margin-bottom:4px; overflow-wrap:anywhere"><span class="tag">${esc(p.kind)}</span> <b class="mono">${p.pid}</b> <span class="mono faint">${esc(p.command.slice(0, 220))}</span></div>`).join("") : `<div class="empty">None.</div>`}
            <div class="small faint" style="margin-top:6px">While any of these run, queued experiments wait (unless marked to ignore them).</div>
            ${s.legacy_running.length ? `<div class="small" style="margin-top:8px">Shown as: ${s.legacy_running.map((n) => `<a href="#/exp/${enc(n)}">${esc(n)}</a>`).join(", ")} (re-imported every 5 min)</div>` : ""}</div></div>
        <div class="card" style="padding:0"><div class="table-wrap"><table><thead><tr><th>Job</th><th>Experiment</th><th>Status</th><th>Started</th><th>Took</th><th></th></tr></thead><tbody>
          ${jobs.map((j) => `<tr><td>${esc(j.kind)}</td><td>${j.experiment ? `<a href="#/exp/${enc(j.experiment)}">${esc(j.experiment)}</a>` : "–"}</td><td>${badge(j.status === "done" ? "finished" : j.status === "failed" ? "failed" : "running")}</td>
            <td class="small">${clock(j.created)}</td><td class="small num">${j.ended ? dur(j.ended - j.created) : "…"}</td><td>${j.log ? `<button class="icon" data-log="${j.id}">Log</button>` : ""}</td></tr>`).join("")}</tbody></table></div></div>`;
      $("#import").onclick = async () => { await api("/import", { method: "POST", json: {} }); toast("Import started (takes ~15 s per run)"); setTimeout(draw, 1500); };
      main.querySelectorAll("[data-log]").forEach((b) => (b.onclick = () => { const j = jobs.find((x) => x.id === +b.dataset.log); showError(`${j.kind} ${j.experiment || ""}`, j.log); }));
    };
    await draw();
    every(8000, draw);
  }

  // --- start -------------------------------------------------------------------------------------------------------------
  refreshSched();
  route();
  window.expmgr = { api, route };
})();
