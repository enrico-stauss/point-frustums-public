/* expmgr web UI: An experiment's page: header, actions and the Overview, Config, Log and Code tabs */
import { $, ago, api, badge, behindText, clock, dur, enc, ep, esc, every, fmtVal, hasTypedInput, jobBadge, jobForm, jobProgress, leftPage, morph, now, num, ownerTag, phaseOf, project, queuedText, setDirtyCheck, shortOf, toast, unchecked, waitJob } from "./core.js";
import { classTables } from "./classtable.js";
import { environmentBlock } from "./environment.js";
import { action, copyBlock, metricLine, metricsErrorNote, progressBlock, showError, stopTitle } from "./experiments.js";
import { bindPlacement, hostBadge, placementPicker, unreachableNote } from "./hosts.js";
import { route } from "./main.js";
import { imagesTab, logTab, pointcloudsTab } from "./media.js";
import { metricsTab } from "./metrics.js";
import { experimentOptions, newExperimentDialog } from "./newexp.js";
import { viewsOffered, viewsTab } from "./views.js";

// --- experiment page ----------------------------------------------------------------------------------------------------
export const TABS = [["overview", "Overview"], ["config", "Config"], ["metrics", "Metrics"], ["pointclouds", "Point clouds"], ["images", "Images"], ["views", "Views"], ["log", "Log"], ["code", "Code"]];

export async function experimentPage(main, name, tab) {
  const left = leftPage();
  const [e, groups, hosts, offered] = await Promise.all([api(`/experiments/${ep(name)}`), api("/groups"), api("/hosts"), viewsOffered(name)]);
  if (left()) return;
  const managed = e.kind === "managed";
  const tabs = TABS.filter(([t]) => (managed || !["code"].includes(t)) && (t !== "views" || t === tab || (e.metrics_db && offered)));
  const group = groups.find((g) => g.name === e.group) || {};
  const isBaseline = group.baseline === e.name;
  main.innerHTML = `
    <div class="exp-head"><h1><a class="crumb" href="#/?group=${enc(e.group)}">${esc(e.group)}</a> <span class="crumb">/</span> ${esc(shortOf(e.name))}</h1>${badge(phaseOf(e))}${e.unreachable_since ? `<span class="badge stalled" title="The host has not answered since ${esc(clock(e.unreachable_since))}">unreachable</span>` : ""}${hostBadge(e)}
      ${isBaseline ? `<span class="tag" title="The group's baseline: other experiments of the group are compared with it">★ baseline</span>` : ""}${e.kind === "imported" ? `<span class="tag">TensorBoard import</span>` : `<span class="tag mono">${esc(e.branch || "")}</span>`}${ownerTag(e)}
      <div class="actions" id="actions"></div></div>
    ${e.description ? `<div class="muted small" style="margin-top:4px">${esc(e.description)}</div>` : ""}
    ${metricsErrorNote(e)}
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
  if (["running", "preparing", "stopping"].includes(e.status)) btns.push(`<button title="${stopTitle(e)}" class="danger" data-act="stop" data-name="${esc(name)}">Stop</button>`);
  btns.push(`<button title="New experiment from this one: its code (the commit it ran) and its config, to change and run again" id="fork">Fork…</button>`);
  btns.push(isBaseline ? `<button id="baseline" title="Unset the group's baseline">★ Unset baseline</button>` : `<button id="baseline" title="Compare the group's experiments with this one">☆ Set as baseline</button>`);
  if (!managed) btns.push(`<button title="Move this imported run into another group" id="move">Move to group…</button>`);
  if (!["running", "preparing", "stopping", "creating", "queued"].includes(e.status)) {
    btns.push(`<button title="Hide it from the lists (nothing is deleted; unarchive any time)" id="archive">${e.archived ? "Unarchive" : "Archive"}</button>`);
    if (managed || !e.alive) btns.push(`<button title="Delete it (asks what to remove)" class="danger" data-act="delete" data-name="${esc(name)}">Delete</button>`);
  }
  const picker = placementPicker(e, hosts);
  if (picker) btns.unshift(picker);
  actions.innerHTML = btns.join("");
  bindPlacement(actions, () => route());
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
  if (e.metrics_error && ["metrics", "pointclouds", "images", "views"].includes(tab)) return; // the note above says why
  const el = $("#tab");
  const pages = { overview: overviewTab, config: configTab, metrics: metricsTab, pointclouds: pointcloudsTab, images: imagesTab, views: viewsTab, log: logTab, code: codeTab };
  await (pages[tab] || overviewTab)(el, e);
}

// Overview
/* The datasets the run trained on (recorded at train start): id (a link if a descriptor of it was read here), splits with
   short fingerprints and whether each is still the dataset's current snapshot, weight */
function dataBlock(ds) {
  if (!ds) return `<div class="faint small">Not recorded.</div>`;
  const fp = (f) => esc(String(f || "").replace(/^\w+:/, "").slice(0, 10));
  const flag = (c) => (c === true ? `<span class="faint">current</span>` : c === false ? `<span class="tag" title="the dataset has another snapshot of this split now">changed since</span>` : `<span class="faint">unknown</span>`);
  return ds.map((d) => `<div class="small" style="margin-bottom:4px">${d.described ? `<a href="#/data/${ep(d.id)}">${esc(d.id)}</a>` : d.id ? esc(d.id) : `<span class="mono">${esc(d.uri || "?")}</span>`}${d.stream ? ` <span class="faint">${esc(d.stream)}</span>` : ""} · weight ${num(d.weight, 2)}
    ${Object.entries(d.splits || {}).map(([s, f]) => `<div>${esc(s)} <span class="mono" title="${esc(f)}">${fp(f)}</span> ${flag(d.current?.[s])}</div>`).join("")}</div>`).join("");
}

/* The run's checkpoints, newest first, and where each is: a run on a host has them there, here (pulled) or both; a
   Download per complete entry that is on the host only */
function ckptBlock(e, ckpts) {
  if (!ckpts.length) return "";
  const host = esc(e.executor || "the host");
  const places = { local: "here", remote: `on ${host}`, both: `here and on ${host}` };
  const size = (b) => (b >= 1e9 ? `${num(b / 1e9, 1)} GB` : b >= 1e6 ? `${num(b / 1e6, 1)} MB` : b >= 1e3 ? `${num(b / 1e3, 1)} kB` : `${b} B`);
  const get = (c) => (c.pulling ? `<span class="faint small">pulling…</span>`
    : `<button class="icon" data-pull="${esc(c.path)}" title="Copy it from ${host} into the run directory here (in the background)">Download</button>`);
  const rows = [...ckpts].sort((a, b) => (b.modified || 0) - (a.modified || 0)).map((c) => `<tr>
    <td><span class="mono small" style="word-break:break-all">${esc(c.path)}</span>${c.complete ? "" : ` <span class="faint small">(being written)</span>`}
      <div class="faint small">${c.step != null ? `step ${c.step} · ` : ""}saved ${ago(c.modified)}</div></td>
    <td class="n num small">${size(c.bytes)}</td>
    <td class="small">${places[c.where] || esc(c.where)}${c.where === "remote" && c.complete ? `<div style="margin-top:4px">${get(c)}</div>` : ""}</td></tr>`).join("");
  return `<div class="card section" style="padding:0"><h3 style="padding:12px 14px 0">Checkpoints</h3><div class="table-wrap"><table>
    <thead><tr><th>Path</th><th class="n">Size</th><th>Where</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
}

export async function overviewTab(el, e) {
  const left = leftPage();
  // The project's jobs that run on an experiment or one of its checkpoints; the producers of the point clouds and the
  // ledgers are started from their views (Point clouds tab, Duel)
  const kinds = (await api("/job-kinds").catch(() => [])).filter((k) => k.scope !== "global" && !["frames/v1", "ledger/v1"].includes(k.produces));
  if (left()) return;
  const checkpoints = () => api(`/experiments/${ep(e.name)}/checkpoints`).catch(() => []);
  let [ckpts, tables] = await Promise.all([checkpoints(), classTables(e)]);
  if (left()) return;
  const draw = (e) => {
    const p = e.progress;
    const failed = e.error ? `<div class="msg err"><b>Error</b><pre>${esc(e.error)}</pre></div>` : "";
    const opts = e.options || {};
    const editable = e.kind === "managed" && !["running", "preparing", "stopping"].includes(e.status);
    morph(el, `
      ${failed}${unreachableNote(e)}
      ${p ? `<div class="card section">${progressBlock(e)}${metricLine(e) ? `<div style="margin-top:8px">${metricLine(e)}</div>` : ""}</div>` : ""}
      <div class="grid2 section">
        <div class="card"><h3>Details</h3><dl class="kv">
          <dt>Kind</dt><dd>${esc(e.kind)}</dd>
          ${e.owner ? `<dt>Owner</dt><dd>${esc(e.owner)} <button class="icon" id="hand-over" title="Make it another user's">Hand over…</button></dd>` : ""}
          ${e.parent ? `<dt>Parent</dt><dd><a href="#/exp/${ep(e.parent)}">${esc(e.parent)}</a></dd>` : ""}
          ${e.base_ref ? `<dt>Base</dt><dd><span class="mono">${esc(e.base_ref)}</span> <span class="faint mono">${esc((e.base_commit || "").slice(0, 10))}</span>${behindText(e) ? ` <span class="small">· ${esc(behindText(e))}</span>` : ""}</dd>` : ""}
          ${e.snapshot_commit ? `<dt>Ran commit</dt><dd class="mono">${esc(e.snapshot_commit.slice(0, 10))}</dd>` : ""}
          ${e.worktree ? `<dt>Worktree</dt><dd class="mono small">${esc(e.worktree)}</dd>` : ""}
          ${e.run_dir ? `<dt>Run dir</dt><dd class="mono small">${esc(e.run_dir)}</dd>` : ""}
          <dt>Created</dt><dd>${clock(e.created)}</dd>
          ${e.started ? `<dt>Started</dt><dd>${clock(e.started)}</dd>` : ""}
          ${e.ended ? `<dt>Ended</dt><dd>${clock(e.ended)}${e.started ? ` (${dur(e.ended - e.started)})` : ""}</dd>` : ""}
          ${e.process ? `<dt>Process</dt><dd class="mono">${esc(e.process)}${e.unreachable_since ? ` (host unreachable since ${clock(e.unreachable_since)})` : e.alive === false ? " (gone)" : ""}</dd>` : ""}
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
      ${tables.html()}
      ${e.meta ? `<div class="card section"><h3>Data</h3>${dataBlock(e.datasets)}</div>
        <div class="card section" id="environment"><h3>Environment</h3>${environmentBlock(e.environment, e.meta.environment_changes)}</div>` : ""}
      ${ckptBlock(e, ckpts)}
      ${kinds.length ? `<div class="card section"><h3>Run a job</h3><div class="row">${kinds.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}">${esc(k.title || k.kind)}…</button>`).join("")}</div></div>` : ""}
      ${e.jobs && e.jobs.length ? `<div class="card section"><h3>Jobs</h3>${e.jobs.map((j) => `<details><summary>${jobBadge(j)} ${esc(j.kind)} <span class="faint small">${clock(j.created)}</span>${jobProgress(j)}${j.status === "running" && j.detached ? ` <button class="icon" data-cancel="${j.id}" title="Stop this job (a waiting one never starts)">Cancel</button>` : ""}</summary>${copyBlock(j.log, "log", "margin-top:6px")}</details>`).join("")}</div>` : ""}`);
    tables.bind(el, () => draw(e));
    el.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(kinds[+b.dataset.kind], e.name)));
    el.querySelectorAll("[data-pull]").forEach((b) => (b.onclick = async () => {
      try {
        await api(`/experiments/${ep(e.name)}/pull`, { method: "POST", json: { ckpt: b.dataset.pull } });
        toast(`Pulling ${b.dataset.pull}`);
        ckpts = await checkpoints();
        if (left()) return;
        draw(e);
        poll();
      } catch (err) { showError(err.message); }
    }));
    el.querySelectorAll("[data-cancel]").forEach((b) => (b.onclick = async (ev) => {
      ev.preventDefault();
      try { await api(`/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); toast(`Cancelling job ${b.dataset.cancel}`); } catch (err) { showError(err.message); }
    }));
    if ($("#hand-over")) $("#hand-over").onclick = async () => {
      const owner = prompt(`Whose is ${e.name}? (empty: everybody's)`, e.owner);
      if (owner === null || owner.trim() === e.owner) return;
      try { await api(`/experiments/${ep(e.name)}`, { method: "PATCH", json: { owner: owner.trim() } }); route(); } catch (err) { showError(err.message); }
    };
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
  // Refreshed while the run or one of its jobs is active, or a pull of its checkpoints goes on (a Download starts it)
  let cur = e;
  let polling = false;
  const live = () => ["running", "preparing", "stopping", "queued", "creating"].includes(cur.status) || cur.alive
    || (cur.jobs || []).some((j) => j.status === "running") || ckpts.some((c) => c.pulling);
  function poll() {
    if (polling) return;
    polling = true;
    every(5000, async () => {
      // Idle once nothing goes on (an ended run whose pulls are done) until the next Download
      if (!live()) return;
      if (document.activeElement && ["desc", "o-val", "o-train", "o-max"].includes(document.activeElement.id)) return;
      const fresh = await api(`/experiments/${ep(e.name)}`);
      [ckpts, tables] = await Promise.all([checkpoints(), classTables(fresh)]);
      if (left()) return;
      // A new status changes the tabs: a new page, unless that would discard typed Notes or options
      if (fresh.status !== e.status && !hasTypedInput(el)) route(); else { cur = fresh; draw(fresh); }
    });
  }
  if (live()) poll();
}

// Config: a foldable tree compared with the group's baseline (or any experiment), and the editor
export async function configTab(el, e) {
  const left = leftPage();
  const [text, groups, all] = await Promise.all([api(`/experiments/${ep(e.name)}/config`), api("/groups"), api("/experiments")]);
  if (left()) return;
  const editable = e.kind === "managed" && ["draft", "queued", "error"].includes(e.status) && !e.busy;
  const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
  // Lines are matched with the tree and folded in YAML only; the tree shows and compares every format
  const format = e.config_rel.split(".").pop(), isYaml = format === "yaml";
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
      <div class="seg" id="cfg-view"><button title="The config as a foldable tree, compared with another config" data-v="tree" class="on">Tree</button><button title="${esc(isYaml ? "The YAML: foldable, with the differences colored" : e.config_rel)}" data-v="edit">${editable ? "Edit" : format.toUpperCase()}</button></div>
      <label class="check small">Compare with <select id="cfg-against" style="max-width:280px">${againstOptions()}</select></label>
      <span class="grow"></span>
      <span id="dirty" class="badge stalled" hidden>unsaved</span>
      ${editable ? `<select id="cfg-load" style="max-width:220px" aria-label="Load config from"><option value="">Load config from…</option>
          <optgroup label="Experiments">${all.filter((x) => x.name !== e.name).sort((a, b) => a.name.localeCompare(b.name)).map((x) => `<option value="exp:${esc(x.name)}">${esc(x.name)}</option>`).join("")}</optgroup>
          <optgroup label="Config files (overlays on the base config)" id="cfg-files"></optgroup></select>
        <button title="Save the config (Cmd/Ctrl+S)" class="primary" id="save">Save</button><button title="Save, then check the config ([adapter].validate of expmgr.toml)" id="validate">Validate</button>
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
      <div class="row small section" ${isYaml ? "" : "hidden"}><span class="muted" id="edit-legend"></span><span class="grow"></span>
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
      value: st.text, mode: format === "toml" ? null : "yaml", lineNumbers: true, readOnly: !editable, indentUnit: 2, tabSize: 2, lineWrapping: false,
      viewportMargin: 50, foldGutter: isYaml && { rangeFinder: yamlFold }, foldOptions: { rangeFinder: yamlFold, widget: "⋯" },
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
    if (!cm || !isYaml) return;
    if (st.logged) { $("#edit-legend").textContent = "The file the run started from. The tree compares what the run logged."; return; }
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
  setDirtyCheck(() => st.text !== st.saved);
  const msg = (cls, html) => ($("#cfg-msg").innerHTML = html ? `<div class="msg ${cls}">${html}</div>` : "");

  // --- tree ---
  const glyph = { changed: "~", added: "+", removed: "−" };
  const nodeHtml = (n, depth) => {
    if (st.onlyDiff && st.against && n.n === 0) return "";
    const doc = st.docs ? st.docs[n.p] : null;
    const key = `<span class="ck" ${doc ? `title="${esc(doc)}"` : ""}>${esc(n.k)}</span>${doc ? `<button class="ci" data-doc="${esc(n.p)}" aria-label="Description" title="${esc(doc)}">i</button>` : ""}`;
    // Compared, every row has the column of the mark, so that the keys of a level stay aligned
    const mark = !st.against ? "" : n.s === "same" ? `<span class="cm"></span>`
      : `<span class="cm" title="${n.s}">${glyph[n.s]}</span>`;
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
      r = await api("/config-tree", { method: "POST", json: { id: e.name, text: editable ? st.text : undefined, against: st.against || null } });
    } catch (err) { $("#tree").innerHTML = `<div class="msg err">${esc(err.message)}</div>`; return; }
    if (seq !== treeSeq || !$("#tree")) return;
    st.tree = r.tree; st.logged = r.logged;
    $("#tree-summary").innerHTML = st.against
      ? `<b class="num">${r.tree.n}</b> difference${r.tree.n === 1 ? "" : "s"} against <a href="#/exp/${ep(st.against)}/config">${esc(st.against)}</a>${st.text !== st.saved ? " (unsaved edits included)" : ""}`
      : "No comparison";
    if (r.logged) $("#tree-summary").innerHTML += ` · the effective config that the run logged (${esc(format.toUpperCase())}: the file it started from)`;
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
  if (left()) return;
  // Parameter descriptions, derived from the experiment's code (slow the first time: imports the model)
  api(`/experiments/${ep(e.name)}/config-docs`).then((docs) => { st.docs = docs; if (st.view === "tree") renderTree(); }).catch(() => {});

  // --- editing ---
  const save = async () => {
    try {
      const r = await api(`/experiments/${ep(e.name)}/config`, { method: "PUT", text: st.text });
      st.saved = st.text; setDirty();
      if (e.status === "queued" && r.status === "draft") msg("info", "Saved. It left the queue (validated with the old config): validate and queue it again.");
      else msg("ok", "Saved.");
      e.status = r.status;
      return true;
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
    msg("info", "Checking the config…");
    try {
      const r = await api(`/experiments/${ep(e.name)}/validate`, { method: "POST" });
      const job = await waitJob(r.job);
      if (job.status !== "done") msg("err", `Invalid config${copyBlock(job.log)}`);
      else if (unchecked(job)) msg("warn", `The config was ${esc(job.log)}`);
      else msg("ok", "The config is valid.");
    } catch (err) { msg("err", esc(err.message)); }
  };
  const ss = $("#save-start");
  if (ss) ss.onclick = async () => {
    if (!(await save())) return;
    msg("info", "Validating, then queueing…");
    try {
      const r = await api(`/experiments/${ep(e.name)}/start`, { method: "POST" });
      const job = await waitJob(r.job);
      if (job.status === "done") { toast(queuedText(e.name, job)); setDirtyCheck(null); location.hash = "#/"; }
      else msg("err", `Invalid config — not started${copyBlock(job.log)}`);
    } catch (err) { msg("err", esc(err.message)); }
  };
}

export function diffHtml(text) {
  return text.split("\n").map((l) => {
    const cls = l.startsWith("+++") || l.startsWith("---") || l.startsWith("diff ") ? "file" : l.startsWith("+") ? "add" : l.startsWith("-") ? "del" : l.startsWith("@@") ? "hunk" : "";
    return cls ? `<span class="${cls}">${esc(l)}</span>` : esc(l);
  }).join("\n");
}

export function showDiff(title, text) {
  const d = document.createElement("dialog");
  d.style.width = "min(1100px, 96vw)";
  d.innerHTML = `<div class="dlg-head"><b>${esc(title)}</b></div><div class="dlg-body"><pre class="diff">${diffHtml(text)}</pre></div><div class="dlg-foot"><button class="primary">Close</button></div>`;
  document.body.append(d);
  d.querySelector(".dlg-foot button").onclick = () => d.close();
  d.addEventListener("close", () => d.remove());
  d.showModal();
}

// Code
export async function codeTab(el, e) {
  const left = leftPage();
  const d = await api(`/experiments/${ep(e.name)}/diff`);
  if (left()) return;
  el.innerHTML = `
    <p class="muted small">Changes against the base <span class="mono">${esc(e.base_ref || "")} ${esc((d.base_commit || "").slice(0, 10))}</span>, including uncommitted work in <span class="mono">${esc(e.worktree || "")}</span>. ${e.snapshot_commit ? "At start, everything was committed to the experiment branch." : "Everything is committed to the experiment branch when it starts."}</p>
    <pre class="diff">${d.code ? diffHtml(d.code) : "(no code changes)"}</pre>
    ${d.config ? `<h2 style="margin-top:18px">Config against ${esc(d.parent)}</h2><pre class="diff">${diffHtml(d.config)}</pre>` : ""}`;
}
