/* expmgr web UI: The Compare page: the selection of runs (or every running one: #/compare?running), its tabs, and the
   Metrics tab */
import { $, api, badge, color, enc, ep, esc, every, leftPage, morph, num, onCleanup, phaseOf, shortOf, summaryDefs, summaryLabel, toast } from "./core.js";
import { configTab, emptyNote, overviewTab, selectedRuns } from "./comparetabs.js";
import { environmentNotice } from "./environment.js";
import { howFar, isRunning } from "./experiments.js";
import { setLastHash } from "./main.js";
import { fillCharts, groupTags } from "./metrics.js";
import { bindVariant, splitVariant, variantHtml } from "./variant.js";
import { xAxisHtml } from "./xaxis.js";

// --- compare ------------------------------------------------------------------------------------------------------------
export const CMP_CLOSED = () => new Set(JSON.parse(localStorage.getItem("cmpClosed") || "[]"));

/* The runs to compare, per group (groups in the order of their latest run), collapsible; a group with a selected run
   starts open */
export function compareList(all, names) {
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

/* The tabs: what each draws beside the list of runs (and below both). `draw` follows a changed selection, `refresh`
   the state of the runs every few seconds */
const TABS = { overview: ["Overview", overviewTab], metrics: ["Metrics", metricsTab], config: ["Config", configTab] };
const defaultTab = (running) => (running ? "overview" : "metrics");
/* At most this many are selected by hand: the colors of the charts repeat after it */
const MAX_SELECTED = 8;

function compareHash({ running, names }, tab) {
  const selection = running ? "running" : "names=" + names.map(enc).join(",");
  return `#/compare?${selection}${tab === defaultTab(running) ? "" : "&tab=" + tab}`;
}

export async function comparePage(main, query) {
  const left = leftPage();
  // A run that is still preparing has no metrics yet; one of `known` that ended without any stays in the list
  const load = async (known = []) => (await api("/experiments"))
    .filter((x) => x.metrics_db || isRunning(x) || known.some((k) => k.name === x.name));
  // `running`: the selection is every running experiment, until it is changed by hand
  const cmp = { all: await load(), running: query.has("running"), names: (query.get("names") || "").split(",").filter(Boolean) };
  if (left()) return;
  if (cmp.running) cmp.names = cmp.all.filter(isRunning).map((x) => x.name);
  const active = Object.hasOwn(TABS, query.get("tab")) ? query.get("tab") : defaultTab(cmp.running);
  const links = () => Object.entries(TABS).map(([tab, [label]]) => `<a href="${esc(compareHash(cmp, tab))}" ${tab === active ? `class="active" aria-current="page"` : ""}>${label}</a>`).join("");
  main.innerHTML = `
    <div class="row"><h1 class="grow">Compare</h1></div>
    <nav class="tabs" id="c-tabs" aria-label="Views">${links()}</nav>
    <div class="grid2 cmp-grid section">
      <div class="card"><h3>Experiments</h3><input id="c-filter" placeholder="Filter…" style="width:100%;margin-bottom:6px">
        <div class="multi grouped" id="c-list"></div></div>
      <div id="c-side"></div></div>
    <div id="c-below"></div>`;
  const tab = TABS[active][1]($("#c-side"), cmp, $("#c-below"));
  const picker = runPicker(cmp, () => {
    cmp.running = false;
    history.replaceState(null, "", compareHash(cmp, active));
    setLastHash(location.hash);
    morph($("#c-tabs"), links());
    tab.draw();
  });
  every(5000, async () => {
    const all = await load(cmp.all).catch(() => null); // offline: the next refresh tries again
    if (!all || left()) return;
    cmp.all = all;
    // A training that starts meanwhile joins the overview of the running ones; one that ends stays until a reload
    if (cmp.running && active === "overview") {
      cmp.names.push(...all.filter((x) => isRunning(x) && !cmp.names.includes(x.name)).map((x) => x.name));
    }
    picker.refresh();
    tab.refresh();
  });
  await tab.draw();
}

/* The list of runs with its filter; it changes `cmp.names` and calls `changed` */
function runPicker(cmp, changed) {
  const list = $("#c-list"), filter = $("#c-filter");
  // Filter: matching runs only, their groups opened (the collapsed state returns when the filter is cleared)
  const applyFilter = () => {
    const f = filter.value.toLowerCase();
    list.querySelectorAll("label").forEach((l) => { l.hidden = !!f && !l.dataset.name.toLowerCase().includes(f); });
    list.querySelectorAll("details").forEach((d) => { d.hidden = !d.querySelector("label:not([hidden])"); });
  };
  const refresh = () => { morph(list, compareList(cmp.all, cmp.names)); applyFilter(); };
  filter.oninput = () => {
    applyFilter();
    list.querySelectorAll("details").forEach((d) => { d.open = filter.value ? true : !CMP_CLOSED().has(d.dataset.group); });
  };
  // A toggle does not bubble: caught on its way down
  list.addEventListener("toggle", (ev) => {
    if (filter.value) return;
    const closed = CMP_CLOSED();
    ev.target.open ? closed.delete(ev.target.dataset.group) : closed.add(ev.target.dataset.group);
    localStorage.setItem("cmpClosed", JSON.stringify([...closed]));
  }, true);
  list.onchange = (ev) => {
    const { value, checked } = ev.target;
    if (checked && selectedRuns(cmp).length >= MAX_SELECTED) {
      ev.target.checked = false;
      toast(`At most ${MAX_SELECTED} experiments are compared: remove one first`);
      return;
    }
    // In the order of selection (the first one is the primary run: its colors come first)
    cmp.names = cmp.names.filter((n) => n !== value);
    if (checked) cmp.names.push(value);
    refresh();
    changed();
  };
  refresh();
  return { refresh };
}

function metricsTable(sel) {
  const defs = summaryDefs();
  return `<div class="table-wrap"><table><thead><tr><th>Experiment</th><th>Status</th><th class="n">Epochs</th>${defs.map((d, k) => `<th class="n">${esc(summaryLabel(d))}</th>${k ? "" : `<th class="n">best</th>`}`).join("")}</tr></thead><tbody>
    ${sel.map((x, i) => `<tr><td><span class="swatch" style="background:${color(i)}"></span><a href="#/exp/${ep(x.name)}/metrics">${esc(x.name)}</a>${x.metrics_error ? ` <span class="badge stalled" title="${esc(x.metrics_error)}">metrics not shown</span>` : ""}</td><td>${badge(phaseOf(x))}</td>
      <td class="n">${howFar(x.progress)}</td>
      ${defs.map((d, k) => `<td class="n">${num(x.summary?.[d.key]?.last, d.digits)}</td>${k ? "" : `<td class="n muted">${num(x.summary?.[d.key]?.best, d.digits)}</td>`}`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

/* The key metrics as a table and every chart with the runs overlaid */
function metricsTab(side, cmp, below) {
  const st = { x: "epoch", smooth: 0.6, robust: true, variant: false, highlight: new Charts.Highlight() };
  side.className = "card";
  side.id = "c-table";
  side.style.padding = 0;
  below.innerHTML = `<div id="c-env"></div>
    <div class="row section">
      ${xAxisHtml(st.x)}<span id="c-variant" class="row"></span>
      <label class="check small">Smoothing (train) <input type="range" id="smooth" min="0" max="0.95" step="0.05" value="0.6" style="width:110px"></label>
      <label class="check small"><input type="checkbox" id="robust" checked> Ignore outliers</label>
      <span class="grow"></span><span class="small faint">Drag over a chart to zoom, double-click to reset</span>
    </div>
    <div id="c-charts"></div>`;
  const box = $("#c-charts"), envBox = $("#c-env");
  const left = leftPage();
  const instances = [];
  let loaded = new Map(); // container -> charts
  let token = 0;
  // A draw still waiting for an answer as the tab is left ends there
  onCleanup(() => { token++; instances.forEach((c) => c.destroy()); });
  const refresh = () => {
    const sel = selectedRuns(cmp);
    morph(side, sel.length ? metricsTable(sel) : `<div style="padding:0 14px">${emptyNote(cmp)}</div>`);
  };
  const draw = async () => {
    const my = ++token;
    instances.splice(0).forEach((c) => c.destroy());
    loaded = new Map();
    box.innerHTML = $("#c-variant").innerHTML = "";
    refresh();
    const sel = selectedRuns(cmp);
    const environment = await environmentNotice(sel.map((x) => x.name));
    if (my !== token) return;
    envBox.innerHTML = environment;
    if (!sel.length) return;
    // Every chart of any of the runs (the tags differ, e.g. the learning rate of other optimizers)
    const tagLists = await Promise.all(sel.filter((x) => x.metrics_db && !x.metrics_error).map((x) => api(`/experiments/${ep(x.name)}/tags`).catch(() => [])));
    if (my !== token) return;
    const byName = new Map(tagLists.flat().map((t) => [t.name, t]));
    const { base, has } = splitVariant([...byName.values()]);
    st.variant &&= has;
    $("#c-variant").innerHTML = has ? variantHtml(st.variant) : "";
    bindVariant($("#c-variant"), (on) => { st.variant = on; refill(); });
    const g = groupTags(base);
    const ids = sel.map((x) => x.name);
    box.innerHTML = `<div class="charts" id="c-key"></div>
      ${[...g.groups.entries()].map(([name, charts]) => `<details class="group" data-group="${esc(name)}"><summary>${esc(name)} <span class="faint">(${charts.length})</span></summary><div class="charts"></div></details>`).join("")}`;
    const fill = async (container, charts) => {
      loaded.set(container, charts);
      await fillCharts(container, charts, ids, st, instances, left);
    };
    box.querySelectorAll("details[data-group]").forEach((det) => det.addEventListener("toggle", () => {
      if (det.open && !loaded.has(det.lastElementChild)) fill(det.lastElementChild, g.groups.get(det.dataset.group));
    }));
    await fill(box.querySelector("#c-key"), g.key);
  };
  const refill = async () => {
    for (const [container, charts] of loaded) {
      if (left()) return;
      await fillCharts(container, charts, selectedRuns(cmp).map((x) => x.name), st, instances, left);
    }
  };
  const axes = below.querySelectorAll("#xaxis button");
  axes.forEach((b) => (b.onclick = () => {
    st.x = b.dataset.x; axes.forEach((x) => x.classList.toggle("on", x === b)); refill();
  }));
  let t = null;
  $("#smooth").oninput = (ev) => { st.smooth = +ev.target.value; clearTimeout(t); t = setTimeout(refill, 150); };
  $("#robust").onchange = (ev) => { st.robust = ev.target.checked; refill(); };
  return { draw, refresh };
}
