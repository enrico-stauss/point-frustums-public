/* expmgr web UI: The Compare page */
import { $, api, badge, color, enc, ep, esc, num, onCleanup, phaseOf, shortOf, summaryDefs, summaryLabel } from "./core.js";
import { environmentNotice } from "./environment.js";
import { setLastHash } from "./main.js";
import { fillCharts, groupTags } from "./metrics.js";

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
export async function comparePage(main, query) {
  const all = (await api("/experiments")).filter((x) => x.metrics_db);
  let names = (query.get("names") || "").split(",").filter(Boolean);
  const st = { x: "epoch", smooth: 0.6, robust: true };
  main.innerHTML = `
    <div class="row section"><h1 class="grow">Compare</h1></div>
    <div class="grid2 section" style="grid-template-columns: minmax(260px, 340px) 1fr">
      <div class="card"><h3>Experiments</h3><input id="c-filter" placeholder="Filter…" style="width:100%;margin-bottom:6px">
        <div class="multi grouped" id="c-list" style="max-height:340px">${compareList(all, names)}</div></div>
      <div class="card" style="padding:0" id="c-table"></div></div>
    <div id="c-env"></div>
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
      ${sel.map((x, i) => `<tr><td><span class="swatch" style="background:${color(i)}"></span><a href="#/exp/${ep(x.name)}/metrics">${esc(x.name)}</a>${x.metrics_error ? ` <span class="badge stalled" title="${esc(x.metrics_error)}">metrics not shown</span>` : ""}</td><td>${badge(phaseOf(x))}</td>
        <td class="n">${x.progress?.epoch !== undefined && x.progress?.epoch !== null ? x.progress.epoch + 1 : "–"}/${x.progress?.max_epochs ?? "–"}</td>
        ${summaryDefs().map((d, k) => `<td class="n">${num(x.summary?.[d.key]?.last, d.digits)}</td>${k ? "" : `<td class="n muted">${num(x.summary?.[d.key]?.best, d.digits)}</td>`}`).join("")}</tr>`).join("")}</tbody></table></div>` : `<div class="empty" style="padding:14px">Select experiments on the left.</div>`;
    const environment = await environmentNotice(sel.map((x) => x.name));
    if (my !== token) return;
    $("#c-env").innerHTML = environment;
    if (!sel.length) return;
    // Every chart of any of the runs (the tags differ, e.g. the learning rate of other optimizers)
    const tagLists = await Promise.all(sel.filter((x) => !x.metrics_error).map((x) => api(`/experiments/${ep(x.name)}/tags`).catch(() => [])));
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
  const sync = () => { history.replaceState(null, "", "#/compare?names=" + names.map(enc).join(",")); setLastHash(location.hash); };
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
