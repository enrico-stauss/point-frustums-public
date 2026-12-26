/* expmgr web UI: Metrics: chart groups, the per-experiment view settings, Compare-with controls, the Metrics tab */
import { $, api, color, enc, ep, esc, every, leftPage, num, onCleanup, shortOf, summaryDefs, summaryLabel, toast } from "./core.js";
import { panel } from "./data.js";
import { ERR } from "./experiment.js";
import { noteTimes, xAxis, xAxisHtml, xOptions, xPoint } from "./xaxis.js";

export function chartHelp(title) {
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

export function groupTags(tags) {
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

/* One stored point per step that any of the series has, those without a place on the x axis left out (point: xPoint) */
function stepRows(series, point) {
  return [...new Map(series.flat().map((p) => [p[0], p])).values()].filter((p) => point(p)).sort((a, b) => a[0] - b[0]);
}

/* The share of the positives per featuremap level from the cumulative counters (a counter restarts at 0 when a
   run is resumed): per logged interval, the increment of each level over the sum of the increments */
export function levelShares(c, d, point) {
  const levels = c.tags.map(({ tag, split }) => ({ split, pts: d.series[tag] || [] }));
  const rows = stepRows(levels.map((l) => l.pts), point);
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
  const total = rows.map(([s]) => incr.reduce((a, m) => a + (m.get(s) || 0), 0));
  return levels.map((l, k) => ({
    split: l.split,
    points: rows.map((p, i) => point(p, total[i] > 0 && incr[k].has(p[0]) ? incr[k].get(p[0]) / total[i] : null)).filter((p, i) => i > 0 || total.length === 1),
  }));
}

/* Per-class shares stacked to 100 %: the 7 classes with the largest mean share get a color each, the rest is
   folded into "other" (itemized in the tooltip) */
export function stackSeries(c, d, point) {
  const classes = c.tags.map(({ tag, split }) => ({ label: split.replace(/_/g, " "), pts: d.series[tag] || [] })).filter((k) => k.pts.length);
  if (!classes.length) return [];
  const rows = stepRows(classes.map((k) => k.pts), point);
  const aligned = classes.map((k) => {
    const m = new Map(k.pts.map((p) => [p[0], p[2]]));
    return { label: k.label, points: rows.map((p) => point(p, m.get(p[0]) ?? null)) };
  });
  const mean = (k) => { const v = k.points.map((p) => p[1]).filter((v) => v !== null); return v.reduce((a, b) => a + b, 0) / (v.length || 1); };
  aligned.sort((a, b) => mean(b) - mean(a));
  const head = aligned.length > 8 ? aligned.slice(0, 7) : aligned;
  const series = head.map((k, i) => ({ label: k.label, color: color(i), points: k.points }));
  if (aligned.length > 8) {
    const rest = aligned.slice(7);
    series.push({
      label: "other", color: getComputedStyle(document.documentElement).getPropertyValue("--ink-3").trim(), members: rest,
      points: rows.map((p, i) => point(p, rest.reduce((a, k) => a + (k.points[i][1] || 0), 0))),
    });
  }
  return series;
}

export const PAIR_SPLITS = ["train", "val", "step", "epoch", null];

/* Draw the charts (from groupTags) of the runs `names` into container, the first run is the primary one; charts are
   added to `instances` (destroyed by the caller). st: {x: epoch|step|time, smooth, robust, log?: {chart key: true},
   setLog?: (chart key, on) => … (keeps the log scale of a chart for other run sets and x axes)} */
/* The charts in `container`, new ones added to `instances` for the page to destroy. `left` is the page's leftPage: no
   chart is made once its cleanup ran, nor in a container that was replaced meanwhile */
export async function fillCharts(container, charts, names, st, instances, left) {
  const tagList = [...new Set(charts.flatMap((c) => c.tags.map((t) => t.tag)))];
  const data = await api(`/compare?names=${names.map(enc).join(",")}&tags=${tagList.map(enc).join(",")}${st.x === "time" ? "&time=true" : ""}`);
  if (left() || !container.isConnected) return [];
  noteTimes(st.x, data);
  // A refresh updates the existing charts in place (same title): no flashing, the page keeps its height and scroll
  //   position; charts that are gone are removed at the end
  const oldCards = new Map([...container.querySelectorAll(".chart-card")].map((card) => [card.dataset.title, card]));
  const made = [];
  // Zoom and log scale of a chart are kept per page, run set and x axis (the charts are re-created on refresh)
  const key = (k) => `${location.hash.split("?")[0]}|${names.join(",")}|${st.x}|${k}`;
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
        const series = stackSeries(c, d, xPoint(d, st.x));
        if (!series.length) return;
        const card = newCard(names.length > 1 ? `${c.title} · ${n}` : c.title);
        chartIn(card, { series, stacked: true, yRange: [0, 1], yFormat: pct, ...xOptions(st.x), stateKey: key(`${c.key}|${n}`), sync: key(`zoom|${st.x}`) });
      });
      continue;
    }
    if (c.kind === "levels") {
      const shares = names.map((n) => (data[n] ? levelShares(c, data[n], xPoint(data[n], st.x)) : []));
      const opts = { yFormat: pct, ...xOptions(st.x), robust: false, sync: key(`zoom|${st.x}`) };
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
      const point = xPoint(d, st.x);
      for (const { tag, split } of c.tags) {
        const raw = d.series[tag];
        if (!raw || !raw.length) continue;
        let pts = raw.map((p) => point(p, p[2])).filter(Boolean);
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
    chartIn(card, { series, ...xOptions(st.x), robust: st.robust, ...logOf(c.key), stateKey: key(c.key), sync: key(`zoom|${st.x}`) });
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
export const views = new Map(); // name -> settings object
export const viewSaves = new Map(); // name -> timer of a change not sent yet
export async function loadView(name) {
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
export const viewOf = (name) => { if (!views.has(name)) views.set(name, {}); return views.get(name); };
export function sendView(name) {
  clearTimeout(viewSaves.get(name));
  viewSaves.delete(name);
  return fetch(`/api/experiments/${ep(name)}/view`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(viewOf(name)), keepalive: true })
    .catch(() => { /* kept in this page (and the compared runs for the session) */ });
}
/* Change settings of `name` (an object of keys, merged) and send them after a pause */
export function setView(name, changes) {
  const v = Object.assign(viewOf(name), changes);
  if (changes.compare) {
    try { sessionStorage.setItem(`expmgr-compare:${name}`, JSON.stringify(v.compare)); } catch (err) { /* no storage */ }
  }
  clearTimeout(viewSaves.get(name));
  viewSaves.set(name, setTimeout(() => sendView(name), 500));
}
// Leaving the page (reload, closing the tab) sends what is still waiting
addEventListener("pagehide", () => [...viewSaves.keys()].forEach(sendView));

export const COMPARE_MAX = 7;
export const comparedWith = (name) => (Array.isArray(viewOf(name).compare) ? viewOf(name).compare : []);

/* "Compare with…": the runs with metrics, per group (the experiment's own group first, then by their latest run),
   collapsible: only the experiment's group is open at first, a folded group says how many of its runs are selected,
   the filter opens every group with a match. On a phone the list is a sheet over the page; on a desktop a panel under
   the button, kept inside the window. At most COMPARE_MAX runs. */
export function compareControlsHtml(all, baseline, selected, group) {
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
export function bindCompareControls(root, name, baseline, onChange) {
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

export async function metricsTab(el, e) {
  const left = leftPage();
  let tags;
  try { tags = await api(`/experiments/${ep(e.name)}/tags`); } catch (err) { el.innerHTML = `<div class="empty">No metrics yet.</div>`; return; }
  if (left()) return;
  if (!tags.length) { el.innerHTML = `<div class="empty">No metrics yet.</div>`; return; }
  // The train / val sibling of each tag: a run without a validation yet still shows the validation of the runs it
  //   is compared with (their series are fetched by tag; a run without the tag has no points)
  const own = new Set(tags.map((t) => t.name));
  const siblings = tags.flatMap((t) => { const m = t.name.match(/^(.*)\/(train|val)$/); return m ? [`${m[1]}/${m[2] === "train" ? "val" : "train"}`] : []; });
  const g = groupTags([...tags, ...[...new Set(siblings)].filter((n) => !own.has(n)).map((name) => ({ name }))]);
  const [allList, groups, vs] = await Promise.all([api("/experiments"), api("/groups"), loadView(e.name)]);
  if (left()) return;
  const all = allList.filter((x) => x.name !== e.name && x.metrics_db);
  const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
  const smooth = typeof vs.smooth === "number" && vs.smooth >= 0 && vs.smooth <= 0.95 ? vs.smooth : 0.6;
  const log = vs.log && typeof vs.log === "object" ? { ...vs.log } : {};
  const st = {
    x: xAxis(vs.x), smooth, compare: comparedWith(e.name).filter((n) => all.some((x) => x.name === n)), robust: vs.robust !== false,
    // The log scale of a chart (by its key), for every run set and x axis
    log, setLog: (k, on) => { on ? (log[k] = true) : delete log[k]; setView(e.name, { log: { ...log } }); },
  };
  const open = new Set(Array.isArray(vs.open) ? vs.open : []);
  el.innerHTML = `
    <div class="row section">
      ${xAxisHtml(st.x)}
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
    const made = await fillCharts(container, charts, [e.name, ...st.compare], st, instances, left);
    loaded.set(container, { charts, made });
  }

  async function perClass() {
    const body = $("#perclass-body");
    if (!body) return;
    const metrics = ["AP", "ATE", "ASE", "AOE", "AVE", "AAE"];
    const tagsWanted = g.classes.flatMap((c) => metrics.map((m) => `Metric/${m}/${c}`)).filter(g.has);
    const data = await api(`/experiments/${ep(e.name)}/scalars?tags=${tagsWanted.map(enc).join(",")}&max_points=0`);
    if (left()) return;
    const last = (t) => { const s = data[t]; return s && s.length ? s[s.length - 1][2] : null; };
    body.innerHTML = `<div class="table-wrap"><table><thead><tr><th>Class</th>${metrics.map((m) => `<th class="n">${m}</th>`).join("")}</tr></thead><tbody>
      ${g.classes.map((c) => `<tr><td>${esc(c)}</td>${metrics.map((m) => `<td class="n">${num(last(`Metric/${m}/${c}`), 3)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  const keyEl = $("#key");
  await fill(keyEl, g.key);
  if (left()) return;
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
      if (left()) return;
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
export const frameCache = new Map();
