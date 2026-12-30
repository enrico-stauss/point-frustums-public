/* expmgr web UI: The project's tables of [[charts]] with the newest values: on an experiment's Overview a column per
   metric, on Compare's Overview a column per run */
import { api, color, ep, esc, morph, num, summaryDefs, summaryLabel } from "./core.js";
import { isRunning } from "./experiments.js";
import { groupTags, loadView, setView, viewOf } from "./metrics.js";
import { NOTHING, words } from "./rows.js";
import { bindVariant, splitVariant, variantHtml, variantTag } from "./variant.js";

/* The tables of a run with their values: {html(), bind(root, redraw)}; empty without metrics */
export async function classTables(e) {
  const tags = e.metrics_db ? await api(`/experiments/${ep(e.name)}/tags`).catch(() => []) : [];
  const { base, has } = splitVariant(tags), { tables } = groupTags(base);
  if (!tables.length) return { html: () => "", bind() {} };
  const last = new Map(tags.map((t) => [t.name, t.last_value]));
  await loadView(e.name);
  // Read at each draw: the switch may be used while a refresh is on its way
  const on = () => has && !!viewOf(e.name).variant;
  const value = (tag) => num(last.get(variantTag(tag, on())), 3);
  const table = ({ title, help, columns, rows }) => `<div class="card section class-table">
    <div class="row"><h3 class="grow">${esc(title)}${help ? ` <span class="faint">(${esc(help)})</span>` : ""}</h3>${has ? variantHtml(on()) : ""}</div>
    <div class="table-wrap"><table><thead><tr><th>Class</th>${columns.map((c) => `<th class="n">${esc(c)}</th>`).join("")}</tr></thead><tbody>
      ${Object.keys(rows).sort().map((r) => `<tr><td>${esc(r)}</td>${columns.map((c) => `<td class="n">${rows[r][c] ? value(rows[r][c]) : "–"}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`;
  return {
    html: () => tables.map(table).join(""),
    bind: (root, redraw) => bindVariant(root, (now) => { setView(e.name, { variant: now }); redraw(); }),
  };
}

/* The tables of the compared runs below the cards of Compare's Overview, with their switch. draw(sel): for these runs;
   what was read stays while a run's answer is missing. refresh(sel): read again what a training still changes */
export function runTables(el) {
  const tags = new Map(); // run -> Map(tag -> its entry of GET /tags)
  let live = new Set(), on = false, token = 0;
  const show = (sel) => {
    const runs = sel.map((x, index) => ({ name: x.name, index, tags: tags.get(x.name) || new Map() }));
    const { base, has } = splitVariant([...new Map(runs.flatMap((run) => [...run.tags])).values()]);
    const { tables } = groupTags(base);
    morph(el, tables.length ? `${has ? `<div class="row section">${variantHtml(on)}</div>` : ""}${tables.map((t) => compareTable(t, runs, has && on)).join("")}` : "");
    bindVariant(el, (now) => { on = now; show(sel); });
  };
  const load = async (sel, wanted) => {
    const my = ++token;
    await Promise.all(wanted.filter((x) => x.metrics_db && !x.metrics_error).map(async (x) => {
      const list = await api(`/experiments/${ep(x.name)}/tags`).catch(() => null); // offline: the next refresh tries again
      if (list) tags.set(x.name, new Map(list.map((t) => [t.name, t])));
    }));
    if (my !== token || !el.isConnected) return;
    // Once more after its end, for the last validation
    live = new Set(sel.filter(isRunning).map((x) => x.name));
    show(sel);
  };
  return {
    draw: (sel) => load(sel, sel),
    refresh: (sel) => {
      const wanted = sel.filter((x) => live.has(x.name) || isRunning(x) || !tags.has(x.name));
      return wanted.length ? load(sel, wanted) : null;
    },
  };
}

const DIGITS = 4; // so that two runs that differ rarely read the same

/* A table of groupTags with a column per run: a strong row per column of the project's table (the value over all
   classes), below it one per class, and first the key metrics of the same prefix. The best value of a row is bold.
   runs: [{name, tags: Map(tag -> its entry of GET /tags)}], on: the second set of the metrics (variant.js) */
function compareTable({ match, title, help, columns, rows, requires, means, better }, runs, on) {
  const entry = (run, tag) => run.tags.get(variantTag(tag, on));
  const known = (tag) => runs.some((run) => run.tags.has(tag));
  const row = ({ label, tag, fallback, strong, needs }) => {
    const values = runs.map((run) => {
      const value = tag && entry(run, tag)?.last_value;
      return Number.isFinite(value) ? { value: +value.toFixed(DIGITS), empty: !!needs && !(entry(run, needs)?.last_value >= NOTHING) } : null;
    });
    // What a run logged about its metric counts before what the project says
    const way = (tag && runs.map((run) => entry(run, tag)?.better).find(Boolean)) || fallback;
    const valid = values.filter((v) => v && !v.empty).map((v) => v.value);
    const best = way && new Set(valid).size > 1 ? Math[way](...valid) : null;
    const cell = (v) => (!v ? `<td class="n">–</td>` : v.empty ? `<td class="n nothing" title="No ${esc(requires)}: this says nothing">${num(v.value, DIGITS)}</td>`
      : `<td class="n${v.value === best ? " best" : ""}">${num(v.value, DIGITS)}</td>`);
    const arrow = strong && way ? ` <span class="faint" title="${way === "min" ? "Lower" : "Higher"} is better">${way === "min" ? "↓" : "↑"}</span>` : "";
    return `<tr class="${strong ? "strong" : "sub"}"><th scope="row">${esc(label)}${arrow}</th>${values.map(cell).join("")}</tr>`;
  };
  const nameOf = (tag) => tag.replace(/\/(train|val)$/, "").split("/").pop();
  const first = summaryDefs().filter((d) => d.tag.startsWith(`${match.split("/")[0]}/`) && !means.includes(d.tag) && known(d.tag))
    .map((d) => row({ label: summaryLabel(d), tag: d.tag, fallback: d.better, strong: true }));
  const groups = columns.flatMap((column, i) => {
    const classes = Object.keys(rows).sort().filter((r) => rows[r][column]);
    if (!classes.length) return [];
    const strong = row({ label: means[i] ? nameOf(means[i]) : column, tag: means[i], fallback: better[i], strong: true });
    return [strong, ...classes.map((r) => row({ label: words(r), tag: rows[r][column], fallback: better[i], needs: column === requires ? null : rows[r][requires] }))];
  });
  return `<details class="group" open><summary>${esc(title)}${help ? ` <span class="faint">(${esc(help)})</span>` : ""}</summary>
    <div class="card" style="padding:0"><div class="table-wrap run-table"><table><thead><tr><th>Metric</th>${runs.map((run) => `<th class="n"><span class="swatch" style="background:${color(run.index)}"></span>${esc(run.name).replaceAll("/", "/<wbr>")}</th>`).join("")}</tr></thead>
    <tbody>${first.join("")}${groups.join("")}</tbody></table></div></div></details>`;
}
