/* expmgr web UI: The Overview and Config tabs of the Compare page */
import { api, badge, color, enc, ep, esc, fmtVal, morph, phaseOf } from "./core.js";
import { runTables } from "./classtable.js";
import { runCard } from "./experiments.js";

/* The selected runs that exist, in the order of selection */
export const selectedRuns = (cmp) => cmp.names.map((n) => cmp.all.find((x) => x.name === n)).filter(Boolean);
export const emptyNote = (cmp) => `<div class="empty">${cmp.running ? "Nothing is running. " : ""}Select experiments in the list.</div>`;

const swatch = (i) => `<span class="swatch" style="background:${color(i)}"></span>`;

/* A card per run with its state, below them the metrics of the runs side by side */
export function overviewTab(side, cmp, below) {
  side.className = "grid2 cmp-cards";
  const tables = runTables(below);
  const cards = () => {
    const card = (x, i) => runCard(x, swatch(i) + badge(phaseOf(x)));
    morph(side, selectedRuns(cmp).map(card).join("") || emptyNote(cmp));
  };
  return {
    draw: () => { cards(); return tables.draw(selectedRuns(cmp)); },
    refresh: () => { cards(); tables.refresh(selectedRuns(cmp)); },
  };
}

/* The keys in which the configs of the runs differ, as rows; the runs as columns */
export function configTab(side, cmp) {
  let token = 0;
  const draw = async () => {
    const my = ++token;
    const names = selectedRuns(cmp).map((x) => x.name);
    if (names.length < 2) {
      side.innerHTML = names.length ? `<div class="empty">Select a second experiment to see what differs.</div>` : emptyNote(cmp);
      return;
    }
    let html;
    try {
      html = configTable(names, await api(`/config-table?names=${names.map(enc).join(",")}`));
    } catch (e) { html = `<div class="msg err">${esc(e.message)}</div>`; }
    if (my === token) side.innerHTML = html;
  };
  return { draw, refresh: () => {} }; // the config of a run that has started does not change
}

function configTable(names, { rows, errors, logged }) {
  const failed = Object.entries(errors).map(([name, why]) => `<div class="msg warn small"><b>Config of ${esc(name)} not shown:</b> ${esc(why)}</div>`).join("");
  // With the color each run has in the other tabs
  const shown = names.map((name, i) => [name, i]).filter(([name]) => !(name in errors));
  if (shown.length < 2) return failed;
  const cell = (row, name) => (name in row.values ? `<td>${fmtVal(row.values[name])}</td>` : `<td class="faint">not set</td>`);
  // Long paths break after a dot
  const key = (path) => esc(path).replaceAll(".", ".<wbr>");
  const table = `<div class="card" style="padding:0"><div class="table-wrap cfg-table"><table>
    <thead><tr><th>Key</th>${shown.map(([name, i]) => `<th>${swatch(i)}<a href="#/exp/${ep(name)}/config">${esc(name)}</a></th>`).join("")}</tr></thead>
    <tbody>${rows.map((row) => `<tr><th scope="row">${key(row.path)}</th>${shown.map(([name]) => cell(row, name)).join("")}</tr>`).join("")}</tbody></table></div></div>`;
  const note = logged ? `<div class="muted small section">The effective configs that the runs logged.</div>` : "";
  return failed + note + (rows.length ? table : `<div class="empty">The configs do not differ (output locations aside).</div>`);
}
