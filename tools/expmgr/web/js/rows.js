/* expmgr web UI: The charts of a table of the project's [[charts]]: one per column. One run: a curve per row (class).
   Compared runs: a line per row with a dot per run at its newest value, in the run's color as in every other chart, and
   its earlier values as a fading trail; a curve per row and run would mix up what a color means */
import { color, esc } from "./core.js";

const NEUTRAL = ["--ink", "--ink-3"]; // after the series colors, so that ten rows differ
const ROW_PX = 22, AXIS_PX = 22, TOP_PX = 4, RIGHT_PX = 12;
const TRAIL = 20; // earlier values per run and row
export const NOTHING = 0.001; // below it a column that the others require reads 0.000

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const words = (row) => row.replace(/_/g, " ");
const finite = (points) => (points || []).filter((p) => p[2] !== null && isFinite(p[2]));

/* A chart per column of a table (groupTags): its tags in the order of the rows, each with the tag it requires */
export function rowCharts({ match, columns, rows, requires }) {
  const names = Object.keys(rows).sort();
  return columns.map((column) => {
    const title = match.replace("*", () => column).replace(/\/?\*/, "");
    const tags = names.map((row, index) => ({ tag: rows[row][column], split: row, index, requires: rows[row][requires] }));
    return { key: `${title}/*`, title, kind: "rows", tags: tags.filter((t) => t.tag) };
  }).filter((c) => c.tags.length);
}

/* The curves of one run, a color per row: the same in the charts of all columns */
export function rowLines(c, d, point) {
  return c.tags.map(({ tag, split, index }) => ({
    label: words(split), dash: index >= 8 + NEUTRAL.length,
    color: index % 10 < 8 ? color(index % 10) : css(NEUTRAL[index % 10 - 8]),
    points: (d.series[tag] || []).map((p) => point(p, p[2])).filter(Boolean),
  })).filter((s) => s.points.length);
}

/* The dots of the compared runs: {runs: [{label, color}], rows: [{label, dots: [{run, value, at, age, last, empty}]}]}.
   age: 0 (a run's first value) to 1 (its newest); empty: the column this one requires is 0, so the value says nothing.
   The rows are in the order of the required column in the first run, thus the same in the charts of all columns */
export function rowDots(c, data, names) {
  const rows = c.tags.map(({ tag, split, requires }) => {
    const dots = names.flatMap((n, run) => {
      const d = data[n], points = finite(d?.series[tag]);
      if (!points.length) return [];
      const needed = requires && requires !== tag ? new Map(finite(d.series[requires]).map((p) => [p[0], p[2]])) : null;
      const newest = points.at(-1)[0], every = Math.ceil(points.length / TRAIL);
      return points.filter((_, i) => (points.length - 1 - i) % every === 0).map(([step, , value]) => ({
        run, value, last: step === newest, age: newest ? step / newest : 1, empty: !!needed && !(needed.get(step) >= NOTHING),
        at: d.steps_per_epoch ? `epoch ${+(step / d.steps_per_epoch).toFixed(1)}` : `step ${step}`,
      }));
    }).filter((dot) => dot.last || !dot.empty);
    return { label: words(split), dots, rank: finite(data[names[0]]?.series[requires || tag]).at(-1)?.[2] ?? -Infinity };
  });
  rows.sort((a, b) => (a.rank === b.rank ? 0 : b.rank - a.rank));
  return { runs: names.map((label, i) => ({ label, color: color(i) })), rows: rows.filter((r) => r.dots.length) };
}

/* opts: {runs, rows (rowDots), robust, highlight: the Charts.Highlight of the tab} */
export class DotChart {
  constructor(el, opts) {
    this.el = el;
    el.classList.add("dots");
    el.innerHTML = `<svg role="img"></svg><div class="tooltip" hidden></div>`;
    [this.svg, this.tip] = el.children;
    this.legend = document.createElement("div");
    this.legend.className = "legend";
    el.after(this.legend);
    this.legend.onclick = (e) => {
      const run = e.target.closest(".entry")?.dataset.label;
      if (run !== undefined) this.opts.highlight.on(run);
    };
    el.onpointermove = el.onpointerdown = (e) => this.hover(e);
    el.onpointerleave = el.onpointercancel = () => { this.tip.hidden = true; };
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(el);
    this.set(opts);
  }

  set(opts) {
    this.opts = opts;
    opts.highlight.charts.add(this);
    const labels = [...this.legend.children].map((b) => b.dataset.label);
    // The entries stay the same elements, so a refresh takes no keyboard focus
    if (labels.join("\n") !== opts.runs.map((r) => r.label).join("\n")) {
      this.legend.innerHTML = opts.runs.map((r) => `<button type="button" class="entry" data-label="${esc(r.label)}"
        title="${Charts.FADE_HINT}"><span class="dot" style="background:${r.color}"></span>${esc(r.label)}</button>`).join("");
    }
    this.refocus();
  }

  refocus() {
    for (const b of this.legend.children) b.setAttribute("aria-pressed", b.dataset.label === this.opts.highlight.label);
    this.draw();
  }

  faded(run) {
    return this.opts.highlight.fades(this.opts.runs[run].label, this.opts.runs.map((r) => r.label));
  }

  domain() {
    const dots = this.opts.rows.flatMap((r) => r.dots), values = dots.map((d) => d.value);
    let [lo, hi] = this.opts.robust ? Charts.robustRange(values) : [Math.min(...values), Math.max(...values)];
    // Every newest value is in the chart, and 0 is the start where nothing is negative
    for (const d of dots) if (d.last) { lo = Math.min(lo, d.value); hi = Math.max(hi, d.value); }
    lo = Math.min(...values) >= 0 ? 0 : lo;
    return [lo, hi > lo ? hi + (hi - lo) * 0.04 : lo + 1];
  }

  draw() {
    const W = this.el.clientWidth, { rows } = this.opts;
    if (!W) return;
    const bottom = TOP_PX + rows.length * ROW_PX;
    this.svg.setAttribute("height", bottom + AXIS_PX);
    if (!rows.length) { this.svg.innerHTML = `<text x="10" y="16">no data</text>`; return; }
    const [lo, hi] = this.domain();
    const left = Math.min(W * 0.4, 6.4 * Math.max(...rows.map((r) => r.label.length)) + 12);
    const X = (v) => left + ((v - lo) / (hi - lo)) * (W - left - RIGHT_PX);
    const at = Charts.ticks(lo, hi, Math.max(2, Math.floor((W - left) / 70)));
    const digits = at.length > 1 ? Math.max(0, -Math.floor(Math.log10(at[1] - at[0]) + 1e-9)) : 2;
    this.svg.innerHTML = at.map((v) => `<line class="grid" x1="${X(v)}" x2="${X(v)}" y1="${TOP_PX}" y2="${bottom}"/>
        <text x="${X(v)}" y="${bottom + 15}" text-anchor="middle">${v.toFixed(digits)}</text>`).join("") +
      rows.map((r, i) => {
        const y = TOP_PX + (i + 0.5) * ROW_PX;
        const shown = this.inOrder(r.dots).filter((d) => d.value >= lo && d.value <= hi);
        return `<g data-row="${esc(r.label)}"><text class="row" x="${left - 10}" y="${y + 4}" text-anchor="end">${esc(r.label)}</text>${shown.map((d) => this.dot(d, X(d.value), y)).join("")}</g>`;
      }).join("");
  }

  /* From the bottom to the top: the run in front after the others, then the newer value over the older one, whichever
     run it is of. Runs are of different lengths, so new is measured by a run's own newest value */
  inOrder(dots) {
    return [...dots].sort((a, b) => this.faded(b.run) - this.faded(a.run) || a.age - b.age);
  }

  dot({ run, last, age, empty }, x, y) {
    const { label, color: c } = this.opts.runs[run];
    const r = last ? (empty ? 4 : 5) : 1.3 + 2.4 * age;
    const opacity = (last ? 1 : 0.12 + 0.5 * age * age) * (this.faded(run) ? 0.15 : 1);
    const paint = !last ? `fill:${c}` : empty ? `fill:var(--surface);stroke:${c}` : `fill:${c};stroke:var(--surface)`;
    return `<circle cx="${x.toFixed(1)}" cy="${y}" r="${r.toFixed(2)}" style="${paint}" opacity="${opacity.toFixed(3)}" data-run="${esc(label)}"${last ? " data-last" : ""}${empty ? " data-empty" : ""}/>`;
  }

  /* The newest values of the row under the pointer */
  hover(e) {
    const box = this.el.getBoundingClientRect();
    const i = Math.floor((e.clientY - box.top - TOP_PX) / ROW_PX), row = this.opts.rows[i];
    this.tip.hidden = !row;
    if (!row) return;
    this.tip.innerHTML = `<div class="t">${esc(row.label)}</div>` + this.opts.runs.map((r, run) => {
      const d = row.dots.find((x) => x.last && x.run === run);
      return `<div class="r"><span><span class="dot" style="background:${r.color}"></span>${esc(r.label)}${d ? ` <span class="faint">${d.at}</span>` : ""}</span><b class="num">${d && !d.empty ? Charts.fmt(d.value) : "–"}</b></div>`;
    }).join("");
    const x = e.clientX - box.left, w = this.tip.offsetWidth, h = this.tip.offsetHeight;
    this.tip.style.left = `${Math.max(0, x + 14 + w > box.width ? x - 14 - w : x + 14)}px`;
    // Beside the row, not over it
    this.tip.style.top = `${i < this.opts.rows.length / 2 ? TOP_PX + (i + 1) * ROW_PX + 2 : TOP_PX + i * ROW_PX - h - 2}px`;
  }

  destroy() {
    this.opts.highlight.leave(this);
    this.ro.disconnect();
    this.legend.remove();
    this.el.innerHTML = "";
  }
}
