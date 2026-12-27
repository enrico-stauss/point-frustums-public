/* expmgr web UI: the x axis of the metric charts: epochs, steps, or the time a run has trained (the server's clock,
   src/elapsed.rs: from the start of the first launch, without the pauses of a stopped run) */
import { $ } from "./core.js";

const AXES = { epoch: "Epochs", step: "Steps", time: "Time" };
export const xAxis = (x) => (Object.hasOwn(AXES, x) ? x : "epoch");
export const xAxisHtml = (x) => `<div class="seg" id="xaxis">${Object.entries(AXES).map(([k, label]) =>
  `<button data-x="${k}" class="${k === x ? "on" : ""}">${label}</button>`).join("")}</div><span class="small faint" id="xaxis-note" hidden></span>`;

/* The axis the charts are drawn on: a run without epochs has only its steps in common with the others */
const noEpochs = (data) => Object.keys(data).filter((n) => data[n].without_epochs);
export const drawnAxis = (axis, data) => (axis === "epoch" && noEpochs(data).length ? "step" : axis);

/* A chart point of a stored point [step, wall_time, value, elapsed] of run `d` (GET /compare, `elapsed` with time=true): [x, y], over time with the
   epoch or step as the tooltip's note; null if the point has no usable time */
export function xPoint(d, axis) {
  const spe = d.steps_per_epoch;
  if (axis !== "time") return ([step], y) => [axis === "epoch" && spe ? step / spe : step, y];
  return ([step, , , elapsed], y) => (elapsed === null ? null : [elapsed, y, spe ? `epoch ${Charts.fmt(step / spe)}` : `step ${step}`]);
}

/* The chart options of the axis */
export const xOptions = (axis) => (axis === "time" ? { xLabel: "time", xFormat: elapsedText, xTicks: elapsedTicks } : { xLabel: axis });

const HOUR = 3600, DAY = 24 * HOUR;
const UNITS = [[DAY, "d"], [HOUR, "h"], [60, "min"], [1, "s"]];
/* "45 s", "12 min 30 s", "3 h 20 min", "2 d 5 h 10 min": seconds only below an hour */
export function elapsedText(seconds) {
  return exactText(seconds < HOUR ? Math.round(seconds) : 60 * Math.round(seconds / 60));
}
function exactText(seconds) {
  const parts = [];
  for (const [size, unit] of UNITS) {
    const n = Math.floor(seconds / size);
    if (n) parts.push(`${n} ${unit}`);
    seconds -= n * size;
  }
  return parts.join(" ") || "0";
}

/* About `count` ticks [{at, label}] at readable times: the steps divide the next unit. Labels of whole hours are short
   and may stand closer */
const TICK_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, ...[1, 2, 3, 4, 6, 8, 12, 24].map((h) => h * HOUR)];
export function elapsedTicks(lo, hi, count) {
  const raw = (hi - lo) / count;
  const step = TICK_STEPS.find((s) => s >= (s < HOUR ? raw : raw / 1.5)) ?? DAY * Math.ceil(raw / 1.5 / DAY);
  const out = [];
  // None before the run: a stacked chart whose first point is at 0 starts one interval earlier (charts.js, firstBand)
  for (let t = Math.max(0, Math.ceil(lo / step)) * step; t <= hi; t += step) out.push({ at: t, label: exactText(t) });
  return out;
}

/* Says under the switch for which runs the time is not what it seems, and why there are no epochs */
export function noteAxis(axis, data) {
  const el = $("#xaxis-note");
  if (!el) return;
  const names = (from) => Object.keys(data).filter((n) => axis === "time" && data[n].time_from === from).join(", ");
  const guessed = names("first_point"), none = names(null), notes = [];
  if (guessed) notes.push(`No launch recorded, time since the first logged point with any pauses: ${guessed}`);
  if (none) notes.push(`Not shown, logged without times: ${none}`);
  if (drawnAxis(axis, data) !== axis) notes.push(`Drawn over steps, trained without epochs: ${noEpochs(data).join(", ")}`);
  el.hidden = !notes.length;
  el.textContent = notes.join(". ");
}
