/* expmgr web UI: A second set of the project's metrics that measures the same in another way ([metric_variant] of
   expmgr.toml): not charts of its own, but a switch that shows it in place of the first set */
import { esc, project } from "./core.js";

const def = () => project?.metric_variant;

/* The tag of the second set for a tag of the first one; every other tag stays */
export function variantTag(tag, on) {
  const v = def();
  return on && v && tag.startsWith(`${v.of}/`) ? v.group + tag.slice(v.of.length) : tag;
}

/* The tags without those of the second set that stand in for one of the first set, and whether there are any */
export function splitVariant(tags) {
  const v = def(), names = new Set(tags.map((t) => t.name));
  const isTwin = (n) => v && n.startsWith(`${v.group}/`) && names.has(v.of + n.slice(v.group.length));
  const base = tags.filter((t) => !isTwin(t.name));
  return { base, has: base.length < tags.length };
}

export function variantHtml(on) {
  const { labels, help } = def();
  return `<div class="seg variant">${labels.map((label, i) => `<button type="button" data-variant="${i}" class="${!!i === on ? "on" : ""}" aria-pressed="${!!i === on}">${esc(label)}</button>`).join("")}</div>${help ? `<button class="ci chart-info" data-help="${esc(help)}" title="${esc(help)}" aria-label="What this shows">i</button>` : ""}`;
}

/* Calls `changed` with the new state on a click on the other side of the switch in `root` */
export function bindVariant(root, changed) {
  const buttons = root.querySelectorAll("[data-variant]");
  buttons.forEach((b) => (b.onclick = () => {
    if (b.classList.contains("on")) return;
    buttons.forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); });
    changed(b.dataset.variant === "1");
  }));
}

/* Names the second set in the title of a chart that shows it */
export function markVariant(card, title, on) {
  card.querySelector(".chart-title .set")?.remove();
  if (variantTag(title, on) === title) return;
  const html = `<span class="set">${esc(def().labels[1].toLowerCase())}</span>`, sub = card.querySelector(".chart-title .sub");
  // Before what the chart says about its curves, also where that is there already
  sub ? sub.insertAdjacentHTML("beforebegin", html) : card.querySelector(".chart-title").insertAdjacentHTML("beforeend", html);
}
