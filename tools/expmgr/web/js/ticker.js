/* expmgr web UI: The names of the running experiments in the header, passing from right to left if they do not fit */
import { $, esc } from "./core.js";

const PX_PER_S = 45;
/* The duration of a loop, "" at rest. Set by `fitTicker` and drawn again by every refresh, which therefore changes
   nothing and lets the names move on */
let loop = "";

/* One link to all running experiments. The second copy of the names closes the loop */
export function tickerHtml(names) {
  const text = names.map(esc).join(" · ");
  const state = loop ? `class="ticker moving" style="--ticker-s:${loop}"` : `class="ticker"`;
  return `<a ${state} href="#/compare?running" title="All running experiments"><span class="ticker-track"><span>${text}</span><span aria-hidden="true">${text}</span></span></a>`;
}

/* Let the names move if they are wider than the pane, always at the same speed; true if that changed */
export function fitTicker() {
  const pane = $(".ticker");
  if (!pane) return false;
  const track = pane.querySelector(".ticker-track"), width = track.firstElementChild.offsetWidth;
  const before = loop;
  // One loop passes the names and the gap to their copy
  const way = width + parseFloat(getComputedStyle(track).columnGap);
  loop = width > pane.clientWidth ? `${(way / PX_PER_S).toFixed(1)}s` : "";
  return loop !== before;
}
