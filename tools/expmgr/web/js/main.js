/* expmgr web UI: Start: the router (hash routes #/, #/exp/<name>/<tab>, #/compare?names=... or ?running, #/data[/<family>/<version>], #/hosts, #/system, #/duel) and the header's scheduler state */
import { comparePage } from "./compare.js";
import { $, api, badge, codeChoice, codeText, color, dataLine, dirtyCheck, ep, esc, every, failureOf, jobProgress, leftPage, morph, onCleanup, parseHash, project, runCleanups, setDirtyCheck, setProject, toast, waitJob } from "./core.js";
import { dataPage } from "./data.js";
import { experimentPage } from "./experiment.js";
import { experimentsPage, showError } from "./experiments.js";
import { hostsPage } from "./hosts.js";
import { systemPage } from "./system.js";
import { fitTicker, tickerHtml } from "./ticker.js";

export let lastHash = location.hash;
/* Reassigned only here (an import is read-only): the Compare page keeps it in step when it rewrites the hash */
export function setLastHash(h) { lastHash = h; }

export async function route() {
  if (dirtyCheck && dirtyCheck() && !confirm("Discard unsaved changes to the config?")) {
    history.replaceState(null, "", lastHash || "#/");
    return;
  }
  setLastHash(location.hash);
  setDirtyCheck(null);
  runCleanups();
  const left = leftPage();
  const { parts, query } = parseHash();
  const main = $("#main");
  if (!project) try { setProject((await api("/system")).project); } catch (e) { /* the page reports it */ }
  if (left()) return;
  document.querySelectorAll("header nav a").forEach((a) => a.classList.toggle("active",
    a.dataset.nav === (["compare", "system", "duel", "data", "hosts"].includes(parts[0]) ? parts[0] : "experiments")));
  try {
    if (parts[0] === "exp" && parts[1] && parts[2]) await experimentPage(main, `${parts[1]}/${parts[2]}`, parts[3] || "overview");
    else if (parts[0] === "compare") await comparePage(main, query);
    else if (parts[0] === "system") await systemPage(main);
    else if (parts[0] === "hosts") await hostsPage(main);
    else if (parts[0] === "data") await dataPage(main, parts);
    else if (parts[0] === "duel") await window.DuelPage(main, query, { api, esc, ep, color, toast, waitJob, onCleanup, leftPage, $, jobProgress, every, codeChoice, codeText, dataLine, failureOf, showError });
    else await experimentsPage(main);
  } catch (e) {
    if (left()) return; // it failed on elements that went with it: the page shown now is another one
    console.error(e); // shown on the page, and a failure for dev/ui_check.py
    main.innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
  }
}
window.addEventListener("hashchange", route);
window.addEventListener("beforeunload", (e) => { if (dirtyCheck && dirtyCheck()) { e.preventDefault(); e.returnValue = ""; } });

// --- header: scheduler state ------------------------------------------------------------------------------------------
function schedHtml(s) {
  const queued = s.queue.length ? ` · ${s.queue.length} queued` : "";
  // A read-only preview (serve --read-only) says so on every page: its buttons do nothing
  const preview = s.read_only ? `<span class="badge queued" title="A snapshot of the real server's state; it starts nothing and refuses changes">read-only preview</span> ` : "";
  if (s.active.length) return `${preview}${badge("running")} ${tickerHtml(s.active)}${queued}`;
  const external = s.external_processes.length && !s.blocked_by_external ? ` <span class="faint">· external training running</span>` : "";
  let state;
  if (s.queue_hold) state = `<span class="badge stalled">on hold</span>${queued}${s.interrupted.length ? ` · <a href="#/">${s.interrupted.length} interrupted</a>` : ""}`;
  else if (s.blocked_by_external) state = `<span class="badge stalled">waiting</span> for an external training to finish${queued}`;
  else if (s.queue_waiting) state = `<span class="badge stalled">waiting</span> <span title="${esc(s.queue_waiting.reason)}">for a job that writes its data</span>${queued}`;
  else state = `<span class="faint">idle${queued}</span>`;
  return preview + state + external;
}

let sched = null; // the last answer of /system, drawn again when the window changes its width
function drawSched() {
  if (!sched) return;
  morph($("#sched"), schedHtml(sched));
  if (fitTicker()) morph($("#sched"), schedHtml(sched));
}
export async function refreshSched() {
  try { sched = await api("/system"); } catch (e) { return; /* offline */ }
  drawSched();
}
// Once per frame: dragging the window's edge sends many events, and each drawing measures the layout
let redraw = 0;
window.addEventListener("resize", () => {
  cancelAnimationFrame(redraw);
  redraw = requestAnimationFrame(drawSched);
});
setInterval(() => { if (document.visibilityState === "visible") refreshSched(); }, 10000);

// --- start -------------------------------------------------------------------------------------------------------------
refreshSched();
route();
window.expmgr = { api, route };
