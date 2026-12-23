/* expmgr web UI: Start: the router (hash routes #/, #/exp/<name>/<tab>, #/compare?names=..., #/data[/<family>/<version>], #/hosts, #/system, #/duel) and the header's scheduler state */
import { comparePage } from "./compare.js";
import { $, api, badge, codeChoice, codeText, color, dirtyCheck, ep, esc, every, jobProgress, morph, onCleanup, parseHash, project, runCleanups, setDirtyCheck, setProject, toast, waitJob } from "./core.js";
import { dataPage } from "./data.js";
import { experimentPage } from "./experiment.js";
import { experimentsPage } from "./experiments.js";
import { hostsPage } from "./hosts.js";
import { systemPage } from "./system.js";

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
  const { parts, query } = parseHash();
  const main = $("#main");
  if (!project) try { setProject((await api("/system")).project); } catch (e) { /* the page reports it */ }
  document.querySelectorAll("header nav a").forEach((a) => a.classList.toggle("active",
    a.dataset.nav === (["compare", "system", "duel", "data", "hosts"].includes(parts[0]) ? parts[0] : "experiments")));
  try {
    if (parts[0] === "exp" && parts[1] && parts[2]) await experimentPage(main, `${parts[1]}/${parts[2]}`, parts[3] || "overview");
    else if (parts[0] === "compare") await comparePage(main, query);
    else if (parts[0] === "system") await systemPage(main);
    else if (parts[0] === "hosts") await hostsPage(main);
    else if (parts[0] === "data") await dataPage(main, parts);
    else if (parts[0] === "duel") await window.DuelPage(main, query, { api, esc, ep, color, toast, waitJob, onCleanup, $, jobProgress, every, codeChoice, codeText });
    else await experimentsPage(main);
  } catch (e) {
    console.error(e); // shown on the page, and a failure for dev/ui_check.py
    main.innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
  }
}
window.addEventListener("hashchange", route);
window.addEventListener("beforeunload", (e) => { if (dirtyCheck && dirtyCheck()) { e.preventDefault(); e.returnValue = ""; } });

// --- header: scheduler state ------------------------------------------------------------------------------------------
export async function refreshSched() {
  try {
    const s = await api("/system");
    const el = $("#sched");
    if (s.queue_hold && !s.active.length) morph(el, `<span class="badge stalled">on hold</span>${s.queue.length ? ` · ${s.queue.length} queued` : ""}${s.interrupted.length ? ` · <a href="#/">${s.interrupted.length} interrupted</a>` : ""}`);
    else if (s.active.length) morph(el, `${badge("running")} <a href="#/exp/${ep(s.active[0])}">${esc(s.active[0])}</a>${s.active.length > 1 ? ` +${s.active.length - 1}` : ""}${s.queue.length ? ` · ${s.queue.length} queued` : ""}`);
    else if (s.blocked_by_external) morph(el, `<span class="badge stalled">waiting</span> for an external training to finish${s.queue.length ? ` · ${s.queue.length} queued` : ""}`);
    else if (s.queue_waiting) morph(el, `<span class="badge stalled">waiting</span> <span title="${esc(s.queue_waiting.reason)}">for a job that writes its data</span> · ${s.queue.length} queued`);
    else morph(el, `<span class="faint">idle${s.queue.length ? ` · ${s.queue.length} queued` : ""}</span>`);
    if (s.external_processes.length && s.active.length === 0 && !s.blocked_by_external) el.innerHTML += ` <span class="faint">· external training running</span>`;
    // A read-only preview (serve --read-only) says so on every page: its buttons do nothing
    if (s.read_only) el.innerHTML = `<span class="badge queued" title="A snapshot of the real server's state; it starts nothing and refuses changes">read-only preview</span> ` + el.innerHTML;
  } catch (e) { /* offline */ }
}
setInterval(() => { if (document.visibilityState === "visible") refreshSched(); }, 10000);

// --- start -------------------------------------------------------------------------------------------------------------
refreshSched();
route();
window.expmgr = { api, route };
