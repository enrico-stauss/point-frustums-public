/* expmgr web UI: The Views tab: a run's artifacts in the project's custom views (.expmgr/views), and as a list */
import { $, api, clock, enc, ep, esc, jobForm, leftPage, onCleanup, size, toast } from "./core.js";
import { showError } from "./experiments.js";
import { route } from "./main.js";
import { bindCompareControls, compareControlsHtml, comparedWith, loadView, setView } from "./metrics.js";

const MEDIA_TYPE = /^[a-z0-9][a-z0-9._-]*\/[a-z0-9][a-z0-9._-]*@v\d+$/;
const LISTED = 500;
const READY_MS = 20000; // without a sign of a view that is not ready
const MESSAGES_MAX = 1000; // of a view that wait for the page; its bridge has at most 32 requests on the way
const AT_ONCE = 4; // answers in work, and messages per turn: the rest of a browser's six connections stays for the page

/* What the tab has to show for a run: its artifacts by media type, what was left out, and the project's jobs that make
   some. Null: nothing, no tab */
export async function viewsOffered(name) {
  const [found, kinds] = await Promise.all([
    api(`/experiments/${ep(name)}/artifacts?limit=0`).catch(() => ({ types: {} })),
    api("/job-kinds").catch(() => []),
  ]);
  const jobs = kinds.filter((k) => k.scope !== "global" && MEDIA_TYPE.test(k.produces || ""));
  return Object.keys(found.types).length || found.skipped || jobs.length ? { ...found, jobs } : null;
}

export async function viewsTab(el, e) {
  const left = leftPage();
  const [offered, views, allList, groups, settings] = await Promise.all([viewsOffered(e.name), api("/views"), api("/experiments"), api("/groups"), loadView(e.name)]);
  if (left()) return;
  const { types, skipped, jobs } = offered || { types: {}, jobs: [] };
  const fitting = views.filter((v) => !v.error && v.media_types.some((t) => types[t]));
  const all = allList.filter((x) => x.name !== e.name && x.metrics_db);
  const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
  const compared = () => comparedWith(e.name).filter((n) => all.some((x) => x.name === n));
  const chosen = fitting.some((v) => v.id === settings.artifact_view) || settings.artifact_view === "" ? settings.artifact_view : fitting[0]?.id;
  el.innerHTML = `
    ${views.filter((v) => v.error).map((v) => `<div class="msg err">The view <b>${esc(v.id)}</b> is broken: ${esc(v.error)}</div>`).join("")}
    ${skipped ? `<div class="msg warn">${skipped.count === 1 ? "An artifact was left out for its size:" : `${esc(skipped.count)} artifacts were left out for their size, the last one`} “${esc(skipped.key)}” (${esc(skipped.media_type)}) at step ${esc(skipped.step)}: ${esc(skipped.reason)}</div>` : ""}
    <div class="row section">
      ${fitting.length ? `<label class="field">View <select id="view-pick">${fitting.map((v) => `<option value="${esc(v.id)}">${esc(v.title)}</option>`).join("")}<option value="">List of artifacts</option></select></label>` : ""}
      ${jobs.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}: makes ${esc(k.produces)}">${esc(k.title || k.kind)}…</button>`).join("")}
      <span class="grow"></span><span class="row" id="view-compare">${compareControlsHtml(all, baseline !== e.name ? baseline : null, compared(), e.group)}</span></div>
    <div id="view-box"></div>`;
  // A sync of the run's store replaces what a job adds here while the run goes on elsewhere
  const intro = e.alive && e.executor && e.executor !== "local" ? `This run trains on ${e.executor}. Its store is copied from there and replaces the one here, with what this job adds: run it once the training has ended.` : "";
  el.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(jobs[+b.dataset.kind], e.name, { intro })));
  const pick = $("#view-pick"), box = $("#view-box");
  let unmount = () => {}, shown = 0;
  onCleanup(() => unmount());
  const show = () => {
    const mine = ++shown, over = () => left() || mine !== shown;
    unmount();
    const view = fitting.find((v) => v.id === pick?.value);
    $("#view-compare").hidden = !view?.supports_compare;
    unmount = view ? mountView(box, view, view.supports_compare ? [e.name, ...compared()] : [e.name]) : () => {};
    if (!view) listArtifacts(box, e, types, over).catch((err) => { if (!over()) showError(err.message); });
  };
  if (pick) {
    pick.value = chosen;
    pick.onchange = () => { setView(e.name, { artifact_view: pick.value }); show(); };
  }
  bindCompareControls(el, e.name, baseline, show);
  show();
}

/* A view in its sandbox: a frame with an origin of its own, which gets nothing but answers to its messages, and only for
   `experiments` and the media types it declares (the protocol: web/viewclient.js). Returns what ends it */
function mountView(box, view, experiments) {
  box.innerHTML = `<div class="custom-view"><div class="small muted" id="view-note">Loading ${esc(view.title)}…</div></div>`;
  const note = $("#view-note", box), frame = document.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts");
  frame.title = view.title;
  frame.src = `/api/views/${enc(view.id)}/document`;
  let ready = false, ended = false, working = 0, timer = 0, asked = false, error = "";
  const waiting = [], turn = new MessageChannel();
  const end = () => { ended = true; clearTimeout(timer); removeEventListener("message", receive); turn.port1.close(); waiting.length = 0; frame.remove(); };
  const fail = (why) => { end(); say(why); };
  const say = (why) => { note.className = "msg err"; note.textContent = `${view.title}: ${why}${error ? `\nIts last error: ${error}` : ""}`; };
  // The time without a request, but not while it waits for an answer: that may be a large artifact. Other messages are no
  // sign of a view that gets on: with them a broken one would stay for good
  const watch = () => {
    clearTimeout(timer);
    if (!ready && !ended && !working) timer = setTimeout(() => fail(`the view did not become ready within ${READY_MS / 1000} s and was ended`), READY_MS);
  };
  const answer = async ({ id, method, params }) => {
    const message = { expmgr: 1, type: "response", id };
    working++;
    watch();
    try { message.result = await reply(view, experiments, frame, method, params || {}); } catch (err) { message.error = err.message; }
    working--;
    // "*": the frame's origin is opaque. It stays the view's or another page of this server (frame-src)
    frame.contentWindow?.postMessage(message, "*", message.result instanceof ArrayBuffer ? [message.result] : []);
    next();
    watch();
  };
  const handle = (data) => {
    if (data?.expmgr !== 1) return;
    if (data.type === "request") answer(data);
    if (data.type === "ready" && !ready) { ready = true; watch(); note.hidden = !error; }
    if (data.type === "error") { error = String(data.message).slice(0, 500); note.hidden = false; say("an error in the view"); }
  };
  // A few messages per turn of the event loop, and the page comes between them. What a view sends faster than that piles
  // up in `waiting` however slow the page is; a limit per second would never be reached by one that is blocked
  const next = () => {
    if (asked || ended || !waiting.length || working >= AT_ONCE) return;
    asked = true;
    turn.port2.postMessage(0);
  };
  turn.port1.onmessage = () => {
    asked = false;
    for (let n = 0; n < AT_ONCE && working < AT_ONCE && waiting.length; n++) handle(waiting.shift());
    next();
  };
  function receive(ev) {
    if (ev.source !== frame.contentWindow) return;
    if (waiting.push(ev.data) > MESSAGES_MAX) return fail("the view sent too many messages and was ended");
    next();
  }
  addEventListener("message", receive);
  note.after(frame);
  watch();
  return end;
}

/* The answer to a request of a view. `params` come from its code: names are compared, never put into a path as they are */
async function reply(view, experiments, frame, method, params) {
  if (method === "context") {
    const theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    return { experiments, media_types: view.media_types, theme, width: frame.clientWidth, height: frame.clientHeight };
  }
  const { experiment = experiments[0], media_type, id } = params;
  if (!experiments.includes(experiment)) throw new Error("the page does not show this experiment");
  if (method === "listArtifacts") {
    if (media_type !== undefined && !view.media_types.includes(media_type)) throw new Error("the view does not declare this media type");
    const found = await api(`/experiments/${ep(experiment)}/artifacts?media_type=${enc(media_type ?? view.media_types.join(","))}`);
    return found.artifacts.map((a) => ({ experiment, ...a }));
  }
  if (method === "fetchArtifact") {
    if (!Number.isSafeInteger(id)) throw new Error("the id of an artifact is a number");
    const res = await api(`/experiments/${ep(experiment)}/artifacts/${id}`, { raw: true });
    if (!view.media_types.includes(res.headers.get("x-expmgr-media-type"))) throw new Error("the view does not declare this artifact's media type");
    return res.arrayBuffer();
  }
  throw new Error("version 1 of the bridge has no such method");
}

/* The plain list, for media types without a view */
async function listArtifacts(box, e, types, over) {
  // The newest of each type: one that is logged at every step would push the others out of a common list
  const lists = await Promise.all(Object.keys(types).map((type) => api(`/experiments/${ep(e.name)}/artifacts?media_type=${enc(type)}&limit=${LISTED}`)));
  const artifacts = lists.flatMap((list) => list.artifacts);
  if (over()) return;
  const url = (a) => `/experiments/${ep(e.name)}/artifacts/${a.id}`;
  const row = (a) => `<tr><td>${esc(a.key)}</td><td class="n num">${esc(a.step)}</td><td class="n num nowrap">${a.bytes < 1000 ? `${esc(a.bytes)} B` : size(a.bytes)}</td><td class="small nowrap hide-phone">${esc(clock(a.wall_time))}</td>
    <td class="nowrap"><a href="/api${url(a)}" download>Download</a> <button class="icon" data-del="${esc(a.id)}" title="Delete this artifact">Delete</button></td></tr>`;
  const card = ([type, n]) => {
    const rows = artifacts.filter((a) => a.media_type === type);
    return `<div class="card section" style="padding:0"><div class="row" style="padding:12px 14px 0"><b class="mono">${esc(type)}</b>
        <span class="small faint">${rows.length < n ? `the newest ${rows.length} of ${n}` : n}</span><span class="grow"></span><button class="icon" data-del-type="${esc(type)}" title="Delete every artifact of this type">Delete all</button></div>
      <div class="table-wrap"><table><thead><tr><th>Key</th><th class="n">Step</th><th class="n">Size</th><th class="hide-phone">Logged</th><th></th></tr></thead><tbody>${rows.map(row).join("")}</tbody></table></div></div>`;
  };
  box.innerHTML = Object.entries(types).map(card).join("") || `<div class="empty">No artifacts.</div>`;
  const remove = async (question, path) => {
    if (!confirm(question)) return;
    try { toast(`${(await api(path, { method: "DELETE" })).deleted} deleted`); route(); } catch (err) { showError(err.message); }
  };
  box.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => {
    const a = artifacts.find((x) => x.id === +b.dataset.del);
    remove(`Delete ${a.key} (step ${a.step})?`, url(a));
  }));
  box.querySelectorAll("[data-del-type]").forEach((b) => (b.onclick = () => remove(`Delete all ${types[b.dataset.delType]} artifacts of ${b.dataset.delType}?`, `/experiments/${ep(e.name)}/artifacts?media_type=${enc(b.dataset.delType)}`)));
}
