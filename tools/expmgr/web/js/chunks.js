/* expmgr web UI: The chunks of a dataset's streams on the Data page: which copy holds which chunk, a selection, and
   the data jobs started on it (sync, remove, build) with their progress */
import { $, api, esc, jobBadge, jobForm, jobProgress, morph, project, toast } from "./core.js";
import { showError } from "./experiments.js";
import { gb } from "./system.js";

/* The project's jobs this page starts, by what they do, and the labels of the build form's parameters where the
   manifest gives none. The one place in expmgr that names project job kinds. TEMPORARY: see map/temporary.md */
export const DATA_JOBS = { build: "nuscenes.build", sync: "data.sync", remove: "data.remove" };
const BUILD_LABELS = { version: "Dataset version", parts: "Parts to build", target: "Where to build it", local: "Local stream directory",
  bucket: "Bucket stream", num_workers: "Workers", output: "Stream", source_dir: "Directory with downloaded archives" };
const TARGET_NOTES = { local: "this machine", bucket: "the bucket only", both: "this machine, then mirrored to the bucket" };
export const dataKind = (role) => ((project && project.jobs) || []).find((k) => k.kind === DATA_JOBS[role]);

/* The data jobs whose result the descriptor does not show yet: queued or running, or ended after the descriptor was
   written (its describe is still to come); a failed or cancelled job changed nothing to wait for */
export function pendingJobs(jobs, describedAt) {
  const since = Date.parse(describedAt || "") / 1000 || 0;
  const kinds = [DATA_JOBS.sync, DATA_JOBS.remove];
  return (jobs || []).filter((j) => kinds.includes(j.kind) && (j.status === "running" || (j.status === "done" && j.ended > since)));
}

/* Per copy (uri) the chunk keys (split/name) a pending job writes: a sync its destination, a remove its copy */
function pendingChunks(jobs, describedAt) {
  const by = new Map();
  for (const j of pendingJobs(jobs, describedAt)) {
    const p = j.params || {}, uri = j.kind === DATA_JOBS.sync ? p.dst : p.location;
    if (!by.has(uri)) by.set(uri, new Set());
    for (const name of String(p.chunks || "").split(" ").filter(Boolean)) by.get(uri).add(name.includes("/") ? name : `${p.splits}/${name}`);
  }
  return by;
}

/* Per split the catalog's chunks by group (in index order), each with its hash and state in every copy that lists
   its chunks: present, missing, or conflict (held with another hash than another copy holds) */
export function chunkModel(stream, pending = new Map()) {
  const locs = (stream.locations || []).filter((l) => l.chunks);
  const splits = Object.entries(stream.catalog || {}).map(([split, entries]) => {
    const groups = new Map();
    const chunks = entries.map((e) => {
      const held = locs.map((l) => l.chunks[split]?.[e.name] || null);
      const hashes = new Set(held.filter(Boolean));
      const state = held.map((h) => (!h ? "missing" : hashes.size > 1 ? "conflict" : "present"));
      const key = `${split}/${e.name}`;
      const c = { ...e, split, held, state, key, pending: locs.map((l) => !!pending.get(l.uri)?.has(key)) };
      const g = e.group ?? "";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(c);
      return c;
    });
    return { split, chunks, groups: [...groups].map(([group, cs]) => ({ group, chunks: cs })) };
  });
  return { locs, splits, chunks: splits.flatMap((s) => s.chunks) };
}

/* What the selection allows. Sync: per target copy (readable, or absent: it holds nothing yet) the chunks it lacks,
   each copied from the first readable copy that holds it (a conflict is left to a person). Remove: per readable copy
   the chunks of the selection it holds. A chunk with a pending job on a copy is left out for that copy (no second
   job for the same work); one being removed is no source */
export function selectionActions(model, keys) {
  const chosen = model.chunks.filter((c) => keys.has(c.key));
  const ok = (i) => model.locs[i].status === "ok";
  const sync = [], remove = [];
  model.locs.forEach((dst, b) => {
    if (!ok(b) && dst.status !== "absent") return;
    const from = new Map();
    for (const c of chosen) {
      if (c.state[b] !== "missing" || c.pending[b]) continue;
      const a = c.state.findIndex((st, i) => st === "present" && ok(i) && !c.pending[i]);
      if (a < 0) continue;
      if (!from.has(a)) from.set(a, []);
      from.get(a).push(c);
    }
    const chunks = [...from.values()].flat();
    if (chunks.length) sync.push({ dst, b, chunks, from: [...from].map(([a, cs]) => ({ src: model.locs[a], chunks: cs })) });
  });
  model.locs.forEach((loc, a) => {
    const cs = chosen.filter((c) => c.held[a] && !c.pending[a]);
    if (cs.length && ok(a)) remove.push({ loc, a, chunks: cs });
  });
  return { chosen, sync, remove };
}

/* The chunks whose data a removal from the copies `idx` loses: a copy in idx holds it with a hash that no other copy
   holds */
export function lostBy(model, chunks, idx) {
  const out = new Set(idx);
  return chunks.filter((c) => [...out].some((a) => c.held[a] && !c.held.some((h, j) => !out.has(j) && h === c.held[a])));
}

const BOX_COLS = 20;
const sizeOf = (cs) => cs.reduce((n, c) => n + (c.bytes || 0), 0);
const groupName = (g) => (g === "" ? "all" : g);
const countText = (cs) => `${cs.length.toLocaleString("en-US")} chunk${cs.length === 1 ? "" : "s"} (${gb(sizeOf(cs))})`;

/* The selection of each stream (dataset id and stream id → chunk keys) and what the handlers of a drawn card need */
const selections = new Map();
const views = new Map();
const selectionOf = (cardId) => {
  if (!selections.has(cardId)) selections.set(cardId, new Set());
  return selections.get(cardId);
};

function boxes(chunks, i, cols, keys) {
  // cols 0: as many as the row's width holds (a wide group); the rows of a group have one width, so a chunk keeps its
  // place in every copy's row
  const cells = chunks.map((c) => `<i class="cbox ${c.state[i]}${c.pending[i] ? " pending" : ""}${keys.has(c.key) ? " sel" : ""}" data-c="${esc(c.key)}" data-l="${i}"></i>`);
  return `<div class="ck-boxes" style="grid-template-columns:repeat(${cols || "auto-fill"}, var(--ck))">${cells.join("")}</div>`;
}
function splitBlock(s, model, keys) {
  const groups = s.groups.map((g, gi) => {
    const wide = g.chunks.length > BOX_COLS, cols = wide ? 0 : g.chunks.length;
    const rows = model.locs.map((l, i) => `<div class="ck-row${l.status === "unreachable" ? " stale" : ""}"><span class="ck-lname" title="${esc(l.uri)}${l.status === "ok" ? "" : ` (${esc(l.status)})`}">${esc(l.id)}</span>${boxes(g.chunks, i, cols, keys)}</div>`);
    return `<div class="ck-group${wide ? " wide" : ""}"><button class="ck-head small" data-g="${gi}" data-s="${esc(s.split)}" title="Select the ${countText(g.chunks)} of group ${esc(groupName(g.group))}">${esc(groupName(g.group))} <span class="faint">${g.chunks.length}</span></button>${rows.join("")}</div>`;
  });
  return `<div class="ck-split"><button class="ck-head" data-s="${esc(s.split)}" title="Select all chunks of ${esc(s.split)}"><b>${esc(s.split)}</b> <span class="faint small">${countText(s.chunks)}</span></button>
    <div class="ck-groups">${groups.join("")}</div></div>`;
}

const LEGEND = `<div class="legend"><span><i class="cbox present"></i> present</span><span><i class="cbox missing"></i> missing</span>
  <span><i class="cbox conflict"></i> conflict, crossed (another hash than in another copy)</span><span title="A sync or remove is queued or runs for it, or its result is not described yet"><i class="cbox missing pending"></i> job pending, striped</span><span title="While a selection exists, the chunks outside it are drawn light with an edge"><i class="cbox present"></i><i class="cbox present faded"></i> selected / not</span></div>`;

/* Per card: the copies ticked in the pane's Sync to / Remove from lists, and whether the pane was put away (Done) */
const ticks = new Map();
const ticksOf = (cardId) => {
  if (!ticks.has(cardId)) ticks.set(cardId, { sync: null, remove: new Set(), away: false, busy: null, paneH: 0 });
  return ticks.get(cardId);
};

/* The objects per class of the chunks (where the catalog has item counts): one bar per class, longest = most */
function classBars(chunks, classes) {
  if (!classes.length || !chunks.every((c) => Array.isArray(c.classes))) return "";
  const sums = classes.map((_, k) => chunks.reduce((n, c) => n + (c.classes[k] || 0), 0));
  const max = Math.max(1, ...sums);
  const rows = classes.map((name, k) => `<span class="ck-cls">${esc(name.replaceAll("_", " "))}</span><span class="ck-bar"><i style="width:${(100 * sums[k] / max).toFixed(1)}%"></i></span><span class="ck-num">${sums[k].toLocaleString("en-US")}</span>`);
  return `<div class="ck-sect"><div class="small faint">Objects per class (annotations in the ${chunks.length === 1 ? "chunk's" : "selection's"} samples)</div><div class="ck-bars">${rows.join("")}</div></div>`;
}

/* A drop-down list of copies to tick; its summary names the ticked ones */
function copyPicker(role, options, ticked) {
  const names = options.filter((o) => ticked.has(o.i)).map((o) => esc(o.loc.id));
  return `<details class="ck-dd" data-dd="${role}"><summary class="btn">${names.length ? names.join(", ") : "choose…"} <span class="faint">▾</span></summary>
    <div class="ck-dd-list card">${options.map((o) => `<label class="check"><input type="checkbox" data-tick="${role}" value="${o.i}" ${ticked.has(o.i) ? "checked" : ""}>
      <span class="grow">${esc(o.loc.id)}${o.loc.status === "absent" ? ' <span class="faint">(empty)</span>' : ""}</span> <span class="small faint nowrap">${esc(o.note)}</span></label>`).join("")}</div></details>`;
}

/* The pane at the bottom of the screen while chunks are selected: what they are (one chunk: its details), their
   objects per class, and Sync to / Remove from with the copies to act on */
function sheet(cardId, model, classes) {
  const t = ticksOf(cardId), { chosen, sync, remove } = selectionActions(model, selectionOf(cardId));
  if (!chosen.length || t.away) return "";
  // A single target is ticked whenever there is one (also again after a job emptied the list)
  if (!t.sync?.size || [...t.sync].some((i) => !sync.some((x) => x.b === i))) t.sync = new Set(sync.length === 1 ? [sync[0].b] : []);
  for (const i of [...t.remove]) if (!remove.some((x) => x.a === i)) t.remove.delete(i);
  const items = chosen.reduce((n, c) => n + (c.items || 0), 0);
  const title = chosen.length === 1 ? `<b class="mono">${esc(chosen[0].name)}</b>` : `<b>${chosen.length.toLocaleString("en-US")} chunks</b>`;
  const about = chosen.length === 1 ? details(model, chosen[0], false)
    : `${[...new Set(chosen.map((c) => c.split))].map(esc).join(", ")} · ${items.toLocaleString("en-US")} items · ${gb(sizeOf(chosen))}`;
  const syncKind = dataKind("sync"), removeKind = dataKind("remove");
  const why = (role) => `the project declares no job ${DATA_JOBS[role]}`;
  const syncN = sync.filter((x) => t.sync.has(x.b)).reduce((n, x) => n + x.chunks.length, 0);
  const pendingN = chosen.filter((c) => c.pending.some(Boolean)).length;
  // While a submission runs (its check can take seconds) both buttons wait: a second click must not start it twice
  const label = (role, text) => (t.busy === role ? "Starting…" : text), off = (ok) => (ok && !t.busy ? "" : "disabled");
  const removing = remove.filter((x) => t.remove.has(x.a)), removeN = new Set(removing.flatMap((x) => x.chunks.map((c) => c.key))).size;
  const syncRow = sync.length
    ? `<div class="ck-act"><span class="ck-label">Sync to</span>${copyPicker("sync", sync.map((x) => ({ i: x.b, loc: x.dst, note: `${x.chunks.length} missing` })), t.sync)}
        <button data-sync ${off(syncKind && syncN)} title="${syncKind ? "Copy the selected chunks that the ticked copies lack, from a copy that holds them" : why("sync")}">${label("sync", `Sync${syncN ? ` ${syncN}` : ""}`)}</button></div>`
    : `<div class="ck-act small faint">Sync: ${pendingN ? "nothing else to copy while the pending jobs run." : "every copy holds the selected chunks already."}</div>`;
  const removeRow = remove.length
    ? `<div class="ck-act"><span class="ck-label">Remove from</span>${copyPicker("remove", remove.map((x) => ({ i: x.a, loc: x.loc, note: `holds ${x.chunks.length}` })), t.remove)}
        <button class="danger" data-remove ${off(removeKind && removeN)} title="${removeKind ? "Delete the selected chunks from the ticked copies (asks first)" : why("remove")}">${label("remove", `Remove${removeN ? ` ${removeN}` : ""}${removing.length > 1 ? ` from ${removing.length} copies` : ""}…`)}</button></div>`
    : "";
  return `<div class="ck-sheet card" role="dialog" aria-label="Selected chunks">
    <div class="ck-sheet-head"><div class="grow">${title}</div><button data-away title="Put the pane away; the selection stays (click a chunk to bring it back)">Done</button><button data-clear title="Select nothing">Clear</button></div>
    <div class="ck-sheet-body"><div class="small">${about}</div>${pendingN ? `<div class="small"><i class="cbox missing pending"></i> ${pendingN === 1 && chosen.length === 1 ? "A job is pending for this chunk" : `${pendingN.toLocaleString("en-US")} of the selected chunks have a job pending`}: left out of new actions until it is done and described.</div>` : ""}${classBars(chosen, classes)}<div class="ck-sect">${syncRow}${removeRow}</div></div></div>`;
}

/* A card per stream with a catalog: per split and group one box per chunk and copy */
export function chunkCard(datasetId, stream, classes = [], jobs = [], describedAt = null) {
  const model = chunkModel(stream, pendingChunks(jobs, describedAt));
  if (!model.chunks.length) return "";
  const cardId = `${datasetId}|${stream.id}`;
  views.set(cardId, { model, classes });
  const keys = selectionOf(cardId), known = new Set(model.chunks.map((c) => c.key));
  for (const k of [...keys]) if (!known.has(k)) keys.delete(k);
  const unlisted = (stream.locations || []).filter((l) => !l.chunks).map((l) => esc(l.id));
  return `<div class="card section ck-card${keys.size ? " has-sel" : ""}" data-card="${esc(cardId)}"><div class="row" style="flex-wrap:wrap"><h3 class="grow">Chunks <span class="faint small">${esc(stream.id)}</span></h3>
      <button data-all title="Select every chunk of the stream">Select all</button></div>
    ${LEGEND}${unlisted.length ? `<div class="small faint">${unlisted.join(", ")}: no chunk list in the descriptor (not shown).</div>` : ""}
    ${model.splits.map((s) => splitBlock(s, model, keys)).join("")}
    <div class="small faint ck-hint">Click a chunk, a group or a split to select it (Shift or Ctrl/Cmd adds to the selection); its details and actions open at the bottom.</div>
    <div class="ck-pane">${sheet(cardId, model, classes)}</div></div>`;
}

/* A chunk: name, group, items, size, and its hash (first 12 hex digits of the sha256) in each copy */
function details(model, c, withName = true) {
  const copies = model.locs.map((x, j) => `${esc(x.id)} ${c.held[j] ? `<span class="mono">${esc(c.held[j])}</span>${c.state[j] === "conflict" ? " <b>conflict</b>" : ""}` : "missing"}${c.pending[j] ? " (job pending)" : ""}`).join(" · ");
  return `${withName ? `<b class="mono">${esc(c.name)}</b> · ` : ""}${esc(c.split)} · group ${esc(groupName(c.group ?? ""))} · ${(c.items ?? "?").toLocaleString("en-US")} items · ${gb(c.bytes)}
    <br>sha256: ${copies}`;
}

/* Clicks select (Shift, Ctrl or Cmd add), the pointer shows a chunk's details; the handlers are properties, so a
   redraw (morph) keeps them */
export function wireChunks(root, redraw) {
  root.querySelectorAll(".ck-card").forEach((card) => {
    const cardId = card.dataset.card, { model, classes } = views.get(cardId), keys = selectionOf(cardId), t = ticksOf(cardId);
    const tip = $("#ck-tip") || document.body.appendChild(Object.assign(document.createElement("div"), { id: "ck-tip" }));
    const redrawCard = () => {
      const open = [...card.querySelectorAll(".ck-dd[open]")].map((d) => d.dataset.dd);
      morph($(".ck-pane", card), sheet(cardId, model, classes));
      open.forEach((role) => { const d = card.querySelector(`.ck-dd[data-dd="${role}"]`); if (d) d.open = true; });
      card.classList.toggle("has-sel", keys.size > 0);
      card.querySelectorAll("[data-c]").forEach((b) => b.classList.toggle("sel", keys.has(b.dataset.c)));
      // The page ends above the pane, so the last chunks stay reachable under it; toasts show above it
      const pane = card.querySelector(".ck-sheet"), h = pane ? pane.offsetHeight + 8 : 0;
      document.body.style.paddingBottom = h ? `${h}px` : "";
      document.body.style.setProperty("--pane-h", `${h}px`);
      // A pane that grows or shrinks (a note, a job) moves the page by as much, so what was in sight above it stays
      if (h && t.paneH && h !== t.paneH) scrollBy(0, h - t.paneH);
      t.paneH = h;
    };
    // The chosen chunk stays in sight above the pane in every copy's row (on a phone the pane covers half the screen)
    const keepAbovePane = (box) => {
      const pane = card.querySelector(".ck-sheet");
      if (!box || !pane) return;
      const rows = [...card.querySelectorAll(`[data-c="${CSS.escape(box.dataset.c)}"]`)];
      const over = Math.max(...rows.map((b) => b.getBoundingClientRect().bottom)) - (innerHeight - pane.offsetHeight - 16);
      if (over > 0) scrollBy({ top: over, behavior: "smooth" });
    };
    const choose = (cs, ev) => {
      const add = ev.shiftKey || ev.ctrlKey || ev.metaKey, all = cs.every((c) => keys.has(c.key));
      if (!add) keys.clear();
      cs.forEach((c) => (all && add ? keys.delete(c.key) : keys.add(c.key)));
      t.away = false;
      redrawCard();
      keepAbovePane(ev.target?.closest?.("[data-c]") || card.querySelector(".cbox.sel"));
    };
    // A submission: the button says so at once and both wait until the jobs exist (then the page shows them pending)
    const run = async (role, f) => {
      if (t.busy) return;
      t.busy = role;
      redrawCard();
      try { await f(); } finally { t.busy = null; await redraw(); }
    };
    card.onchange = (ev) => {
      const x = ev.target.closest("[data-tick]");
      if (!x) return;
      const set = t[x.dataset.tick], i = +x.value;
      if (x.checked) set.add(i); else set.delete(i);
      redrawCard();
    };
    card.onclick = (ev) => {
      // An open copy list closes on a click outside it (and before an action starts)
      card.querySelectorAll(".ck-dd[open]").forEach((d) => { if (!d.contains(ev.target) || ev.target.closest("[data-sync], [data-remove]")) d.open = false; });
      const target = ev.target.closest("[data-c], [data-g], [data-s], [data-all], [data-clear], [data-away], [data-sync], [data-remove]");
      if (!target) return;
      if (!target.dataset.c) tip.style.display = "none";
      const split = model.splits.find((x) => x.split === target.dataset.s);
      const acts = () => selectionActions(model, keys);
      if (target.dataset.c) choose(model.chunks.filter((c) => c.key === target.dataset.c), ev);
      else if (target.dataset.g !== undefined && split) choose(split.groups[+target.dataset.g].chunks, ev);
      else if (split) choose(split.chunks, ev);
      else if (target.hasAttribute("data-all")) choose(model.chunks, {});
      else if (target.hasAttribute("data-clear")) { keys.clear(); redrawCard(); }
      else if (target.hasAttribute("data-away")) { t.away = true; redrawCard(); }
      else if (target.hasAttribute("data-sync")) run("sync", () => startSync(acts().sync.filter((x) => t.sync.has(x.b))));
      else if (target.hasAttribute("data-remove")) run("remove", () => confirmRemove(model, acts().remove.filter((x) => t.remove.has(x.a))));
    };
    let lit = [];
    const light = (key) => {
      lit.forEach((x) => x.classList.remove("hl"));
      lit = key ? [...card.querySelectorAll(`[data-c="${CSS.escape(key)}"]`)] : [];
      lit.forEach((x) => x.classList.add("hl"));
    };
    card.onmouseover = (ev) => {
      const b = ev.target.closest("[data-c]");
      light(b?.dataset.c);
      if (!b) { tip.style.display = "none"; return; }
      tip.innerHTML = details(model, model.chunks.find((c) => c.key === b.dataset.c));
      const r = b.getBoundingClientRect();
      tip.style.display = "block";
      tip.style.left = `${Math.min(r.left, innerWidth - tip.offsetWidth - 8)}px`;
      tip.style.top = `${r.bottom + tip.offsetHeight + 8 > innerHeight ? r.top - tip.offsetHeight - 6 : r.bottom + 6}px`;
    };
    card.onmouseleave = () => { tip.style.display = "none"; light(null); };
    redrawCard();
  });
}

/* One job per split: chunk names are unique within a split only. Never a job without chunks (empty means all) */
async function submitPerSplit(role, chunks, params) {
  const kind = dataKind(role), declared = new Set(kind.params.map((p) => p.name));
  const splits = [...new Set(chunks.map((c) => c.split))];
  const ids = [];
  for (const split of splits) {
    const names = chunks.filter((c) => c.split === split).map((c) => c.name);
    if (!names.length) continue;
    const all = { ...params, splits: split, chunks: names.join(" ") };
    const json = { kind: kind.kind, params: Object.fromEntries(Object.entries(all).filter(([k]) => declared.has(k))) };
    ids.push((await api("/jobs", { method: "POST", json })).job);
  }
  toast(`${ids.length === 1 ? "Job" : "Jobs"} ${ids.join(", ")} queued (${kind.kind})`);
}

async function startSync(targets) {
  try {
    for (const x of targets) for (const f of x.from) await submitPerSplit("sync", f.chunks, { src: f.src.uri, dst: x.dst.uri });
  } catch (e) { showError(e.message); }
}

/* A dialog with buttons; resolves to the value of the one pressed (null: closed) */
function ask(title, body, buttons) {
  return new Promise((resolve) => {
    const d = document.createElement("dialog");
    d.innerHTML = `<div class="dlg-head"><b>${esc(title)}</b></div><div class="dlg-body">${body}</div>
      <div class="dlg-foot" style="flex-wrap:wrap">${buttons.map((b, i) => `<button data-i="${i}" class="${b.cls || ""}">${esc(b.label)}</button>`).join("")}</div>`;
    document.body.append(d);
    let value = null;
    d.querySelectorAll("[data-i]").forEach((b) => (b.onclick = () => { value = buttons[+b.dataset.i].value; d.close(); }));
    d.addEventListener("close", () => { d.remove(); resolve(value); });
    d.showModal();
  });
}

/* Remove asks first; chunks whose data no unticked copy holds alike are lost with it, so they need a second, explicit
   yes (or are kept in every ticked copy) */
async function confirmRemove(model, xs) {
  if (!xs.length) return;
  const all = [...new Map(xs.flatMap((x) => x.chunks).map((c) => [c.key, c])).values()];
  const lost = lostBy(model, all, xs.map((x) => x.a));
  const copies = xs.map((x) => `<li><b>${esc(x.loc.id)}</b>: ${countText(x.chunks)}<br><span class="mono small faint">${esc(x.loc.uri)}</span></li>`).join("");
  const first = await ask(`Remove from ${xs.map((x) => x.loc.id).join(", ")}`, `<div>Delete the selected chunks from</div><ul class="ck-copies">${copies}</ul><div>The copies' catalogs, indexes and counts are rewritten; trainings that read them wait for the jobs.</div>
      ${lost.length ? `<div class="msg info">Of these, ${countText(lost)} ${lost.length === 1 ? "has" : "have"} no other copy: the next step asks about ${lost.length === 1 ? "it" : "them"}.</div>` : ""}`,
    [{ label: "Cancel", value: null }, { label: `Remove`, value: "yes", cls: "danger" }]);
  if (first !== "yes") return;
  let keep = new Set(), allowLast = false;
  if (lost.length) {
    const lostNames = `<div class="mono small">${lost.slice(0, 12).map((c) => `${esc(c.split)}/${esc(c.name)}`).join("<br>")}${lost.length > 12 ? `<br><span class="faint">… and ${lost.length - 12} more</span>` : ""}</div>`;
    const second = await ask("Delete the last copy?", `<div class="msg err">No other copy holds ${countText(lost)}. Deleting ${lost.length === 1 ? "it" : "them"} loses the data: only a new build brings it back.</div>${lostNames}`,
      [{ label: "Cancel", value: null }, ...(all.length > lost.length ? [{ label: `Keep ${lost.length === 1 ? "it" : "them"}, remove the others`, value: "keep" }] : []),
        { label: `Delete all`, value: "all", cls: "danger" }]);
    if (!second) return;
    if (second === "keep") keep = new Set(lost.map((c) => c.key));
    else allowLast = true;
  }
  try {
    for (const x of xs) {
      const chunks = x.chunks.filter((c) => !keep.has(c.key));
      if (chunks.length) await submitPerSplit("remove", chunks, { location: x.loc.uri, allow_last_copy: allowLast });
    }
  } catch (e) { showError(e.message); }
}

/* The parts of a dataset each copy holds: a part tag of a build that covered several parts ("1-3") counts for each */
export function builtParts(desc, locs) {
  const ids = (desc.parts || []).map((p) => String(p.id)), by = new Map(ids.map((p) => [p, []]));
  for (const l of locs) {
    for (const tag of (l.parts || []).map(String)) {
      const [a, b] = tag.split("-");
      const span = b !== undefined && ids.includes(a) && ids.includes(b) ? ids.slice(ids.indexOf(a), ids.indexOf(b) + 1) : [tag];
      span.forEach((p) => by.get(p)?.push(l.id));
    }
  }
  return by;
}

/* Build (and Add parts: the parts no copy holds yet) if the project's build job builds this dataset's version */
export function buildButtons(desc, locs) {
  const kind = dataKind("build");
  const version = kind?.params.find((p) => p.name === "version");
  if (!kind || (version && !version.choices.includes(desc.version))) return "";
  const missing = [...builtParts(desc, locs)].filter(([, at]) => !at.length).map(([p]) => p);
  return `<button data-build="all" title="Build parts of ${esc(desc.title)} (job ${esc(kind.kind)}): choose the parts, where to (local, bucket, both) and the workers">Build…</button>
    ${missing.length ? `<button data-build="missing" title="Build the parts that no copy holds yet: ${esc(missing.join(", "))}">Add ${missing.length} missing part${missing.length === 1 ? "" : "s"}…</button>` : ""}`;
}

export function wireBuild(root, desc, locs) {
  root.querySelectorAll("[data-build]").forEach((b) => (b.onclick = () => {
    const kind = dataKind("build"), built = builtParts(desc, locs);
    const notes = Object.fromEntries([...built].filter(([, at]) => at.length).map(([p, at]) => [p, `built: ${at.join(", ")}`]));
    const missing = [...built].filter(([, at]) => !at.length).map(([p]) => p);
    const labels = Object.fromEntries(kind.params.filter((p) => !p.label && BUILD_LABELS[p.name]).map((p) => [p.name, BUILD_LABELS[p.name]]));
    const add = b.dataset.build === "missing";
    jobForm(kind, undefined, { labels, values: { version: desc.version, ...(add ? { parts: missing } : {}) }, notes: { parts: notes, target: TARGET_NOTES },
      intro: add ? `Preselected: the parts no copy holds yet (${missing.join(", ")}).` : "Parts marked built are held by the copies named." });
  }));
}

/* The data jobs of this dataset (build, sync, remove: a parameter names one of its copies or its version): the
   running ones with their progress and Cancel, the last ended ones; a copy is shown by its id */
export function dataJobs(jobs, desc) {
  const kinds = Object.values(DATA_JOBS);
  const locs = desc.streams.flatMap((s) => s.locations), idOf = new Map(locs.map((l) => [l.uri, l.id]));
  const ours = (j) => Object.values(j.params || {}).some((v) => idOf.has(v) || v === desc.version);
  const xs = jobs.filter((j) => kinds.includes(j.kind) && ours(j));
  const shown = [...xs.filter((j) => j.status === "running"), ...xs.filter((j) => j.status !== "running").slice(0, 3)];
  if (!shown.length) return "";
  const what = (p) => Object.entries(p || {}).filter(([, v]) => v !== "" && v !== null && v !== false && !(Array.isArray(v) && !v.length))
    .map(([k, v]) => {
      if (idOf.has(v)) return `${esc(k)} <span title="${esc(v)}">${esc(idOf.get(v))}</span>`;
      const n = typeof v === "string" ? v.split(" ").length : 0;
      return n > 3 ? `${n} ${esc(k)}` : `${esc(k)} ${esc(Array.isArray(v) ? v.join(", ") : v)}`;
    }).join(" · ");
  return `<div class="card section"><h3>Data jobs</h3>${shown.map((j) => `<div class="row" style="flex-wrap:wrap; gap:8px; margin-bottom:6px">${jobBadge(j)} <b class="small">${esc(j.kind)}</b> <span class="small faint">job ${j.id} · ${what(j.params)}</span>
      ${jobProgress(j)}${j.status === "running" ? `<button class="icon" data-jcancel="${j.id}" title="Stop this job (a waiting one never starts)">Cancel</button>` : ""}<button class="icon" data-dlog="${j.id}" title="The job's log">Log</button></div>`).join("")}</div>`;
}

export function wireDataJobs(root, redraw) {
  root.querySelectorAll("[data-jcancel]").forEach((b) => (b.onclick = async () => {
    try { await api(`/jobs/${b.dataset.jcancel}/cancel`, { method: "POST" }); toast(`Cancelling job ${b.dataset.jcancel}`); redraw(); } catch (e) { showError(e.message); }
  }));
}
