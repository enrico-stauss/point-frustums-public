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

/* Per split the catalog's chunks by group (in index order), each with its hash and state in every copy that lists
   its chunks: present, missing, or conflict (held with another hash than another copy holds) */
export function chunkModel(stream) {
  const locs = (stream.locations || []).filter((l) => l.chunks);
  const splits = Object.entries(stream.catalog || {}).map(([split, entries]) => {
    const groups = new Map();
    const chunks = entries.map((e) => {
      const held = locs.map((l) => l.chunks[split]?.[e.name] || null);
      const hashes = new Set(held.filter(Boolean));
      const state = held.map((h) => (!h ? "missing" : hashes.size > 1 ? "conflict" : "present"));
      const c = { ...e, split, held, state, key: `${split}/${e.name}` };
      const g = e.group ?? "";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(c);
      return c;
    });
    return { split, chunks, groups: [...groups].map(([group, cs]) => ({ group, chunks: cs })) };
  });
  return { locs, splits, chunks: splits.flatMap((s) => s.chunks) };
}

/* What the selection allows: per ordered pair of readable copies the chunks the first holds and the second lacks
   (conflicts are left to a person), per copy the chunks it holds and those of them that no other copy holds alike */
export function selectionActions(model, keys) {
  const chosen = model.chunks.filter((c) => keys.has(c.key));
  const ok = (i) => model.locs[i].status === "ok";
  const sync = [], remove = [];
  model.locs.forEach((src, a) => model.locs.forEach((dst, b) => {
    if (a === b || !ok(a) || !ok(b)) return;
    const cs = chosen.filter((c) => c.state[a] === "present" && c.state[b] === "missing");
    if (cs.length) sync.push({ src, dst, chunks: cs });
  }));
  model.locs.forEach((loc, a) => {
    const cs = chosen.filter((c) => c.held[a]);
    const last = cs.filter((c) => !c.held.some((h, i) => i !== a && h === c.held[a]));
    if (cs.length && ok(a)) remove.push({ loc, chunks: cs, last });
  });
  return { chosen, sync, remove };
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
  const cells = chunks.map((c) => `<i class="cbox ${c.state[i]}${keys.has(c.key) ? " sel" : ""}" data-c="${esc(c.key)}" data-l="${i}"></i>`);
  return `<div class="ck-boxes" style="grid-template-columns:repeat(${cols}, var(--ck))">${cells.join("")}</div>`;
}
function splitBlock(s, model, keys) {
  const groups = s.groups.map((g, gi) => {
    const cols = Math.min(BOX_COLS, g.chunks.length);
    const rows = model.locs.map((l, i) => `<div class="ck-row${l.status === "ok" ? "" : " stale"}"><span class="ck-lname" title="${esc(l.uri)}${l.status === "ok" ? "" : ` (${esc(l.status)})`}">${esc(l.id)}</span>${boxes(g.chunks, i, cols, keys)}</div>`);
    return `<div class="ck-group"><button class="ck-head small" data-g="${gi}" data-s="${esc(s.split)}" title="Select the ${countText(g.chunks)} of group ${esc(groupName(g.group))}">${esc(groupName(g.group))} <span class="faint">${g.chunks.length}</span></button>${rows.join("")}</div>`;
  });
  return `<div class="ck-split"><button class="ck-head" data-s="${esc(s.split)}" title="Select all chunks of ${esc(s.split)}"><b>${esc(s.split)}</b> <span class="faint small">${countText(s.chunks)}</span></button>
    <div class="ck-groups">${groups.join("")}</div></div>`;
}

const LEGEND = `<div class="legend"><span><i class="cbox present"></i> present</span><span><i class="cbox missing"></i> missing</span>
  <span><i class="cbox conflict"></i> conflict, crossed (another hash than in another copy)</span><span title="While a selection exists, the chunks outside it are drawn light with an edge"><i class="cbox present"></i><i class="cbox present faded"></i> selected / not</span></div>`;

function actionBar(cardId, model) {
  const { chosen, sync, remove } = selectionActions(model, selectionOf(cardId));
  if (!chosen.length) return `<div class="small faint">Click a chunk, a group or a split to select it (Shift or Ctrl/Cmd adds to the selection).</div>`;
  // One chunk: its details here too, for screens without a pointer to hover with
  const what = chosen.length === 1 ? `<div class="small">${details(model, chosen[0])}</div>` : `<span class="small">Selected: ${countText(chosen)}</span>`;
  const syncKind = dataKind("sync"), removeKind = dataKind("remove");
  const why = (role) => `the project declares no job ${DATA_JOBS[role]}`;
  const buttons = [
    ...sync.map((x, i) => `<button data-sync="${i}" ${syncKind ? "" : "disabled"} title="${syncKind ? `Copy the ${countText(x.chunks)} that ${esc(x.src.id)} holds and ${esc(x.dst.id)} lacks (job ${syncKind.kind})` : why("sync")}">Sync ${x.chunks.length} to ${esc(x.dst.id)}</button>`),
    ...remove.map((x, i) => `<button class="danger" data-remove="${i}" ${removeKind ? "" : "disabled"} title="${removeKind ? `Delete the ${countText(x.chunks)} from ${esc(x.loc.id)} (asks first; job ${removeKind.kind})` : why("remove")}">Remove ${x.chunks.length} from ${esc(x.loc.id)}…</button>`),
  ];
  return `<div class="row" style="flex-wrap:wrap; gap:8px"><div class="grow">${what}</div>${buttons.join("")}<button data-clear title="Select nothing">Clear</button></div>`;
}

/* A card per stream with a catalog: per split and group one box per chunk and copy */
export function chunkCard(datasetId, stream) {
  const model = chunkModel(stream);
  if (!model.chunks.length) return "";
  const cardId = `${datasetId}|${stream.id}`;
  views.set(cardId, model);
  const keys = selectionOf(cardId), known = new Set(model.chunks.map((c) => c.key));
  for (const k of [...keys]) if (!known.has(k)) keys.delete(k);
  const unlisted = (stream.locations || []).filter((l) => !l.chunks).map((l) => esc(l.id));
  return `<div class="card section ck-card${keys.size ? " has-sel" : ""}" data-card="${esc(cardId)}"><div class="row" style="flex-wrap:wrap"><h3 class="grow">Chunks <span class="faint small">${esc(stream.id)}</span></h3>
      <button data-all title="Select every chunk of the stream">Select all</button></div>
    ${LEGEND}${unlisted.length ? `<div class="small faint">${unlisted.join(", ")}: no chunk list in the descriptor (not shown).</div>` : ""}
    ${model.splits.map((s) => splitBlock(s, model, keys)).join("")}
    <div class="ck-actions">${actionBar(cardId, model)}</div></div>`;
}

/* A chunk: name, group, items, size, and its hash (first 12 hex digits of the sha256) in each copy */
function details(model, c) {
  const copies = model.locs.map((x, j) => `${esc(x.id)} ${c.held[j] ? `<span class="mono">${esc(c.held[j])}</span>${c.state[j] === "conflict" ? " <b>conflict</b>" : ""}` : "missing"}`).join(" · ");
  return `<b class="mono">${esc(c.name)}</b> · ${esc(c.split)} · group ${esc(groupName(c.group ?? ""))} · ${(c.items ?? "?").toLocaleString("en-US")} items · ${gb(c.bytes)}
    <br>sha256: ${copies}`;
}

/* Clicks select (Shift, Ctrl or Cmd add), the pointer shows a chunk's details; the handlers are properties, so a
   redraw (morph) keeps them */
export function wireChunks(root, redraw) {
  root.querySelectorAll(".ck-card").forEach((card) => {
    const cardId = card.dataset.card, model = views.get(cardId), keys = selectionOf(cardId);
    const tip = $("#ck-tip") || document.body.appendChild(Object.assign(document.createElement("div"), { id: "ck-tip" }));
    const redrawCard = () => {
      morph($(".ck-actions", card), actionBar(cardId, model));
      card.classList.toggle("has-sel", keys.size > 0);
      card.querySelectorAll("[data-c]").forEach((b) => b.classList.toggle("sel", keys.has(b.dataset.c)));
    };
    const choose = (cs, ev) => {
      const all = cs.every((c) => keys.has(c.key));
      if (!(ev.shiftKey || ev.ctrlKey || ev.metaKey)) keys.clear();
      cs.forEach((c) => (all && (ev.shiftKey || ev.ctrlKey || ev.metaKey) ? keys.delete(c.key) : keys.add(c.key)));
      redrawCard();
    };
    card.onclick = (ev) => {
      const t = ev.target.closest("[data-c], [data-g], [data-s], [data-all], [data-clear], [data-sync], [data-remove]");
      if (!t) return;
      if (!t.dataset.c) tip.style.display = "none";
      const split = model.splits.find((s) => s.split === t.dataset.s);
      if (t.dataset.c) choose(model.chunks.filter((c) => c.key === t.dataset.c), ev);
      else if (t.dataset.g !== undefined && split) choose(split.groups[+t.dataset.g].chunks, ev);
      else if (split) choose(split.chunks, ev);
      else if (t.hasAttribute("data-all")) choose(model.chunks, { shiftKey: false });
      else if (t.hasAttribute("data-clear")) { keys.clear(); redrawCard(); }
      else if (t.dataset.sync) startSync(selectionActions(model, keys).sync[+t.dataset.sync], redraw);
      else if (t.dataset.remove) confirmRemove(selectionActions(model, keys).remove[+t.dataset.remove], redraw);
    };
    card.onmouseover = (ev) => {
      const b = ev.target.closest("[data-c]");
      if (!b) { tip.style.display = "none"; return; }
      tip.innerHTML = details(model, model.chunks.find((c) => c.key === b.dataset.c));
      const r = b.getBoundingClientRect();
      tip.style.display = "block";
      tip.style.left = `${Math.min(r.left, innerWidth - tip.offsetWidth - 8)}px`;
      tip.style.top = `${r.bottom + tip.offsetHeight + 8 > innerHeight ? r.top - tip.offsetHeight - 6 : r.bottom + 6}px`;
    };
    card.onmouseleave = () => { tip.style.display = "none"; };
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

async function startSync(x, redraw) {
  if (!x) return;
  try { await submitPerSplit("sync", x.chunks, { src: x.src.uri, dst: x.dst.uri }); redraw(); } catch (e) { showError(e.message); }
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

/* Remove asks first; chunks that no other copy holds alike are lost with it, so they need a second, explicit yes */
async function confirmRemove(x, redraw) {
  if (!x) return;
  const where = `<b>${esc(x.loc.id)}</b> <span class="mono small">${esc(x.loc.uri)}</span>`;
  const first = await ask(`Remove from ${x.loc.id}`, `<div>Delete ${countText(x.chunks)} from ${where}? The copy's catalog, index and counts are rewritten; trainings that read it wait for the job.</div>
      ${x.last.length ? `<div class="msg info">Of these, ${countText(x.last)} ${x.last.length === 1 ? "has" : "have"} no other copy: the next step asks about ${x.last.length === 1 ? "it" : "them"}.</div>` : ""}`,
    [{ label: "Cancel", value: null }, { label: `Remove ${x.chunks.length}`, value: "yes", cls: "danger" }]);
  if (first !== "yes") return;
  let chunks = x.chunks, allowLast = false;
  if (x.last.length) {
    const lastNames = `<div class="mono small">${x.last.slice(0, 12).map((c) => `${esc(c.split)}/${esc(c.name)}`).join("<br>")}${x.last.length > 12 ? `<br><span class="faint">… and ${x.last.length - 12} more</span>` : ""}</div>`;
    const second = await ask("Delete the last copy?", `<div class="msg err">Only ${esc(x.loc.id)} holds ${countText(x.last)}. Deleting the last copy loses the data: only a new build brings it back.</div>${lastNames}`,
      [{ label: "Cancel", value: null }, ...(x.chunks.length > x.last.length ? [{ label: `Remove only the other ${x.chunks.length - x.last.length}`, value: "keep" }] : []),
        { label: `Delete all ${x.chunks.length}`, value: "all", cls: "danger" }]);
    if (!second) return;
    if (second === "keep") chunks = x.chunks.filter((c) => !x.last.includes(c));
    else allowLast = true;
  }
  try { await submitPerSplit("remove", chunks, { location: x.loc.uri, allow_last_copy: allowLast }); redraw(); } catch (e) { showError(e.message); }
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
