/* expmgr web UI: The Data page: dataset descriptors and their locations */
import { $, ago, api, badge, clock, enc, ep, esc, every, jobBadge, jobForm, jobProgress, morph, now, num, project, toast } from "./core.js";
import { showError } from "./experiments.js";
import { gb } from "./system.js";
import { buildButtons, chunkCard, DATA_JOBS, dataJobs, dataKind, pendingJobs, wireBuild, wireChunks, wireDataJobs } from "./chunks.js";

// --- data ----------------------------------------------------------------------------------------------------------------
/* The datasets (descriptors expmgr.dataset/1 that the project's describe command writes): #/data lists them with what
   is built of each split, #/data/<family>/<version> shows one. Values come from the producer; nothing is computed
   here but shares and spans */
export const LOC_STATE = { ok: "finished", unreachable: "stalled", absent: "draft" };
export const locBadge = (l) => `<span class="badge ${LOC_STATE[l.status] || "unknown"}">${esc(l.status || "unknown")}</span>`;
export const isoAgo = (t) => { const s = Date.parse(t); return isFinite(s) ? ago(s / 1000) : "–"; };
export const int = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString("en-US"));
export const shortFp = (f) => esc(String(f || "").replace(/^sha(1|256):/, "").slice(0, 10));
/* A copy that a job writes or waits to write: the page warns (values change while it runs), the locks decide */
export const lockBadges = (l) => (l.locks || []).map((k) => `<span class="badge ${k.started ? "running" : "queued"}" title="${k.started ? "being written by" : "waits to write it:"} job ${k.job} (${esc(k.kind)})">${k.started ? "being written" : "write queued"} · job ${k.job}</span>`).join(" ");
export const lockWarning = (d) => {
  const ls = d.locations.flatMap((l) => (l.locks || []).filter((k) => k.started).map((k) => `${esc(l.id)} is being written by job ${k.job} (${esc(k.kind)})`));
  return ls.length ? `<div class="msg info">${ls.join("; ")}: its values change while the job runs; trainings that read it wait for it.</div>` : "";
};
/* Refresh (the project's describe command as job datasets.describe) and the state of the last one */
export const canDescribe = () => !!(project && project.datasets && project.datasets.describe);
export function refreshBar(jobs) {
  if (!canDescribe()) return "";
  const j = jobs.find((x) => x.kind === "datasets.describe");
  const last = !j ? "" : j.status === "running" ? `${jobBadge(j)}${jobProgress(j)}` : `<span class="small faint">last refresh ${ago(j.ended)}</span> ${jobBadge(j)}${j.status === "failed" ? ` <button class="icon" data-dlog="${j.id}">Log</button>` : ""}`;
  return `<span class="row" style="gap:8px; flex-wrap:wrap">${last}<button data-refresh="0" title="Run the project's describe command (reads the copies again)">Refresh</button>${(project.datasets.describe_full || []).length ? `<button data-refresh="1" title="Also the statistics from the dataset's metadata (slow: minutes)">Full refresh</button>` : ""}</span>`;
}
export function wireRefresh(root, jobs, redraw) {
  root.querySelectorAll("[data-refresh]").forEach((b) => (b.onclick = async () => {
    try { const r = await api(`/datasets/refresh${b.dataset.refresh === "1" ? "?full=1" : ""}`, { method: "POST" }); toast(`Describe queued (job ${r.job})`); redraw(); } catch (e) { showError(e.message); }
  }));
  root.querySelectorAll("[data-dlog]").forEach((b) => (b.onclick = async () => showError(`Job ${b.dataset.dlog}`, (await api(`/jobs/${b.dataset.dlog}/log`).catch(() => ({ text: "" }))).text || "(empty)")));
}
/* The terms of use of the streams' data (from their catalogs), each once */
export function termsLine(streams) {
  const seen = new Map((streams || []).filter((s) => s.terms).map((s) => [JSON.stringify(s.terms), s.terms]));
  return [...seen.values()].map((t) => `<div class="small" title="The terms of use of the data: they bind every copy and every model trained on it">Terms: ${t.url ? `<a href="${esc(t.url)}" target="_blank" rel="noopener">${esc(t.license || t.url)}</a>` : esc(t.license || "?")}${t.restriction ? ` · <b>${esc(t.restriction)}</b>` : ""}</div>`).join("");
}
/* How a copy compares with the local one by chunk hashes (the producer's compare), per split */
export const compareLine = (l) => Object.entries(l.compare || {}).map(([s, c]) => `<div class="small faint" title="Compared with the local copy by chunk hashes">${esc(s)}: ${int(c.same)} same · ${int(c.only_here)} only here · ${int(c.only_local)} only local${(c.conflicts || []).length ? ` · <span class="badge failed" title="${esc(c.conflicts.join(", "))}">${c.conflicts.length} conflict${c.conflicts.length === 1 ? "" : "s"}</span>` : ""}</div>`).join("");
/* A long path with its middle left out: the start and the end tell copies apart */
export const elide = (s, n = 56) => (String(s).length <= n ? String(s) : `${String(s).slice(0, n / 2 - 2)}…${String(s).slice(-(n / 2 - 1))}`);
export const locName = (l) => `${esc(l.id)}${l.kind && l.kind !== l.id ? ` <span class="faint small">${esc(l.kind)}</span>` : ""}`;

/* One bar per stream and split: built in a local copy, only in a remote one (hatched while it is unreachable), missing
   of the whole split (the producer's totals; without them the bar ends at what is built) */
export function coverage(d) {
  const streams = [...new Set(d.locations.map((l) => l.stream))];
  const rows = [];
  for (const s of streams) {
    const locs = d.locations.filter((l) => l.stream === s);
    const splits = [...new Set(locs.flatMap((l) => Object.keys(l.splits || {})))];
    for (const split of splits) {
      const items = (kind) => Math.max(0, ...locs.filter((l) => (l.kind === "local") === (kind === "local")).map((l) => l.splits?.[split]?.items || 0));
      const local = items("local"), remote = items("remote");
      const unreachable = locs.some((l) => l.kind !== "local" && l.status === "unreachable");
      const total = d.splits?.[split]?.frames;
      const scale = Math.max(total || 0, local, remote) || 1;
      const pct = (n) => (100 * n / scale).toFixed(2) + "%";
      const extra = Math.max(0, remote - local);
      rows.push(`<div class="cov-row"><div class="small"><b>${esc(split)}</b>${streams.length > 1 ? ` <span class="faint">${esc(s)}</span>` : ""}
          <span class="num">${int(local)}</span> local${extra ? ` · <span class="num">+${int(extra)}</span> remote only${unreachable ? " (unreachable)" : ""}` : ""}
          ${total ? ` of <span class="num">${int(total)}</span> frames (${(100 * Math.max(local, remote) / total).toFixed(0)}%)` : ` <span class="faint">(whole split unknown)</span>`}</div>
        <div class="cov" title="${esc(split)}: built locally / remote only / missing"><div class="l" style="width:${pct(local)}"></div><div class="r${unreachable ? " hatch" : ""}" style="width:${pct(extra)}"></div></div></div>`);
    }
  }
  return rows.join("") || `<div class="faint small">Nothing built.</div>`;
}

export function datasetCard(d) {
  if (!d.locations) return `<div class="card"><div class="row"><b class="grow">Invalid descriptor</b><span class="badge failed">not read</span></div><div class="mono small faint" style="overflow-wrap:anywhere">${esc(d.path)}</div><div class="msg err">${esc(d.error)}</div></div>`;
  const [family, version] = String(d.id).split("/");
  return `<div class="card"><div class="row" style="flex-wrap:wrap"><a class="grow" href="#/data/${enc(family)}/${enc(version)}"><b>${esc(d.title)}</b></a>
      ${d.locations.map((l) => `<span class="small">${esc(l.id)} ${locBadge(l)} ${lockBadges(l)}</span>`).join(" ")}</div>
    <div class="small faint" style="margin:2px 0 8px">${esc(d.id)} · described ${isoAgo(d.generated?.at)}${d.generated?.mode ? ` (${esc(d.generated.mode)})` : ""}${d.parts?.length ? ` · ${d.parts.length} parts` : ""}</div>
    ${termsLine(d.streams)}
    ${d.error ? `<div class="msg err">${esc(d.error)} (showing the last valid content)</div>` : ""}
    ${(d.warnings || []).map((w) => `<div class="msg info">${esc(w)}</div>`).join("")}${lockWarning(d)}
    ${coverage(d)}</div>`;
}

export async function dataPage(main, parts) {
  if (parts[1] && parts[2]) return datasetPage(main, `${parts[1]}/${parts[2]}`);
  main.innerHTML = `<div class="row section" style="flex-wrap:wrap"><h1 class="grow">Data</h1><span id="ds-refresh"></span></div><div id="ds"></div>`;
  const draw = async () => {
    const jobs = canDescribe() ? await api("/jobs?limit=50").catch(() => []) : [];
    if ($("#ds-refresh")) { morph($("#ds-refresh"), refreshBar(jobs)); wireRefresh($("#ds-refresh"), jobs, draw); }
    // The ones that cannot be read last
    const list = (await api("/datasets")).sort((a, b) => !a.locations - !b.locations || String(a.title).localeCompare(String(b.title)));
    const el = $("#ds");
    if (!el) return;
    const gone = list.filter((x) => x.gone), shown = list.filter((x) => !x.gone);
    morph(el, list.length ? `<div class="grid2">${shown.map(datasetCard).join("")}</div>
      ${gone.length ? `<details class="section"><summary class="small faint">No longer described (${gone.length}): their files were deleted; kept for their history</summary><div class="grid2" style="margin-top:8px">${gone.map(datasetCard).join("")}</div></details>` : ""}`
      : `<div class="empty">No dataset descriptors. The project's describe command writes them (expmgr.dataset/1); expmgr looks for ${((project && project.datasets && project.datasets.descriptors) || []).map((p) => `<span class="mono">${esc(p)}</span>`).join(", ")}.</div>`);
  };
  await draw();
  every(10000, draw);
}

/* The parts a group tag covers ("1-5": parts 1 to 5 of desc.parts; a tag that names no parts covers none) */
function partsOf(tag, ids) {
  const [a, b] = String(tag).split("-");
  if (b !== undefined && ids.includes(a) && ids.includes(b)) return ids.slice(ids.indexOf(a), ids.indexOf(b) + 1);
  return ids.includes(String(tag)) ? [String(tag)] : [];
}

/* The labels of consecutive parts in one line: "v1.0-trainval01_blobs_lidar.tgz" to "…05…" as "v1.0-trainval01–05_blobs_lidar.tgz" */
function labelRange(labels) {
  if (labels.length < 2) return labels[0] || "";
  const first = labels[0], last = labels[labels.length - 1];
  let pre = 0;
  while (pre < Math.min(first.length, last.length) && first[pre] === last[pre]) pre++;
  while (pre > 0 && /\d/.test(first[pre - 1])) pre--;
  let suf = 0;
  while (suf < Math.min(first.length, last.length) - pre && first[first.length - 1 - suf] === last[last.length - 1 - suf]) suf++;
  while (suf > 0 && /\d/.test(first[first.length - suf])) suf--;
  return `${first.slice(0, first.length - suf)}–${last.slice(pre, last.length - suf)}${first.slice(first.length - suf)}`;
}

/* Runs of consecutive ids as "6–10, 12" */
function runs(ids, all) {
  const out = [];
  for (const id of ids) {
    const prev = out[out.length - 1];
    if (prev && all.indexOf(id) === all.indexOf(prev[prev.length - 1]) + 1) prev.push(id);
    else out.push([id]);
  }
  return out;
}

/* The build groups of a dataset (a chunk's group in the catalog: one build run, named by the parts it covered), per
   group the parts it covers and per copy how many of its chunks the copy holds; below, the parts no copy holds yet */
export function groupsCard(desc, locs) {
  const ids = (desc.parts || []).map((p) => String(p.id)), label = new Map((desc.parts || []).map((p) => [String(p.id), p.label || ""]));
  const groups = new Map();
  for (const st of desc.streams || []) {
    for (const [split, entries] of Object.entries(st.catalog || {})) {
      for (const e of entries) {
        const g = e.group ?? "";
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g).push({ stream: st.id, split, name: e.name, items: e.items || 0 });
      }
    }
  }
  // Without a catalog: the parts each copy reports, without chunk counts
  const cataloged = groups.size > 0;
  if (!cataloged) locs.forEach((l) => (l.parts || []).forEach((t) => groups.has(String(t)) || groups.set(String(t), [])));
  if (!groups.size) return "";
  const chunksOf = (l) => desc.streams.find((x) => x.id === l.stream)?.locations.find((x) => x.id === l.id)?.chunks || {};
  const order = [...groups.keys()].sort((x, y) => (ids.indexOf(partsOf(x, ids)[0]) - ids.indexOf(partsOf(y, ids)[0])) || x.localeCompare(y));
  const rows = order.map((g) => {
    const cs = groups.get(g), covers = partsOf(g, ids);
    const bySplit = {};
    cs.forEach((c) => (bySplit[c.split] = (bySplit[c.split] || 0) + c.items));
    const span = covers.length > 1 ? `${covers[0]}–${covers[covers.length - 1]}` : covers[0];
    const head = `<td><b>${esc(g === "" ? "all" : g)}</b>${covers.length ? ` <span class="small faint">${covers.length === 1 ? "part" : "parts"} ${esc(span)}</span>` : ""}</td>`;
    const size = cataloged ? `<td class="n num">${int(cs.length)}</td>` : "";
    const about = [covers.length ? labelRange(covers.map((p) => label.get(p))) : "", Object.entries(bySplit).map(([sp, n]) => `${sp} ${int(n)}`).join(" · ") + (cs.length ? " samples" : "")].filter(Boolean).join(" · ");
    const cells = locs.map((l) => {
      if (l.status === "unreachable") return `<td class="n faint" title="unreachable">?</td>`;
      if (!cataloged) { const has = (l.parts || []).map(String).includes(g); return `<td class="n grp ${has ? "full" : ""}">${has ? "✓" : "–"}</td>`; }
      const held = chunksOf(l), n = cs.filter((c) => held[c.split]?.[c.name] !== undefined).length;
      const state = n === cs.length ? "full" : n ? "some" : "";
      return `<td class="n num grp ${state}" title="${int(n)} of the ${int(cs.length)} chunks of group ${esc(g)}">${n ? (n === cs.length ? "all" : `${int(n)} / ${int(cs.length)}`) : "–"}</td>`;
    });
    const sub = about ? `<tr class="sub"><td colspan="${1 + (cataloged ? 1 : 0) + locs.length}" class="small faint" title="${esc(covers.map((p) => label.get(p)).join("\n"))}">${esc(about)}</td></tr>` : "";
    return `<tr class="${sub ? "has-sub" : ""}">${head}${size}${cells.join("")}</tr>${sub}`;
  });
  const built = new Set(order.flatMap((g) => partsOf(g, ids)));
  const missing = ids.filter((p) => !built.has(p));
  const note = ids.length ? `<div class="small faint" style="margin-top:8px">${missing.length
    ? `Not built in any copy: ${runs(missing, ids).map((r) => `part${r.length > 1 ? "s" : ""} ${esc(r.length > 1 ? `${r[0]}–${r[r.length - 1]}` : r[0])} (${esc(labelRange(r.map((p) => label.get(p))))})`).join(", ")}.`
    : `Every part of ${esc(desc.title)} is built.`}</div>` : "";
  return `<div class="card section"><h3>Groups</h3><div class="small faint" style="margin-bottom:6px">A group is one build run, named by the parts it covered; each chunk of the catalog belongs to one.</div>
    <div class="table-wrap"><table class="groups"><thead><tr><th>Group</th>${cataloged ? `<th class="n">Chunks</th>` : ""}${locs.map((l) => `<th class="n">${locName(l)}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>${note}</div>`;
}

/* A panel of the descriptor, drawn by its kind; stale if computed for another fingerprint than the current one of its
   scope (<stream>@<location>/<split>) */
export function panel(p, current) {
  const stale = p.scope && p.fingerprint && current[p.scope] && current[p.scope] !== p.fingerprint;
  const head = `<div class="row"><h3 class="grow">${esc(p.title)}</h3>${stale ? `<span class="tag" title="computed for ${shortFp(p.fingerprint)}, the stream is at ${shortFp(current[p.scope])} now">stale</span>` : ""}</div>`;
  const unit = p.unit ? ` ${esc(p.unit)}` : "";
  const table = (cols, rows) => `<div class="table-wrap"><table class="small"><thead><tr>${cols.map((c, i) => `<th class="${i ? "n" : ""}">${c}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((v, i) => `<td class="${i ? "n num" : ""}">${typeof v === "number" ? int(v) : esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  let body = "";
  if (p.kind === "value") body = `<div style="font-size:22px" class="num">${typeof p.value === "number" ? int(p.value) : esc(p.value)}${unit}</div>`;
  else if (p.kind === "table") body = table((p.columns || []).map(esc), p.rows || []);
  else if (p.kind === "histogram") {
    const e = p.edges || [], bin = (i) => `${e[i]}${e[i + 1] >= 1e8 ? "+" : `–${e[i + 1]}`}`;
    body = table(["", ...e.slice(0, -1).map((_, i) => esc(bin(i)) + unit)], Object.entries(p.series || {}).map(([k, v]) => [k, ...v]));
  } else if (p.kind === "quantiles") body = table(["", ...(p.q || []).map((q) => `p${Math.round(q * 100)}`)], Object.entries(p.series || {}).map(([k, v]) => [k, ...v]));
  else body = `<div class="faint small">Unknown panel kind ${esc(p.kind)}.</div>`;
  return `<div class="card">${head}${body}</div>`;
}

export async function datasetPage(main, id) {
  main.innerHTML = `<div id="ds"></div>`;
  const draw = async () => {
    const withJobs = canDescribe() || Object.keys(DATA_JOBS).some(dataKind);
    const [d, jobs] = await Promise.all([api(`/datasets/${ep(id)}`), withJobs ? api("/jobs?limit=50").catch(() => []) : []]);
    const desc = d.descriptor, el = $("#ds");
    if (!el) return;
    const locs = d.locations;
    const splits = [...new Set([...Object.keys(desc.splits || {}), ...locs.flatMap((l) => Object.keys(l.splits || {}))])];
    const current = {};
    locs.forEach((l) => Object.entries(l.splits || {}).forEach(([s, x]) => { current[`${l.stream}@${l.id}/${s}`] = x.fingerprint; }));
    const g = desc.generated || {};
    const classes = desc.taxonomy?.classes || [];
    const kinds = ((project && project.jobs) || []).filter((k) => k.group === id && k.scope === "global");
    const build = buildButtons(desc, locs);
    const full = (l, s) => desc.streams.find((x) => x.id === l.stream)?.locations.find((x) => x.id === l.id)?.splits?.[s] || {};
    morph(el, `
      <div class="row section" style="flex-wrap:wrap"><h1 class="grow"><a class="crumb" href="#/data">Data</a> <span class="crumb">/</span> ${esc(desc.title)}</h1><span class="row" style="gap:8px; flex-wrap:wrap">${build}${refreshBar(jobs)}</span></div>
      ${termsLine(desc.streams)}
      <div class="small faint section">${esc(desc.id)} · described ${isoAgo(g.at)} (${esc(g.mode || "?")}) by <span class="mono">${esc(g.by || "?")}</span>${g.commit ? ` at <span class="mono">${esc(String(g.commit).slice(0, 8))}</span>` : ""}
        · <span class="mono" style="overflow-wrap:anywhere">${esc(d.path)}</span></div>
      ${d.error ? `<div class="msg err">${esc(d.error)} (showing the last valid content)</div>` : ""}
      ${(d.warnings || []).map((w) => `<div class="msg info">${esc(w)}</div>`).join("")}${lockWarning(d)}
      <div class="grid2 section">
        <div class="card"><h3>Coverage</h3>${coverage(d)}</div>
        <div class="card"><h3>Copies</h3>${locs.map((l) => `<div style="margin-bottom:8px"><div class="row" style="flex-wrap:wrap">${locName(l)} ${locBadge(l)} ${lockBadges(l)}</div>
            <div class="mono small" style="overflow-wrap:anywhere" title="${esc(l.uri)}"><span class="uri-short">${esc(elide(l.uri))}</span><span class="uri-full">${esc(l.uri)}</span></div>
            <div class="small faint">${l.status === "unreachable" ? `unreachable (${esc(l.error || "?")}), last seen ${isoAgo(l.as_of)}` : l.as_of ? `read ${isoAgo(l.as_of)}` : "not checked yet"}${l.in_progress ? ` · build in progress: ${esc(JSON.stringify(l.in_progress))}` : ""}</div>
            ${l.note ? `<div class="small faint">${esc(l.note)}</div>` : ""}${compareLine(l)}</div>`).join("")}</div></div>
      ${desc.streams.map((s) => chunkCard(desc.id, s, classes, jobs, g.at)).join("")}
      ${dataJobs(jobs, desc)}
      <div class="card section" style="padding:0"><div class="table-wrap"><table><thead><tr><th>Split</th><th class="n">Scenes</th><th class="n">Frames</th>${locs.map((l) => `<th class="n">${locName(l)}</th>`).join("")}</tr></thead><tbody>
        ${splits.map((s) => `<tr><td>${esc(s)}</td><td class="n num">${int(desc.splits?.[s]?.scenes)}</td><td class="n num">${int(desc.splits?.[s]?.frames)}</td>
          ${locs.map((l) => { const x = l.splits?.[s]; return `<td class="n num">${x ? `${int(x.items)}${x.scenes !== null && x.scenes !== undefined ? ` <span class="faint">(${int(x.scenes)} sc.)</span>` : ""}` : "–"}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></div>
      ${groupsCard(desc, locs)}
      ${classes.length ? `<div class="card section"><h3>Objects per class (local copy / whole split)</h3><div class="table-wrap"><table class="small"><thead><tr><th>Class</th>${splits.map((s) => `<th class="n">${esc(s)}</th>`).join("")}</tr></thead><tbody>
        ${classes.map((c, i) => `<tr><td>${esc(c)}</td>${splits.map((s) => { const l = locs.find((x) => x.kind === "local" && full(x, s).objects); const have = l ? full(l, s).objects[i] : null, all = desc.splits?.[s]?.objects?.[i];
          return `<td class="n num">${int(have)}${all !== undefined ? ` <span class="faint">/ ${int(all)}</span>` : ""}</td>`; }).join("")}</tr>`).join("")}</tbody></table></div></div>` : ""}
      <div class="card section"><h3>Sizes</h3><div class="table-wrap"><table class="small"><thead><tr><th>Copy</th><th>Split</th><th class="n">Size</th><th class="n">Chunks</th><th class="n">Items per chunk</th><th class="n">Mean chunk</th></tr></thead><tbody>
        ${locs.flatMap((l) => Object.keys(l.splits || {}).map((s) => { const x = full(l, s), c = x.chunks || {};
          return `<tr><td>${locName(l)}</td><td>${esc(s)}</td><td class="n num">${gb(x.bytes)}</td><td class="n num">${int(c.n)}</td><td class="n num">${c.n ? `${c.items_min}–${c.items_max}` : "–"}</td><td class="n num">${gb(c.bytes_mean)}</td></tr>`; })).join("")}</tbody></table></div>
        ${desc.storage ? `<dl class="kv" style="margin-top:8px">${desc.storage.volume_free_bytes !== undefined ? `<dt>Free on the volume</dt><dd>${gb(desc.storage.volume_free_bytes)}</dd>` : ""}${desc.storage.raw_root ? `<dt>Raw data</dt><dd>${gb(desc.storage.raw_root.bytes)} <span class="mono small">${esc(desc.storage.raw_root.path)}</span></dd>` : ""}</dl>` : ""}</div>
      ${(desc.panels || []).length ? `<div class="grid2 section">${desc.panels.map((p) => panel(p, current)).join("")}</div>` : ""}
      <div class="card section" style="padding:0"><div style="padding:12px 16px 0"><h3>Snapshots</h3><div class="small faint">Every state of a split a descriptor reported (the sha1 of its index.json); kept as the stream grows.</div></div>
        <div class="table-wrap"><table class="small"><thead><tr><th>Fingerprint</th><th>Copy</th><th>Split</th><th class="n">Frames</th><th>Parts</th><th>First seen</th><th>Last seen</th><th>Runs</th></tr></thead><tbody>
        ${d.snapshots.map((s) => `<tr><td class="mono" title="${esc(s.fingerprint)}">${shortFp(s.fingerprint)}</td><td>${esc(s.location)}${d.locations.some((l) => l.stream !== s.stream) ? ` <span class="faint">${esc(s.stream)}</span>` : ""}</td><td>${esc(s.split)}</td><td class="n num">${int(s.items)}</td>
          <td>${esc(s.parts.join(", ")) || "–"}</td><td>${clock(s.first_seen)}</td><td>${clock(s.last_seen)}</td>
          <td>${(d.runs || []).filter((r) => (!r.stream || r.stream === s.stream) && r.splits?.[s.split] === s.fingerprint).map((r) => `<a href="#/exp/${ep(r.name)}">${esc(r.name)}</a>`).join(", ") || "–"}</td></tr>`).join("") || `<tr><td colspan="8" class="faint">None yet.</td></tr>`}</tbody></table></div></div>
      ${kinds.length ? `<div class="card section"><h3>Actions</h3><div class="row" style="flex-wrap:wrap">${kinds.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}">${esc(k.title || k.kind)}…</button>`).join("")}</div></div>` : ""}
      ${d.also_at.length ? `<div class="small faint section">Also described in ${d.also_at.map((p) => `<span class="mono">${esc(p)}</span>`).join(", ")}</div>` : ""}`);
    el.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(kinds[+b.dataset.kind])));
    wireRefresh(el, jobs, draw);
    wireChunks(el, draw);
    wireBuild(el, desc, locs);
    wireDataJobs(el, draw);
    busy = pendingJobs(jobs, desc.generated?.at).length > 0;
    last = Date.now();
  };
  // Every 10 s, every 2 s while a data job on this dataset is queued, runs or awaits its describe
  let busy = false, last = 0;
  await draw();
  every(2000, () => (busy || Date.now() - last > 10000) && draw());
}
