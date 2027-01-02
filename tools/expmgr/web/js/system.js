/* expmgr web UI: The System page: devices, storage, jobs of the project */
import { $, api, badge, clock, dur, enc, ep, esc, every, jobBadge, jobForm, jobProgress, leftPage, now, num, project, shortOf, toast } from "./core.js";
import { panel } from "./data.js";
import { action, copyBlock, showError } from "./experiments.js";
import { deleteGroupDialog } from "./groupdelete.js";

// --- system --------------------------------------------------------------------------------------------------------------
export async function systemPage(main) {
  const left = leftPage();
  const draw = async () => {
    const [s, jobs, sess] = await Promise.all([api("/system"), api("/jobs?limit=30"), api("/sessions")]);
    if (left()) return;
    const globalKinds = (s.project.jobs || []).filter((k) => k.scope === "global");
    if ($("#pairing")?.childElementCount) return; // keep a shown pairing code
    const root = $("#sys");
    const users = sess.sessions.some((d) => d.user);
    root.innerHTML = `
      <div class="grid2 section">
        <div class="card"><h3>Scheduler</h3><dl class="kv">
          <dt>Running</dt><dd>${s.active.map((n) => `<a href="#/exp/${ep(n)}">${esc(n)}</a>`).join(", ") || "–"}</dd>
          <dt>Queue</dt><dd>${s.queue.map(esc).join(" → ") || "–"}</dd>
          <dt>External</dt><dd>${s.block_on_external ? "a training not started by expmgr holds back the trainings placed on this machine" : "ignored"}${s.blocked_by_external ? " — <b>blocking now</b>" : ""}</dd>
          <dt>Disk free</dt><dd>${s.disk_free ? (s.disk_free / 1e9).toFixed(1) + " GB" : "–"}</dd>
          <dt>Repository</dt><dd class="mono small">${esc(s.repo)}</dd>
          <dt>Version</dt><dd>${esc(s.version)}</dd></dl></div>
        <div class="card"><h3>Trainings outside of expmgr</h3>
          ${s.external_processes.length ? s.external_processes.map((p) => `<div class="small" style="margin-bottom:4px; overflow-wrap:anywhere"><span class="tag">${esc(p.kind)}</span> <b class="mono">${p.pid}</b> <span class="mono faint">${esc(p.command.slice(0, 220))}</span></div>`).join("") : `<div class="empty">None.</div>`}
          <div class="small faint" style="margin-top:6px">While any of these run, queued experiments wait (unless marked to ignore them).</div>
          ${s.legacy_running.length ? `<div class="small" style="margin-top:8px">Shown as: ${s.legacy_running.map((n) => `<a href="#/exp/${ep(n)}">${esc(n)}</a>`).join(", ")} (re-imported every 5 min)</div>` : ""}</div></div>
      <div class="card section"><div class="row"><h3 class="grow">Devices${sess.user ? ` <span class="small faint" style="text-transform:none; letter-spacing:0">you are ${esc(sess.user)}${sess.admin ? " (admin)" : ""}${sess.sessions.some((d) => d.current) ? "" : ", says the proxy"}</span>` : ""}</h3>${sess.can_pair ? `<div style="display:flex; gap:8px; min-width:0">
          <input id="pair-user" placeholder="user (optional)" aria-label="User of the device" title="On a server for several people: whose device it is, a name or an e-mail address" autocapitalize="off" autocomplete="off" spellcheck="false" style="width:180px; min-width:0">
          <button title="Show a one-time code to log in another device" id="pair">Pair a device</button></div>` : ""}</div>
        <div id="pairing"></div>
        <div class="table-wrap"><table><thead><tr><th>Device</th>${users ? "<th>User</th>" : ""}<th>Paired</th><th>Last used</th><th>From</th><th></th></tr></thead><tbody>
        ${sess.sessions.map((d) => `<tr><td>${esc(d.label)}${d.current ? ` <span class="tag">this one</span>` : ""}</td>${users ? `<td>${esc(d.user || "–")}</td>` : ""}<td class="small">${clock(d.created)}</td><td class="small">${clock(d.last_seen)}</td>
          <td class="small mono">${esc(d.last_ip || (d.kind === "cli" ? "this machine" : "–"))}</td><td>${d.kind === "device" ? `<button class="icon" data-revoke="${esc(d.id)}">${d.current ? "Log out" : "Revoke"}</button>` : ""}</td></tr>`).join("")}</tbody></table></div>
        <div class="small faint" style="margin-top:6px">Other devices may connect from: ${sess.allow.length ? sess.allow.map((n) => `<span class="mono">${esc(n)}</span>`).join(", ") : "none (the server listens on this machine only)"}. A session ends 90 days after its last use.</div></div>
      ${globalKinds.length ? `<div class="card section"><h3>Jobs of the project</h3><div class="row">${globalKinds.map((k, i) => `<button data-kind="${i}" title="${esc(k.kind)}${k.slot ? ` (slot ${esc(k.slot)})` : ""}">${esc(k.title || k.kind)}…</button>`).join("")}</div></div>` : ""}
      <div class="card" style="padding:0"><div class="table-wrap"><table><thead><tr><th>Job</th><th>Experiment</th><th>Status</th><th>Started</th><th>Took</th><th></th></tr></thead><tbody>
        ${jobs.map((j) => `<tr><td>${esc(j.kind)}</td><td>${j.experiment ? `<a href="#/exp/${ep(j.experiment)}">${esc(j.experiment)}</a>` : "–"}</td><td>${jobBadge(j)}${jobProgress(j)}</td>
          <td class="small">${clock(j.created)}</td><td class="small num">${j.ended ? dur(j.ended - j.created) : "…"}</td><td style="white-space:nowrap">${j.log || j.detached ? `<button title="Show the output of this job" class="icon" data-log="${j.id}">Log</button>` : ""}${j.status === "running" && j.detached ? ` <button class="icon" data-cancel="${j.id}" title="Stop this job (a waiting one never starts)">Cancel</button>` : ""}</td></tr>`).join("")}</tbody></table></div></div>`;
    root.querySelectorAll("[data-kind]").forEach((b) => (b.onclick = () => jobForm(globalKinds[+b.dataset.kind])));
    root.querySelectorAll("[data-log]").forEach((b) => (b.onclick = async () => {
      const j = jobs.find((x) => x.id === +b.dataset.log);
      const log = j.detached ? (await api(`/jobs/${j.id}/log`).catch(() => ({ text: j.log }))).text : j.log;
      showError(`${j.kind} ${j.experiment || ""}`, log || "(empty)");
    }));
    root.querySelectorAll("[data-cancel]").forEach((b) => (b.onclick = async () => {
      try { await api(`/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); toast(`Cancelling job ${b.dataset.cancel}`); draw(); } catch (err) { showError(err.message); }
    }));
    root.querySelectorAll("[data-revoke]").forEach((b) => (b.onclick = async () => {
      const d = sess.sessions.find((x) => x.id === b.dataset.revoke);
      if (d.current) { location.href = "/logout"; return; }
      if (!confirm(`End the session of ${d.label}? It has to be paired again.`)) return;
      await api(`/sessions/${encodeURIComponent(d.id)}`, { method: "DELETE" }); toast("Revoked"); draw();
    }));
    if ($("#pair")) $("#pair").onclick = async () => {
      let p;
      try { p = await api("/pair", { method: "POST", json: { user: $("#pair-user").value.trim() } }); } catch (e) { toast(e.message || String(e)); return; }
      const box = $("#pairing");
      box.innerHTML = `<div class="pairing">
        <div class="qr">${p.qr_svg.replace(/^<\?xml[^>]*>/, "")}</div>
        <div>${p.user ? `<div>For <b>${esc(p.user)}</b></div>` : ""}<div class="small muted">Scan with the phone's camera, or open the link, or enter the code on its login page. One device, valid for 10 minutes.</div>
          <div class="mono" style="font-size:22px; letter-spacing:.08em; margin:8px 0">${esc(p.code)}</div>
          ${p.urls.map((u) => `<div class="small"><span class="faint">${esc(u.kind)}:</span> <span class="mono" style="overflow-wrap:anywhere">${esc(u.url)}</span></div>`).join("")}
          <button title="Hide the code" id="pair-done" style="margin-top:8px">Done</button></div></div>`;
      $("#pair-done").onclick = () => { box.innerHTML = ""; draw(); };
    };
  };
  main.innerHTML = `<div class="row section"><h1 class="grow">System</h1><button id="import" title="Import new and changed TensorBoard runs from training_logs">Re-import TensorBoard runs</button></div>
    <div id="disk" class="section"></div><div id="sys"></div><div id="storage" class="section"></div>`;
  $("#import").onclick = async () => { await api("/import", { method: "POST", json: {} }); toast("Import started (takes ~15 s per run)"); setTimeout(draw, 1500); };
  await draw();
  if (left()) return;
  every(8000, () => { if (!$("#pair-user")?.value && document.activeElement?.id !== "pair-user") draw(); });
  storageViews($("#disk"), $("#storage"), left);
}

export const gb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(0) + " MB" : b ? (b / 1e3).toFixed(0) + " kB" : "–");

/* Disk use: a donut (inner ring: groups, one colour each; outer ring: their experiments in the group's colour) with
   a panel for the hovered/tapped slice (sizes, paths, actions), and the table of all experiments below. Measured on
   demand (walks the run directories), not with the periodic refresh. `left`: the page's leftPage */
export async function storageViews(top, bottom, left) {
  top.innerHTML = `<div class="card"><h3>Disk use</h3><div class="empty">Measuring…</div></div>`;
  bottom.innerHTML = "";
  const [st, groups] = await Promise.all([api("/storage"), api("/groups")]);
  if (left()) return;
  const refresh = () => storageViews(top, bottom, left);
  const rows = st.experiments.filter((r) => r.total > 0);
  const total = rows.reduce((a, r) => a + r.total, 0);
  // Groups by size; colours in that fixed order (beyond 8 groups the rest share the last colour)
  const byGroup = new Map();
  for (const r of rows) { if (!byGroup.has(r.group)) byGroup.set(r.group, []); byGroup.get(r.group).push(r); }
  const gs = [...byGroup.entries()].map(([name, xs]) => ({ name, xs: xs.sort((a, b) => b.total - a.total), total: xs.reduce((a, r) => a + r.total, 0) }))
    .sort((a, b) => b.total - a.total);
  gs.forEach((g, i) => (g.color = `var(--s${Math.min(i, 7) + 1})`));
  const counts = new Map();
  for (const r of st.experiments) counts.set(r.group, (counts.get(r.group) || 0) + 1);
  // Groups without a slice: empty ones, and those whose experiments have no files
  const without = groups.filter((g) => !byGroup.has(g.name));
  const groupDelete = (g) => `<button class="icon danger" data-delgroup="${esc(g.name)}" title="${counts.get(g.name) ? "Delete the group with all its experiments (asks first)" : "Delete the empty group"}">Delete${counts.get(g.name) ? " group…" : ""}</button>`;

  // Geometry
  const C = 170, R0 = 70, R1 = 112, R2 = 116, R3 = 162;
  const pt = (r, a) => [C + r * Math.sin(a), C - r * Math.cos(a)];
  const arc = (r0, r1, a0, a1) => {
    if (a1 - a0 >= Math.PI * 2 - 1e-6) a1 = a0 + Math.PI * 2 - 1e-4;
    const large = a1 - a0 > Math.PI ? 1 : 0;
    const [x0, y0] = pt(r1, a0), [x1, y1] = pt(r1, a1), [x2, y2] = pt(r0, a1), [x3, y3] = pt(r0, a0);
    return `M${x0} ${y0}A${r1} ${r1} 0 ${large} 1 ${x1} ${y1}L${x2} ${y2}A${r0} ${r0} 0 ${large} 0 ${x3} ${y3}Z`;
  };
  let a = 0;
  const slices = [];
  for (const g of gs) {
    const ga = (g.total / total) * Math.PI * 2;
    slices.push(`<path class="slice" d="${arc(R0, R1, a, a + ga)}" style="fill:${g.color}" data-g="${esc(g.name)}"></path>`);
    let b = a;
    for (const r of g.xs) {
      const ra = (r.total / total) * Math.PI * 2;
      slices.push(`<path class="slice exp${r.archived ? " archived" : ""}" d="${arc(R2, R3, b, b + ra)}" style="fill:${g.color}" data-e="${esc(r.name)}"></path>`);
      b += ra;
    }
    a += ga;
  }
  const legend = () => `<div class="small muted" style="margin-bottom:6px">Hover or tap a slice: inner ring groups, outer ring their experiments.</div>
    <table class="small disk-legend"><tbody>${gs.map((g) => `<tr data-g="${esc(g.name)}"><td><span class="swatch" style="background:${g.color}"></span>${esc(g.name)}</td>
      <td class="n num">${gb(g.total)}</td><td class="n faint">${g.xs.length} exp.</td></tr>`).join("")}</tbody></table>
    ${without.length ? `<div class="small" style="margin-top:10px">Groups without files: ${without.map((g) => `<span class="nowrap">${esc(g.name)} ${groupDelete(g)}</span>`).join(" ")}</div>` : ""}
    ${st.ignored_runs.length ? `<div class="small" style="margin-top:10px">Removed from expmgr (files kept, not imported again): ${st.ignored_runs.map((r) => `<span class="nowrap mono">${esc(r)} <button class="icon" data-restore="${esc(r)}" title="Import this TensorBoard run again">Import again</button></span>`).join(" ")}</div>` : ""}`;
  const pathRow = (label, path) => path ? `<div class="disk-path"><span class="faint">${label}</span>${copyBlock(path, "mono")}</div>` : "";
  const expPanel = (r) => {
    const other = Math.max(0, r.run - r.checkpoints - r.ledgers);
    return `<div class="row"><a href="#/exp/${ep(r.name)}"><b>${esc(r.name)}</b></a>${badge(r.status)}${r.archived ? `<span class="tag">archived</span>` : ""}</div>
      <div class="disk-big num">${gb(r.total)} <span class="faint small">${((r.total / total) * 100).toFixed(1)} % of all</span></div>
      <table class="small"><tbody>
        <tr><td>Checkpoints</td><td class="n num">${gb(r.checkpoints)}</td><td class="faint">${r.n_checkpoints || 0}</td></tr>
        <tr><td>Ledgers</td><td class="n num">${gb(r.ledgers)}</td><td class="faint">${r.n_ledgers || 0}</td></tr>
        <tr><td>Logs, metrics, renders</td><td class="n num">${gb(other)}</td><td></td></tr>
        ${r.store ? `<tr><td>Import (metrics store)</td><td class="n num">${gb(r.store)}</td><td></td></tr>` : ""}
        ${r.worktree ? `<tr><td>Code (worktree)</td><td class="n num">${gb(r.worktree)}</td><td></td></tr>` : ""}</tbody></table>
      ${pathRow("Run directory", r.run_dir)}${pathRow("Code", r.kind === "managed" ? r.worktree_dir : null)}${pathRow("Import", r.store_dir)}
      <div class="row" style="margin-top:8px">${["running", "preparing", "stopping", "creating", "queued"].includes(r.status) ? `<span class="faint small">${r.status === "queued" ? "queued: unqueue it before deleting" : "running: stop it before deleting"}</span>` : `
        <button class="icon" data-arch="${esc(r.name)}" data-to="${r.archived ? 0 : 1}" title="Hide it from the lists (nothing is deleted) / show it again">${r.archived ? "Unarchive" : "Archive"}</button>
        <button class="icon danger" data-del="${esc(r.name)}" title="Delete it (asks what to remove)">Delete…</button>`}</div>`;
  };
  const groupPanel = (g) => `<div class="row"><span class="swatch" style="background:${g.color}"></span><b>${esc(g.name)}</b><span class="faint small">${g.xs.length} experiments</span></div>
    <div class="disk-big num">${gb(g.total)} <span class="faint small">${((g.total / total) * 100).toFixed(1)} % of all</span></div>
    <table class="small"><tbody>${g.xs.slice(0, 8).map((r) => `<tr data-e="${esc(r.name)}" class="click"><td>${esc(shortOf(r.name))}${r.archived ? ` <span class="faint">archived</span>` : ""}</td><td class="n num">${gb(r.total)}</td></tr>`).join("")}
      ${g.xs.length > 8 ? `<tr><td class="faint" colspan="2">${g.xs.length - 8} more</td></tr>` : ""}</tbody></table>
    <div class="row" style="margin-top:8px"><button class="icon" data-act="archive-group" data-name="${esc(g.name)}" title="Archive every finished run of the group (hidden, nothing deleted)">Archive group</button>
      ${groupDelete(g)}${groups.find((x) => x.name === g.name)?.deleting ? `<span class="small faint">being deleted</span>` : ""}
      <span class="small faint">Archiving frees no space.</span></div>`;

  top.innerHTML = `<div class="card disk">
    <div class="row"><h3 class="grow" style="margin:0">Disk use</h3><span class="small faint">${gb(total)} in ${rows.length} experiments · ${gb(st.disk_free)} free on the disk</span>
      <button class="icon" id="st-refresh" title="Measure the disk use again">Measure again</button></div>
    <div class="disk-body">
      <svg viewBox="0 0 ${2 * C} ${2 * C}" class="disk-pie" role="img" aria-label="Disk use per group and experiment">${slices.join("")}
        <text x="${C}" y="${C - 4}" class="disk-total">${gb(total)}</text><text x="${C}" y="${C + 16}" class="disk-sub">${gs.length} groups</text></svg>
      <div class="disk-panel" id="disk-panel">${legend()}</div></div></div>`;
  const panel = $("#disk-panel");
  const bindPanel = () => {
    panel.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => action("delete", b.dataset.del, refresh)));
    panel.querySelectorAll("[data-act]").forEach((b) => (b.onclick = (ev) => { ev.preventDefault(); action(b.dataset.act, b.dataset.name, refresh); }));
    panel.querySelectorAll("[data-arch]").forEach((b) => (b.onclick = async () => { await api(`/experiments/${ep(b.dataset.arch)}`, { method: "PATCH", json: { archived: b.dataset.to === "1" } }); refresh(); }));
    panel.querySelectorAll("tr[data-e]").forEach((tr) => (tr.onclick = () => show(tr.dataset.e, null)));
    panel.querySelectorAll("tr[data-g]").forEach((tr) => (tr.onclick = () => show(null, tr.dataset.g)));
    panel.querySelectorAll("[data-delgroup]").forEach((b) => (b.onclick = async () => {
      if (counts.get(b.dataset.delgroup)) return deleteGroupDialog(b.dataset.delgroup, refresh);
      try { await api(`/groups/${enc(b.dataset.delgroup)}`, { method: "DELETE" }); toast(`Group ${b.dataset.delgroup} deleted`); refresh(); } catch (err) { showError(err.message); }
    }));
    panel.querySelectorAll("[data-restore]").forEach((b) => (b.onclick = async () => {
      b.disabled = true; b.textContent = "importing…";
      try { await api(`/ignored-runs/${enc(b.dataset.restore)}`, { method: "DELETE" }); toast(`${b.dataset.restore} imported again`); } catch (err) { showError(err.message); }
      refresh();
    }));
  };
  // The panel keeps the last hovered slice (so its buttons can be reached); a click on the background resets it
  let shown = null;
  const show = (e, g) => {
    const key = e ? `e:${e}` : g ? `g:${g}` : null;
    if (key === shown) return;
    shown = key;
    top.querySelectorAll(".slice").forEach((p) => p.classList.toggle("on", (e && p.dataset.e === e) || (g && p.dataset.g === g) || (e && p.dataset.g === (rows.find((r) => r.name === e) || {}).group)));
    panel.innerHTML = e ? expPanel(rows.find((r) => r.name === e)) : g ? groupPanel(gs.find((x) => x.name === g)) : legend();
    bindPanel();
  };
  top.querySelectorAll(".slice").forEach((p) => {
    p.onpointerenter = () => show(p.dataset.e || null, p.dataset.e ? null : p.dataset.g);
    p.onclick = (ev) => { ev.stopPropagation(); show(p.dataset.e || null, p.dataset.e ? null : p.dataset.g); };
  });
  top.querySelector(".disk-pie").onclick = () => show(null, null);
  bindPanel();
  $("#st-refresh").onclick = refresh;

  // The table (all experiments, largest first)
  const busy = (r) => ["running", "preparing", "stopping", "creating", "queued"].includes(r.status);
  const colorOf = new Map(gs.map((g) => [g.name, g.color]));
  bottom.innerHTML = `<div class="card" style="padding:0">
      <div class="row" style="padding:14px 16px 6px"><h3 class="grow" style="margin:0">All experiments by size</h3></div>
      <div class="table-wrap" style="max-height:480px"><table><thead><tr><th>Experiment</th><th>Status</th><th class="n">Total</th><th class="n">Checkpoints</th><th class="n">Ledgers</th><th class="n">Code</th><th></th></tr></thead><tbody>
      ${st.experiments.map((r) => `<tr class="${r.archived ? "faint" : ""}"><td><span class="swatch" style="background:${colorOf.get(r.group) || "var(--axis)"}"></span><a href="#/exp/${ep(r.name)}">${esc(r.name)}</a>${r.kind === "imported" ? ` <span class="tag">import</span>` : ""}${r.archived ? ` <span class="small">archived</span>` : ""}</td>
        <td>${badge(r.status)}</td><td class="n num">${gb(r.total)}</td><td class="n num">${gb(r.checkpoints)}${r.n_checkpoints ? ` <span class="faint small">(${r.n_checkpoints})</span>` : ""}</td>
        <td class="n num">${gb(r.ledgers)}${r.n_ledgers ? ` <span class="faint small">(${r.n_ledgers})</span>` : ""}</td><td class="n num">${gb(r.worktree)}</td>
        <td style="white-space:nowrap">${busy(r) ? "" : `<button class="icon" title="Hide it from the lists (nothing is deleted) / show it again" data-arch="${esc(r.name)}" data-to="${r.archived ? 0 : 1}">${r.archived ? "Unarchive" : "Archive"}</button>
          <button class="icon danger" title="Delete it (asks what to remove)" data-del="${esc(r.name)}">Delete…</button>`}</td></tr>`).join("")}</tbody></table></div></div>`;
  bottom.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => action("delete", b.dataset.del, refresh)));
  bottom.querySelectorAll("[data-arch]").forEach((b) => (b.onclick = async () => {
    await api(`/experiments/${ep(b.dataset.arch)}`, { method: "PATCH", json: { archived: b.dataset.to === "1" } });
    refresh();
  }));
}
