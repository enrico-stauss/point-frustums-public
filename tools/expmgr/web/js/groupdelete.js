/* expmgr web UI: Deleting a group with its experiments (the System page's disk use): what goes, the typed confirmation,
   the progress and the result. The server deletes only what the listing's code (`confirm`) names */
import { $, api, badge, enc, esc, jobProgress, shortOf } from "./core.js";
import { gb } from "./system.js";

const plural = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`;

/* The listing: per experiment its state, its checkpoints and its size */
function table(plan) {
  const row = (r) => {
    const n = r.n_checkpoints + r.older_runs.n_checkpoints;
    const notes = [r.archived ? "archived" : "", r.kind === "imported" ? "import" : "", r.older_runs.n ? `+ ${plural(r.older_runs.n, "earlier run")}` : ""];
    return `<tr><td>${esc(shortOf(r.name))} ${badge(r.status)} ${notes.filter(Boolean).map((t) => `<span class="tag">${t}</span>`).join(" ")}</td>
      <td class="n num">${n ? `<b>${n}</b>` : "–"}</td><td class="n num">${gb(r.total + r.older_runs.bytes)}</td></tr>`;
  };
  return `<div class="table-wrap gd-list"><table class="small"><thead><tr><th>Experiment</th><th class="n">Checkpoints</th><th class="n">Size</th></tr></thead>
    <tbody>${plan.experiments.map(row).join("")}</tbody></table></div>`;
}

/* What the ticked or unticked run directories mean for this group, and what experiments of other groups lose */
function consequences(plan, withRun) {
  const xs = plan.experiments, managed = xs.filter((r) => r.kind === "managed"), imported = xs.filter((r) => r.kind === "imported");
  const kept = imported.filter((r) => !r.deletable_files), hosts = [...new Set(xs.map((r) => r.host).filter(Boolean))];
  const trained = xs.filter((r) => r.n_checkpoints + r.older_runs.n_checkpoints > 0 && (r.deletable_files || !withRun));
  const names = (rows) => rows.map((r) => esc(shortOf(r.name))).join(", ");
  const lines = [
    managed.length && `Goes: the worktrees, <b>including uncommitted code changes</b>. Branches that hold snapshots of code that ran stay.`,
    withRun && trained.length && `Goes: <b>the checkpoints of ${plural(trained.length, "experiment")}</b> (${names(trained)}). These trainings cannot be resumed or evaluated again.`,
    !withRun && xs.some((r) => r.run + r.older_runs.bytes > 0) && `Stays: the run directories (logs, checkpoints, metrics), on the disk but no longer in expmgr.`,
    imported.length && `Imported TensorBoard runs are not imported again (restore them on this page).`,
    withRun && kept.length && `Stays: the files of ${names(kept)}, which are not expmgr's to delete.`,
    hosts.length && `Stays: what these runs left on ${hosts.map(esc).join(", ")}.`,
    ...plan.affected.filter((a) => withRun || !a.with_run).map((a) => `<b>${esc(a.name)}</b> (another group): ${esc(a.text)}.`),
  ];
  return `<ul class="gd-notes small">${lines.filter(Boolean).map((l) => `<li>${l}</li>`).join("")}</ul>`;
}

/* The result of an ended deletion, from its job */
function outcome(job) {
  const r = job.result;
  if (!r) return `<div class="msg err">The deletion failed: ${esc(job.log)}</div>`;
  const failed = r.failed.map((f) => `<li><b>${esc(f.name)}</b>: ${esc(f.error)}</li>`).join("");
  const others = r.left.filter((n) => !r.failed.some((f) => f.name === n));
  return `<div class="msg ${r.failed.length ? "err" : "ok"}">${r.group_deleted ? `The group ${esc(r.group)} and its ${plural(r.deleted.length, "experiment")} are deleted.` : `${plural(r.deleted.length, "experiment")} deleted. The group ${esc(r.group)} stays.`}</div>
    ${failed ? `<div class="small">Not deleted, still in the group (try again once the cause is gone):<ul class="gd-notes">${failed}</ul></div>` : ""}
    ${others.length ? `<div class="small">Came into the group meanwhile and not deleted: ${others.map(esc).join(", ")}</div>` : ""}`;
}

/* Ask, delete, show the progress and the result; `after` runs when the dialog closes and something may be deleted */
export function deleteGroupDialog(group, after) {
  const d = document.createElement("dialog");
  d.className = "group-delete";
  document.body.append(d);
  let changed = false, closed = false;
  d.addEventListener("close", () => { closed = true; d.remove(); if (changed) after(); });
  const draw = (body, foot = "") => {
    d.innerHTML = `<div class="dlg-head"><b>Delete the group ${esc(group)}</b></div><div class="dlg-body">${body}</div>
      <div class="dlg-foot"><button id="gd-close" title="Close this window">Close</button>${foot}</div>`;
    $("#gd-close", d).onclick = () => d.close();
  };
  const follow = async (id) => {
    changed = true;
    while (!closed) {
      let job;
      // A restarting server does not answer for a moment; the deletion goes on after it
      try { job = await api(`/jobs/${id}`); } catch (e) { job = null; }
      if (closed) return;
      if (job && job.status !== "running") return draw(outcome(job));
      draw(`${job ? jobProgress(job) : `<div class="small faint">The server does not answer; trying again…</div>`}
        <div class="small faint">One experiment after the other. It goes on when you close this window, also after a restart of the server; the jobs on this page show it.</div>`);
      await new Promise((r) => setTimeout(r, 1000));
    }
  };
  const ask = (plan, withRun, error) => {
    const n = plan.experiments.length, archived = plan.experiments.filter((r) => r.archived).length;
    draw(`${error ? `<div class="msg err">${esc(error)}</div>` : ""}
      <div><b>${plural(n, "experiment")}</b>${archived ? `, ${archived} of them archived (hidden in the lists)` : ""}</div>
      ${table(plan)}
      <label class="check"><input type="checkbox" id="gd-run" ${withRun ? "checked" : ""}> Also delete the run directories (logs, checkpoints, metrics)</label>
      <div id="gd-what"></div>
      <label class="field">Type the group's name to confirm: ${esc(group)}<input id="gd-name" type="text" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false"></label>`,
    `<button id="gd-yes" class="danger solid" disabled></button>`);
    const run = $("#gd-run", d), name = $("#gd-name", d), yes = $("#gd-yes", d);
    const update = () => {
      $("#gd-what", d).innerHTML = consequences(plan, run.checked);
      const freed = run.checked ? plan.frees_with_run : plan.frees;
      yes.textContent = `Delete ${plural(n, "experiment")}${freed ? ` (${gb(freed)})` : ""}`;
      yes.title = "Delete for good (type the group's name first)";
      yes.disabled = name.value !== group;
    };
    run.onchange = name.oninput = update;
    update();
    yes.onclick = async () => {
      yes.disabled = true;
      changed = true; // also when the answer gets lost, or the dialog closes before it
      try {
        const { job } = await api(`/groups/${enc(group)}/deletion`, { method: "POST", json: { confirm: plan.confirm, with_run: run.checked } });
        follow(job);
      } catch (e) { load(run.checked, e.message); }
    };
  };
  const load = async (withRun = false, error = "") => {
    draw(`<div class="empty">Measuring…</div>`);
    let plan;
    try { plan = await api(`/groups/${enc(group)}/deletion`); } catch (e) { return draw(`<div class="msg err">${esc(error || e.message)}</div>`); }
    if (plan.deleting) return follow(plan.deleting);
    if (!plan.refusals.length) return ask(plan, withRun, error);
    draw(`<div class="msg err">Not now: ${plural(plan.refusals.length, "experiment")} of ${plan.experiments.length} cannot be deleted. Nothing was changed.</div>
      <ul class="gd-notes small">${plan.refusals.map((r) => `<li>${esc(r.reason)}</li>`).join("")}</ul>`, `<button id="gd-again" title="Look again">Check again</button>`);
    $("#gd-again", d).onclick = () => load(withRun);
  };
  d.showModal();
  return load();
}
