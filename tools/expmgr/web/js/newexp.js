/* expmgr web UI: The New experiment dialog */
import { $, api, ep, esc, every, groupOf, shortOf, toast, waitJob } from "./core.js";

// --- new experiment dialog ----------------------------------------------------------------------------------------------
/* <option>s of all experiments, grouped (<optgroup> per group) */
export function experimentOptions(list, selected, exclude) {
  const groups = [...new Set(list.map((e) => e.group))].sort();
  return groups.map((g) => `<optgroup label="${esc(g)}">${list.filter((e) => e.group === g && e.name !== exclude)
    .sort((a, b) => a.name.localeCompare(b.name))
    .map((e) => `<option value="${esc(e.name)}" ${e.name === selected ? "selected" : ""}>${esc(shortOf(e.name))}${e.kind === "imported" ? " (TensorBoard: config only)" : ""}</option>`).join("")}</optgroup>`).join("");
}

/* What the form asks for, as POST /experiments takes it */
function requestOf(f, mode) {
  const text = (field) => field.value.trim();
  const options = {};
  if (text(f.val)) options.EXPMGR_VAL_SAMPLES = text(f.val);
  if (text(f.train)) options.EXPMGR_TRAIN_PC_EVERY = text(f.train);
  if (text(f.maxp)) options.EXPMGR_MAX_POINTS = text(f.maxp);
  const body = { group: text(f.group), name: text(f.name), description: text(f.description), options };
  if (text(f.base)) body.base_ref = text(f.base);
  if (f.fetch.checked) body.fetch = true;
  if (mode === "fork") body.parent = f.parent.value;
  if (mode === "files") body.config_files = [...f.querySelectorAll("#files input:checked")].map((x) => x.value);
  return body;
}

export async function newExperimentDialog({ parent, group }) {
  const [list, files, refs, groups, sys] = await Promise.all([api("/experiments"), api("/config-files"), api("/refs"), api("/groups"), api("/system")]);
  const baseConfig = sys.project.train.base_config, experimentsDir = sys.project.experiments;
  const defaultGroup = group || (parent ? groupOf(parent) : "");
  const d = document.createElement("dialog");
  const mode = { v: parent ? "fork" : "fork" };
  d.innerHTML = `
    <div class="dlg-head"><b>New experiment</b></div>
    <form class="dlg-body" id="nf" autocomplete="off">
      <div class="row" style="align-items:flex-start">
        <label class="field" style="flex:1">Group <input name="group" list="groups" required pattern="[A-Za-z0-9][A-Za-z0-9._\\-]{0,79}" placeholder="e.g. cmp" value="${esc(defaultGroup)}">
          <datalist id="groups">${groups.map((g) => `<option value="${esc(g.name)}">${esc(g.description || "")}</option>`).join("")}</datalist></label>
        <label class="field" style="flex:2">Name <input name="name" required pattern="[A-Za-z0-9][A-Za-z0-9._\\-]{0,79}" placeholder="e.g. max-ub4-lb2" autofocus></label></div>
      <span class="faint small" id="nf-paths"></span>
      <div class="field">Start from
        <div class="seg" id="mode"><button title="Copy the code and config of an existing experiment" type="button" data-m="fork">Fork an experiment</button><button title="Resolve overlay config files onto the base config" type="button" data-m="files">Config files</button><button title="Start from ${esc(baseConfig)}" type="button" data-m="base">Base config</button></div></div>
      <div data-show="fork"><label class="field">Experiment (its config; its code if it is managed)
        <select name="parent">${experimentOptions(list, parent)}</select></label></div>
      <div data-show="files"><div class="field">Overlays on <code>${esc(baseConfig)}</code> (in this order)
        <input id="file-filter" placeholder="Filter…"><div class="multi" id="files">${files.map((f) => `<label class="check"><input type="checkbox" value="${esc(f)}"> <span class="mono">${esc(f)}</span></label>`).join("")}</div></div></div>
      <label class="field">Code: branch or commit to start from
        <input name="base" list="refs" placeholder="default: the parent's code, else main"><datalist id="refs">${refs.map((r) => `<option value="${esc(r.name)}">${esc(r.commit)} ${esc(r.subject)}</option>`).join("")}</datalist></label>
      <label class="check small" title="The server fetches it from the repository's git remote, with its own git configuration; no branch here changes"><input type="checkbox" name="fetch"> Fetch it from the git remote first: a pushed branch, a tag or a full commit id</label>
      <label class="field">Description <textarea name="description" rows="2" placeholder="What does this experiment test?"></textarea></label>
      <details><summary class="small muted">Point cloud logging</summary>
        <div class="row" style="margin-top:8px">
          <label class="field">Validation samples <input name="val" placeholder="0,1000,2000"></label>
          <label class="field">Train frame every n steps <input name="train" placeholder="2000" inputmode="numeric"></label>
          <label class="field">Max points <input name="maxp" placeholder="60000" inputmode="numeric"></label></div></details>
      <div id="nf-msg"></div>
    </form>
    <div class="dlg-foot"><button title="Close without creating" type="button" id="nf-cancel">Cancel</button><button title="Create the worktree, branch and config (a draft: edit, then queue it)" class="primary" type="submit" form="nf" id="nf-ok">Create</button></div>`;
  document.body.append(d);
  const setMode = (m) => {
    mode.v = m;
    d.querySelectorAll("#mode button").forEach((b) => b.classList.toggle("on", b.dataset.m === m));
    d.querySelectorAll("[data-show]").forEach((x) => (x.hidden = x.dataset.show !== m));
  };
  setMode(parent || list.length ? "fork" : "base");
  d.querySelectorAll("#mode button").forEach((b) => (b.onclick = () => setMode(b.dataset.m)));
  $("#file-filter", d).oninput = (e) => d.querySelectorAll("#files label").forEach((l) => (l.hidden = !l.textContent.toLowerCase().includes(e.target.value.toLowerCase())));
  $("#nf-cancel", d).onclick = () => d.close();
  d.addEventListener("close", () => d.remove());
  const form = $("#nf", d);
  let groupTouched = !!group;
  const paths = () => {
    const id = `${form.group.value.trim() || "<group>"}/${form.name.value.trim() || "<name>"}`;
    $("#nf-paths", d).innerHTML = `Branch <code>exp/${esc(id)}</code>, config <code>experiments/${esc(id)}/config.yaml</code>, worktree and run in <code>${esc(experimentsDir)}/${esc(id)}/</code>.`;
  };
  form.group.addEventListener("input", () => { groupTouched = true; paths(); });
  form.name.addEventListener("input", paths);
  form.fetch.addEventListener("change", () => { form.base.required = form.fetch.checked; });
  form.parent.addEventListener("change", () => { if (!groupTouched) { form.group.value = groupOf(form.parent.value); paths(); } });
  if (!form.group.value && mode.v === "fork" && form.parent.value) form.group.value = groupOf(form.parent.value);
  paths();
  $("#nf", d).onsubmit = async (ev) => {
    ev.preventDefault();
    const msg = $("#nf-msg", d), ok = $("#nf-ok", d);
    const body = requestOf(ev.target, mode.v);
    const id = `${body.group}/${body.name}`;
    const info = (text) => { msg.innerHTML = `<div class="msg info">${esc(text)}</div>`; };
    ok.disabled = true;
    if (body.fetch) info(`Fetching ${body.base_ref} from the git remote…`);
    else info("Creating the worktree and resolving the config…");
    try {
      const r = await api("/experiments", { method: "POST", json: body });
      if (body.fetch) info(`Fetched ${body.base_ref} (${r.commit.slice(0, 10)}). Creating the worktree and resolving the config…`);
      const job = await waitJob(r.job);
      if (job.status === "done") {
        d.close();
        toast(`${id} created — edit its config and code, then start`);
        location.hash = `#/exp/${ep(id)}/config`;
      } else {
        msg.innerHTML = `<div class="msg err">Creation failed<pre>${esc(job.log)}</pre></div>`;
        ok.disabled = false;
      }
    } catch (e) {
      msg.innerHTML = `<div class="msg err">${esc(e.message)}</div>`;
      ok.disabled = false;
    }
  };
  d.showModal();
}
