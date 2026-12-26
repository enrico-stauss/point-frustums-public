/* expmgr web UI: The Hosts page (machines reached over ssh by their ~/.ssh/config alias: add, check, change, remove; a
   colab host's runtime started and stopped),
   and what other pages show of hosts: the host badge, the unreachable state and the placement picker */
import { $, ago, api, badge, clock, dur, esc, every, leftPage, morph, now, toast } from "./core.js";
import { copyBlock, showError } from "./experiments.js";

// --- shared: badge, unreachable state, placement picker --------------------------------------------------------------
const STARTED = ["preparing", "running", "stopping", "finished", "failed", "stopped", "interrupted"];

/* Where an experiment runs or ran (`executor`), or where it will run (`placement`) before it starts; nothing for this
   machine */
export function hostBadge(e) {
  if (e.kind !== "managed") return "";
  const where = STARTED.includes(e.status) && e.started ? e.executor : e.placement;
  if (!where || where === "local") return "";
  const title = where === "any-remote" ? "Runs on the first free host that is enabled and answers" : `Runs on host ${where}`;
  return `<span class="tag host" title="${esc(title)}">⌂ ${esc(where)}</span>`;
}

/* A host that does not answer while a training runs there: the training may go on unseen */
export function unreachableNote(e) {
  if (!e.unreachable_since) return "";
  const since = `${clock(e.unreachable_since)} (${dur(now() - e.unreachable_since)})`;
  return `<div class="msg warn small"><span class="badge stalled">unreachable</span> Host <b>${esc(e.executor)}</b> has not answered since ${since}. The training may run on; expmgr asks again, less and less often. <a href="#/hosts">Check the host</a> once it is back.</div>`;
}

/* The choices of a placement: this machine, the first free host, each host (a disabled or unreachable one marked) */
export function placementOptions(hosts, current) {
  const opt = (value, label) => `<option value="${esc(value)}" ${value === current ? "selected" : ""}>${esc(label)}</option>`;
  const state = (h) => (!h.enabled ? " (disabled)" : h.unreachable_since ? " (unreachable)" : "");
  return [opt("local", "this machine"), opt("any-remote", "any free host"), ...hosts.map((h) => opt(h.alias, h.alias + state(h)))].join("");
}

/* A select that places a draft or queued experiment (nothing while there are no hosts): `data-place` holds its name */
export function placementPicker(e, hosts) {
  if (!hosts.length || e.kind !== "managed" || !["draft", "queued", "error"].includes(e.status)) return "";
  return `<label class="placement small" title="Where it runs: this machine, the first free host, or one host">on
    <select data-place="${esc(e.name)}" aria-label="Where ${esc(e.name)} runs">${placementOptions(hosts, e.placement)}</select></label>`;
}

/* Bind the pickers under `root` (properties, not listeners: `morph` reuses the elements) */
export function bindPlacement(root, after) {
  root.querySelectorAll("select[data-place]").forEach((sel) => (sel.onchange = async () => {
    try {
      await api(`/experiments/${sel.dataset.place.split("/").map(encodeURIComponent).join("/")}/place`, { method: "POST", json: { on: sel.value } });
      toast(`${sel.dataset.place} runs on ${sel.value === "local" ? "this machine" : sel.value === "any-remote" ? "any free host" : sel.value}`);
    } catch (err) { showError(err.message); }
    if (after) after();
  }));
}

// --- the hosts page --------------------------------------------------------------------------------------------------
/* What the host is now: disabled, unreachable, busy, idle, or not checked yet */
function hostState(h) {
  const off = h.enabled ? "" : badge("disabled");
  if (h.colab && h.colab.session_running === false) return `${off}<span class="badge draft" title="Its Colab session is not running: start it to train there">runtime off</span>`;
  if (h.colab && !h.unreachable_since && typeof h.colab.session_running !== "boolean") return `${off}<span class="badge draft" title="The Colab CLI has not said yet whether the session runs (a read-only preview never asks)">runtime not known</span>`;
  if (h.unreachable_since) return `${off}<span class="badge stalled" title="Since ${esc(clock(h.unreachable_since))}">unreachable</span>`;
  if (off) return off;
  if (h.running.length) return `<span class="badge running">busy ${h.running.length}/${h.slots}</span>`;
  if (!h.last_seen) return `<span class="badge draft">not checked</span>`;
  return badge("idle");
}

/* GPU names (count) and, if a poll or check reported it, their utilization */
function gpuLine(h) {
  const now = h.gpus_now || [], seen = (h.last_status && h.last_status.gpus) || [];
  const gpus = now.length ? now : seen;
  if (!gpus.length) return `<span class="faint">${h.last_seen ? "none found" : "not known yet (no successful check)"}</span>`;
  const names = [...new Set(gpus.map((g) => g.name))].map((n) => `${gpus.filter((g) => g.name === n).length}× ${esc(n)}`).join(", ");
  const util = gpus.filter((g) => Number.isFinite(g.utilization)).map((g) => `${g.utilization} %`);
  const at = now.length ? h.answered_at : h.last_seen;
  return `${names}${util.length ? ` · <b>${util.join(" / ")}</b> busy <span class="faint">(${ago(at)})</span>` : ""}`;
}

function lastCheck(h) {
  const s = h.last_status;
  if (!s) return `<span class="faint">never</span>`;
  if (s.error) return `<span class="err-ink">failed ${ago(s.at)}</span><div class="mono small faint" style="overflow-wrap:anywhere">${esc(String(s.error).slice(0, 300))}</div>`;
  const tools = ["python3", "uv", "git", "rsync", "nvcc"].map((t) => `${t} ${s[t] ? esc(s[t]) : "–"}`).join(" · ");
  return `ok ${ago(h.last_seen)}${s.disk_free_gb !== undefined && s.disk_free_gb !== null ? ` · ${esc(s.disk_free_gb)} GB free` : ""}<div class="small faint">${tools}</div>`;
}

function idleLine(h) {
  if (h.running.length) return h.running.map((n) => `<a href="#/exp/${n.split("/").map(encodeURIComponent).join("/")}">${esc(n)}</a>`).join(", ");
  return h.idle_since ? `idle for ${dur(now() - h.idle_since)}` : `<span class="faint">no training yet</span>`;
}

/* #160's cost keys, where set: the bandwidth of a pull and the idle watchdog */
function limits(h) {
  const parts = [];
  if (h.bwlimit_kbps) parts.push(`pulls at most ${esc(h.bwlimit_kbps)} KiB/s`);
  if (h.idle_shutdown_min && h.kind === "colab") parts.push(`runtime stopped after ${esc(h.idle_shutdown_min)} min idle`);
  else if (h.idle_shutdown_min) parts.push(`shuts down after ${esc(h.idle_shutdown_min)} min idle and ${esc(h.idle_poll_hours ?? 2)} h without a poll`);
  return parts.length ? `<dt>Limits</dt><dd>${parts.join(" · ")}</dd>` : "";
}

/* A colab host: its session and the account's compute units, as the Colab CLI said last */
function colabLines(h) {
  const c = h.colab;
  if (!c) return "";
  const session = c.session_running === null || c.session_running === undefined ? `<span class="faint">not asked yet</span>`
    : c.session_running ? `running${c.running_since ? ` for ${dur(now() - c.running_since)}` : ""}${h.colab_gpu ? ` · ${esc(h.colab_gpu)}` : ""}` : `<span class="faint">not running</span>`;
  const u = c.usage || {};
  const units = Number.isFinite(u.balance) ? `${esc(u.balance)} units left${Number.isFinite(u.rate_per_hour) ? ` · <b>${esc(u.rate_per_hour)}/h</b> now` : ""}` : `<span class="faint">${c.error ? esc(c.error.slice(0, 200)) : "not asked yet"}</span>`;
  return `<dt>Colab</dt><dd>session <span class="mono">${esc(h.colab_session)}</span> ${session}</dd>
      <dt>Units</dt><dd>${units}</dd>`;
}

function hostCard(h) {
  const a = esc(h.alias);
  const env = Object.entries(h.build_env || {}).map(([k, v]) => `${esc(k)}=${esc(v)}`).join(" ");
  return `<div class="card host-card" data-name="${a}">
    <div class="title row"><b class="mono">${a}</b>${hostState(h)}</div>
    ${h.unreachable_since ? `<div class="msg warn small">Not answering since ${clock(h.unreachable_since)} (${dur(now() - h.unreachable_since)}): no new training starts here; running ones are asked again, less and less often. Check it once it is back.</div>` : ""}
    <dl class="kv">
      ${colabLines(h)}
      <dt>Trainings</dt><dd>${idleLine(h)}${h.queued ? ` · ${h.queued} queued for it` : ""}</dd>
      <dt>GPUs</dt><dd>${gpuLine(h)}</dd>
      <dt>Slots</dt><dd>${esc(h.slots)} <span class="faint small">(trainings at once)</span> · GPUs per training ${h.gpus ? esc(h.gpus) : `<span class="faint">config's own</span>`}</dd>
      <dt>Workdir</dt><dd class="mono small">${esc(h.workdir)}</dd>
      ${env ? `<dt>Build env</dt><dd class="mono small">${env}</dd>` : ""}
      ${limits(h)}
      <dt>Last check</dt><dd>${lastCheck(h)}</dd></dl>
    <div class="row host-actions">
      ${h.colab ? (h.colab.session_running
        ? `<button class="icon" data-host-act="stop" data-alias="${a}" title="Stop the runtime (ends its billing); its R2 credentials are deleted there first">Stop runtime</button>`
        : `<button class="icon" data-host-act="start" data-alias="${a}" title="Start a runtime (colab new: billed per hour)">Start runtime</button>`) : ""}
      <button class="icon" data-host-act="check" data-alias="${a}" title="Probe the host over ssh: GPUs, CUDA, tools, free disk">Check</button>
      <button class="icon" data-host-act="edit" data-alias="${a}" title="Change its workdir, GPUs, slots, build variables, pull limit, idle shutdown, stream cache${h.colab ? ", session and GPU" : ""}">Edit</button>
      <button class="icon" data-host-act="${h.enabled ? "disable" : "enable"}" data-alias="${a}" title="${h.enabled ? "Take no new trainings (the running ones go on)" : "Take new trainings again"}">${h.enabled ? "Disable" : "Enable"}</button>
      <span class="grow"></span>
      <button class="icon danger" data-host-act="remove" data-alias="${a}" title="Remove the host${h.colab ? ", its runtime stopped first" : ""} (refused while trainings are queued for it or run there)">Remove</button></div></div>`;
}

/** A whole number of at least 1 from a field, else an error that names the field (Number("abc") would be sent as null) */
function count(text, label) {
  const n = Number(text);
  if (!Number.isInteger(n) || n < 1) throw new Error(`${label} must be a whole number of at least 1, not "${text}"`);
  return n;
}

/** What the workdir and the stream cache are, by the host's kind */
function pathHelp(kind) {
  return kind === "colab"
    ? { workdir: `Where expmgr keeps the code, environment, runs and cache. <span class="mono">/content</span> is the runtime's own disk: it is empty at every start and gone after a stop.`,
      cache: "Leave it empty: the streamed data is kept under the workdir and downloaded again for each new runtime." }
    : { workdir: "A directory for expmgr alone, on the host's largest fast disk: the code, environments, runs and checkpoints go there. An absolute path; the check says how much is free.",
      cache: "Leave it empty to use the directory the config names. Else an absolute path on the host, sized to keep every chunk." };
}

/** Stands in the entry until the user names their key */
const NO_KEY = "<SSH_KEY_FILE>";

/** The ~/.ssh/config entry of a host by its kind, with the names typed so far */
function sshEntry(kind, alias, session, key) {
  const a = alias || (kind === "colab" ? "colab1" : "gpu1");
  if (kind !== "colab") return `Host ${a}\n    HostName 192.0.2.10\n    User me`;
  return `Host ${a}
    User root
    ProxyCommand ~/.local/bin/colab ssh --proxy-mode -s ${session || a} -i ${key}.pub
    IdentityFile ${key}
    IdentitiesOnly yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null`;
}

/** What to do with that entry; for colab also which key it can name: the ones this machine has, or a new one */
function sshHelp(kind, keys) {
  const put = `Put it into <span class="mono">~/.ssh/config</span> of the machine expmgr runs on, which expmgr does not write`;
  if (kind !== "colab") return `${put}, with your address and user.`;
  return `${put}, with your key file for <span class="mono">${esc(NO_KEY)}</span>.
    <details id="hf-key"><summary>Which key?</summary>
      <div>Colab takes Ed25519 and ECDSA keys, not RSA. The <span class="mono">.pub</span> file lies beside the private one. A passphrase works only if your ssh-agent holds the key: expmgr cannot type it.</div>
      ${keys.length ? `<div>You have these; a click puts one into the entry:</div><div class="row">${keys.map((k) => `<button type="button" class="icon mono" data-key="${esc(k)}">${esc(k)}</button>`).join("")}</div>`
        : `<div>No such key was found in <span class="mono">~/.ssh</span>.</div>`}
      <div>To make a new one: <span class="mono">ssh-keygen -t ed25519 -f ~/.ssh/colab</span> (<a href="https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent" target="_blank" rel="noopener">a guide by GitHub</a>; skip its steps for GitHub itself).</div></details>`;
}

/** The idle shutdown's meaning by the host's kind: a colab runtime is stopped from this machine */
function idleHelp(kind) {
  return kind === "colab"
    ? `Idle shutdown: this server stops the runtime (<span class="mono">colab stop</span>, which ends its billing) after this many minutes without a training of expmgr on it or queued for it.`
    : `Idle shutdown: the host shuts itself down after this many minutes without a training of expmgr and without a poll of this server (<span class="mono">expmgr host set</span> changes the poll hours and the command).`;
}

/** The dialog's HTML: to add a host (no `h`; `entries` of ~/.ssh/config to choose from, `keys` Colab accepts) or to change one */
function hostForm(h, kind, entries, keys) {
  const env = h ? Object.entries(h.build_env || {}).map(([k, v]) => `${k}=${v}`).join("\n") : "";
  return `<div class="dlg-head"><b>${h ? `Host ${esc(h.alias)}${kind === "colab" ? " (colab)" : ""}` : "Add a host"}</b></div>
    <form class="dlg-body" id="hf">
      ${h || !entries.length ? "" : `<label class="field">From ~/.ssh/config <select id="hf-entry"><option value="">choose, or type a new one below</option>
        ${entries.map((e) => `<option value="${esc(e.alias)}">${esc(e.alias)}${e.colab_session ? ` (Colab session ${esc(e.colab_session)})` : ""}</option>`).join("")}</select></label>`}
      ${h ? "" : `<div class="row"><label class="field">Kind <select id="hf-kind"><option value="ssh">ssh: a machine you reach over ssh</option><option value="colab">colab: a Colab runtime</option></select></label>
        <label class="field">Alias <input id="hf-alias" placeholder="gpu1" autocomplete="off" required></label></div>
        <div class="small faint">The name of this host's entry in <span class="mono">~/.ssh/config</span> of the machine expmgr runs on.</div>`}
      <div class="row" id="hf-colab"${kind === "colab" ? "" : " hidden"}><label class="field">Colab session <input id="hf-session" value="${esc(h?.colab_session ?? "")}" autocomplete="off"></label>
        <label class="field">GPU <input id="hf-gpu" value="${esc(h?.colab_gpu ?? "")}" placeholder="none (CPU only)" list="hf-gpus-known" autocomplete="off"></label>
        <datalist id="hf-gpus-known"><option value="T4"><option value="L4"><option value="A100"></datalist></div>
      <div class="small faint" id="hf-colab-help"${kind === "colab" ? "" : " hidden"}>The session is a name of your choice for the runtime; the ssh entry names the same one. GPU: T4, L4 or A100, as your Colab plan allows.</div>
      <details id="hf-ssh"${h ? " hidden" : ""}><summary class="small">The ssh entry it needs</summary><div id="hf-ssh-entry">${copyBlock("", "log")}</div>
        <div class="small faint" id="hf-ssh-help">${sshHelp("ssh")}</div><div class="small faint" id="hf-key-help">${sshHelp("colab", keys)}</div></details>
      <label class="field">Workdir <input id="hf-workdir" value="${esc(h ? h.workdir : "")}" placeholder="/nvme/expmgr" required></label>
      <div class="small faint" id="hf-workdir-help">${pathHelp(kind).workdir}</div>
      <div class="row"><label class="field">Idle shutdown, min <input id="hf-idle" inputmode="numeric" value="${esc(h?.idle_shutdown_min ?? "")}" placeholder="off"></label></div>
      <div class="small faint" id="hf-idle-help">${idleHelp(kind)}</div>
      <details id="hf-more"${h ? " open" : ""}><summary class="small">More settings (the defaults are fine to start)</summary>
      <div class="row"><label class="field">GPUs per training <input id="hf-gpus" inputmode="numeric" value="${esc(h && h.gpus ? h.gpus : "")}" placeholder="config's own"></label>
        <label class="field">Slots <input id="hf-slots" inputmode="numeric" value="${esc(h ? h.slots : 1)}"></label>
        <label class="field">Pull limit, KiB/s <input id="hf-bwlimit" inputmode="numeric" value="${esc(h?.bwlimit_kbps ?? "")}" placeholder="unlimited"></label></div>
      <div class="small faint">Slots: how many trainings run there at once. Pull limit: the bandwidth for bringing checkpoints here.</div>
      <label class="field">Stream cache <input id="hf-cache" value="${esc(h?.stream_cache ?? "")}" autocomplete="off"></label>
      <div class="small faint" id="hf-cache-help">${pathHelp(kind).cache}</div>
      <label class="field">Build env <textarea id="hf-env" rows="2" placeholder="FORCE_CUDA=1">${esc(env)}</textarea></label>
      <div class="small faint">Usually empty. One NAME=value per line, for the build of the extension there.</div></details>
      <div id="hf-msg"></div></form>
    <div class="dlg-foot"><button type="button" id="hf-close">Cancel</button><button class="primary" type="submit" form="hf">${h ? "Save" : "Add"}</button></div>`;
}

/** What only adding a host has: the usual values of a colab host, the choice of an entry and of a key (`setKey`) */
function bindAdd(d, entries, setKey) {
  // The usual values of a colab host, in fields still empty (and the session after the alias until it is typed)
  const COLAB = { "#hf-workdir": "/content/expmgr", "#hf-gpu": "T4", "#hf-gpus": "1", "#hf-idle": "20" };
  let named = false;
  $("#hf-session", d).oninput = () => { named = true; };
  $("#hf-alias", d).oninput = () => { if (!named) $("#hf-session", d).value = $("#hf-alias", d).value.trim(); };
  $("#hf-kind", d).onchange = () => {
    const colab = $("#hf-kind", d).value === "colab";
    for (const [id, value] of Object.entries(COLAB)) {
      const el = $(id, d);
      if (colab && !el.value) el.value = value;
      else if (!colab && el.value === value) el.value = "";
    }
    $("#hf-ssh", d).open = colab;
  };
  // A second click takes the key out again
  d.querySelectorAll("[data-key]").forEach((b) => { b.onclick = () => setKey(b.dataset.key); });
  const pick = $("#hf-entry", d);
  if (pick) pick.onchange = () => {
    const e = entries.find((x) => x.alias === pick.value);
    $("#hf-alias", d).value = e ? e.alias : "";
    $("#hf-kind", d).value = e?.colab_session ? "colab" : "ssh";
    $("#hf-session", d).value = e?.colab_session ?? "";
    named = Boolean(e?.colab_session);
    $("#hf-kind", d).onchange();
  };
}

/** The fields as the API takes them; throws what is wrong with a number */
function hostValues(d, kind) {
  const val = (id) => $(id, d).value.trim();
  const build_env = Object.fromEntries(val("#hf-env").split("\n").map((l) => l.trim()).filter(Boolean).map((l) => [l.split("=")[0], l.split("=").slice(1).join("=")]));
  const opt = (id, label) => (val(id) === "" ? null : count(val(id), label));
  const body = {
    workdir: val("#hf-workdir"), gpus: opt("#hf-gpus", "GPUs per training"), slots: count(val("#hf-slots") || "1", "Slots"), build_env,
    bwlimit_kbps: opt("#hf-bwlimit", "Pull limit"), idle_shutdown_min: opt("#hf-idle", "Idle shutdown"),
    stream_cache: val("#hf-cache") || null,
  };
  if (kind === "colab") {
    body.colab_session = val("#hf-session");
    body.colab_gpu = val("#hf-gpu") || null;
  }
  return body;
}

/* Add (no `h`) or change a host: only the fields that changed are sent. The kind is chosen when it is added */
async function hostDialog(h, after) {
  // The names in the server's ~/.ssh/config that are no host here yet (none if that fails: a name can be typed)
  const [ssh, hosts] = h ? [{}, []] : await Promise.all([api("/ssh-entries"), api("/hosts")]).catch(() => [{}, []]);
  const entries = (ssh.entries || []).filter((e) => !hosts.some((x) => x.alias === e.alias));
  let key = NO_KEY;
  const d = document.createElement("dialog");
  const kind = h ? h.kind || "ssh" : "ssh";
  d.innerHTML = hostForm(h, kind, entries, ssh.colab_keys || []);
  document.body.append(d);
  d.addEventListener("close", () => d.remove());
  $("#hf-close", d).onclick = () => d.close();
  const kindOf = () => (h ? kind : $("#hf-kind", d).value);
  // What depends on the kind and on the names typed so far: hints, the ssh entry, the default cache
  const hints = () => {
    const k = kindOf(), help = pathHelp(k), dir = $("#hf-workdir", d).value.trim().replace(/\/+$/, "");
    $("#hf-colab", d).hidden = $("#hf-colab-help", d).hidden = k !== "colab";
    $("#hf-session", d).required = k === "colab";
    $("#hf-workdir-help", d).innerHTML = help.workdir;
    $("#hf-cache-help", d).innerHTML = help.cache;
    $("#hf-idle-help", d).innerHTML = idleHelp(k);
    $("#hf-cache", d).placeholder = k === "colab" ? `${dir || "/content/expmgr"}/cache` : "the config's own";
    if (h) return;
    $("#hf-ssh-entry pre", d).textContent = sshEntry(k, $("#hf-alias", d).value.trim(), $("#hf-session", d).value.trim(), key);
    $("#hf-ssh-help", d).hidden = k !== "ssh";
    $("#hf-key-help", d).hidden = k !== "colab";
    d.querySelectorAll("[data-key]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.key === key));
    // An alias that has its entry needs none
    $("#hf-ssh", d).hidden = entries.some((e) => e.alias === $("#hf-alias", d).value.trim());
  };
  if (!h) bindAdd(d, entries, (k) => { key = key === k ? NO_KEY : k; hints(); });
  // They bubble up to the form after the fields' own handlers
  $("#hf", d).addEventListener("input", hints);
  $("#hf", d).addEventListener("change", hints);
  hints();
  $("#hf", d).onsubmit = async (ev) => {
    ev.preventDefault();
    try {
      const alias = h ? h.alias : $("#hf-alias", d).value.trim();
      const body = hostValues(d, kindOf());
      if (h) {
        const changed = Object.fromEntries(Object.entries(body).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(h[k] ?? null)));
        await api(`/hosts/${encodeURIComponent(h.alias)}`, { method: "PATCH", json: changed });
      } else {
        await api("/hosts", { method: "POST", json: { alias, kind: kindOf(), ...body } });
      }
      d.close();
      toast(h ? `${h.alias} changed` : `${alias} added; ${kindOf() === "colab" ? "start its runtime, then check it" : "check it to see what it offers"}`);
      after();
    } catch (err) {
      $("#hf-msg", d).innerHTML = `<div class="msg err">${esc(err.message)}</div>`;
      $("#hf-more", d).open = true;
      $("#hf-msg", d).scrollIntoView({ block: "nearest" });
    }
  };
  d.showModal();
}

async function hostAction(act, alias, hosts, after) {
  const h = hosts.find((x) => x.alias === alias);
  try {
    if (act === "edit") return hostDialog(h, after);
    if (act === "start") {
      if (!confirm(`Start a Colab runtime for ${alias}${h.colab_gpu ? ` (${h.colab_gpu})` : ""}? It spends compute units until it is stopped.`)) return;
      toast(`Starting ${alias}…`);
      const r = await api(`/hosts/${encodeURIComponent(alias)}/start`, { method: "POST" });
      toast(`${alias}: runtime ${r.started ? "started" : "already running"}`);
    } else if (act === "stop") {
      if (!confirm(`Stop the Colab runtime of ${alias}? Its disk is gone after it (the stream cache, checkpoints not pulled here).`)) return;
      await api(`/hosts/${encodeURIComponent(alias)}/stop`, { method: "POST" });
      toast(`${alias}: runtime stopped`);
    } else if (act === "check") {
      toast(`Checking ${alias}…`);
      try { await api(`/hosts/${encodeURIComponent(alias)}/check`, { method: "POST" }); toast(`${alias} answers`); }
      catch (err) { showError(`${alias} does not answer`, err.message); }
    } else if (act === "enable" || act === "disable") {
      await api(`/hosts/${encodeURIComponent(alias)}`, { method: "PATCH", json: { enabled: act === "enable" } });
      toast(act === "enable" ? `${alias} takes trainings again` : `${alias} takes no new trainings`);
    } else if (act === "remove") {
      const on = h.colab && h.colab.session_running !== false;
      const ask = !h.colab ? `Remove host ${alias}? Its files on the host stay.`
        : `Remove host ${alias}?${on ? " Its Colab runtime is stopped first: its disk is gone then (the stream cache, checkpoints not pulled here)." : ""}`;
      if (!confirm(ask)) return;
      if (on) toast(`Stopping the runtime of ${alias}…`);
      const r = await api(`/hosts/${encodeURIComponent(alias)}`, { method: "DELETE" });
      toast(r.runtime_stopped ? `${alias}: runtime stopped, host removed` : `${alias} removed`);
    }
  } catch (err) { showError(err.message); }
  after();
}

export async function hostsPage(main) {
  main.innerHTML = `<div class="row section"><h1 class="grow">Hosts</h1>
      <button class="primary" id="add-host" title="Add a machine reached over ssh by its alias">＋ Add host</button></div>
    <div class="small muted section">Trainings placed on a host run there over ssh; each host runs as many at once as it has slots.
      Place an experiment with the picker next to Queue, or <span class="mono">expmgr start --on &lt;alias&gt;</span>.</div>
    <div class="grid2" id="hosts"></div>`;
  const left = leftPage();
  const draw = async () => {
    const hosts = await api("/hosts");
    if (left()) return;
    const root = $("#hosts");
    morph(root, hosts.map(hostCard).join("") || `<div class="empty">No hosts. Add one by its ~/.ssh/config alias.</div>`);
    root.querySelectorAll("[data-host-act]").forEach((b) => (b.onclick = () => hostAction(b.dataset.hostAct, b.dataset.alias, hosts, draw)));
  };
  $("#add-host").onclick = () => hostDialog(null, draw);
  await draw();
  if (left()) return;
  every(10000, () => { if (!document.querySelector("dialog[open]")) draw(); });
}
