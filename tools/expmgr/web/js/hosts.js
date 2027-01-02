/* expmgr web UI: The Hosts page (machines reached over ssh by their ~/.ssh/config alias: add, check, change, remove; the
   machine behind one started and stopped, see hostmachine.js),
   and what other pages show of hosts: the host badge, the unreachable state and the placement picker */
import { $, ago, api, badge, clock, dur, esc, every, leftPage, morph, now, toast } from "./core.js";
import { copyBlock, showError } from "./experiments.js";
import { hasWatchdog, idleHelp, idleStopLine, isEphemeral, kindOfHost, kindOptions, machineBadge, machineButtons, machineLines, machineNotes, pluginHint, pluginOf, pluginValues, showPluginFields, switchMachine } from "./hostmachine.js";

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
  const state = (h) => (!h.enabled ? " (disabled)" : h.unreachable_since ? " (unreachable)" : h.machine?.state === "stopped" ? " (off)" : "");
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
  const machine = machineBadge(h);
  if (machine) return `${off}${machine}`;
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
  if (h.machine) parts.push(idleStopLine(h));
  else if (h.idle_shutdown_min) parts.push(`shuts down after ${esc(h.idle_shutdown_min)} min idle and ${esc(h.idle_poll_hours ?? 2)} h without a poll`);
  return parts.length ? `<dt>Limits</dt><dd>${parts.join(" · ")}</dd>` : "";
}

function hostCard(h) {
  const a = esc(h.alias);
  const env = Object.entries(h.build_env || {}).map(([k, v]) => `${esc(k)}=${esc(v)}`).join(" ");
  return `<div class="card host-card" data-name="${a}">
    <div class="title row"><b class="mono">${a}</b>${hostState(h)}</div>
    ${h.unreachable_since ? `<div class="msg warn small">Not answering since ${clock(h.unreachable_since)} (${dur(now() - h.unreachable_since)}): no new training starts here; running ones are asked again, less and less often. Check it once it is back.</div>` : ""}
    ${machineNotes(h)}
    <dl class="kv">
      ${machineLines(h)}
      <dt>Trainings</dt><dd>${idleLine(h)}${h.queued ? ` · ${h.queued} queued for it` : ""}</dd>
      <dt>GPUs</dt><dd>${gpuLine(h)}</dd>
      <dt>Slots</dt><dd>${esc(h.slots)} <span class="faint small">(trainings at once)</span> · GPUs per training ${h.gpus ? esc(h.gpus) : `<span class="faint">config's own</span>`}</dd>
      <dt>Workdir</dt><dd class="mono small">${esc(h.workdir)}</dd>
      ${env ? `<dt>Build env</dt><dd class="mono small">${env}</dd>` : ""}
      ${limits(h)}
      <dt>Last check</dt><dd>${lastCheck(h)}</dd></dl>
    <div class="row host-actions">
      ${machineButtons(h)}
      <button class="icon" data-host-act="check" data-alias="${a}" title="Probe the host over ssh: GPUs, CUDA, tools, free disk">Check</button>
      <button class="icon" data-host-act="edit" data-alias="${a}" title="Change its workdir, GPUs, slots, build variables, pull limit, idle shutdown, stream cache${h.colab ? ", session and GPU" : h.machine ? ", and the values for its plugin" : ""}">Edit</button>
      <button class="icon" data-host-act="${h.enabled ? "disable" : "enable"}" data-alias="${a}" title="${h.enabled ? "Take no new trainings (the running ones go on)" : "Take new trainings again"}">${h.enabled ? "Disable" : "Enable"}</button>
      <span class="grow"></span>
      <button class="icon danger" data-host-act="remove" data-alias="${a}" title="Remove the host${h.machine ? ", its machine stopped first" : ""} (refused while trainings are queued for it or run there)">Remove</button></div></div>`;
}

/** A whole number of at least 1 from a field, else an error that names the field (Number("abc") would be sent as null) */
function count(text, label) {
  const n = Number(text);
  if (!Number.isInteger(n) || n < 1) throw new Error(`${label} must be a whole number of at least 1, not "${text}"`);
  return n;
}

/** What the workdir and the stream cache are, by the host's kind and whether a stop wipes its disk */
function pathHelp(kind, ephemeral, dir) {
  const cache = ephemeral ? `Leave it empty: the streamed data is kept under the workdir and downloaded again for each ${kind === "colab" ? "new runtime" : "start of the machine"}.`
    : `Leave it empty to use the directory the config names. For a training that streams from <span class="mono">s3://</span> give <span class="mono">${esc(dir || "/nvme/expmgr")}/cache</span>: it keeps every chunk, so each is downloaded once.`;
  return kind === "colab"
    ? { workdir: `Where expmgr keeps the code, environment, runs and cache. <span class="mono">/content</span> is the runtime's own disk: it is empty at every start and gone after a stop.`, cache }
    : { workdir: `A directory for expmgr alone, on the host's largest fast disk: the code, environments, runs and checkpoints go there. An absolute path; the check says how much is free.${ephemeral ? " It is gone after a stop of the machine." : ""}`, cache };
}

/** Stands in the entry until the user names their key */
const NO_KEY = "<SSH_KEY_FILE>";

/** The ~/.ssh/config entry of a host by its kind, with the names typed so far; `<...>` stands for what the user fills in */
function sshEntry(kind, alias, session, key) {
  const a = alias || (kind === "colab" ? "colab1" : "gpu1");
  const plugin = pluginOf(kind);
  if (kind !== "colab") return `Host ${a}
${plugin ? "    # address: from the plugin\n    HostName 192.0.2.1" : "    HostName <ADDRESS>"}
    User <USERNAME_ON_THE_${plugin ? "VM" : "HOST"}>
    IdentityFile ${key}
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new`;
  return `Host ${a}
    User root
    ProxyCommand ~/.local/bin/colab ssh --proxy-mode -s ${session || a} -i ${key}.pub
    IdentityFile ${key}
    IdentitiesOnly yes
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null`;
}

/** What the user still has to put in for the `<...>` of an entry */
function toFillIn(entry) {
  const what = { ADDRESS: "the host's name or IP address", SSH_KEY_FILE: "your key file",
    USERNAME_ON_THE_VM: "your login name on the machine, not your account at its provider", USERNAME_ON_THE_HOST: "your login name there" };
  const open = [...new Set([...entry.matchAll(/<([A-Z_]+)>/g)].map((m) => m[1]))].filter((name) => what[name]);
  return open.length ? `Still to fill in: ${open.map((name) => `<span class="mono">&lt;${name}&gt;</span> (${what[name]})`).join(", ")}.` : "";
}

/** What to do with that entry, and which key it can name: the ones this machine has (Colab takes only some), or a new one */
function sshHelp(kind, keys) {
  const colab = kind === "colab", fit = keys.filter((k) => k.colab || !colab).map((k) => k.path);
  return `Put it into <span class="mono">~/.ssh/config</span> of the machine expmgr runs on, which expmgr does not write.
    <div id="hf-fill"></div>
    <details id="hf-key"><summary>Which key?</summary>
      <div>${colab ? "Colab takes Ed25519 and ECDSA keys, not RSA." : "The one whose public part the host knows (<span class=\"mono\">~/.ssh/authorized_keys</span> there, or your provider's list of keys)."} The <span class="mono">.pub</span> file lies beside the private one. A passphrase works only if your ssh-agent holds the key: expmgr cannot type it.</div>
      ${fit.length ? `<div>You have these; a click puts one into the entry:</div><div class="row">${fit.map((k) => `<button type="button" class="icon mono" data-key="${esc(k)}">${esc(k)}</button>`).join("")}</div>`
        : `<div>No such key was found in <span class="mono">~/.ssh</span>.</div>`}
      <div>To make a new one: <span class="mono">ssh-keygen -t ed25519 -f ~/.ssh/${colab ? "colab" : "gpu"}</span> (<a href="https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent" target="_blank" rel="noopener">a guide by GitHub</a>; skip its steps for GitHub itself).</div></details>`;
}

/** The dialog's HTML: to add a host (no `h`; `entries` of ~/.ssh/config to choose from) or to change one */
function hostForm(h, kind, entries, plugins) {
  const env = h ? Object.entries(h.build_env || {}).map(([k, v]) => `${k}=${v}`).join("\n") : "";
  return `<div class="dlg-head"><b>${h ? `Host ${esc(h.alias)}${kind === "ssh" ? "" : ` (${esc(pluginOf(kind) || kind)})`}` : "Add a host"}</b></div>
    <form class="dlg-body" id="hf" autocapitalize="off" spellcheck="false">
      ${h || !entries.length ? "" : `<label class="field">From ~/.ssh/config <select id="hf-entry"><option value="">choose, or type a new one below</option>
        ${entries.map((e) => `<option value="${esc(e.alias)}">${esc(e.alias)}${e.colab_session ? ` (Colab session ${esc(e.colab_session)})` : ""}</option>`).join("")}</select></label>`}
      ${h ? "" : `<div class="row"><label class="field">Kind <select id="hf-kind">${kindOptions(plugins, kind, "ssh: a machine you reach over ssh", true)}</select></label>
        <label class="field">Alias <input id="hf-alias" placeholder="gpu1" autocomplete="off" autocapitalize="off" autocorrect="off" required></label></div>
        <div class="small faint">The name of this host's entry in <span class="mono">~/.ssh/config</span> of the machine expmgr runs on.</div>
        <div class="small faint">${pluginHint(plugins)}</div>`}
      ${h && kind === "ssh" && plugins.length ? `<label class="field">Machine <select id="hf-kind">${kindOptions(plugins, kind, "you switch it on and off yourself", false)}</select></label>
        <div class="small faint">Whether a plugin starts and stops the machine behind this host.</div>` : ""}
      <div id="hf-plugin"></div>
      <div class="row" id="hf-colab"${kind === "colab" ? "" : " hidden"}><label class="field">Colab session <input id="hf-session" value="${esc(h?.colab_session ?? "")}" autocomplete="off" autocapitalize="off" autocorrect="off"></label>
        <label class="field">GPU <input id="hf-gpu" value="${esc(h?.colab_gpu ?? "")}" placeholder="none (CPU only)" list="hf-gpus-known" autocomplete="off"></label>
        <datalist id="hf-gpus-known"><option value="T4"><option value="L4"><option value="A100"></datalist></div>
      <div class="small faint" id="hf-colab-help"${kind === "colab" ? "" : " hidden"}>The session is a name of your choice for the runtime; the ssh entry names the same one. GPU: T4, L4 or A100, as your Colab plan allows.</div>
      <details id="hf-ssh"${h ? " hidden" : ""}><summary class="small">The ssh entry it needs</summary><div id="hf-ssh-entry">${copyBlock("", "log")}</div>
        <div class="small faint" id="hf-ssh-help"></div></details>
      <label class="field">Workdir <input id="hf-workdir" value="${esc(h ? h.workdir : "")}" placeholder="/nvme/expmgr" required></label>
      <div class="small faint" id="hf-workdir-help"></div>
      <div class="row"><label class="field">Idle shutdown, min <input id="hf-idle" inputmode="numeric" value="${esc(h?.idle_shutdown_min ?? "")}" placeholder="off"></label>
        <label class="field" id="hf-poll">Hours without a poll <input id="hf-poll-hours" inputmode="decimal" value="${esc(h?.idle_poll_hours ?? "")}" placeholder="2"></label></div>
      <div class="small faint" id="hf-idle-help"></div>
      <details id="hf-more"${h ? " open" : ""}><summary class="small">More settings (the defaults are fine to start)</summary>
      <div class="row"><label class="field">GPUs per training <input id="hf-gpus" inputmode="numeric" value="${esc(h && h.gpus ? h.gpus : "")}" placeholder="config's own"></label>
        <label class="field">Slots <input id="hf-slots" inputmode="numeric" value="${esc(h ? h.slots : 1)}"></label>
        <label class="field">Pull limit, KiB/s <input id="hf-bwlimit" inputmode="numeric" value="${esc(h?.bwlimit_kbps ?? "")}" placeholder="unlimited"></label></div>
      <div class="small faint">GPUs per training: how many each training gets; empty leaves it to its config. Slots: how many trainings run there at once. Pull limit: the bandwidth for bringing checkpoints here.</div>
      <label class="field">Stream cache <input id="hf-cache" value="${esc(h?.stream_cache ?? "")}" autocomplete="off"></label>
      <div class="small faint" id="hf-cache-help"></div>
      <label class="field">Build env <textarea id="hf-env" rows="2" placeholder="FORCE_CUDA=1">${esc(env)}</textarea></label>
      <div class="small faint">Usually empty. One NAME=value per line, for the build of the extension there.</div></details>
      <div id="hf-msg"></div></form>
    <div class="dlg-foot"><button type="button" id="hf-close">Cancel</button><button class="primary" type="submit" form="hf">${h ? "Save" : "Add"}</button></div>`;
}

/** What only adding a host has: the usual values of a colab host, the choice of an entry */
function bindAdd(d, entries) {
  // The usual values of a colab host (a plugin's: only the idle stop, since it may be billed), in fields still empty
  // (and the session after the alias until it is typed)
  const COLAB = { "#hf-workdir": "/content/expmgr", "#hf-gpu": "T4", "#hf-gpus": "1", "#hf-idle": "20" };
  const PLUGIN = { "#hf-idle": "20" };
  let named = false;
  $("#hf-session", d).oninput = () => { named = true; };
  $("#hf-alias", d).oninput = () => { if (!named) $("#hf-session", d).value = $("#hf-alias", d).value.trim(); };
  $("#hf-kind", d).onchange = () => {
    const kind = $("#hf-kind", d).value, colab = kind === "colab";
    const usual = colab ? COLAB : pluginOf(kind) ? PLUGIN : {};
    for (const [id, value] of Object.entries(COLAB)) {
      const el = $(id, d);
      if (usual[id] && !el.value) el.value = usual[id];
      else if (!usual[id] && el.value === value) el.value = "";
    }
    $("#hf-ssh", d).open = colab;
  };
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

/** The fields as the API takes them (`h`: the host they change); throws what is wrong with a number */
function hostValues(d, kind, h) {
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
  if (!$("#hf-poll", d).hidden) {
    const hours = val("#hf-poll-hours") === "" ? null : Number(val("#hf-poll-hours"));
    if (hours !== null && !(Number.isFinite(hours) && hours > 0)) throw new Error(`The hours without a poll must be a number above 0, not "${val("#hf-poll-hours")}"`);
    body.idle_poll_hours = hours;
  }
  if (pluginOf(kind)) {
    body.provider = pluginOf(kind);
    body.provider_fields = pluginValues(d, h);
  }
  return body;
}

/* Add (no `h`) or change a host: only the fields that changed are sent. The kind is chosen when it is added */
async function hostDialog(h, after) {
  // The names in the server's ~/.ssh/config that are no host here yet (none if that fails: a name can be typed)
  const [[ssh, hosts], plugins] = await Promise.all([
    h ? [{}, []] : Promise.all([api("/ssh-entries"), api("/hosts")]).catch(() => [{}, []]),
    api("/plugins").catch(() => []),
  ]);
  const entries = (ssh.entries || []).filter((e) => !hosts.some((x) => x.alias === e.alias));
  let key = NO_KEY;
  const d = document.createElement("dialog");
  const kind = kindOfHost(h);
  d.innerHTML = hostForm(h, kind, entries, plugins);
  document.body.append(d);
  d.addEventListener("close", () => d.remove());
  $("#hf-close", d).onclick = () => d.close();
  const kindOf = () => $("#hf-kind", d)?.value ?? kind;
  let helped = null;
  // What depends on the kind and on the names typed so far: hints, the ssh entry, the default cache
  const hints = () => {
    const k = kindOf(), dir = $("#hf-workdir", d).value.trim().replace(/\/+$/, "");
    const plugin = plugins.find((p) => p.name === pluginOf(k) && !p.error);
    const ephemeral = isEphemeral(k, plugin), help = pathHelp(k, ephemeral, dir);
    showPluginFields(d, plugin, h?.provider_fields || {});
    $("#hf-colab", d).hidden = $("#hf-colab-help", d).hidden = k !== "colab";
    $("#hf-session", d).required = k === "colab";
    $("#hf-workdir-help", d).innerHTML = help.workdir;
    $("#hf-cache-help", d).innerHTML = help.cache;
    $("#hf-idle-help", d).innerHTML = idleHelp(k, plugin);
    $("#hf-poll", d).hidden = !hasWatchdog(k, plugin);
    $("#hf-cache", d).placeholder = ephemeral ? `${dir || (k === "colab" ? "/content/expmgr" : "/nvme/expmgr")}/cache` : "the config's own";
    if (h) return;
    const entry = $("#hf-ssh-entry pre", d);
    entry.textContent = sshEntry(k, $("#hf-alias", d).value.trim(), $("#hf-session", d).value.trim(), key);
    // Only when the kind changed, so that the keys stay open
    if (helped !== k) $("#hf-ssh-help", d).innerHTML = sshHelp(k, ssh.keys || []);
    helped = k;
    $("#hf-fill", d).innerHTML = toFillIn(entry.textContent);
    d.querySelectorAll("[data-key]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.key === key));
    // An alias that has its entry needs none
    $("#hf-ssh", d).hidden = entries.some((e) => e.alias === $("#hf-alias", d).value.trim());
  };
  if (!h) bindAdd(d, entries);
  // A second click takes the key out again
  $("#hf-ssh-help", d).onclick = (ev) => {
    const k = ev.target.closest("[data-key]")?.dataset.key;
    if (k) { key = key === k ? NO_KEY : k; hints(); }
  };
  // They bubble up to the form after the fields' own handlers
  $("#hf", d).addEventListener("input", hints);
  $("#hf", d).addEventListener("change", hints);
  hints();
  $("#hf", d).onsubmit = async (ev) => {
    ev.preventDefault();
    try {
      const alias = h ? h.alias : $("#hf-alias", d).value.trim();
      const body = hostValues(d, kindOf(), h);
      if (h) {
        const changed = Object.fromEntries(Object.entries(body).filter(([k, v]) => (k === "provider_fields" ? Object.keys(v).length : JSON.stringify(v) !== JSON.stringify(h[k] ?? null))));
        await api(`/hosts/${encodeURIComponent(h.alias)}`, { method: "PATCH", json: changed });
      } else {
        await api("/hosts", { method: "POST", json: { alias, kind: kindOf() === "colab" ? "colab" : "ssh", ...body } });
      }
      d.close();
      toast(h ? `${h.alias} changed` : `${alias} added; ${kindOf() === "colab" ? "start its runtime, then check it" : pluginOf(kindOf()) ? "start its machine, then check it" : "check it to see what it offers"}`);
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
    if (act === "start" || act === "stop") {
      await switchMachine(act, h, after);
    } else if (act === "check") {
      toast(`Checking ${alias}…`);
      try { await api(`/hosts/${encodeURIComponent(alias)}/check`, { method: "POST" }); toast(`${alias} answers`); }
      catch (err) { showError(`${alias} does not answer`, err.message); }
    } else if (act === "enable" || act === "disable") {
      await api(`/hosts/${encodeURIComponent(alias)}`, { method: "PATCH", json: { enabled: act === "enable" } });
      toast(act === "enable" ? `${alias} takes trainings again` : `${alias} takes no new trainings`);
    } else if (act === "remove") {
      const on = h.machine && h.machine.state !== "stopped", what = h.colab ? "Colab runtime" : "machine";
      const disk = h.machine?.disk === "ephemeral" ? ": its disk is gone then (the stream cache, checkpoints not pulled here)" : "";
      const ask = `Remove host ${alias}?${on ? ` Its ${what} is stopped first${disk}.` : ""}${disk ? "" : " Its files on the host stay."}`;
      if (!confirm(ask)) return;
      if (on) toast(`Stopping the ${what} of ${alias}…`);
      const r = await api(`/hosts/${encodeURIComponent(alias)}`, { method: "DELETE" });
      toast(r.runtime_stopped ? `${alias}: ${what} stopped, host removed` : `${alias} removed`);
    }
  } catch (err) { showError(err.message); }
  after();
}

export async function hostsPage(main) {
  main.innerHTML = `<div class="row section"><h1 class="grow">Hosts</h1>
      <button class="primary" id="add-host" title="Add a machine reached over ssh by its alias, a Colab runtime or a cloud VM">＋ Add host</button></div>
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
