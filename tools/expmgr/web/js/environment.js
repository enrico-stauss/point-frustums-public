/* expmgr web UI: The environments runs trained in: what one was, and what differs between runs */
import { api, clock, enc, ep, esc } from "./core.js";

const SHOWN = 5;

const changeText = (c) => (c.from === null ? `${esc(c.name)} ${esc(c.to)} <span class="faint">added</span>`
  : c.to === null ? `${esc(c.name)} ${esc(c.from)} <span class="faint">removed</span>`
  : `${esc(c.name)} ${esc(c.from)} → ${esc(c.to)}`);
/* The server's changes (the most telling first): the first few, the others behind a count (a Mac and a CUDA machine
   differ in dozens of packages) */
function changesHtml(changes) {
  const list = (cs) => cs.map(changeText).join(" · ");
  if (changes.length <= SHOWN) return `<div>${list(changes)}</div>`;
  return `<details><summary>${list(changes.slice(0, SHOWN))} <b>and ${changes.length - SHOWN} more</b></summary>${list(changes.slice(SHOWN))}</details>`;
}

const link = (name) => `<a href="#/exp/${ep(name)}">${esc(name)}</a>`;

/* A run's environment on its page: `env` the server's view of it (null: not recorded), `resumes` the changes between
   the launches of the run, from the store of the training: a record of another form is left out */
export function environmentBlock(env, resumes) {
  if (!env) return `<div class="faint small">Not recorded.</div>`;
  const key = Object.entries(env.key_packages).map(([name, version]) => `<dt>${esc(name)}</dt><dd>${version === null ? "not installed" : esc(version)}</dd>`);
  const baseline = !env.changes ? `<span class="faint">not recorded there</span>` : env.changes.length ? changesHtml(env.changes) : "the same";
  const changed = (Array.isArray(resumes) ? resumes : []).filter((r) => typeof r?.time === "number" && Array.isArray(r.changes));
  return `<dl class="kv">
    <dt>Python</dt><dd>${esc(env.python)} <span class="faint">on ${esc(env.platform)}</span></dd>
    ${key.join("")}
    <dt>Packages</dt><dd>${esc(env.packages)} installed</dd>
    <dt>uv.lock</dt><dd>${env.lock_sha256 ? `<span class="mono" title="${esc(env.lock_sha256)}">${esc(env.lock_sha256.slice(0, 10))}</span>` : "none"}</dd>
    ${env.against ? `<dt>Against baseline</dt><dd>${link(env.against)} ${baseline}</dd>` : ""}
    ${changed.map((r) => `<dt>Changed on resume</dt><dd><span class="faint">${clock(r.time)}</span> ${changesHtml(r.changes)}</dd>`).join("")}
  </dl>`;
}

/* The Compare page's notice: the runs whose environment differs from the first recorded one's, and those without a
   record; empty if there is nothing to tell */
export async function environmentNotice(names) {
  if (!names.length) return "";
  let runs;
  try {
    runs = Object.entries(await api(`/environments?names=${names.map(enc).join(",")}`));
  } catch (err) { return `<div class="msg err">The environments could not be compared: ${esc(err.message)}</div>`; }
  const differ = runs.filter(([, env]) => env?.changes?.length);
  const missing = runs.filter(([, env]) => !env).map(([name]) => link(name));
  return (differ.length ? `<div class="msg warn">The environment differs from ${link(differ[0][1].against)}:${differ.map(([name, env]) => `<div><b>${link(name)}</b> ${changesHtml(env.changes)}</div>`).join("")}</div>` : "")
    + (missing.length ? `<div class="small faint section">Environment not recorded: ${missing.join(", ")}</div>` : "");
}
