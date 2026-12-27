/* expmgr web UI: The Point clouds and Images tabs */
import { $, api, codeChoice, codeText, dataLine, enc, ep, esc, every, leftPage, num, onCleanup, shortOf, toast, waitJob } from "./core.js";
import { panel } from "./data.js";
import { showError } from "./experiments.js";
import { route } from "./main.js";
import { bindCompareControls, compareControlsHtml, comparedWith, frameCache, loadView, setView } from "./metrics.js";

export async function loadFrame(name, id) {
  const key = name + "/" + id;
  if (frameCache.has(key)) { const v = frameCache.get(key); frameCache.delete(key); frameCache.set(key, v); return v; }
  const [res, boxes] = await Promise.all([
    api(`/experiments/${ep(name)}/pointclouds/${id}/points`, { raw: true }),
    api(`/experiments/${ep(name)}/pointclouds/${id}/boxes`),
  ]);
  const frame = { points: await res.arrayBuffer(), boxes: boxes.boxes || {}, meta: boxes.meta || {}, n: boxes.n_points };
  frameCache.set(key, frame);
  while (frameCache.size > 8) frameCache.delete(frameCache.keys().next().value);
  return frame;
}

export async function pointcloudsTab(el, e) {
  const left = leftPage();
  const list = await api(`/experiments/${ep(e.name)}/pointclouds`);
  if (left()) return;
  const byTag = new Map();
  for (const f of list) { if (!byTag.has(f.tag)) byTag.set(f.tag, []); byTag.get(f.tag).push(f); }
  const tags = [...byTag.keys()].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const [ckpts, info, vs, kinds] = await Promise.all([
    api(`/experiments/${ep(e.name)}/checkpoints`).catch(() => []),
    api(`/experiments/${ep(e.name)}/render-info`).catch((err) => ({ error: err.message })),
    loadView(e.name),
    api("/job-kinds").catch(() => []),
  ]);
  if (left()) return;
  // The display settings (view settings "pc"; the viewer's defaults for what is missing or invalid)
  const PC = { mode: 1, channel: 0, size: 2, gt: true, det: true, velocity: true, minScore: 0.3 };
  const pcSaved = vs.pc && typeof vs.pc === "object" ? vs.pc : {};
  const pc = Object.fromEntries(Object.entries(PC).map(([k, d]) => [k, typeof pcSaved[k] === typeof d ? pcSaved[k] : d]));
  const keepPc = (changes) => setView(e.name, { pc: { ...pcSaved, ...Object.assign(pc, changes) } });
  ckpts.sort((a, b) => (b.modified || 0) - (a.modified || 0)); // newest first
  // A render runs the project's job that produces frames (expmgr.toml: produces = "frames/v1")
  const canRender = ckpts.length > 0 && kinds.some((k) => k.produces === "frames/v1");
  const code = codeChoice(info, "frames/v1");
  el.innerHTML = `
    <div class="viewer-wrap">
      <div class="viewer" id="viewer"><div class="overlay" id="ov"></div>
        <div class="hud"><button title="Perspective view (drag to orbit)" class="icon" id="v-3d">3D</button><button title="Bird's-eye view from above" class="icon" id="v-bev">BEV</button></div>
        ${list.length ? "" : `<div class="loading">No point clouds logged yet. Validation samples are logged at every validation, training frames every n steps (Overview → logging options); or render one from a checkpoint.</div>`}</div>
      <div class="side">
        <div class="card"><h3>Frame</h3>
          <select id="pc-tag" style="width:100%">${tags.map((t) => `<option>${esc(t)}</option>`).join("")}</select>
          <div style="margin-top:8px"><input type="range" id="pc-step" min="0" max="0" value="0"></div>
          <div class="small muted num" id="pc-step-label"></div>
          <div class="small faint" id="pc-info" style="margin-top:6px"></div>
          ${list.length ? `<div class="row" style="margin-top:8px"><button class="icon" id="pc-del" title="Delete this frame">Delete frame</button><button class="icon" id="pc-del-tag" title="Delete every frame of this tag">Delete all of this tag</button></div>` : ""}</div>
        <div class="card"><h3>Display</h3>
          <label class="field">Color by <select id="pc-mode"></select></label>
          <label class="field" style="margin-top:6px">Point size <input type="range" id="pc-size" min="1" max="6" step="0.5" value="${pc.size}"></label>
          <div class="row" style="margin-top:6px"><label class="check"><input type="checkbox" id="pc-gt" ${pc.gt ? "checked" : ""}><span class="swatch" style="background:#2fd65a"></span>Targets</label>
            <label class="check"><input type="checkbox" id="pc-det" ${pc.det ? "checked" : ""}><span class="swatch" style="background:#ff8a3d"></span>Detections</label>
            <label class="check" title="An arrow per box from its centre to where it is in 1 s (from 0.2 m/s; frames logged before the velocities were stored have none)"><input type="checkbox" id="pc-vel" ${pc.velocity ? "checked" : ""}>Velocity</label></div>
          <label class="field" style="margin-top:6px">Min. score <span class="num" id="pc-score-v">${pc.minScore.toFixed(2)}</span><input type="range" id="pc-score" min="0" max="1" step="0.05" value="${pc.minScore}"></label>
          <div id="pc-classes" class="row small" style="margin-top:6px"></div>
          <div class="small faint" id="pc-counts" style="margin-top:6px"></div></div>
        ${canRender ? `<div class="card"><h3>Render from checkpoint</h3>
          <label class="field">Checkpoint <select id="r-ckpt">${ckpts.map((c) => `<option value="${esc(c.path)}">${esc(c.path)}</option>`).join("")}</select></label>
          <label class="field" style="margin-top:6px" title="The worktree this render runs with; the experiment keeps its own code">Code <select id="r-code">${code.options}</select></label>
          ${code.why ? `<div class="small err-ink" id="r-why" style="margin-top:4px">${esc(code.why)}</div>` : ""}
          <div class="row" style="margin-top:6px"><label class="field grow">Samples <input id="r-idx" value="" placeholder="empty: a random sample" autocapitalize="off" autocomplete="off" spellcheck="false" title="Dataset indices, the dataset's sample tokens or 'random', separated by spaces (empty: one random sample)"></label>
            <label class="field">Split <select id="r-split"><option>val</option><option>train</option></select></label></div>
          <div class="small faint" style="margin-top:4px">Indices, sample tokens or <span class="mono">random</span>, separated by spaces</div>
          <div class="small faint" id="r-data" style="margin-top:4px"></div>
          <div class="row" style="margin-top:8px"><button title="Run the checkpoint on these samples (CPU) and add the frames here" id="r-go">Render (CPU)</button><span class="small faint" id="r-msg"></span></div></div>` : ""}
      </div></div>
    <div id="pc-cams" hidden></div>`;
  if (!list.length && !canRender) return;
  let viewer;
  try { viewer = new PointViewer($("#viewer")); } catch (err) { $("#viewer").innerHTML = `<div class="loading">${esc(err.message)}</div>`; return; }
  onCleanup(() => viewer.destroy());
  viewer.update({ ...pc });
  // The camera images of the frame (if its sample's images are on disk) follow the viewer's box settings
  const cams = new CameraViews($("#pc-cams"));
  onCleanup(() => cams.destroy());
  const viewerUpdate = viewer.update.bind(viewer);
  viewer.update = (settings) => { viewerUpdate(settings); cams.update({ ...viewer.settings }); };
  $("#v-3d").onclick = () => viewer.setView("3d");
  $("#v-bev").onclick = () => viewer.setView("bev");
  const ov = $("#ov");
  /* The colour modes: one per stored channel of the frame (mode 1 with the channel's index), height, range, gray */
  const colorOptions = (meta) => {
    const names = PointColors.layout(meta).channels;
    const options = [...names.map((c, k) => [`1:${k}`, c.charAt(0).toUpperCase() + c.slice(1)]), ["0", "Height"], ["2", "Range"], ["3", "Gray"]];
    const s = viewer.settings, current = s.mode === 1 ? `1:${Math.min(s.channel, Math.max(0, names.length - 1))}` : String(s.mode);
    $("#pc-mode").innerHTML = options.map(([v, l]) => `<option value="${v}" ${v === current ? "selected" : ""}>${esc(l)}</option>`).join("");
  };
  colorOptions({});
  let classesShown = null, frame = null;
  const counts = () => { const c = viewer.counts(); $("#pc-counts").textContent = `${c.gt} targets · ${c.det} detections shown`; };
  const show = async () => {
    const tag = $("#pc-tag").value;
    const frames = byTag.get(tag) || [];
    if (!frames.length) return;
    const slider = $("#pc-step");
    slider.max = frames.length - 1;
    const f = frames[Math.min(+slider.value, frames.length - 1)];
    $("#pc-step-label").textContent = `step ${f.step}${f.epoch !== null ? " · epoch " + (f.epoch + 1) : ""} · ${frames.indexOf(f) + 1}/${frames.length}`;
    ov.textContent = "loading…";
    frame = await loadFrame(e.name, f.id);
    if (left()) return;
    viewer.setFrame(frame);
    cams.set({ cameras: frame.meta.cameras || [], boxes: frame.boxes, points: frame.points, meta: frame.meta }, { ...viewer.settings });
    colorOptions(frame.meta);
    const classes = frame.meta.classes || [];
    if (!classesShown) classesShown = new Set(classes.map((_, i) => i));
    $("#pc-classes").innerHTML = classes.map((c, i) => `<label class="check"><input type="checkbox" data-c="${i}" ${classesShown.has(i) ? "checked" : ""}>${esc(c)}</label>`).join("");
    $("#pc-classes").querySelectorAll("input").forEach((cb) => (cb.onchange = () => {
      cb.checked ? classesShown.add(+cb.dataset.c) : classesShown.delete(+cb.dataset.c);
      viewer.update({ classes: classesShown }); counts();
    }));
    viewer.update({ classes: classes.length ? classesShown : null });
    ov.textContent = `${f.n_points.toLocaleString()} points · ${(f.bytes / 1024).toFixed(0)} kB · ${f.source}`;
    const region = frame.meta.region ? ` · annotated: ${frame.meta.region.kind === "azimuth_range" ? `azimuth ${esc(String(frame.meta.region.min_deg))}° to ${esc(String(frame.meta.region.max_deg))}°` : esc(frame.meta.region.kind)} (outside dimmed, not evaluated)` : "";
    $("#pc-info").innerHTML = `${frame.meta.dataset ? esc(frame.meta.dataset) + " · " : ""}${frame.meta.scene ? esc(frame.meta.scene) + " · " : ""}<span class="mono">${esc((f.sample || "").slice(0, 16))}</span>${frame.meta.n_points_raw ? ` · ${frame.meta.n_points_raw.toLocaleString()} points before subsampling` : ""}${f.source.startsWith("checkpoint:") ? ` · <span title="${esc(frame.meta.code?.worktree)}">${esc(codeText(frame.meta.code))}</span>` : ""}${region}`;
    counts();
  };
  $("#pc-tag").onchange = () => { const n = (byTag.get($("#pc-tag").value) || []).length; $("#pc-step").value = n - 1; show(); };
  $("#pc-step").oninput = show;
  $("#pc-mode").onchange = (ev) => {
    const [mode, channel] = ev.target.value.split(":").map(Number), changes = { mode, channel: channel || 0 };
    viewer.update(changes); keepPc(changes);
  };
  const current = () => { const frames = byTag.get($("#pc-tag").value) || []; return frames[Math.min(+$("#pc-step").value, frames.length - 1)]; };
  if ($("#pc-del")) $("#pc-del").onclick = async () => {
    const f = current();
    if (!f || !confirm(`Delete the frame ${f.tag} (step ${f.step})?`)) return;
    try { await api(`/experiments/${ep(e.name)}/pointclouds/${f.id}`, { method: "DELETE" }); toast("Frame deleted"); route(); } catch (err) { showError(err.message); }
  };
  if ($("#pc-del-tag")) $("#pc-del-tag").onclick = async () => {
    const tag = $("#pc-tag").value, n = (byTag.get(tag) || []).length;
    if (!confirm(`Delete all ${n} frames of ${tag}?`)) return;
    try { await api(`/experiments/${ep(e.name)}/pointclouds?tag=${enc(tag)}`, { method: "DELETE" }); toast(`${n} frames deleted`); route(); } catch (err) { showError(err.message); }
  };
  $("#pc-size").oninput = (ev) => { viewer.update({ size: +ev.target.value }); keepPc({ size: +ev.target.value }); };
  $("#pc-gt").onchange = (ev) => { viewer.update({ gt: ev.target.checked }); keepPc({ gt: ev.target.checked }); counts(); };
  $("#pc-det").onchange = (ev) => { viewer.update({ det: ev.target.checked }); keepPc({ det: ev.target.checked }); counts(); };
  $("#pc-vel").onchange = (ev) => { viewer.update({ velocity: ev.target.checked }); keepPc({ velocity: ev.target.checked }); };
  $("#pc-score").oninput = (ev) => { $("#pc-score-v").textContent = (+ev.target.value).toFixed(2); viewer.update({ minScore: +ev.target.value }); keepPc({ minScore: +ev.target.value }); counts(); };
  const go = $("#r-go");
  if (go) {
    const data = () => { $("#r-data").innerHTML = dataLine(info, $("#r-split").value); };
    $("#r-split").onchange = data;
    data();
  }
  if (go && code.must) {
    const choice = $("#r-code");
    choice.onchange = () => { go.disabled = !choice.value; };
    choice.onchange();
  }
  if (go) go.onclick = async () => {
    go.disabled = true;
    $("#r-msg").textContent = "rendering on the CPU…";
    try {
      const body = { ckpt: $("#r-ckpt").value, indices: $("#r-idx").value, split: $("#r-split").value, code: $("#r-code").value };
      const r = await api(`/experiments/${ep(e.name)}/render`, { method: "POST", json: body });
      const job = await waitJob(r.job);
      if (job.status === "done") { toast("Rendered"); route(); } else showError("Rendering failed", job.log);
    } catch (err) { showError(err.message); }
    go.disabled = false;
    $("#r-msg").textContent = "";
  };
  if (tags.length) {
    $("#pc-step").max = byTag.get(tags[0]).length - 1;
    $("#pc-step").value = byTag.get(tags[0]).length - 1;
    await show();
  }
}

// Images
/* Images: all images stacked in training order (step, then sample), one shown at a time and selected with a
   slider, like the old dashboard's gallery. The runs compared with the experiment (shared with the Metrics tab) are
   shown beside it: the slider drives this experiment, each other run shows its image of the same sample at the same
   or the closest training progress (by epoch if all shown runs know their steps per epoch, else by step). Without an
   image of that sample it takes the closest in progress of the same image kind and says "other sample" in the
   caption. An image is loaded before it replaces the current one. */
export async function imagesTab(el, e) {
  const left = leftPage();
  const sortImages = (l) => l.sort((a, b) => a.step - b.step || a.tag.localeCompare(b.tag) || a.id - b.id);
  const load = async (name) => sortImages(await api(`/experiments/${ep(name)}/images`));
  const kindOf = (i) => i.tag.split(":")[0];
  const sampleOf = (i) => (i.tag.includes(":") ? i.tag.split(":").slice(1).join(":").trim() : i.tag);
  let list = await load(e.name);
  if (left()) return;
  if (!list.length) { el.innerHTML = `<div class="empty">No images.</div>`; return; }
  const [allList, groups] = await Promise.all([api("/experiments"), api("/groups"), loadView(e.name)]);
  if (left()) return;
  const all = allList.filter((x) => x.name !== e.name && x.metrics_db);
  const baseline = (groups.find((g) => g.name === e.group) || {}).baseline;
  const selected = comparedWith(e.name).filter((n) => all.some((x) => x.name === n));
  el.innerHTML = `<div class="gallery">
    <div class="row section gallery-controls">
      <select id="img-tag" aria-label="Kind"></select>
      <button id="img-prev" aria-label="Previous image">‹</button>
      <input type="range" id="img-slider" min="0" value="0" aria-label="Training progress">
      <button id="img-next" aria-label="Next image">›</button>
    </div>
    <div class="row section"><span class="grow"></span>${compareControlsHtml(all, baseline !== e.name ? baseline : null, selected, e.group)}</div>
    <div class="gal-panels" id="gal-panels"></div></div>`;
  const sel = $("#img-tag"), slider = $("#img-slider");
  const panels = [{ name: e.name, list, spe: e.progress?.steps_per_epoch }];
  let shown = [], pos = 0;
  const panelHtml = (p, k) => `<div class="gal-panel"><div class="gal-head"><b>${esc(shortOf(p.name))}</b>${k ? ` <span class="faint small">${esc(p.group || "")}</span>` : ""}</div>
    <div class="small muted gal-cap" id="gal-cap${k}"></div><a id="gal-link${k}" target="_blank" rel="noopener"><img id="gal-img${k}" alt=""></a></div>`;
  const layout = () => {
    $("#gal-panels").innerHTML = panels.map(panelHtml).join("");
    $("#gal-panels").classList.toggle("two", panels.length === 2);
    $("#gal-panels").classList.toggle("many", panels.length > 2);
  };
  const fill = () => {
    const kinds = [...new Set(list.map(kindOf))].sort();
    const cur = sel.value;
    sel.innerHTML = (kinds.length > 1 ? `<option value="">All (${list.length})</option>` : "") +
      kinds.map((x) => `<option value="${esc(x)}">${esc(x)} (${list.filter((i) => kindOf(i) === x).length})</option>`).join("");
    if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  };
  const ofKind = (l) => l.filter((i) => !sel.value || kindOf(i) === sel.value);
  // Training progress of an image: epochs if every shown run knows its steps per epoch, else steps
  const byEpoch = () => panels.every((p) => p.spe);
  const progressOf = (p, i) => (byEpoch() ? i.step / p.spe : i.step);
  const fmt = (p, i) => `step ${i.step.toLocaleString()}` + (p.spe ? ` · epoch ${(i.step / p.spe).toFixed(2)}` : "");
  const put = (k, src, alt) => {
    const img = $(`#gal-img${k}`);
    if (!img) return;
    img.dataset.want = src;
    const pre = new Image();
    pre.onload = () => { if (img.dataset.want === src) { img.src = src; img.alt = alt; $(`#gal-link${k}`).href = src; } };
    pre.src = src;
  };
  const srcOf = (p, i) => `/api/experiments/${ep(p.name)}/images/${i.id}`;
  const show = (k) => {
    if (!shown.length) return;
    pos = Math.max(0, Math.min(shown.length - 1, k));
    slider.value = pos;
    const lead = panels[0], it = shown[pos];
    $("#gal-cap0").textContent = `${pos + 1} / ${shown.length} · ${fmt(lead, it)} · ${sampleOf(it)}`;
    put(0, srcOf(lead, it), it.tag);
    [pos - 1, pos + 1].filter((x) => x >= 0 && x < shown.length).forEach((x) => { new Image().src = srcOf(lead, shown[x]); });
    panels.slice(1).forEach((p, n) => {
      const k2 = n + 1, l = ofKind(p.list);
      if (!l.length) { $(`#gal-cap${k2}`).textContent = "No images of this kind."; $(`#gal-img${k2}`).removeAttribute("src"); return; }
      const target = progressOf(lead, it);
      // 1:1 comparison: the same sample at the same or the closest step; without one, the same image kind, else any
      const same = l.filter((i) => sampleOf(i) === sampleOf(it));
      const sameKind = l.filter((i) => kindOf(i) === kindOf(it));
      const pool = same.length ? same : sameKind.length ? sameKind : l;
      const best = pool.reduce((b, i) => (Math.abs(progressOf(p, i) - target) < Math.abs(progressOf(p, b) - target) ? i : b), pool[0]);
      const unit = byEpoch() ? "epochs" : "steps";
      const off = progressOf(p, best) - target;
      $(`#gal-cap${k2}`).textContent = `${same.length ? "" : "other sample · "}${pool.indexOf(best) + 1} / ${pool.length} ${same.length ? "of this sample" : sameKind.length ? "of this kind" : "images"} · ${fmt(p, best)} · ${sampleOf(best)} · ` +
        (Math.abs(off) < 1e-9 ? "same progress" : `${off > 0 ? "+" : "−"}${byEpoch() ? Math.abs(off).toFixed(2) : Math.round(Math.abs(off)).toLocaleString()} ${unit}`);
      put(k2, srcOf(p, best), best.tag);
    });
  };
  const select = (keepPosition) => {
    const atEnd = !shown.length || pos === shown.length - 1;
    const current = shown[pos]?.id;
    shown = ofKind(list);
    slider.max = Math.max(0, shown.length - 1);
    slider.disabled = shown.length < 2;
    const k = keepPosition && !atEnd ? shown.findIndex((i) => i.id === current) : -1;
    show(k >= 0 ? k : shown.length - 1);
  };
  const compareWith = async (names) => {
    const loaded = await Promise.all(names.map(async (name) => {
      const x = all.find((o) => o.name === name);
      let l = [];
      try { l = await load(name); } catch (err) { /* no images */ }
      return { name, group: x?.group, list: l, spe: x?.progress?.steps_per_epoch };
    }));
    if (left()) return;
    panels.length = 1;
    panels.push(...loaded);
    layout();
    select(true);
  };
  fill();
  sel.onchange = () => select(false);
  slider.oninput = () => show(+slider.value);
  $("#img-prev").onclick = () => show(pos - 1);
  $("#img-next").onclick = () => show(pos + 1);
  bindCompareControls(el, e.name, baseline, (names) => compareWith(names));
  const key = (ev) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName) && document.activeElement !== slider) return;
    if (ev.key === "ArrowLeft") { show(pos - 1); ev.preventDefault(); }
    if (ev.key === "ArrowRight") { show(pos + 1); ev.preventDefault(); }
  };
  document.addEventListener("keydown", key);
  onCleanup(() => document.removeEventListener("keydown", key));
  if (selected.length) await compareWith(selected);
  else { layout(); select(false); }
  if (left()) return;
  // Running experiments get new images (any panel); the slider follows them while it is at the newest image
  every(60000, async () => {
    if (!e.alive && !panels.slice(1).some((p) => all.find((o) => o.name === p.name)?.alive)) return;
    const fresh = await Promise.all(panels.map((p) => load(p.name).catch(() => p.list)));
    if (left() || fresh.every((l, k) => l.length === panels[k].list.length)) return;
    fresh.forEach((l, k) => (panels[k].list = l));
    list = panels[0].list;
    fill();
    select(true);
  });
}

// Log: the training's console, or the log of the preparation before it
export async function logTab(el, e) {
  let bytes = 60000, file = e.status === "preparing" ? "build" : "run", chosen = false;
  const left = leftPage();
  el.innerHTML = `<div class="row section"><button title="Load older log lines" id="more">Load more</button>
      <div class="seg" id="log-file" hidden><button title="The console log of the training" data-f="run">Training</button><button title="The log of the preparation: the extension's build, the host's setup" data-f="build">Preparation</button></div>
      <label class="check"><input type="checkbox" id="follow" ${e.alive || e.status === "preparing" ? "checked" : ""}> Follow</label><span class="grow"></span><span class="small faint mono" id="log-path"></span></div>
    <div class="muted small section" id="log-note" hidden></div><pre class="log" id="log"></pre>`;
  const pre = $("#log");
  const show = (f) => { file = f; pre.textContent = ""; return load(); };
  const note = (r) => {
    if (file === "build" && r.status === "preparing") return "Preparing: the output of a step appears when the step ends.";
    if (file === "build") return "The preparation before the training: the extension's build, the host's setup.";
    return r.current === "build" && r.text ? "The log of an earlier run, not of the latest attempt." : "";
  };
  const load = async () => {
    const asked = file;
    el.querySelectorAll("[data-f]").forEach((b) => b.classList.toggle("on", b.dataset.f === asked));
    let r;
    try { r = await api(`/experiments/${ep(e.name)}/log?file=${asked}&bytes=${bytes}`); } catch (err) {
      // What is shown stays; following tries again
      if (!left() && file === asked && !pre.textContent) pre.textContent = `(the log could not be loaded: ${err.message})`;
      return;
    }
    if (left() || file !== asked) return;
    // A log chosen by hand stays; else a new status redraws the page, and the tab shows the latest attempt's log
    if (!chosen && r.status && r.status !== e.status) return route();
    if (!chosen && r.current && r.current !== file) return show(r.current);
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
    pre.textContent = r.text || (r.status === "preparing" ? "(nothing logged yet)" : "(empty)");
    $("#log-path").textContent = r.path || "";
    $("#log-note").textContent = note(r);
    $("#log-note").hidden = !note(r);
    $("#log-file").hidden = !(r.logs || []).includes("build");
    if (atBottom || $("#follow").checked) pre.scrollTop = pre.scrollHeight;
  };
  el.querySelectorAll("[data-f]").forEach((b) => (b.onclick = () => { chosen = true; show(b.dataset.f); }));
  $("#more").onclick = () => { bytes *= 4; load(); };
  await load();
  if (left()) return;
  pre.scrollTop = pre.scrollHeight;
  every(4000, () => { if ($("#follow").checked) load(); });
}
