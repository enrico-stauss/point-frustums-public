/* Object duel: two object ledgers (python -m expmgr.ledger) of the same frames, compared object by object.

   Every annotated object is found by a run if the run's matched detection scores at least the run's operating
   threshold of that class (default: the threshold of the best F1 of the class, so that differently calibrated models
   are compared at their own best trade-off). Who finds what is then broken down by position (battle map), range,
   points in the box, size and class, and every disputed object opens in the 3D viewer with both runs' detections.

   Context probes (if the ledgers have them): ghost = the frame without the points inside the annotated boxes
   (found anyway: detected from the surroundings), solo = only the points inside the boxes (own points suffice),
   void = no points (the learned prior).

   Levels (if a ledger has them): the feature level each prediction comes from, as the project's job wrote it. */
(function () {
  "use strict";

  const RANGE_BINS = [0, 10, 20, 30, 40, 50, 60];
  const SECTORS = 16;
  const PTS_BINS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, Infinity];
  const SIZE_BINS = [0, 0.75, 1.5, 3, 5, 8, Infinity];
  const MIN_CELL = 12; // objects: cells with fewer are drawn faint
  const LEVELS_HELP = "Which feature level of the model each prediction comes from, for the predictions above the operating thresholds. What 'comes from' means depends on the model and is written next to its name, so compare the two runs with care. Number on the right: predictions; faint: fewer than " + MIN_CELL + ". Follows the filter (class, cell).";

  /* The rule a ledger's scores were matched by. Ledgers of schema expmgr.ledger/1 carry none: they were matched by
     nuScenes centre distance (2 m) over their own classes, everywhere around the vehicle */
  function ruleOf(meta) {
    return meta.evaluation || { rule: "center_distance", max_distance_m: 2, classes: meta.classes, region: null };
  }

  /* Number B's classes like A's, by name (two ledgers may order or choose their classes differently). Returns B's index
     -> A's index; a class A does not have maps to -1 */
  function alignClasses(A, B) {
    const index = new Map(A.meta.classes.map((name, i) => [name, i]));
    const map = B.meta.classes.map((name) => index.get(name) ?? -1);
    for (const t of [B.objects, B.dets]) t.cls = t.cls.map((c) => map[c] ?? -1);
    B.meta.ownClasses = B.meta.classes;
    B.meta.classes = A.meta.classes;
    return map;
  }

  /* Why the scores of two ledgers do not compare one to one (empty: they do) */
  function differences(A, B) {
    const a = A.meta, b = B.meta, ra = ruleOf(a), rb = ruleOf(b), out = [];
    const da = a.dataset || {}, db = b.dataset || {};
    if (da.id && db.id && da.id !== db.id) out.push(`different datasets (${da.id} / ${db.id})`);
    else if (da.fingerprint && db.fingerprint && da.fingerprint !== db.fingerprint)
      out.push("the data changed between the two ledgers (different fingerprints of the split): the frames may differ");
    if (a.split !== b.split) out.push(`different splits (${a.split} / ${b.split})`);
    if (a.frames !== b.frames) out.push(`different frame counts (${a.frames} / ${b.frames}): the frames differ`);
    if (ra.rule !== rb.rule || ra.max_distance_m !== rb.max_distance_m)
      out.push(`different matching rules (${ra.rule} ${ra.max_distance_m ?? ""} / ${rb.rule} ${rb.max_distance_m ?? ""})`);
    if (JSON.stringify(ra.region ?? null) !== JSON.stringify(rb.region ?? null)) out.push("different evaluated regions");
    const own = b.ownClasses || b.classes;
    const onlyA = a.classes.filter((c) => !own.includes(c)), onlyB = own.filter((c) => !a.classes.includes(c));
    if (onlyA.length) out.push(`classes only in A (left out): ${onlyA.join(", ")}`);
    if (onlyB.length) out.push(`classes only in B (left out): ${onlyB.join(", ")}`);
    return out;
  }

  /* Whether a ledger names the feature levels of its detections. The column alone does not tell: it is there, but empty,
     for a model without levels */
  const hasLevels = (L) => Boolean(L.dets.level && L.meta.levels);

  /* The predictions of a ledger that reach the operating threshold of their class, with the feature level they come
     from; null for a ledger without levels */
  function levelPredictions(L, thresholds) {
    if (!hasLevels(L)) return null;
    const d = L.dets;
    const out = [];
    for (let i = 0; i < d.cls.length; i++) {
      if (d.level[i] === null || !(d.score[i] >= thresholds[d.cls[i]])) continue;
      const x = d.x[i], y = d.y[i];
      out.push({ c: d.cls[i], range: Math.hypot(x, y), az: Math.atan2(y, x), level: d.level[i], found: d.obj[i] >= 0 });
    }
    return out;
  }

  /* The levels are ordered: steps of the run's colour from the surface (the first, finest level) towards the ink */
  function levelStyle(k, n, color) {
    const t = n > 1 ? k / (n - 1) : 0;
    const [share, other] = t < 0.5 ? [55 + 60 * t, "--surface"] : [150 - 100 * t, "--ink"];
    return `background:color-mix(in oklab, ${color} ${Math.round(share)}%, var(${other}));color:var(${t < 0.5 ? "--ink" : "--surface"})`;
  }

  /* One bar of 100 %: the share of each level in the predictions */
  function levelBar(label, preds, names, color, esc) {
    const n = preds.length;
    const parts = names.map((name, k) => {
      const count = preds.filter((p) => p.level === k).length, share = (100 * count) / n;
      const tip = `${label}, ${name}: ${share.toFixed(1)} % (${count} of ${n})`;
      return count ? `<span style="flex-grow:${count};${levelStyle(k, names.length, color)}" title="${esc(tip)}">${share >= 12 ? Math.round(share) : ""}</span>` : "";
    });
    return `<div class="lvl-row"><span class="lvl-name">${esc(label)}</span><div class="lvl-bar${n < MIN_CELL ? " few" : ""}">${parts.join("")}</div><span class="n faint">${n.toLocaleString()}</span></div>`;
  }

  /* The level bars of a run: the matched predictions and the false positives, then the matched ones per group.
     `groups`: [label, prediction -> bool] */
  function levelPanel(L, preds, groups, color, esc) {
    const head = `<div class="lvl-run"><span class="swatch" style="background:${color}"></span><b>${esc(L.experiment)}</b>`;
    if (!preds) return `${head}</div><p class="faint small">This ledger names no levels: build it again with code that records them (and a model that has levels).</p>`;
    const { names, rule } = L.meta.levels;
    const found = preds.filter((p) => p.found);
    const bars = (rows) => rows.filter(([, p]) => p.length).map(([label, p]) => levelBar(label, p, names, color, esc)).join("");
    return `${head} <span class="faint small">${esc(rule)}</span></div>
      <div class="legend-row small faint lvl-legend">${names.map((name, k) => `<span><i style="${levelStyle(k, names.length, color)}"></i>${esc(name)}</span>`).join("")}</div>
      ${bars([["matched", found], ["false positives", preds.filter((p) => !p.found)]]) || `<p class="faint small">no predictions in this selection</p>`}
      <div class="lvl-groups">${bars(groups.map(([label, test]) => [label, found.filter(test)]))}</div>`;
  }

  /* The name of the level that found object k of a frame ("" if the ledger has none or nothing claimed the object) */
  function levelOfObject(L, frame, k) {
    if (!hasLevels(L)) return "";
    const d = L.dets;
    const i = d.frame.findIndex((f, j) => f === frame && d.obj[j] === k);
    return i < 0 || d.level[i] === null ? "" : L.meta.levels.names[d.level[i]] ?? "";
  }

  function DuelPage(main, query, h) {
    const { api, esc, ep, color, toast, waitJob, onCleanup, $, jobProgress, every, codeChoice, codeText, dataLine, failureOf, showError } = h;
    const st = {
      a: query.get("a") || "",
      b: query.get("b") || "",
      op: query.get("op") || "f1",
      fixed: +(query.get("t") || 0.3),
      who: "B",
      cls: -1,
      cell: null,
      dots: true,
      levelsBy: "range",
    };
    let ledgers = [];
    let producer = null; // the job kind that builds ledgers
    let A = null, B = null, D = null; // the two ledgers and the joined duel
    let bClass = []; // B's class index -> A's (alignClasses)
    let viewer = null, cams = null;
    let classProbes = false; // whether the ledgers have the context probes (the class table shows them)
    const charts = [];
    onCleanup(() => { charts.forEach((c) => c.destroy()); if (viewer) viewer.destroy(); if (cams) cams.destroy(); });

    const idOf = (l) => `${l.experiment}|${l.file}`;
    const labelOf = (l) => `${l.experiment} · ${l.meta.ckpt} (epoch ${l.meta.epoch + 1}) · ${l.meta.split} ${l.meta.frames}${l.meta.probes ? " · probes" : ""} · ${codeText(l.meta.code)}`;
    const pct = (x, d = 1) => (isFinite(x) ? (100 * x).toFixed(d) + " %" : "–");
    const signed = (x, d = 1) => (isFinite(x) ? (x >= 0 ? "+" : "−") + Math.abs(100 * x).toFixed(d) : "–");

    function setHash() {
      const q = new URLSearchParams();
      if (st.a) q.set("a", st.a);
      if (st.b) q.set("b", st.b);
      if (st.op !== "f1") { q.set("op", st.op); q.set("t", st.fixed); }
      history.replaceState(null, "", "#/duel?" + q.toString());
    }

    // --- data -----------------------------------------------------------------------------------------------------------
    async function loadLedger(id) {
      const [exp, file] = id.split("|");
      const l = await api(`/experiments/${ep(exp)}/ledgers/${encodeURIComponent(file)}`);
      l.experiment = exp;
      l.file = file;
      return l;
    }

    /* The operating threshold per class: best F1 (precision from the ledger's detections) or a fixed score */
    function thresholds(l) {
      const nc = l.meta.classes.length;
      const out = new Array(nc).fill(st.fixed);
      if (st.op !== "f1") return out;
      const o = l.objects, d = l.dets;
      for (let c = 0; c < nc; c++) {
        const nObj = o.cls.reduce((n, x) => n + (x === c), 0);
        if (!nObj) { out[c] = 0.3; continue; }
        const list = [];
        for (let i = 0; i < d.cls.length; i++) if (d.cls[i] === c) list.push([d.score[i], d.obj[i] >= 0 ? 1 : 0]);
        list.sort((x, y) => y[0] - x[0]);
        let tp = 0, best = -1, bestT = 0.3;
        for (let i = 0; i < list.length; i++) {
          tp += list[i][1];
          if (i + 1 < list.length && list[i + 1][0] === list[i][0]) continue;
          const p = tp / (i + 1), r = tp / nObj, f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
          if (f1 > best) { best = f1; bestT = list[i][0]; }
        }
        out[c] = bestT;
      }
      return out;
    }

    function precisionAt(l, thr) {
      const d = l.dets;
      let tp = 0, n = 0;
      for (let i = 0; i < d.cls.length; i++) if (d.score[i] >= thr[d.cls[i]]) { n++; tp += d.obj[i] >= 0; }
      return n ? tp / n : NaN;
    }

    /* Join the objects of both ledgers per sample by class and centre (cm): robust to different target filtering */
    function join() {
      const sampleA = new Map(A.frames.idx.map((idx, i) => [idx, A.frames.sample[i] ?? `#${idx}`]));
      const sampleB = new Map(B.frames.idx.map((idx, i) => [idx, B.frames.sample[i] ?? `#${idx}`]));
      const key = (s, o, i) => `${s}|${o.cls[i]}|${Math.round(o.x[i] * 100)}|${Math.round(o.y[i] * 100)}`;
      const ob = new Map();
      const oB = B.objects;
      for (let i = 0; i < oB.cls.length; i++) if (oB.cls[i] >= 0) ob.set(key(sampleB.get(oB.frame[i]), oB, i), i);
      const tA = thresholds(A), tB = thresholds(B);
      const oA = A.objects, rows = [];
      const shared = new Set(bClass.filter((c) => c >= 0)); // A's classes that B has too: only those are compared
      let onlyInA = 0;
      for (let i = 0; i < oA.cls.length; i++) {
        if (!shared.has(oA.cls[i])) continue;
        const j = ob.get(key(sampleA.get(oA.frame[i]), oA, i));
        if (j === undefined) { onlyInA++; continue; }
        ob.delete(key(sampleA.get(oA.frame[i]), oA, i));
        const c = oA.cls[i], x = oA.x[i], y = oA.y[i];
        const r = {
          i, j, c, x, y,
          range: Math.hypot(x, y),
          az: Math.atan2(y, x),
          pts: oA.npts[i],
          size: Math.max(oA.w[i], oA.l[i]),
          sA: oA.score[i], sB: oB.score[j],
          frameA: oA.frame[i], frameB: oB.frame[j],
          sample: sampleA.get(oA.frame[i]),
        };
        r.fA = r.sA >= tA[c] && r.sA > 0;
        r.fB = r.sB >= tB[c] && r.sB > 0;
        for (const [k, L, idx, t] of [["A", oA, i, tA], ["B", oB, j, tB]]) {
          if (L.score_ghost) r["g" + k] = (L.score_ghost[idx] ?? 0) >= t[c] && L.score_ghost[idx] > 0;
          if (L.score_solo) r["o" + k] = (L.score_solo[idx] ?? 0) >= t[c] && L.score_solo[idx] > 0;
          if (L.score_void) r["v" + k] = (L.score_void[idx] ?? 0) >= t[c] && L.score_void[idx] > 0;
        }
        rows.push(r);
      }
      const scenes = new Map(A.frames.idx.map((idx, i) => [idx, A.frames.scene[i]]));
      return { rows, tA, tB, shared, onlyInA, onlyInB: ob.size, pA: precisionAt(A, tA), pB: precisionAt(B, tB), scenes };
    }

    function stats(rows) {
      const n = rows.length;
      let a = 0, b = 0, both = 0, gA = 0, gB = 0, oA = 0, oB = 0, probes = 0;
      for (const r of rows) {
        a += r.fA; b += r.fB; both += r.fA && r.fB;
        if (r.gA !== undefined) { probes++; gA += r.gA; gB += r.gB; oA += r.oA; oB += r.oB; }
      }
      return { n, a, b, both, onlyA: a - both, onlyB: b - both, neither: n - a - b + both, rA: a / n, rB: b / n,
        ghostA: probes ? gA / probes : NaN, ghostB: probes ? gB / probes : NaN, soloA: probes ? oA / probes : NaN, soloB: probes ? oB / probes : NaN };
    }

    function binIndex(bins, v) {
      for (let i = 0; i < bins.length - 1; i++) if (v >= bins[i] && v < bins[i + 1]) return i;
      return -1;
    }

    function cellOf(r) {
      const ri = binIndex(RANGE_BINS, r.range);
      const si = Math.floor((((r.az + Math.PI / SECTORS) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI)) / (2 * Math.PI / SECTORS));
      return ri < 0 ? null : `${ri}|${si}`;
    }

    function selectedRows() {
      return D.rows.filter((r) => (st.cls < 0 || r.c === st.cls) && (!st.cell || cellOf(r) === st.cell));
    }

    // --- page -----------------------------------------------------------------------------------------------------------
    async function render() {
      main.innerHTML = `<div class="empty">Loading…</div>`;
      ledgers = await api("/ledgers");
      // The project's job that builds ledgers (expmgr.toml: produces = "ledger/v1")
      producer = (await api("/job-kinds").catch(() => [])).find((k) => k.produces === "ledger/v1");
      const exps = (await api("/experiments")).filter((e) => e.run_dir);
      if (ledgers.length > 1 && !st.a) st.a = idOf(ledgers[1]);
      if (ledgers.length > 1 && !st.b) st.b = idOf(ledgers[0]);
      const opts = (sel) => ledgers.map((l) => `<option value="${esc(idOf(l))}" ${idOf(l) === sel ? "selected" : ""}>${esc(labelOf(l))}</option>`).join("");
      main.innerHTML = `
        <div class="duel">
          <div class="row section duel-head">
            <h1>Object duel</h1>
            <span class="faint">who finds which object — by position, range, points, size and class</span>
          </div>
          <div class="card duel-pick">
            <label class="field"><span><span class="swatch" style="background:${color(0)}"></span> Run A</span><select id="d-a">${opts(st.a)}</select></label>
            <label class="field"><span><span class="swatch" style="background:${color(1)}"></span> Run B</span><select id="d-b">${opts(st.b)}</select></label>
            <label class="field">Operating point <select id="d-op">
              <option value="f1" ${st.op === "f1" ? "selected" : ""}>best F1 per class (each run)</option>
              <option value="fixed" ${st.op === "fixed" ? "selected" : ""}>fixed score</option></select></label>
            <label class="field" id="d-fixed-wrap" ${st.op === "fixed" ? "" : "hidden"}>Score ≥ <input id="d-fixed" type="number" min="0.01" max="0.99" step="0.05" value="${st.fixed}"></label>
            <button class="btn" id="d-swap" title="Swap A and B">⇄</button>
          </div>
          <details class="card duel-build" ${ledgers.length < 2 ? "open" : ""}>
            <summary>Build a ledger <span class="faint">(${ledgers.length} available)</span></summary>
            <p class="faint small">Runs the checkpoint on evenly spaced frames on the CPU (≈1–2 s per frame with probes, one ledger at a time).
              Ledgers of the same split and frame count cover the same samples.</p>
            ${producer ? `<div class="row wrap">
              <label class="field">Experiment <select id="b-exp">${exps.map((e) => `<option>${esc(e.name)}</option>`).join("")}</select></label>
              <label class="field">Checkpoint <select id="b-ckpt"></select></label>
              <label class="field" title="The worktree this ledger is built with; the experiment keeps its own code">Code <select id="b-code"></select></label>
              <label class="field">Split <select id="b-split"><option>val</option><option>train</option></select></label>
              <label class="field">Frames <input id="b-frames" type="number" value="600" min="10" max="6100" step="50" style="width:90px"></label>
              <label class="check"><input type="checkbox" id="b-probes" checked> context probes</label>
              <button title="Run the checkpoint on the frames and record every object, detection and probe (a CPU job, ~20 min for 600 frames)" class="btn primary" id="b-go">Build</button>
            </div><div class="small err-ink" id="b-why" style="margin:6px 0"></div><div class="small faint" id="b-data" style="margin:6px 0"></div>` : `<p class="small">No job of the project's expmgr.toml produces ledger/v1: declare one to build ledgers here.</p>`}
            <div id="b-jobs" class="small"></div>
            ${ledgers.length ? `<h3 style="margin-top:12px">Ledgers</h3><div class="table-wrap"><table class="small"><tbody>
              ${ledgers.map((l) => `<tr><td title="${esc(l.meta.code?.worktree)}">${esc(labelOf(l))}</td><td class="n num">${(l.bytes / 1e6).toFixed(0)} MB</td>
                <td><button title="Delete this ledger file (it can be built again)" class="icon danger" data-del-ledger="${esc(idOf(l))}">Delete</button></td></tr>`).join("")}</tbody></table></div>` : ""}
          </details>
          <div id="duel-body">${st.a && st.b ? `<div class="empty">Loading the ledgers…</div>` : `<div class="empty">Build two ledgers of the same frames to start a duel.</div>`}</div>
        </div>`;
      if (producer) bindBuild(exps);
      main.querySelectorAll("[data-del-ledger]").forEach((b) => (b.onclick = async () => {
        const l = ledgers.find((x) => idOf(x) === b.dataset.delLedger);
        if (!l || !confirm(`Delete the ledger ${labelOf(l)}? Building it again takes ~20 min.`)) return;
        try {
          await api(`/experiments/${ep(l.experiment)}/ledgers/${encodeURIComponent(l.file)}`, { method: "DELETE" });
          toast("Ledger deleted");
          if (st.a === idOf(l)) st.a = "";
          if (st.b === idOf(l)) st.b = "";
          render();
        } catch (err) { toast(err.message); }
      }));
      $("#d-a").onchange = (e) => { st.a = e.target.value; loadDuel(); };
      $("#d-b").onchange = (e) => { st.b = e.target.value; loadDuel(); };
      $("#d-op").onchange = (e) => { st.op = e.target.value; $("#d-fixed-wrap").hidden = st.op !== "fixed"; recompute(); };
      $("#d-fixed").onchange = (e) => { st.fixed = Math.max(0.01, Math.min(0.99, +e.target.value || 0.3)); recompute(); };
      $("#d-swap").onclick = () => { [st.a, st.b] = [st.b, st.a]; $("#d-a").value = st.a; $("#d-b").value = st.b; loadDuel(); };
      if (st.a && st.b) await loadDuel();
    }

    async function bindBuild(exps) {
      const exp = $("#b-exp"), ck = $("#b-ckpt");
      const fill = async () => {
        const [cks, info] = await Promise.all([api(`/experiments/${ep(exp.value)}/checkpoints`), api(`/experiments/${ep(exp.value)}/render-info`).catch((err) => ({ error: err.message }))]);
        ck.innerHTML = cks.map((c) => `<option value="${esc(c.path)}">${esc(c.path.split("/").pop())} · ${new Date(c.modified * 1000).toLocaleString([], { dateStyle: "short", timeStyle: "short" })}</option>`).join("") || `<option value="">no checkpoint yet</option>`;
        const code = codeChoice(info, "ledger/v1"), choice = $("#b-code");
        choice.innerHTML = code.options;
        choice.onchange = () => { $("#b-go").disabled = code.must && !choice.value; };
        choice.onchange();
        $("#b-why").textContent = code.why;
        const data = () => { $("#b-data").innerHTML = dataLine(info, $("#b-split").value); };
        $("#b-split").onchange = data;
        data();
      };
      exp.onchange = fill;
      const running = exps.find((e) => e.status === "running");
      if (running) exp.value = running.name;
      fill().catch(() => {});
      $("#b-go").onclick = async () => {
        if (!ck.value) return toast("No checkpoint");
        const body = { ckpt: ck.value, split: $("#b-split").value, frames: +$("#b-frames").value, probes: $("#b-probes").checked, code: $("#b-code").value };
        try {
          const { job } = await api(`/experiments/${ep(exp.value)}/ledgers`, { method: "POST", json: body });
          toast(`Ledger job ${job} started`);
          showJobs();
          waitJob(job).then((j) => {
            const msg = { done: "Ledger ready", cancelled: "Ledger cancelled" }[j.status] || `Ledger failed: ${failureOf(j)}`;
            toast(msg); showJobs(); if (j.status === "done") render();
          }).catch(() => {});
        } catch (err) { toast(err.message); }
      };
      showJobs();
      every(5000, () => { if (jobsRunning) showJobs().catch(() => {}); });
    }

    let jobsRunning = false;
    async function showJobs() {
      const el = $("#b-jobs");
      if (!el) return;
      const jobs = (await api("/jobs?limit=60")).filter((j) => j.kind === producer.kind).slice(0, 6);
      jobsRunning = jobs.some((j) => j.status === "running");
      el.innerHTML = jobs.length ? `<div class="table-wrap"><table class="small"><tbody>${jobs.map((j) => `<tr><td>#${j.id}</td><td>${esc(j.experiment || "")}${j.status === "failed" ? `<div class="faint" style="white-space:normal; overflow-wrap:anywhere; margin:2px 0 4px">${esc(failureOf(j).slice(0, 300))}</div><button class="icon" data-log="${j.id}" title="Show the output of this job">Log</button>` : ""}</td>
        <td>${j.status === "running" ? jobProgress(j) || "running" : j.status === "failed" ? `<span class="err-ink">failed</span>` : esc(j.status)}</td>
        <td>${j.status === "running" ? `<button class="icon" data-cancel="${j.id}" title="Stop this ledger (a waiting one never starts)">Cancel</button>` : ""}</td></tr>`).join("")}</tbody></table></div>` : "";
      el.querySelectorAll("[data-log]").forEach((b) => {
        b.onclick = async () => showError(`Ledger job ${b.dataset.log}`, (await api(`/jobs/${b.dataset.log}/log`).catch((err) => ({ text: err.message }))).text || "(empty)");
      });
      el.querySelectorAll("[data-cancel]").forEach((b) => {
        b.onclick = async () => {
          b.disabled = true;
          try {
            await api(`/jobs/${b.dataset.cancel}/cancel`, { method: "POST" });
            toast(`Cancelling ledger job ${b.dataset.cancel}`);
            setTimeout(showJobs, 1500);
          } catch (err) { toast(err.message); b.disabled = false; }
        };
      });
    }

    async function loadDuel() {
      setHash();
      const body = $("#duel-body");
      if (!st.a || !st.b) return;
      body.innerHTML = `<div class="empty">Loading the ledgers…</div>`;
      [A, B] = await Promise.all([loadLedger(st.a), loadLedger(st.b)]);
      bClass = alignClasses(A, B);
      recompute();
    }

    function recompute() {
      setHash();
      if (!A || !B) return;
      D = join();
      st.cell = null;
      st.cls = -1;
      draw();
    }

    // --- drawing --------------------------------------------------------------------------------------------------------
    function draw() {
      charts.splice(0).forEach((c) => c.destroy());
      if (viewer) { viewer.destroy(); viewer = null; }
      if (cams) { cams.destroy(); cams = null; }
      const body = $("#duel-body");
      const s = stats(D.rows);
      const classes = A.meta.classes;
      const warn = [];
      warn.push(...differences(A, B));
      if (D.onlyInA + D.onlyInB > 0.2 * (D.rows.length + 1)) warn.push(`only ${D.rows.length} objects are in both ledgers (A alone ${D.onlyInA}, B alone ${D.onlyInB}): were they built on the same frames?`);
      if (A.experiment === B.experiment && A.file === B.file) warn.push("A and B are the same ledger");
      const hasProbes = s.ghostA === s.ghostA && D.rows.length && D.rows[0].gB !== undefined;
      body.innerHTML = `
        ${warn.length ? `<div class="msg err">${warn.map(esc).join("<br>")}</div>` : ""}
        <div class="duel-meta faint small">
          <span><span class="swatch" style="background:${color(0)}"></span><b>A</b> ${esc(A.experiment)} · ${esc(A.meta.model)} · epoch ${A.meta.epoch + 1} · ${esc(codeText(A.meta.code))} · precision ${pct(D.pA)}</span>
          <span><span class="swatch" style="background:${color(1)}"></span><b>B</b> ${esc(B.experiment)} · ${esc(B.meta.model)} · epoch ${B.meta.epoch + 1} · ${esc(codeText(B.meta.code))} · precision ${pct(D.pB)}</span>
          <span>${D.rows.length} objects in ${A.meta.frames} frames · found = ${ruleOf(A.meta).rule === "center_distance" ? `matched within ${ruleOf(A.meta).max_distance_m} m` : `matched by ${esc(ruleOf(A.meta).rule)}`} at the run's ${st.op === "f1" ? "best-F1 threshold of the class" : "score " + st.fixed}</span>
        </div>
        <div class="tiles">
          ${tile("Both find", s.both, s.n, "var(--ink-3)")}
          ${tile("Only A finds", s.onlyA, s.n, color(0))}
          ${tile("Only B finds", s.onlyB, s.n, color(1))}
          ${tile("Neither", s.neither, s.n, "var(--border)")}
          <div class="tile"><div class="t">Recall</div><div class="v"><span style="color:${color(0)}">■</span> ${pct(s.rA)} <span style="color:${color(1)}">■</span> ${pct(s.rB)}</div>
            <div class="faint small">B − A ${signed(s.rB - s.rA)} pts</div></div>
        </div>
        <div class="card insights"><h3>What stands out <button class="ci chart-info" data-help="The largest differences between the two runs, picked automatically: overall recall, the range, point and size bins and the classes where one run clearly leads, and the context probes." title="The largest differences between the two runs, picked automatically: overall recall, the range, point and size bins and the classes where one run clearly leads, and the context probes." aria-label="What this shows">i</button></h3><ul id="d-insights">${insights().map((t) => `<li>${t}</li>`).join("")}</ul></div>
        <div class="duel-grid">
          <div class="card">
            <div class="row"><h3 style="margin:0">Battle map <button class="ci chart-info" data-help="Bird's-eye view around the sensor (driving direction up): rings of 10 m range, 16 direction sectors. A cell's colour shows which run finds more of its objects that the other run misses (blue: A, orange: B, grey: balanced); its dots are such disputed objects. Click a cell to filter the class table, the charts and the disputed list to it." title="Bird's-eye view around the sensor (driving direction up): rings of 10 m range, 16 direction sectors. A cell's colour shows which run finds more of its objects that the other run misses (blue: A, orange: B, grey: balanced); its dots are such disputed objects. Click a cell to filter the class table, the charts and the disputed list to it." aria-label="What this shows">i</button></h3><span class="grow"></span>
              <label class="check small"><input type="checkbox" id="d-dots" ${st.dots ? "checked" : ""}> disputed objects</label></div>
            <p class="faint small">Bird's eye view, sensor in the centre, driving direction up. Colour: share of the objects of a cell that only
              <span style="color:${color(0)}">A</span> or only <span style="color:${color(1)}">B</span> finds (net). Click a cell to filter the class table and everything below to it.</p>
            <div id="d-map"></div>
          </div>
          <div class="card">
            <div class="row"><h3 style="margin:0">Per class <button class="ci chart-info" data-help="Recall per class: the share of the class's annotated objects that each run finds, each at its own operating threshold (its best F1 for the class, see thr). only A / only B: objects found by one run but missed by the other. ghost/solo: the context probes (see the probe chart)." title="Recall per class: the share of the class's annotated objects that each run finds, each at its own operating threshold (its best F1 for the class, see thr). only A / only B: objects found by one run but missed by the other. ghost/solo: the context probes (see the probe chart)." aria-label="What this shows">i</button></h3><span class="grow"></span><span class="faint small" id="d-class-cell"></span></div>
            <div class="table-wrap"><table id="d-classes"><thead><tr><th>Class</th><th class="n">n</th><th class="n">A</th><th class="n">B</th><th>B − A</th>
              <th class="n">only A</th><th class="n">only B</th>${hasProbes ? `<th class="n" title="Found although the points in the boxes were removed">ghost A/B</th><th class="n" title="Found from the points in the boxes alone">solo A/B</th>` : ""}<th class="n" title="Operating thresholds">thr A/B</th></tr></thead>
              <tbody id="d-class-rows"></tbody></table></div>
          </div>
        </div>
        <div class="row section"><h2 style="margin:0">Recall by …</h2><span class="faint small" style="margin-left:8px">the share of the annotated objects each run finds (at its operating threshold)</span><span class="grow"></span><span class="faint small" id="d-filter"></span></div>
        <div class="charts duel-charts">
          <div class="card chart-card"><div class="chart-title">Range <span class="sub">m</span> <button class="ci chart-info" data-help="Recall by distance from the sensor (10 m bins): the share of the annotated objects in each bin that the run finds. Higher is better; far objects have few points and are hard." title="Recall by distance from the sensor (10 m bins): the share of the annotated objects in each bin that the run finds. Higher is better; far objects have few points and are hard." aria-label="What this shows">i</button></div><div class="chart-host" id="c-range"></div></div>
          <div class="card chart-card"><div class="chart-title">Lidar points in the box <span class="sub">log scale</span> <button class="ci chart-info" data-help="Recall by the number of lidar points inside the object's box (bins that double: 0, 1, 2–3, 4–7, …). Left: nearly invisible objects, right: well covered ones. A run that leads on the left uses more than the object's own points." title="Recall by the number of lidar points inside the object's box (bins that double: 0, 1, 2–3, 4–7, …). Left: nearly invisible objects, right: well covered ones. A run that leads on the left uses more than the object's own points." aria-label="What this shows">i</button></div><div class="chart-host" id="c-pts"></div></div>
          <div class="card chart-card"><div class="chart-title">Object size <span class="sub">long side, m</span> <button class="ci chart-info" data-help="Recall by the object's size (the long side of its box, in m): pedestrians and cones on the left, cars around 4–5 m, buses and trucks on the right." title="Recall by the object's size (the long side of its box, in m): pedestrians and cones on the left, cars around 4–5 m, buses and trucks on the right." aria-label="What this shows">i</button></div><div class="chart-host" id="c-size"></div></div>
          ${hasProbes ? `<div class="card chart-card"><div class="chart-title">Context probes by range <span class="sub">ghost: found without own points · solo: own points only</span> <button class="ci chart-info" data-help="What the runs rely on. Each frame was run again twice per object: ghost (dashed) removes the object's own points (its box enlarged by 0.25 m), so finding it means inferring it from the surroundings; solo (solid) keeps only the object's own points, so finding it means its points alone suffice. Share of the objects per range bin found in each probe." title="What the runs rely on. Each frame was run again twice per object: ghost (dashed) removes the object's own points (its box enlarged by 0.25 m), so finding it means inferring it from the surroundings; solo (solid) keeps only the object's own points, so finding it means its points alone suffice. Share of the objects per range bin found in each probe." aria-label="What this shows">i</button></div><div class="chart-host" id="c-ctx"></div></div>` : ""}
        </div>
        ${hasLevels(A) || hasLevels(B) ? `<div class="card" id="d-levels-card"><div class="row wrap"><h3 style="margin:0">Predictions by level <button class="ci chart-info" data-help="${LEVELS_HELP}" title="${LEVELS_HELP}" aria-label="What this shows">i</button></h3><span class="grow"></span>
          <div class="seg" id="d-levels-by"><button title="The matched predictions per distance from the sensor" data-by="range" class="${st.levelsBy === "range" ? "on" : ""}">by range</button><button title="The matched predictions per class" data-by="class" class="${st.levelsBy === "class" ? "on" : ""}">by class</button></div></div>
          <div class="lvl-panels" id="d-levels"></div></div>` : ""}
        <div class="duel-grid">
          <div class="card">
            <div class="row wrap"><h3 style="margin:0">Disputed objects <button class="ci chart-info" data-help="Objects exactly one run finds, the most convincing first (the winner's score far above its threshold, the loser's far below its own). Switch between the objects only A or only B finds; click one to show it in the frame." title="Objects exactly one run finds, the most convincing first (the winner's score far above its threshold, the loser's far below its own). Switch between the objects only A or only B finds; click one to show it in the frame." aria-label="What this shows">i</button></h3><span class="grow"></span>
              <div class="seg" id="d-who"><button title="Objects only run A finds" data-w="A" class="${st.who === "A" ? "on" : ""}">only A</button><button title="Objects only run B finds" data-w="B" class="${st.who === "B" ? "on" : ""}">only B</button></div></div>
            <div class="table-wrap disputed"><table><thead><tr><th>Class</th><th class="n">range</th><th class="n">points</th><th class="n">A</th><th class="n">B</th><th>scene</th></tr></thead><tbody id="d-list"></tbody></table></div>
          </div>
          <div class="card">
            <div class="row"><h3 style="margin:0">Frame <button class="ci chart-info" data-help="The frame of the selected object: the object in white, the other annotations in green, the detections of A (blue) and B (orange) above their operating thresholds. Below: the camera images where they are on disk." title="The frame of the selected object: the object in white, the other annotations in green, the detections of A (blue) and B (orange) above their operating thresholds. Below: the camera images where they are on disk." aria-label="What this shows">i</button></h3><span class="grow"></span><span class="faint small" id="v-info">click a disputed object</span></div>
            <div class="viewer duel-viewer" id="d-viewer"><div class="overlay" id="d-ov"></div></div>
            <div id="d-cams" hidden></div>
            <div class="faint small legend-row"><span><i style="background:#2fd65a"></i>annotated</span><span><i style="background:#ffffff;outline:1px solid var(--ink-3)"></i>the object</span>
              <span><i style="background:${color(0)}"></i>A detections</span><span><i style="background:${color(1)}"></i>B detections</span><span>(at the operating thresholds)</span></div>
          </div>
        </div>`;
      $("#d-dots").onchange = (e) => { st.dots = e.target.checked; drawMap(); };
      $("#d-who").querySelectorAll("button").forEach((b) => (b.onclick = () => {
        st.who = b.dataset.w;
        $("#d-who").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        drawList();
      }));
      $("#d-levels-by")?.querySelectorAll("button").forEach((b) => (b.onclick = () => {
        st.levelsBy = b.dataset.by;
        $("#d-levels-by").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        drawLevels();
      }));
      classProbes = hasProbes;
      refreshFiltered();
    }

    function drawLevels() {
      const el = $("#d-levels");
      if (!el) return;
      const groups = st.levelsBy === "range"
        ? RANGE_BINS.slice(0, -1).map((lo, i) => [`${lo}–${RANGE_BINS[i + 1]} m`, (p) => p.range >= lo && p.range < RANGE_BINS[i + 1]])
        : A.meta.classes.map((name, c) => [name.replace(/_/g, " "), (p) => p.c === c]);
      // Only the classes both have, as everywhere in the duel
      const selected = (p) => D.shared.has(p.c) && (st.cls < 0 || p.c === st.cls) && (!st.cell || cellOf(p) === st.cell);
      const panel = (L, thr, col) => `<div>${levelPanel(L, levelPredictions(L, thr)?.filter(selected), groups, col, esc)}</div>`;
      el.innerHTML = panel(A, D.tA, color(0)) + panel(B, D.tB, color(1));
    }

    /* The class table, restricted to the selected battle map cell */
    function drawClasses() {
      $("#d-class-rows").innerHTML = classRows(A.meta.classes, classProbes);
      $("#d-class-cell").textContent = st.cell ? `in ${cellLabel(st.cell)}` : "";
      $("#d-classes").querySelectorAll("tr[data-c]").forEach((tr) => {
        tr.classList.toggle("sel", +tr.dataset.c === st.cls);
        tr.onclick = () => {
          st.cls = st.cls === +tr.dataset.c ? -1 : +tr.dataset.c;
          refreshFiltered();
        };
      });
    }

    function refreshFiltered() {
      const parts = [];
      if (st.cls >= 0) parts.push(A.meta.classes[st.cls]);
      if (st.cell) parts.push(cellLabel(st.cell));
      $("#d-filter").innerHTML = parts.length ? `filter: ${esc(parts.join(" · "))} <a href="javascript:void 0" id="d-clear">clear</a>` : "all objects";
      const clear = $("#d-clear");
      if (clear) clear.onclick = () => { st.cls = -1; st.cell = null; refreshFiltered(); };
      drawClasses();
      drawMap();
      drawCharts();
      drawLevels();
      drawList();
    }

    function tile(t, v, n, col) {
      return `<div class="tile"><div class="t"><span class="swatch" style="background:${col}"></span>${t}</div><div class="v">${v.toLocaleString()}</div><div class="faint small">${pct(v / n)}</div></div>`;
    }

    function classRows(classes, hasProbes) {
      const out = [];
      classes.forEach((name, c) => {
        const rows = D.rows.filter((r) => r.c === c && (!st.cell || cellOf(r) === st.cell));
        if (!rows.length) return;
        const s = stats(rows);
        const d = s.rB - s.rA;
        const w = Math.min(50, Math.abs(d) * 250);
        out.push(`<tr data-c="${c}"><td>${esc(name)}</td><td class="n">${s.n}</td><td class="n">${pct(s.rA, 0)}</td><td class="n">${pct(s.rB, 0)}</td>
          <td><div class="dbar"><span style="${d < 0 ? `right:50%;width:${w}%;background:${color(0)}` : `left:50%;width:${w}%;background:${color(1)}`}"></span></div><span class="small">${signed(d)}</span></td>
          <td class="n">${s.onlyA}</td><td class="n">${s.onlyB}</td>
          ${hasProbes ? `<td class="n">${pct(s.ghostA, 0)} / ${pct(s.ghostB, 0)}</td><td class="n">${pct(s.soloA, 0)} / ${pct(s.soloB, 0)}</td>` : ""}
          <td class="n faint">${D.tA[c].toFixed(2)} / ${D.tB[c].toFixed(2)}</td></tr>`);
      });
      return out.join("");
    }

    /* Automatic observations: the largest differences with enough support */
    function insights() {
      const out = [];
      const s = stats(D.rows);
      const lead = s.rB > s.rA ? ["B", color(1), s.rB - s.rA] : ["A", color(0), s.rA - s.rB];
      out.push(`<b style="color:${lead[1]}">${lead[0]}</b> finds ${(100 * lead[2]).toFixed(1)} pts more of all objects (${s.onlyA} only A vs ${s.onlyB} only B).`);
      const cand = [];
      const consider = (what, rows) => {
        if (rows.length < 40) return;
        const t = stats(rows);
        cand.push({ what, d: t.rB - t.rA, n: rows.length, t });
      };
      for (let i = 0; i < RANGE_BINS.length - 1; i++) consider(`at ${RANGE_BINS[i]}–${RANGE_BINS[i + 1]} m`, D.rows.filter((r) => r.range >= RANGE_BINS[i] && r.range < RANGE_BINS[i + 1]));
      for (let i = 0; i < PTS_BINS.length - 1; i++) consider(`with ${ptsLabel(i)} lidar points`, D.rows.filter((r) => r.pts >= PTS_BINS[i] && r.pts < PTS_BINS[i + 1]));
      A.meta.classes.forEach((name, c) => consider(`for ${name.replace(/_/g, " ")}`, D.rows.filter((r) => r.c === c)));
      const rel = cand.map((x) => ({ ...x, z: (x.d - (s.rB - s.rA)) * Math.sqrt(x.n) }));
      const best = (sign) => rel.filter((x) => Math.sign(x.z) === sign).sort((a, b) => Math.abs(b.z) - Math.abs(a.z))[0];
      for (const [sign, who, col] of [[-1, "A", color(0)], [1, "B", color(1)]]) {
        const x = best(sign);
        if (x) out.push(`Relative to the average, <b style="color:${col}">${who}</b> is strongest ${esc(x.what)}: ${pct(x.t.rA, 0)} vs ${pct(x.t.rB, 0)} (n = ${x.n}).`);
      }
      if (D.rows[0] && D.rows[0].gA !== undefined) {
        out.push(`Without their own points, A still finds ${pct(s.ghostA)} and B ${pct(s.ghostB)} of the objects (context / prior); from their own points alone A finds ${pct(s.soloA)}, B ${pct(s.soloB)}.`);
        const vA = D.rows.filter((r) => r.vA).length / D.rows.length, vB = D.rows.filter((r) => r.vB).length / D.rows.length;
        if (vA > 0.002 || vB > 0.002) out.push(`In a frame without any points, A still "finds" ${pct(vA)} and B ${pct(vB)}: detections from the learned prior alone.`);
      }
      const sparse = D.rows.filter((r) => r.pts < 4);
      if (sparse.length > 40) { const t = stats(sparse); out.push(`Objects with fewer than 4 points (${pct(sparse.length / D.rows.length, 0)} of all): A ${pct(t.rA, 0)}, B ${pct(t.rB, 0)}.`); }
      return out;
    }

    function ptsLabel(i) {
      const lo = PTS_BINS[i], hi = PTS_BINS[i + 1];
      return hi === Infinity ? `${lo}+` : hi - lo === 1 ? `${lo}` : `${lo}–${hi - 1}`;
    }

    function cellLabel(cell) {
      const [ri, si] = cell.split("|").map(Number);
      const az = Math.round((si * 360) / SECTORS);
      const deg = az > 180 ? az - 360 : az;
      const names = ["front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right"];
      return `${RANGE_BINS[ri]}–${RANGE_BINS[ri + 1]} m, ${names[Math.round(((deg + 360) % 360) / 45) % 8]} (${deg}°)`;
    }

    // The battle map: polar cells around the sensor, x forward = up, y left = left
    function drawMap() {
      const el = $("#d-map");
      if (!el) return;
      const R = RANGE_BINS[RANGE_BINS.length - 1];
      const size = 520, c0 = size / 2, scale = (c0 - 14) / R;
      const P = (r, a) => [c0 - r * Math.sin(a) * scale, c0 - r * Math.cos(a) * scale]; // a: azimuth from +x, counter-clockwise
      const cells = new Map();
      for (const r of D.rows) {
        if (st.cls >= 0 && r.c !== st.cls) continue;
        const k = cellOf(r);
        if (!k) continue;
        const v = cells.get(k) || { n: 0, a: 0, b: 0, onlyA: 0, onlyB: 0 };
        v.n++; v.a += r.fA; v.b += r.fB; v.onlyA += r.fA && !r.fB; v.onlyB += r.fB && !r.fA;
        cells.set(k, v);
      }
      const dA = 2 * Math.PI / SECTORS;
      const paths = [];
      for (const [k, v] of cells) {
        const [ri, si] = k.split("|").map(Number);
        const r0 = RANGE_BINS[ri], r1 = Math.min(R, RANGE_BINS[ri + 1]);
        const a0 = si * dA - dA / 2, a1 = a0 + dA;
        const [x0, y0] = P(r0, a0), [x1, y1] = P(r1, a0), [x2, y2] = P(r1, a1), [x3, y3] = P(r0, a1);
        const net = (v.onlyB - v.onlyA) / v.n; // > 0: B
        const strength = Math.min(1, Math.abs(net) / 0.15);
        const col = net >= 0 ? color(1) : color(0);
        const fill = `color-mix(in oklab, ${col} ${Math.round(strength * 85)}%, var(--surface-2))`;
        const faint = v.n < MIN_CELL;
        const d = `M${x0},${y0} L${x1},${y1} A${r1 * scale},${r1 * scale} 0 0 0 ${x2},${y2} L${x3},${y3} ${r0 > 0 ? `A${r0 * scale},${r0 * scale} 0 0 1 ${x0},${y0}` : ""} Z`;
        const tip = `${cellLabel(k)}: ${v.n} objects · A ${pct(v.a / v.n, 0)} · B ${pct(v.b / v.n, 0)} · only A ${v.onlyA} · only B ${v.onlyB}`;
        paths.push(`<path d="${d}" data-k="${k}" class="cell${st.cell === k ? " sel" : ""}" style="fill:${fill};opacity:${faint ? 0.35 : 1}"><title>${esc(tip)}</title></path>`);
      }
      const rings = RANGE_BINS.slice(1).map((r) => `<circle cx="${c0}" cy="${c0}" r="${r * scale}" class="ring"/><text x="${c0 + 3}" y="${c0 - r * scale + 11}" class="rl">${r} m</text>`).join("");
      let dots = "";
      if (st.dots) {
        for (const r of D.rows) {
          if (r.fA === r.fB || (st.cls >= 0 && r.c !== st.cls) || r.range > R) continue;
          const [x, y] = P(r.range, r.az);
          dots += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="1.6" style="fill:${r.fA ? color(0) : color(1)}" class="dot"/>`;
        }
      }
      el.innerHTML = `<svg viewBox="0 0 ${size} ${size}" class="battle">${paths.join("")}${rings}${dots}
        <path d="M${c0},${c0 - 9} L${c0 - 5},${c0 + 6} L${c0 + 5},${c0 + 6} Z" class="ego"/>
        <text x="${c0}" y="10" class="dir" text-anchor="middle">front</text><text x="${c0}" y="${size - 2}" class="dir" text-anchor="middle">rear</text>
        <text x="2" y="${c0 + 4}" class="dir">left</text><text x="${size - 2}" y="${c0 + 4}" class="dir" text-anchor="end">right</text></svg>
        <div class="map-legend small"><span style="color:${color(0)}">◀ only A finds more</span><span class="faint">balanced</span><span style="color:${color(1)}">only B finds more ▶</span></div>`;
      el.querySelectorAll("path.cell").forEach((p) => (p.onclick = () => { st.cell = st.cell === p.dataset.k ? null : p.dataset.k; refreshFiltered(); }));
    }

    function curve(rows, bins, get, xs) {
      const a = [], b = [], n = [];
      for (let i = 0; i < bins.length - 1; i++) {
        const sel = rows.filter((r) => get(r) >= bins[i] && get(r) < bins[i + 1]);
        n.push(sel.length);
        if (sel.length < 8) { a.push([xs[i], null]); b.push([xs[i], null]); continue; }
        const s = stats(sel);
        a.push([xs[i], s.rA]);
        b.push([xs[i], s.rB]);
      }
      return { a, b, n };
    }

    function drawCharts() {
      charts.splice(0).forEach((c) => c.destroy());
      const rows = selectedRows();
      const mk = (id, opts) => { const el = $(id); if (el) charts.push(new Charts.LineChart(el, { yRange: [0, 1], yFormat: (v) => Math.round(v * 100) + " %", ...opts })); };
      const series = (c, tipX) => [
        { label: "A", tip: `A · ${A.experiment}`, color: color(0), points: c.a },
        { label: "B", tip: `B · ${B.experiment}`, color: color(1), points: c.b },
      ];
      const mid = (bins) => bins.slice(0, -1).map((b, i) => (bins[i + 1] === Infinity ? b * 1.5 : (b + bins[i + 1]) / 2));
      mk("#c-range", { series: series(curve(rows, RANGE_BINS, (r) => r.range, mid(RANGE_BINS))), xLabel: "m" });
      const px = PTS_BINS.slice(0, -1).map((_, i) => i);
      mk("#c-pts", { series: series(curve(rows, PTS_BINS, (r) => r.pts, px)), xLabel: "points", xFormat: (v) => (Number.isInteger(v) && v >= 0 && v < px.length ? ptsLabel(v) : "") });
      mk("#c-size", { series: series(curve(rows, SIZE_BINS, (r) => r.size, mid(SIZE_BINS))), xLabel: "m" });
      if ($("#c-ctx")) {
        const xs = mid(RANGE_BINS);
        const probe = (key) => RANGE_BINS.slice(0, -1).map((lo, i) => {
          const sel = rows.filter((r) => r.range >= lo && r.range < RANGE_BINS[i + 1]);
          return [xs[i], sel.length >= 8 ? sel.filter((r) => r[key]).length / sel.length : null];
        });
        mk("#c-ctx", { xLabel: "m", series: [
          { label: "A ghost", color: color(0), dash: true, points: probe("gA") },
          { label: "B ghost", color: color(1), dash: true, points: probe("gB") },
          { label: "A solo", color: color(0), points: probe("oA") },
          { label: "B solo", color: color(1), points: probe("oB") },
        ] });
      }
    }

    function drawList() {
      const rows = selectedRows().filter((r) => (st.who === "A" ? r.fA && !r.fB : r.fB && !r.fA));
      // The most convincing wins first: the winner's score above its threshold plus the loser's distance below its own
      const margin = (r) => (st.who === "A" ? r.sA - D.tA[r.c] + (D.tB[r.c] - r.sB) : r.sB - D.tB[r.c] + (D.tA[r.c] - r.sA));
      rows.sort((x, y) => margin(y) - margin(x));
      const list = $("#d-list");
      list.innerHTML = rows.slice(0, 300).map((r, i) => `<tr data-i="${i}" class="click"><td>${esc(A.meta.classes[r.c])}</td><td class="n">${r.range.toFixed(1)}</td><td class="n">${r.pts}</td>
        <td class="n">${r.sA ? r.sA.toFixed(2) : "–"}</td><td class="n">${r.sB ? r.sB.toFixed(2) : "–"}</td><td class="faint small">${esc(D.scenes.get(r.frameA) || "")}</td></tr>`).join("") +
        (rows.length > 300 ? `<tr><td colspan="6" class="faint small">${rows.length - 300} more (filter by class or cell)</td></tr>` : "") +
        (rows.length ? "" : `<tr><td colspan="6" class="faint small">none</td></tr>`);
      list.querySelectorAll("tr[data-i]").forEach((tr) => (tr.onclick = () => {
        list.querySelectorAll("tr.sel").forEach((x) => x.classList.remove("sel"));
        tr.classList.add("sel");
        show(rows[+tr.dataset.i]);
      }));
      // Show the most convincing object right away (an empty viewer reads as "no data")
      const first = list.querySelector("tr[data-i]");
      if (first) first.click();
      else $("#v-info").textContent = "no disputed objects in this selection";
    }

    // --- viewer -----------------------------------------------------------------------------------------------------------
    function corners(x, y, z, w, l, hh, yaw) {
      const c = Math.cos(yaw), s = Math.sin(yaw), k = [];
      for (const [ux, uy, uz] of [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]) {
        const px = (ux - 0.5) * l, py = (uy - 0.5) * w, pz = (uz - 0.5) * hh;
        k.push(Math.round((x + c * px - s * py) * 100), Math.round((y + s * px + c * py) * 100), Math.round((z + pz) * 100));
      }
      return k;
    }

    async function show(r) {
      if (!viewer) {
        try { viewer = new PointViewer($("#d-viewer")); viewer.update({ minScore: 0 }); } catch (err) { $("#d-viewer").innerHTML = `<div class="loading">${esc(err.message)}</div>`; return; }
      }
      $("#d-ov").textContent = "loading…";
      const [res, fa, fb] = await Promise.all([
        api(`/experiments/${ep(A.experiment)}/ledgers/${encodeURIComponent(A.file)}/frames/${r.frameA}/points`, { raw: true }),
        api(`/experiments/${ep(A.experiment)}/ledgers/${encodeURIComponent(A.file)}/frames/${r.frameA}`),
        api(`/experiments/${ep(B.experiment)}/ledgers/${encodeURIComponent(B.file)}/frames/${r.frameB}`),
      ]);
      const gt = [], det = [];
      const o = fa.objects;
      for (let i = 0; i < o.k.length; i++) {
        const me = o.k[i] === A.objects.k[r.i];
        gt.push({ c: o.cls[i], k: corners(o.x[i], o.y[i], o.z[i], o.w[i], o.l[i], o.h[i], o.yaw[i]), col: me ? "#ffffff" : "#2fd65a", a: me ? 1 : 0.55 });
      }
      for (const [f, t, col, cmap] of [[fa, D.tA, color(0), null], [fb, D.tB, color(1), bClass]]) {
        const d = f.dets;
        for (let i = 0; i < d.k.length; i++) {
          const c = cmap ? cmap[d.cls[i]] ?? -1 : d.cls[i];
          if (c < 0 || d.score[i] < t[c]) continue;
          det.push({ c, s: d.score[i], col, k: corners(d.x[i], d.y[i], d.z[i], d.w[i], d.l[i], d.h[i], d.yaw[i]) });
        }
      }
      const points = await res.arrayBuffer();
      viewer.setFrame({ points, boxes: { gt, det }, meta: { classes: A.meta.classes } });
      if (!cams) {
        cams = new CameraViews($("#d-cams"));
      }
      cams.set({ cameras: fa.cameras || [], boxes: { gt, det }, points }, { minScore: 0 });
      viewer.update({ minScore: 0, classes: null });
      viewer.focus(r.x, r.y, Math.max(14, Math.min(40, 6 + r.range * 0.4)));
      $("#d-ov").textContent = "";
      const score = (L, i, frame, s, t) => `${s.toFixed(2)} (${["thr " + t.toFixed(2), esc(levelOfObject(L, frame, L.objects.k[i]))].filter(Boolean).join(", ")})`;
      $("#v-info").innerHTML = `${esc(A.meta.classes[r.c])} at ${r.range.toFixed(1)} m · ${r.pts} points · score A ${score(A, r.i, r.frameA, r.sA, D.tA[r.c])} · B ${score(B, r.j, r.frameB, r.sB, D.tB[r.c])}` +
        (r.gA !== undefined ? ` · ghost ${r.gA ? "A" : ""}${r.gB ? "B" : ""}${!r.gA && !r.gB ? "–" : ""} · solo ${r.oA ? "A" : ""}${r.oB ? "B" : ""}${!r.oA && !r.oB ? "–" : ""}` : "") +
        ` · <span class="mono">${esc(r.sample || "")}</span>`;
    }

    return render();
  }

  window.DuelPage = DuelPage;
})();
