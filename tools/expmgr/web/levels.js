/* The Duel's predictions by level: which feature level of the model the predictions of a ledger come from, as the
   project's job wrote it (`dets.level`, meta `levels`). What a level is depends on the architecture; nothing here knows. */
(function () {
  "use strict";

  /* Whether a ledger names the feature levels of its detections. The column alone does not tell: it is there, but empty,
     for a model without levels */
  const has = (L) => Boolean(L.dets.level && L.meta.levels);

  /* The predictions of a ledger that reach the operating threshold of their class, with the feature level they come
     from; null for a ledger without levels */
  function predictions(L, thresholds) {
    if (!has(L)) return null;
    const d = L.dets;
    const out = [];
    for (let i = 0; i < d.cls.length; i++) {
      if (d.level[i] === null || !(d.score[i] >= thresholds[d.cls[i]])) continue;
      const x = d.x[i], y = d.y[i];
      out.push({ c: d.cls[i], range: Math.hypot(x, y), az: Math.atan2(y, x), level: d.level[i], found: d.obj[i] >= 0 });
    }
    return out;
  }

  /* The name of the level that found object k of a frame ("" if the ledger has none or nothing claimed the object) */
  function ofObject(L, frame, k) {
    if (!has(L)) return "";
    const d = L.dets;
    const i = d.frame.findIndex((f, j) => f === frame && d.obj[j] === k);
    return i < 0 || d.level[i] === null ? "" : L.meta.levels.names[d.level[i]] ?? "";
  }

  /* The levels are ordered: steps of the run's colour from the surface (the first, finest level) towards the ink */
  function levelStyle(k, n, color) {
    const t = n > 1 ? k / (n - 1) : 0;
    const [share, other] = t < 0.5 ? [55 + 60 * t, "--surface"] : [150 - 100 * t, "--ink"];
    return `background:color-mix(in oklab, ${color} ${Math.round(share)}%, var(${other}));color:var(${t < 0.5 ? "--ink" : "--surface"})`;
  }

  const countPerLevel = (preds, names) => names.map((_, k) => preds.filter((p) => p.level === k).length);
  const percent = (count, n) => `${n ? Math.round((100 * count) / n) : 0} %`;

  /* Per class (row) and distance (column) the level most of the matched predictions come from. A cell, a class or a
     distance carries the filter a click on it sets; what the current filter covers is outlined. */
  function grid(found, names, { classes, rings, cls, ring }, color, esc) {
    const button = (c, r, kind, style, title, text) => {
      const covered = (cls >= 0 || ring >= 0) && (cls < 0 || c === cls) && (ring < 0 || r === ring);
      return `<button class="${kind}${covered ? " sel" : ""}" data-c="${c}" data-ring="${r}" aria-pressed="${c === cls && r === ring}"
        ${style ? `style="${style}"` : ""} title="${esc(title)}">${esc(text)}</button>`;
    };
    const cell = (c, name, r) => {
      const counts = countPerLevel(found.filter((p) => p.c === c && p.ring === r), names);
      const n = counts.reduce((a, b) => a + b, 0);
      const where = `${name}, ${rings[r]} m`;
      if (!n) return button(c, r, "lvl-cell none", "", `${where}: no matched prediction`, "·");
      const top = counts.indexOf(Math.max(...counts));
      const split = names.map((level, k) => `${level} ${percent(counts[k], n)}`).join(", ");
      return button(c, r, "lvl-cell", levelStyle(top, names.length, color), `${where}: ${split} (n = ${n})`, names[top]);
    };
    return `<div class="lvl-grid" style="--rings:${rings.length}"><span class="faint lvl-axis">distance (m)</span><span></span>
      ${rings.map((label, r) => button(-1, r, "lvl-ring", "", `All classes at ${label} m`, label)).join("")}
      ${classes.map(([c, name]) => button(c, -1, "lvl-class", "", `${name} at every distance`, name) + rings.map((_, r) => cell(c, name, r)).join("")).join("")}</div>`;
  }

  /* One bar of 100 %: the share of each level in the predictions */
  function levelBar(label, preds, names, color, esc) {
    const n = preds.length;
    const parts = countPerLevel(preds, names).map((count, k) => {
      const share = (100 * count) / n;
      const tip = `${label}, ${names[k]}: ${share.toFixed(1)} % (${count} of ${n})`;
      return count ? `<span style="flex-grow:${count};${levelStyle(k, names.length, color)}" title="${esc(tip)}">${share >= 12 ? Math.round(share) : ""}</span>` : "";
    });
    return `<div class="lvl-row"><span class="lvl-name">${esc(label)}</span><div class="lvl-bar">${parts.join("")}</div><span class="n faint">${n.toLocaleString()}</span></div>`;
  }

  /* One run's levels: the grid over all its predictions (each with its `ring`, -1 beyond the last), and below it the
     numbers of those the filter selects. `view`: the grid's classes [index, name], its rings (labels), the filter
     (cls, ring: -1 = all; label: "" = none) and `selected`, which tests a prediction against it. */
  function panel(L, preds, view, color, esc) {
    const head = `<div class="lvl-run"><span class="swatch" style="background:${color}"></span><b>${esc(L.experiment)}</b>`;
    if (!preds) return `${head}</div><p class="faint small">This ledger names no levels: build it again with code that records them (and a model that has levels).</p>`;
    const { names, rule } = L.meta.levels;
    const chosen = preds.filter(view.selected);
    const found = chosen.filter((p) => p.found), wrong = chosen.filter((p) => !p.found);
    const bars = [["matched", found], ["false positives", wrong]].filter(([, p]) => p.length);
    const shares = countPerLevel(found, names).map((count, k) =>
      `<span><i style="${levelStyle(k, names.length, color)}"></i>${esc(names[k])} ${percent(count, found.length)}</span>`);
    return `${head} <span class="faint small">${esc(rule)}</span></div>
      ${grid(preds.filter((p) => p.found), names, view, color, esc)}
      <div class="lvl-numbers"><b>${esc(view.label || "all classes and distances")}</b>${view.label ? ` <a href="javascript:void 0" data-clear>clear</a>` : ""}
        ${found.length ? `<div class="legend-row small faint lvl-legend">${shares.join("")}</div>` : ""}
        ${bars.map(([label, p]) => levelBar(label, p, names, color, esc)).join("") || `<p class="faint small">no predictions in this selection</p>`}</div>`;
  }

  window.Levels = { has, predictions, ofObject, panel };
})();
