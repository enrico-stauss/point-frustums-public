/* Minimal canvas line charts: thin 2px lines, hairline grid, nice ticks, crosshair + tooltip on hover/touch,
   legend for >= 2 series (a click on an entry fades the others for a moment). Colors come from CSS variables
   (light/dark). */
(function () {
  "use strict";

  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function niceStep(span, count) {
    const raw = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    return (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  }

  function ticks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const step = niceStep(hi - lo, count);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }

  function fmt(v) {
    if (v === null || v === undefined || !isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
    if (a >= 100) return v.toFixed(1);
    if (a >= 10) return v.toFixed(2);
    return v.toPrecision(4).replace(/\.?0+$/, (m) => (m.includes(".") ? "" : m));
  }

  function fmtTick(v, step) {
    if (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0)) return v.toExponential(1);
    const d = Math.max(0, Math.min(6, -Math.floor(Math.log10(step || 1))));
    return v.toFixed(d);
  }

  /* Binary search: index of the point with x closest to x0 (points sorted by x) */
  function nearest(points, x0) {
    let lo = 0, hi = points.length - 1;
    if (hi < 0) return -1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (points[mid][0] < x0) lo = mid; else hi = mid;
    }
    return Math.abs(points[lo][0] - x0) <= Math.abs(points[hi][0] - x0) ? lo : hi;
  }

  const FOCUS_MS = 5000; // how long a clicked legend entry keeps the others faded
  const FADED = 0.2; // the opacity of a faded curve: still there, but not in the way

  /* The legend entry in front, for FOCUS_MS; another entry takes over with its full time. Charts that share one (those of
     a tab) show it together. Kept apart from the drawn elements, so a refresh or a zoom meanwhile changes nothing.
     A chart has `refocus()`, called when the entry changes */
  class Highlight {
    constructor() { this.charts = new Set(); this.label = null; }

    on(label) {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.show(null), FOCUS_MS);
      this.show(label);
    }

    show(label) {
      this.label = label;
      for (const c of this.charts) c.refocus();
    }

    /* The last chart takes the timer with it */
    leave(chart) {
      this.charts.delete(chart);
      if (!this.charts.size) { clearTimeout(this.timer); this.label = null; }
    }

    /* Whether `label` is faded among the `labels` of a chart (none is where the entry in front does not occur) */
    fades(label, labels) {
      return this.label !== null && label !== this.label && labels.includes(this.label);
    }
  }
  const FADE_HINT = `Fade the others for ${FOCUS_MS / 1000} seconds`;

  class LineChart {
    /* opts: {series: [{label, color, dash, width, alpha, points: [[x, y|null, note?], ...]}] (note: said with the point's
              value in the tooltip), xLabel, xFormat, xTicks: (lo, hi, count) => [{at, label}], logY,
              yRange: [lo, hi] (fixed), yFormat: (v) => text,
              stacked: true (the series are stacked as areas, a band per x interval; all series share the same x values;
                       a series may list `members` [{label, points}] that the tooltip itemizes),
              highlight: a Highlight shared with other charts (default: its own),
              onLog: (on) => … (the user switched the log scale, e.g. to keep the choice)} */
    constructor(el, opts) {
      this.el = el;
      el.classList.add("chart");
      this.canvas = document.createElement("canvas");
      this.tip = document.createElement("div");
      this.tip.className = "tooltip";
      this.tip.hidden = true;
      el.append(this.canvas, this.tip);
      this.legend = document.createElement("div");
      this.legend.className = "legend";
      el.after(this.legend);
      this.hoverX = null;
      this.set(opts);
      this.ro = new ResizeObserver(() => this.draw());
      this.ro.observe(el);
      this.bindMouse();
      this.bindTouch();
    }

    /* The crosshair and tooltip at a client x (null: none) */
    hover(clientX) {
      this.hoverX = clientX === null ? null : clientX - this.canvas.getBoundingClientRect().left;
      this.draw();
    }

    /* Mouse (and pen): hover shows the tooltip, a drag zooms into an x range, a double click resets */
    bindMouse() {
      const el = this.el;
      const on = (type, handler) => el.addEventListener(type, (e) => { if (e.pointerType !== "touch") handler(e); });
      on("pointermove", (e) => {
        this.hover(e.clientX);
        if (this.drag) this.drag.x1 = this.hoverX;
      });
      on("pointerdown", (e) => {
        this.hover(e.clientX);
        if (e.pointerType === "mouse" && e.button === 0 && this.plot) {
          this.drag = { x0: this.hoverX, x1: this.hoverX };
          el.setPointerCapture(e.pointerId);
          e.preventDefault();
        }
      });
      on("pointerup", () => {
        const d = this.drag;
        this.drag = null;
        if (d && Math.abs(d.x1 - d.x0) > 6 && this.plot) {
          const { left, pw, dom } = this.plot;
          const toX = (px) => dom.x0 + ((Math.min(Math.max(px, left), left + pw) - left) / pw) * (dom.x1 - dom.x0);
          this.setView([toX(Math.min(d.x0, d.x1)), toX(Math.max(d.x0, d.x1))], false);
        }
        this.draw();
      });
      on("pointerleave", () => { if (!this.drag) this.hover(null); });
      el.addEventListener("dblclick", () => this.reset());
    }

    /* Touch: one finger held still or moved sideways shows the tooltip until it lifts; a vertical move is the page's
       scroll and shows nothing. Two fingers pinch to zoom (and move) the x range, a double tap resets it */
    bindTouch() {
      const el = this.el;
      const HOLD_MS = 200, SLOP = 8; // px a finger may move before the gesture has a direction
      const touches = new Map(); // pointer id -> x in the chart
      let start = null; // the first finger's {x, y} while its gesture is undecided
      let scrub = false; // the finger moves the tooltip
      let hold = 0;
      let lastTap = 0; // when a finger landed that may be the first tap of a double tap; any other gesture sets it to 0
      const undecide = () => { clearTimeout(hold); start = null; };
      const close = () => {
        undecide();
        scrub = false;
        if (this.hoverX !== null) this.hover(null);
      };
      const pinchStart = () => {
        close();
        lastTap = 0;
        const [a, b] = [...touches.values()].sort((p, q) => p - q);
        if (!this.plot || b - a < 10) return;
        const { left, pw, dom } = this.plot;
        const toX = (px) => dom.x0 + ((px - left) / pw) * (dom.x1 - dom.x0);
        this.pinch = { da: toX(a), db: toX(b) };
      };
      const pinchMove = () => {
        const [a, b] = [...touches.values()].sort((p, q) => p - q);
        if (!this.pinch || !this.plot || b - a < 10) return;
        const { left, pw } = this.plot;
        const [f0, f1] = this.fullX;
        const scale = Math.min((this.pinch.db - this.pinch.da) / (b - a), (f1 - f0) / pw); // data per px, not wider than all
        let x0 = this.pinch.da - (a - left) * scale;
        x0 = Math.min(Math.max(x0, f0), f1 - pw * scale);
        const x1 = x0 + pw * scale;
        this.setView(x1 - x0 >= (f1 - f0) * 0.999 ? null : [x0, x1]);
      };
      const on = (type, handler) => el.addEventListener(type, (e) => { if (e.pointerType === "touch") handler(e); });
      const chartX = (e) => e.clientX - this.canvas.getBoundingClientRect().left;
      on("pointerdown", (e) => {
        // The first finger of a new gesture: forget fingers whose end was never reported (see viewer.js)
        if (e.isPrimary) { touches.clear(); this.pinch = null; close(); }
        touches.set(e.pointerId, chartX(e));
        if (touches.size === 2) { pinchStart(); return; }
        if (touches.size > 2) return;
        const now = performance.now();
        if (now - lastTap < 300 && this.state.view) { lastTap = 0; this.reset(); return; }
        lastTap = now;
        const at = start = { x: e.clientX, y: e.clientY };
        hold = setTimeout(() => { undecide(); lastTap = 0; scrub = true; this.hover(at.x); }, HOLD_MS);
      });
      on("pointermove", (e) => {
        if (!touches.has(e.pointerId)) return;
        touches.set(e.pointerId, chartX(e));
        if (touches.size === 2) { pinchMove(); return; }
        if (start) {
          const dx = Math.abs(e.clientX - start.x), dy = Math.abs(e.clientY - start.y);
          if (Math.max(dx, dy) < SLOP) return;
          undecide();
          lastTap = 0;
          scrub = dx > dy;
        }
        if (scrub) this.hover(e.clientX);
      });
      // Every way a touch can end closes the tooltip: when the browser takes the finger for scrolling it sends
      // pointercancel, and not every browser a pointerleave after it
      const end = (e) => {
        if (!touches.delete(e.pointerId)) return;
        close();
        if (touches.size < 2) this.pinch = null;
        if (e.type === "pointercancel") lastTap = 0; // the browser may take a scroll before any pointermove
      };
      for (const type of ["pointerup", "pointercancel", "pointerleave", "lostpointercapture"]) on(type, end);
    }

    /* Zoom and log scale survive re-creating the chart (periodic refresh) through opts.stateKey */
    get state() {
      const key = this.opts.stateKey;
      if (!key) return (this._state ||= {});
      if (!CHART_STATE.has(key)) CHART_STATE.set(key, {});
      return CHART_STATE.get(key);
    }

    reset() {
      this.setView(null);
    }

    /* The x range shown (null: all). Charts with the same opts.sync (e.g. all charts of a metrics tab over steps)
       zoom together: the range goes to every live chart of the group and to charts created later. */
    setView(view, draw = true) {
      const group = this.opts.sync;
      const charts = group ? [...(SYNC.get(group)?.charts || [])].filter((c) => c.el.isConnected) : [];
      if (group) SYNC.get(group).view = view;
      for (const c of new Set([this, ...charts])) {
        c.state.view = view;
        c.syncTools();
        if (draw || c !== this) c.draw();
      }
    }

    syncTools() {
      if (!this.tools) return;
      this.tools.querySelector("[data-a=log]")?.classList.toggle("on", !!this.logY);
      const r = this.tools.querySelector("[data-a=reset]");
      if (r) r.hidden = !this.state.view;
    }

    get logY() {
      return this.state.logY ?? this.opts.logY;
    }

    set(opts) {
      this.opts = Object.assign({ series: [], xLabel: "", xFormat: null, yFormat: null, yRange: null, stacked: false, logY: false, robust: true, stateKey: null, sync: null, onLog: null, xTicks: null }, opts);
      if (this.opts.sync) {
        if (!SYNC.has(this.opts.sync)) SYNC.set(this.opts.sync, { charts: new Set(), view: undefined });
        const group = SYNC.get(this.opts.sync);
        for (const c of group.charts) if (!c.el.isConnected) group.charts.delete(c);
        group.charts.add(this);
        // Join the group's current zoom (a chart created after the zoom, e.g. in a group opened later)
        if (group.view !== undefined) this.state.view = group.view;
      }
      const highlight = this.opts.highlight ?? this.highlight ?? new Highlight();
      if (highlight !== this.highlight) this.highlight?.leave(this);
      this.highlight = highlight;
      highlight.charts.add(this);
      this.renderLegend();
      this.draw();
    }

    refocus() {
      this.syncLegend();
      this.draw();
    }

    faded(s) {
      return this.highlight.fades(s.label, this.opts.series.map((x) => x.label));
    }

    syncLegend() {
      for (const b of this.legend.querySelectorAll(".entry")) b.setAttribute("aria-pressed", b.dataset.label === this.highlight.label);
    }

    renderLegend() {
      // One entry per label (series of the same experiment share a label and color)
      const seen = new Set();
      const ordered = [...this.opts.series].sort((a, b) => (a.dash ? 1 : 0) - (b.dash ? 1 : 0)); // solid swatches first
      const s = ordered.filter((x) => !x.hideInLegend && !seen.has(x.label) && seen.add(x.label));
      s.sort((a, b) => this.opts.series.indexOf(a) - this.opts.series.indexOf(b));
      // A refresh rebuilds the legend: keep the keyboard focus on its button (just clicked) without scrolling
      const { a, label } = this.legend.contains(document.activeElement) ? document.activeElement.dataset : {};
      if (a || label) {
        queueMicrotask(() => [...this.legend.querySelectorAll("button")]
          .find((b) => b.dataset.a === a && b.dataset.label === label)?.focus({ preventScroll: true }));
      }
      this.legend.innerHTML = "";
      // Tools: log scale (not for fixed ranges), reset zoom (drag over the chart or pinch to zoom, double-click/-tap resets)
      this.tools = document.createElement("span");
      this.tools.className = "chart-tools";
      this.tools.innerHTML = (this.opts.yRange ? "" : `<button type="button" data-a="log" title="Logarithmic y axis">log</button>`) +
        `<button type="button" data-a="reset" title="Reset the zoom (or double-click / double-tap the chart)" hidden>reset zoom</button>`;
      this.tools.onclick = (e) => {
        const a = e.target.closest("button")?.dataset.a;
        if (a === "log") { this.state.logY = !this.logY; this.syncTools(); this.draw(); this.opts.onLog?.(this.state.logY); }
        if (a === "reset") this.reset();
      };
      this.syncTools();
      if (s.length < 2) { this.legend.append(this.tools); return; }
      for (const x of s) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "entry";
        item.dataset.label = x.label;
        item.title = FADE_HINT;
        item.onclick = () => this.highlight.on(x.label);
        const sw = document.createElement("span");
        sw.className = "sw" + (x.dash ? " dash" : "");
        sw.style.borderTopColor = x.color;
        item.append(sw, document.createTextNode(x.label));
        this.legend.append(item);
      }
      this.legend.append(this.tools);
      this.syncLegend();
    }

    destroy() {
      this.highlight.leave(this);
      this.ro.disconnect();
      this.legend.remove();
      this.el.innerHTML = "";
    }

    domain() {
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      const ys = [];
      const view = this.state.view;
      const logY = this.logY;
      for (const s of this.opts.series) {
        for (const [x, y] of s.points) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          // Zoomed: the y range follows the visible points
          if (view && (x < view[0] || x > view[1])) continue;
          if (y === null || !isFinite(y) || (logY && y <= 0)) continue;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
          ys.push(y);
        }
      }
      if (this.opts.robust && ys.length) [y0, y1] = robustRange(ys);
      if (!isFinite(x0)) return null;
      if (this.opts.stacked) {
        const xs = this.opts.series[0]?.points.map((p) => p[0]) || [];
        if (xs.length) x0 = firstBand(xs);
      }
      this.fullX = [x0, x1];
      if (view) { x0 = view[0]; x1 = view[1]; }
      if (x1 === x0) x1 = x0 + 1;
      if (this.opts.yRange) return { x0, x1, y0: this.opts.yRange[0], y1: this.opts.yRange[1] };
      if (!isFinite(y0)) { y0 = 0; y1 = 1; }
      if (logY) { y0 = Math.log10(y0); y1 = Math.log10(y1); }
      if (y1 === y0) { y0 -= Math.abs(y0) * 0.1 || 1; y1 += Math.abs(y1) * 0.1 || 1; }
      const pad = (y1 - y0) * 0.06;
      return { x0, x1, y0: y0 - pad, y1: y1 + pad };
    }

    draw() {
      const W = this.el.clientWidth, H = this.el.clientHeight;
      if (!W || !H) return;
      const dpr = window.devicePixelRatio || 1;
      if (this.canvas.width !== Math.round(W * dpr) || this.canvas.height !== Math.round(H * dpr)) {
        this.canvas.width = Math.round(W * dpr);
        this.canvas.height = Math.round(H * dpr);
      }
      const ctx = this.canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const ink2 = css("--ink-2"), grid = css("--grid"), axis = css("--axis"), surface = css("--surface");
      ctx.font = "11px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      const d = this.domain();
      const logY = this.logY;
      if (!d) {
        ctx.fillStyle = ink2;
        ctx.fillText("no data", 10, 20);
        this.tip.hidden = true;
        return;
      }
      // Log scale: over more than a decade ticks at the powers of ten, else nice linear values (placed on the log axis)
      const nY = Math.max(3, Math.floor(H / 45));
      let yt, ylabels;
      if (logY && d.y1 - d.y0 >= 1) {
        yt = ticks(d.y0, d.y1, nY).filter((t) => Number.isInteger(Math.round(t * 1e9) / 1e9));
        ylabels = yt.map((t) => fmt(Math.pow(10, t)));
      } else if (logY) {
        const lin = ticks(Math.pow(10, d.y0), Math.pow(10, d.y1), nY).filter((v) => v > 0);
        const step = lin.length > 1 ? lin[1] - lin[0] : 1;
        yt = lin.map((v) => Math.log10(v));
        ylabels = lin.map((v) => fmtTick(v, step));
      } else {
        yt = ticks(d.y0, d.y1, nY);
        const ystep = yt.length > 1 ? yt[1] - yt[0] : 1;
        ylabels = yt.map((v) => (this.opts.yFormat ? this.opts.yFormat(v) : fmtTick(v, ystep)));
      }
      const left = Math.ceil(Math.max(...ylabels.map((l) => ctx.measureText(l).width))) + 12;
      const right = 10, top = 8, bottom = 22;
      const pw = W - left - right, ph = H - top - bottom;
      this.plot = { left, pw, dom: d };
      const X = (x) => left + ((x - d.x0) / (d.x1 - d.x0)) * pw;
      const Y = (y) => top + (1 - ((logY ? Math.log10(y) : y) - d.y0) / (d.y1 - d.y0)) * ph;
      const Yt = (t) => top + (1 - (t - d.y0) / (d.y1 - d.y0)) * ph;

      // grid and axes
      ctx.lineWidth = 1;
      ctx.strokeStyle = grid;
      ctx.fillStyle = ink2;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      yt.forEach((t, i) => {
        const y = Math.round(Yt(t)) + 0.5;
        ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(W - right, y); ctx.stroke();
        ctx.fillText(ylabels[i], left - 6, y);
      });
      const xt = this.xTicks(d, Math.max(2, Math.floor(pw / 80)));
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const xLabelW = this.opts.xLabel ? ctx.measureText(this.opts.xLabel).width : 0;
      for (const { at, label } of xt) {
        const x = X(at);
        if (x < left - 1 || x > W - right + 1) continue;
        const lw = ctx.measureText(label).width;
        if (xLabelW && x + lw / 2 > W - right - xLabelW - 6) continue; // would collide with the axis label
        ctx.fillText(label, x, top + ph + 6);
      }
      ctx.strokeStyle = axis;
      ctx.beginPath(); ctx.moveTo(left, top + ph + 0.5); ctx.lineTo(W - right, top + ph + 0.5); ctx.stroke();
      if (this.opts.xLabel) {
        ctx.textAlign = "right";
        ctx.fillStyle = css("--ink-3");
        ctx.fillText(this.opts.xLabel, W - right, top + ph + 6 + 12 > H ? top + ph + 6 : top + ph + 6);
      }

      // series (clipped to the plot)
      ctx.save();
      ctx.beginPath(); ctx.rect(left, top, pw, ph); ctx.clip();
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      if (this.opts.stacked) {
        this.drawStacked(ctx, X, Yt, surface);
        ctx.restore();
        return this.stackedTip(ctx, d, X, left, top, pw, ph, W, right, axis);
      }
      // The faded curves first: the clicked one lies on top where they overlap
      for (const s of [...this.opts.series].sort((a, b) => this.faded(b) - this.faded(a))) {
        ctx.strokeStyle = s.color;
        ctx.globalAlpha = (s.alpha ?? 1) * (this.faded(s) ? FADED : 1);
        ctx.lineWidth = s.width ?? 2;
        ctx.setLineDash(s.dash ? [5, 4] : []);
        ctx.beginPath();
        let pen = false;
        for (const [x, y] of s.points) {
          if (y === null || !isFinite(y) || (logY && y <= 0)) { pen = false; continue; }
          const px = X(x), py = Y(y);
          if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
        }
        ctx.stroke();
        // Few points (e.g. a validation every 2 epochs): mark them
        const finite = s.points.filter((p) => p[1] !== null && isFinite(p[1]));
        if (finite.length <= 40 && !s.noMarkers) {
          ctx.setLineDash([]);
          ctx.fillStyle = s.color;
          for (const [x, y] of finite) {
            ctx.beginPath(); ctx.arc(X(x), Y(y), 2.6, 0, 2 * Math.PI); ctx.fill();
          }
        }
      }
      ctx.restore();
      ctx.globalAlpha = 1;
      ctx.setLineDash([]);

      if (this.drag && Math.abs(this.drag.x1 - this.drag.x0) > 2) {
        ctx.fillStyle = axis;
        ctx.globalAlpha = 0.15;
        const a = Math.max(left, Math.min(this.drag.x0, this.drag.x1)), b = Math.min(left + pw, Math.max(this.drag.x0, this.drag.x1));
        ctx.fillRect(a, top, b - a, ph);
        ctx.globalAlpha = 1;
      }

      // crosshair + tooltip
      if (this.hoverX === null || this.hoverX < left || this.hoverX > W - right) { this.tip.hidden = true; return; }
      const x0 = d.x0 + ((this.hoverX - left) / pw) * (d.x1 - d.x0);
      const rows = [];
      let snapX = null;
      for (const s of this.opts.series) {
        const i = nearest(s.points, x0);
        if (i < 0) continue;
        const p = s.points[i];
        if (snapX === null || Math.abs(p[0] - x0) < Math.abs(snapX - x0)) snapX = p[0];
        rows.push({ s, p });
      }
      const cx = Math.round(X(snapX ?? x0)) + 0.5;
      ctx.strokeStyle = axis;
      ctx.beginPath(); ctx.moveTo(cx, top); ctx.lineTo(cx, top + ph); ctx.stroke();
      for (const { s, p } of rows) {
        if (p[1] === null || !isFinite(p[1])) continue;
        ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 4, 0, 2 * Math.PI);
        ctx.fillStyle = s.color; ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = surface; ctx.stroke();
      }
      const yf = (v) => (this.opts.yFormat ? this.opts.yFormat(v) : fmt(v));
      // The points' notes: once in the title if they agree, else each with its curve
      const notes = new Set(rows.map(({ p }) => p[2]));
      this.tip.innerHTML = this.tipTitle(snapX ?? x0, notes.size === 1 ? rows[0].p[2] : null) +
        rows.map(({ s, p }) => `<div class="r"><span><span class="sw" style="background:${s.color}"></span>${esc(s.tip || s.label)}${notes.size > 1 && p[2] ? ` <span class="faint">${esc(p[2])}</span>` : ""}</span><b class="num">${yf(p[1])}</b></div>`).join("");
      this.tip.hidden = false;
      const tw = this.tip.offsetWidth;
      const tx = cx + 12 + tw > W ? cx - 12 - tw : cx + 12;
      this.tip.style.left = Math.max(0, tx) + "px";
      this.tip.style.top = top + 4 + "px";
    }

    xTicks({ x0, x1 }, count) {
      if (this.opts.xTicks) return this.opts.xTicks(x0, x1, count);
      const at = ticks(x0, x1, count), step = at.length > 1 ? at[1] - at[0] : 1;
      return at.map((t) => ({ at: t, label: this.opts.xFormat ? this.opts.xFormat(t) : fmtTick(t, step) }));
    }

    tipTitle(x, note) {
      const { xLabel, xFormat } = this.opts;
      return `<div class="t">${xLabel ? xLabel + " " : ""}${xFormat ? xFormat(x) : fmt(x)}${note ? ` · ${esc(note)}` : ""}</div>`;
    }

    /* Stacked bands: interval (x[i-1], x[i]] of every series on top of the previous ones, separated by a surface gap */
    drawStacked(ctx, X, Y, surface) {
      const series = this.opts.series;
      const xs = series[0]?.points.map((p) => p[0]) || [];
      const lo = new Array(xs.length).fill(0);
      for (const s of series) {
        ctx.fillStyle = s.color;
        ctx.globalAlpha = (s.alpha ?? 1) * (this.faded(s) ? FADED : 1);
        xs.forEach((x, i) => {
          const v = s.points[i]?.[1];
          if (v === null || v === undefined || !isFinite(v) || v <= 0) return;
          const xl = i ? xs[i - 1] : firstBand(xs);
          const a = X(xl), b = X(x), top = Y(lo[i] + v), bottom = Y(lo[i]);
          ctx.fillRect(a, top, Math.max(0, b - a), Math.max(0, bottom - top));
          lo[i] += v;
        });
      }
      ctx.globalAlpha = 1;
      // gaps between the bands and the intervals
      ctx.strokeStyle = surface;
      ctx.lineWidth = 1;
      xs.forEach((x, i) => {
        if (!i) return;
        const a = Math.round(X(xs[i - 1])) + 0.5;
        ctx.beginPath(); ctx.moveTo(a, Y(1)); ctx.lineTo(a, Y(0)); ctx.stroke();
      });
    }

    stackedTip(ctx, d, X, left, top, pw, ph, W, right, axis) {
      if (this.hoverX === null || this.hoverX < left || this.hoverX > W - right) { this.tip.hidden = true; return; }
      const series = this.opts.series;
      const xs = series[0]?.points.map((p) => p[0]) || [];
      const x0 = d.x0 + ((this.hoverX - left) / pw) * (d.x1 - d.x0);
      let i = xs.findIndex((x) => x >= x0);
      if (i < 0) { this.tip.hidden = true; return; }
      const xl = i ? xs[i - 1] : d.x0;
      ctx.fillStyle = axis;
      ctx.globalAlpha = 0.12;
      ctx.fillRect(X(xl), top, X(xs[i]) - X(xl), ph);
      ctx.globalAlpha = 1;
      const yf = (v) => (this.opts.yFormat ? this.opts.yFormat(v) : fmt(v));
      const rows = [];
      for (const s of series) {
        if (s.members) {
          for (const m of s.members) rows.push({ color: s.color, label: m.label, v: m.points[i]?.[1] });
        } else rows.push({ color: s.color, label: s.label, v: s.points[i]?.[1] });
      }
      rows.sort((a, b) => (b.v ?? -1) - (a.v ?? -1));
      this.tip.innerHTML = this.tipTitle(xs[i], series[0].points[i][2]) +
        rows.map((r) => `<div class="r"><span><span class="sw" style="background:${r.color}"></span>${esc(r.label)}</span><b class="num">${yf(r.v)}</b></div>`).join("");
      this.tip.hidden = false;
      const cx = X(xs[i]);
      const tw = this.tip.offsetWidth;
      const tx = cx + 12 + tw > W ? X(xl) - 12 - tw : cx + 12;
      this.tip.style.left = Math.max(0, tx) + "px";
      this.tip.style.top = top + 4 + "px";
    }
  }

  const CHART_STATE = new Map();
  // Zoom sync groups: name -> {charts: Set<LineChart>, view: [x0, x1] | null | undefined (not zoomed yet)}
  const SYNC = new Map();

  function esc(s) {
    return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  }

  /* Where the first band of a stacked chart starts: one interval before its x, but not before the run. At
     x = 0 it does start before it: the band would have no width, and its values would not show */
  function firstBand(xs) {
    const start = xs[0] - (xs.length > 1 ? xs[1] - xs[0] : 1);
    return xs[0] > 0 ? Math.max(0, start) : start;
  }

  /* The range of the values, of many without the outliers (like TensorBoard): the 2-98 % quantiles with a margin, so that
     e.g. the initial spike of a loss does not flatten the rest of the curve (what leaves the plot is clipped) */
  function robustRange(values) {
    const v = [...values].sort((a, b) => a - b), lo = v[0], hi = v[v.length - 1];
    if (v.length <= 50) return [lo, hi];
    const q0 = v[Math.floor(v.length * 0.02)], q1 = v[Math.ceil(v.length * 0.98) - 1], span = q1 - q0;
    return span > 0 ? [Math.max(lo, q0 - span * 0.15), Math.min(hi, q1 + span * 0.15)] : [lo, hi];
  }

  /* Exponential moving average for noisy training curves (0 = off) */
  function smooth(points, weight) {
    if (!weight) return points;
    let last = null;
    return points.map((p) => {
      const [x, y, ...note] = p;
      if (y === null || !isFinite(y)) return p;
      last = last === null ? y : last * weight + (1 - weight) * y;
      return [x, last, ...note];
    });
  }

  window.Charts = { LineChart, smooth, fmt, ticks, robustRange, Highlight, FADE_HINT };
})();
