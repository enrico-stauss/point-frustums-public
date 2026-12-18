/* Camera views of a frame: the six nuScenes images (loaded from /api/camera-file) with the frame's boxes and, optionally,
   its lidar points projected onto them. A view is {sensor, file, width, height, projection: 12 numbers (3 x 4, row-major:
   point cloud coordinates in m -> pixels)}. Boxes use the viewer's format (24 corner coordinates in cm, pytorch3d order,
   `c` class, `s` score of detections, optional `col`). Edges are clipped at the near plane, so boxes beside or behind a
   camera draw correctly. Click a tile to enlarge it. */
(function () {
  "use strict";

  const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7], [1, 6], [2, 5]];
  const NEAR = 0.3; // m in front of the camera
  const images = new Map(); // file -> Promise<HTMLImageElement> (shared across frames)

  function loadImage(file) {
    if (!images.has(file)) {
      images.set(file, new Promise((resolve, reject) => {
        const img = new Image();
        img.decoding = "async";
        img.onload = () => resolve(img);
        img.onerror = () => { images.delete(file); reject(new Error("image unavailable")); };
        img.src = "/api/camera-file?path=" + encodeURIComponent(file);
      }));
      while (images.size > 48) images.delete(images.keys().next().value);
    }
    return images.get(file);
  }


  class CameraViews {
    constructor(container) {
      this.el = container;
      this.el.classList.add("camviews");
      this.views = [];
      this.frame = null;
      // Lidar points on the images: toggled above the images, remembered across pages
      this.settings = { gt: true, det: true, minScore: 0.3, classes: null, mode: 1, size: 2, points: localStorage.getItem("camPoints") !== "0", focus: null };
      this.tiles = [];
      this.token = 0;
      this.ro = new ResizeObserver(() => this.redraw());
      this.ro.observe(this.el);
    }

    destroy() {
      this.ro.disconnect();
      this.el.innerHTML = "";
    }

    /* frame: {cameras: [view], boxes: {gt, det}, points?: ArrayBuffer (records as in viewer.js), meta?: the frame's
       meta (channels, region)} */
    async set(frame, settings = {}) {
      Object.assign(this.settings, settings);
      this.frame = frame;
      this.views = (frame && frame.cameras) || [];
      const token = ++this.token;
      this.el.hidden = !this.views.length;
      if (!this.views.length) { this.el.innerHTML = ""; return; }
      this.el.innerHTML = `<div class="camtools"><label class="check"><input type="checkbox" class="campts" ${this.settings.points ? "checked" : ""}> Lidar points</label><span class="faint">click an image to enlarge</span></div>` + this.views.map((_, i) => `<div class="camtile" data-i="${i}"><canvas></canvas><span class="camlabel"></span></div>`).join("");
      this.el.querySelector(".campts").onchange = (ev) => {
        localStorage.setItem("camPoints", ev.target.checked ? "1" : "0");
        this.update({ points: ev.target.checked });
      };
      this.tiles = [...this.el.querySelectorAll(".camtile")].map((tile, i) => {
        tile.querySelector(".camlabel").textContent = String(this.views[i].sensor ?? "").replace("CAM_", "").replace(/_/g, " ").toLowerCase();
        return { tile, canvas: tile.querySelector("canvas"), view: this.views[i], img: null };
      });
      for (const t of this.tiles) {
        t.tile.onclick = () => { t.tile.classList.toggle("big"); this.redraw(); };
        loadImage(t.view.file).then((img) => { if (token === this.token) { t.img = img; this.drawTile(t); } })
          .catch(() => { if (token === this.token) t.tile.classList.add("missing"); });
      }
      this.decodePoints();
    }

    update(settings) {
      const channel = this.settings.channel;
      Object.assign(this.settings, settings);
      if (this.settings.channel !== channel) this.decodePoints();
      this.redraw();
    }

    decodePoints() {
      this.xyz = null;
      const buf = this.frame && this.frame.points;
      if (!buf) return;
      const layout = PointColors.layout(this.frame.meta), size = layout.stride;
      const channel = Math.max(0, Math.min(this.settings.channel || 0, layout.channels.length - 1));
      const view = new DataView(buf), n = buf.byteLength / size;
      const xyz = new Float32Array(n * 3), intensity = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        xyz[i * 3] = view.getInt16(i * size, true) / 100;
        xyz[i * 3 + 1] = view.getInt16(i * size + 2, true) / 100;
        xyz[i * 3 + 2] = view.getInt16(i * size + 4, true) / 100;
        intensity[i] = view.getUint8(i * size + 6 + channel) / 255;
      }
      this.xyz = xyz;
      this.intensity = intensity;
      this.region = PointColors.region(this.frame.meta);
      this.ranges = PointColors.ranges(buf, layout, channel);
    }

    redraw() {
      for (const t of this.tiles) if (t.img) this.drawTile(t);
    }

    drawTile(t) {
      const { canvas, view, img } = t;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(t.tile.clientWidth * dpr));
      const h = Math.round((w * view.height) / view.width);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, w, h);
      const s = w / view.width;
      const P = view.projection;
      const proj = (x, y, z) => [P[0] * x + P[1] * y + P[2] * z + P[3], P[4] * x + P[5] * y + P[6] * z + P[7], P[8] * x + P[9] * y + P[10] * z + P[11]];
      const st = this.settings;

      if (st.points && this.xyz) {
        // ~1 CSS pixel (up to 1.6 on an enlarged image), semi-transparent so the image stays readable
        const xyz = this.xyz, r = dpr * Math.min(1.6, Math.max(0.8, w / dpr / 700)) * ((st.size || 2) / 2); // scaled by the viewer's point size
        ctx.globalAlpha = 0.7;
        for (let i = 0; i < xyz.length; i += 3) {
          const [u, v, d] = proj(xyz[i], xyz[i + 1], xyz[i + 2]);
          if (d < NEAR) continue;
          const px = (u / d) * s, py = (v / d) * s;
          if (px < 0 || py < 0 || px >= w || py >= h) continue;
          const outside = !PointColors.inside(this.region, xyz[i], xyz[i + 1]);
          ctx.fillStyle = PointColors.css(st.mode, this.ranges, xyz[i], xyz[i + 1], xyz[i + 2], this.intensity[i / 3], outside);
          ctx.fillRect(px - r / 2, py - r / 2, r, r);
        }
        ctx.globalAlpha = 1;
      }

      const keep = (b) => !st.classes || st.classes.has(b.c);
      const drawBox = (b, color, width) => {
        const k = b.k, c = [];
        for (let i = 0; i < 8; i++) c.push(proj(k[i * 3] / 100, k[i * 3 + 1] / 100, k[i * 3 + 2] / 100));
        ctx.strokeStyle = color;
        ctx.lineWidth = width * dpr;
        ctx.beginPath();
        let any = false;
        for (const [a, e] of EDGES) {
          let p = c[a], q = c[e];
          if (p[2] < NEAR && q[2] < NEAR) continue;
          // Clip the edge at the near plane (projection is linear in homogeneous coordinates)
          if (p[2] < NEAR || q[2] < NEAR) {
            const f = (NEAR - p[2]) / (q[2] - p[2]);
            const m = [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]), NEAR];
            if (p[2] < NEAR) p = m; else q = m;
          }
          ctx.moveTo((p[0] / p[2]) * s, (p[1] / p[2]) * s);
          ctx.lineTo((q[0] / q[2]) * s, (q[1] / q[2]) * s);
          any = true;
        }
        if (any) ctx.stroke();
      };
      const boxes = (this.frame && this.frame.boxes) || {};
      if (st.gt) for (const b of boxes.gt || []) if (keep(b)) drawBox(b, b.col || "#2fd65a", b.col === "#ffffff" ? 3 : 1.6);
      if (st.det) for (const b of boxes.det || []) {
        if (b.s < st.minScore || !keep(b)) continue;
        ctx.globalAlpha = 0.45 + 0.55 * Math.min(1, b.s);
        drawBox(b, b.col || "#ff8a3d", 1.6);
        ctx.globalAlpha = 1;
      }
    }
  }

  window.CameraViews = CameraViews;
})();
