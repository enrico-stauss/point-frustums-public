/* WebGL point cloud viewer. The frame's point records (x, y, z int16 in cm, a uint8 per channel named in the meta's
   `channels`, default the intensity, pad to an even size: 8 bytes for one or two channels) are uploaded to the GPU as they arrive (the browser inflates the HTTP deflate encoding), so a 60k point frame costs
   ~480 kB of GPU memory and no per-point JavaScript. Boxes are drawn as lines. Rendering happens only on change
   (camera, settings), not in a loop. Controls: drag = orbit, shift/right drag or two fingers = pan, wheel/pinch = zoom. */
(function () {
  "use strict";

  /* The point colors of the viewer, shared with the camera views (the shader below implements the same): the ramp,
     the robust value ranges of a frame and the ramp position of a point per mode (0 height, 1 the channel
     `settings.channel`, 2 range, 3 gray); points outside the frame's annotated region are dimmed */
  const PointColors = {
    // The records of a frame: the names of its channels and the bytes per point
    layout(meta) {
      const channels = Array.isArray(meta && meta.channels) ? meta.channels : ["intensity"];
      const n = Math.max(1, channels.length);
      return { channels, stride: 6 + n + (n % 2) };
    },
    // The annotated region as an azimuth sector (start and width in rad, counter-clockwise from x), or null (all)
    region(meta) {
      const r = meta && meta.region;
      if (!r || r.kind !== "azimuth_range") return null;
      const start = (r.min_deg * Math.PI) / 180, span = (((r.max_deg - r.min_deg) % 360) + 360) % 360;
      return { start, span: (span * Math.PI) / 180 };
    },
    inside(region, x, y) {
      if (!region) return true;
      const a = (((Math.atan2(y, x) - region.start) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
      return a <= region.span;
    },
    ramp(t) { // dark blue -> cyan -> yellow -> white
      t = Math.max(0, Math.min(1, t));
      const a = [0.15, 0.25, 0.65], b = [0.10, 0.75, 0.85], c = [0.98, 0.85, 0.25], d = [1, 1, 1];
      const mix = (p, q, f) => p.map((v, k) => v + (q[k] - v) * f);
      return t < 0.4 ? mix(a, b, t / 0.4) : t < 0.8 ? mix(b, c, (t - 0.4) / 0.4) : mix(c, d, (t - 0.8) / 0.2);
    },
    // z range for the height coloring and the channel's range (lidar intensities are heavily skewed towards low
    // values): robust percentiles of a sample of the records
    ranges(buffer, layout = { stride: 8 }, channel = 0) {
      const size = layout.stride, view = new DataView(buffer), n = buffer.byteLength / size;
      const zs = [], is = [];
      const every = Math.max(1, Math.floor(n / 4000));
      for (let i = 0; i < n; i += every) {
        zs.push(view.getInt16(i * size + 4, true) / 100);
        is.push(view.getUint8(i * size + 6 + channel) / 255);
      }
      zs.sort((a, b) => a - b);
      is.sort((a, b) => a - b);
      const i0 = is[Math.floor(is.length * 0.01)] ?? 0;
      const i1 = Math.max(is[Math.floor(is.length * 0.99)] ?? 1, i0 + 4 / 255);
      const z0 = zs[Math.floor(zs.length * 0.02)] ?? -2;
      let z1 = zs[Math.floor(zs.length * 0.98)] ?? 2;
      if (z1 - z0 < 0.5) z1 = z0 + 0.5;
      return { z0, z1, i0, i1 };
    },
    // CSS color of a point (x, y, z in m, the channel's value in [0, 1], outside the annotated region or not)
    css(mode, r, x, y, z, intensity, outside = false) {
      if (mode === 3 || outside) return outside ? "rgb(70,72,76)" : "rgb(199,199,199)";
      const t = mode === 0 ? (z - r.z0) / (r.z1 - r.z0)
        : mode === 1 ? Math.sqrt(Math.max(0, Math.min(1, (intensity - r.i0) / (r.i1 - r.i0))))
        : Math.hypot(x, y) / 60;
      const [cr, cg, cb] = PointColors.ramp(t);
      return `rgb(${Math.round(cr * 255)},${Math.round(cg * 255)},${Math.round(cb * 255)})`;
    },
  };
  window.PointColors = PointColors;

  const VS_POINTS = `
    attribute vec3 aPos; attribute float aInt;
    uniform mat4 uMVP; uniform float uSize; uniform int uMode; uniform float uZ0; uniform float uZ1; uniform float uI0; uniform float uI1;
    uniform float uRegion0; uniform float uRegionSpan; // the annotated azimuth sector (span < 0: no region)
    varying vec3 vColor;
    vec3 ramp(float t) {               // dark blue -> cyan -> yellow -> white (readable on the dark background)
      t = clamp(t, 0.0, 1.0);
      vec3 a = vec3(0.15, 0.25, 0.65), b = vec3(0.10, 0.75, 0.85), c = vec3(0.98, 0.85, 0.25), d = vec3(1.0);
      return t < 0.4 ? mix(a, b, t / 0.4) : t < 0.8 ? mix(b, c, (t - 0.4) / 0.4) : mix(c, d, (t - 0.8) / 0.2);
    }
    void main() {
      vec3 p = aPos * 0.01;
      gl_Position = uMVP * vec4(p, 1.0);
      gl_PointSize = uSize;
      float t = uMode == 0 ? (p.z - uZ0) / (uZ1 - uZ0)
              : uMode == 1 ? sqrt(clamp((aInt - uI0) / (uI1 - uI0), 0.0, 1.0))
              : length(p.xy) / 60.0;
      vColor = uMode == 3 ? vec3(0.78) : ramp(t);
      if (uRegionSpan >= 0.0 && mod(atan(p.y, p.x) - uRegion0, 6.2831853) > uRegionSpan) vColor = vec3(0.27, 0.28, 0.3);
    }`;
  const FS_POINTS = `
    precision mediump float; varying vec3 vColor;
    void main() { gl_FragColor = vec4(vColor, 1.0); }`;
  const VS_LINES = `
    attribute vec3 aPos; attribute vec4 aColor; uniform mat4 uMVP; varying vec4 vColor;
    void main() { gl_Position = uMVP * vec4(aPos, 1.0); vColor = aColor; }`;
  const FS_LINES = `
    precision mediump float; varying vec4 vColor;
    void main() { gl_FragColor = vColor; }`;

  // pytorch3d corner order: 0-3 bottom (z=0), 4-7 top; x forward
  const MIN_SPEED = 0.2; // m/s: slower boxes get no velocity arrow
  const EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7],
    [1, 6], [2, 5]]; // the last two: a cross on the front face (x = 1) marks the heading

  function compile(gl, vs, fs) {
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(prog, sh);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    return prog;
  }

  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }

  function lookAt(eye, target, up) {
    const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  }

  function mul(a, b) { // column-major 4x4
    const o = new Array(16).fill(0);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return o;
  }
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

  function hexColor(hex, alpha) {
    const n = parseInt(hex.replace("#", ""), 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha];
  }

  class Viewer {
    constructor(container) {
      this.container = container;
      this.canvas = document.createElement("canvas");
      container.prepend(this.canvas);
      const gl = this.canvas.getContext("webgl", { antialias: true, preserveDrawingBuffer: false });
      if (!gl) throw new Error("WebGL is not available");
      this.gl = gl;
      this.pts = compile(gl, VS_POINTS, FS_POINTS);
      this.lines = compile(gl, VS_LINES, FS_LINES);
      this.pointBuf = gl.createBuffer();
      this.lineBuf = gl.createBuffer();
      this.gridBuf = gl.createBuffer();
      this.regionBuf = gl.createBuffer();
      this.nRegionVerts = 0;
      this.nPoints = 0;
      this.nLineVerts = 0;
      this.settings = { mode: 1, channel: 0, size: 2, gt: true, det: true, velocity: true, minScore: 0.3, classes: null };
      this.cam = { yaw: Math.PI + 0.35, pitch: 0.6, dist: 55, target: [12, 0, 0] };
      this.frame = null;
      this.buildGrid();
      this.bindControls();
      this.ro = new ResizeObserver(() => this.request());
      this.ro.observe(container);
      this.pending = false;
    }

    /* Look at a point of the ground plane from a distance (m) */
    focus(x, y, dist = 18) {
      this.cam.target = [x, y, 0];
      this.cam.dist = dist;
      this.cam.yaw = Math.atan2(y, x) + Math.PI; // from the sensor's side, looking outwards
      this.cam.pitch = 0.75;
      this.request();
    }

    destroy() {
      this.ro.disconnect();
      const ext = this.gl.getExtension("WEBGL_lose_context");
      if (ext) ext.loseContext();
      this.canvas.remove();
    }

    buildGrid() {
      // Range rings every 10 m up to 80 m and the axes at the sensor: scale and orientation
      const v = [];
      const ring = [0.32, 0.34, 0.38, 0.55];
      for (let r = 10; r <= 80; r += 10) {
        const n = 96;
        for (let i = 0; i < n; i++) {
          const a0 = (i / n) * 2 * Math.PI, a1 = ((i + 1) / n) * 2 * Math.PI;
          v.push(r * Math.cos(a0), r * Math.sin(a0), -1.8, ...ring, r * Math.cos(a1), r * Math.sin(a1), -1.8, ...ring);
        }
      }
      v.push(0, 0, 0, 0.93, 0.33, 0.33, 1, 3, 0, 0, 0.93, 0.33, 0.33, 1); // x forward (red)
      v.push(0, 0, 0, 0.33, 0.85, 0.4, 1, 0, 3, 0, 0.33, 0.85, 0.4, 1); // y left (green)
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
      this.nGridVerts = v.length / 7;
    }

    /* frame: {points: ArrayBuffer of records, boxes: {gt: [...], det: [...]}, meta} */
    setFrame(frame) {
      const gl = this.gl;
      this.frame = frame;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
      gl.bufferData(gl.ARRAY_BUFFER, frame.points, gl.STATIC_DRAW);
      this.layout = PointColors.layout(frame.meta);
      this.region = PointColors.region(frame.meta);
      this.nPoints = frame.points.byteLength / this.layout.stride;
      this.ranges = null;
      this.buildRegion();
      this.buildBoxes();
      this.request();
    }

    update(settings) {
      if ("channel" in settings && settings.channel !== this.settings.channel) this.ranges = null;
      Object.assign(this.settings, settings);
      this.buildBoxes();
      this.request();
    }

    /* The area outside the annotated region (detections there are not evaluated): its two edges and a radial hatch
       over it, on the ground up to 80 m */
    buildRegion() {
      const v = [], reg = this.region, edge = [0.85, 0.55, 0.25, 0.9], hatch = [0.5, 0.5, 0.55, 0.3];
      const ray = (a, color) => v.push(0, 0, -1.8, ...color, 80 * Math.cos(a), 80 * Math.sin(a), -1.8, ...color);
      if (reg) {
        const outside = 2 * Math.PI - reg.span, steps = Math.floor(outside / (Math.PI / 18));
        for (let k = 1; k < steps; k++) ray(reg.start + reg.span + (k * outside) / steps, hatch);
        ray(reg.start, edge);
        ray(reg.start + reg.span, edge);
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.regionBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
      this.nRegionVerts = v.length / 7;
    }

    buildBoxes() {
      if (!this.frame) return;
      const s = this.settings, v = [];
      const add = (box, color) => {
        const k = box.k;
        for (const [a, b] of EDGES) {
          v.push(k[a * 3] / 100, k[a * 3 + 1] / 100, k[a * 3 + 2] / 100, ...color);
          v.push(k[b * 3] / 100, k[b * 3 + 1] / 100, k[b * 3 + 2] / 100, ...color);
        }
        if (s.velocity && box.v) arrow(box, color);
      };
      /* The velocity (`v`, cm/s): an arrow from the centre of the box to where it is in 1 s, at half its height; slower
         than MIN_SPEED (parked, noise) none */
      const arrow = (box, color) => {
        const vx = box.v[0] / 100, vy = box.v[1] / 100, speed = Math.hypot(vx, vy);
        if (speed < MIN_SPEED) return;
        const k = box.k, c = [0, 0, 0];
        for (let i = 0; i < 8; i++) for (let j = 0; j < 3; j++) c[j] += k[i * 3 + j] / 800;
        const tip = [c[0] + vx, c[1] + vy, c[2]];
        v.push(...c, ...color, ...tip, ...color);
        // The head: two strokes back from the tip, 25° off the direction
        const head = Math.min(0.6, 0.3 * speed), ux = vx / speed, uy = vy / speed;
        for (const sign of [1, -1]) {
          const cos = Math.cos(0.44), sin = sign * Math.sin(0.44);
          v.push(...tip, ...color, tip[0] - head * (ux * cos - uy * sin), tip[1] - head * (uy * cos + ux * sin), tip[2], ...color);
        }
      };
      const keep = (b) => !s.classes || s.classes.has(b.c);
      // A box outside the annotated region (by its centre: corners 0 and 6 are opposite) is drawn gray and faint: it is
      // not evaluated
      const outside = (b) => !PointColors.inside(this.region, (b.k[0] + b.k[18]) / 200, (b.k[1] + b.k[19]) / 200);
      const color = (b, hex, alpha) => (outside(b) ? [0.55, 0.56, 0.6, 0.3] : hexColor(b.col || hex, alpha));
      // A box may bring its own color (`col`, hex; `a`: alpha of a target box), e.g. two runs in one frame
      if (s.gt) for (const b of this.frame.boxes.gt || []) if (keep(b)) add(b, color(b, "#2fd65a", b.a ?? 1));
      if (s.det) {
        for (const b of this.frame.boxes.det || []) {
          if (b.s < s.minScore || !keep(b)) continue;
          add(b, color(b, "#ff8a3d", 0.35 + 0.65 * Math.min(1, b.s)));
        }
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
      this.nLineVerts = v.length / 7;
    }

    counts() {
      if (!this.frame) return { gt: 0, det: 0 };
      const s = this.settings, keep = (b) => !s.classes || s.classes.has(b.c);
      return {
        gt: (this.frame.boxes.gt || []).filter(keep).length,
        det: (this.frame.boxes.det || []).filter((b) => b.s >= s.minScore && keep(b)).length,
      };
    }

    setView(name) {
      if (name === "bev") Object.assign(this.cam, { pitch: Math.PI / 2 - 0.001, yaw: Math.PI, dist: 110, target: [0, 0, 0] });
      else Object.assign(this.cam, { yaw: Math.PI + 0.35, pitch: 0.6, dist: 55, target: [12, 0, 0] });
      this.request();
    }

    request() {
      if (this.pending) return;
      this.pending = true;
      requestAnimationFrame(() => { this.pending = false; this.render(); });
    }

    render() {
      const gl = this.gl, dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = this.container.clientWidth, H = this.container.clientHeight;
      if (!W || !H) return;
      if (this.canvas.width !== Math.round(W * dpr) || this.canvas.height !== Math.round(H * dpr)) {
        this.canvas.width = Math.round(W * dpr);
        this.canvas.height = Math.round(H * dpr);
      }
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.clearColor(0.05, 0.06, 0.07, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      const c = this.cam;
      const eye = [
        c.target[0] + c.dist * Math.cos(c.pitch) * Math.cos(c.yaw),
        c.target[1] + c.dist * Math.cos(c.pitch) * Math.sin(c.yaw),
        c.target[2] + c.dist * Math.sin(c.pitch),
      ];
      // The eye sits at the angle yaw around the target (yaw = pi: behind the sensor, looking along +x); seen from
      // straight above, the screen's up is the viewing direction
      const up = c.pitch > Math.PI / 2 - 0.01 ? [Math.cos(c.yaw + Math.PI), Math.sin(c.yaw + Math.PI), 0] : [0, 0, 1];
      const mvp = mul(perspective(0.9, W / H, 0.5, 2000), lookAt(eye, c.target, up));

      // points
      if (this.nPoints) {
        const size = this.layout.stride, channel = Math.min(this.settings.channel, this.layout.channels.length - 1);
        if (!this.ranges) this.ranges = PointColors.ranges(this.frame.points, this.layout, Math.max(0, channel));
        gl.useProgram(this.pts);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
        const aPos = gl.getAttribLocation(this.pts, "aPos"), aInt = gl.getAttribLocation(this.pts, "aInt");
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 3, gl.SHORT, false, size, 0);
        gl.enableVertexAttribArray(aInt);
        gl.vertexAttribPointer(aInt, 1, gl.UNSIGNED_BYTE, true, size, 6 + Math.max(0, channel));
        gl.uniformMatrix4fv(gl.getUniformLocation(this.pts, "uMVP"), false, mvp);
        gl.uniform1f(gl.getUniformLocation(this.pts, "uSize"), this.settings.size * dpr);
        gl.uniform1i(gl.getUniformLocation(this.pts, "uMode"), this.settings.mode);
        for (const k of ["z0", "z1", "i0", "i1"]) gl.uniform1f(gl.getUniformLocation(this.pts, "u" + k.toUpperCase()), this.ranges[k]);
        gl.uniform1f(gl.getUniformLocation(this.pts, "uRegion0"), this.region ? this.region.start : 0);
        gl.uniform1f(gl.getUniformLocation(this.pts, "uRegionSpan"), this.region ? this.region.span : -1);
        gl.drawArrays(gl.POINTS, 0, this.nPoints);
        gl.disableVertexAttribArray(aInt);
      }
      // grid and boxes
      gl.useProgram(this.lines);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lines, "uMVP"), false, mvp);
      const lPos = gl.getAttribLocation(this.lines, "aPos"), lCol = gl.getAttribLocation(this.lines, "aColor");
      for (const [buf, n] of [[this.gridBuf, this.nGridVerts], [this.regionBuf, this.nRegionVerts], [this.lineBuf, this.nLineVerts]]) {
        if (!n) continue;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.enableVertexAttribArray(lPos);
        gl.vertexAttribPointer(lPos, 3, gl.FLOAT, false, 28, 0);
        gl.enableVertexAttribArray(lCol);
        gl.vertexAttribPointer(lCol, 4, gl.FLOAT, false, 28, 12);
        gl.drawArrays(gl.LINES, 0, n);
      }
      gl.disable(gl.BLEND);
    }

    bindControls() {
      const el = this.container, pointers = new Map();
      let last = null, pinch = null;
      const pan = (dx, dy) => {
        const c = this.cam, s = c.dist / 600;
        // In the ground plane: forward f (from the eye towards the target) and screen right r = f x z
        const fx = -Math.cos(c.yaw), fy = -Math.sin(c.yaw), rx = fy, ry = -fx;
        // The scene follows the finger: dragging right moves the target left, dragging down moves it forward
        c.target[0] += -rx * dx * s + fx * dy * s;
        c.target[1] += -ry * dx * s + fy * dy * s;
        this.request();
      };
      el.addEventListener("contextmenu", (e) => e.preventDefault());
      el.addEventListener("pointerdown", (e) => {
        // The first finger of a new gesture: forget fingers whose end was never reported (Safari drops pointerup for a
        // touch that slides off the edge; such a ghost made one finger pinch and two fingers rotate until a reload)
        if (e.isPrimary) { pointers.clear(); pinch = null; }
        el.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        last = { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey };
        if (pointers.size === 2) {
          const [a, b] = [...pointers.values()];
          pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), cx: (a.x + b.x) / 2, cy: (a.y + b.y) / 2, dist: this.cam.dist };
        }
      });
      el.addEventListener("pointermove", (e) => {
        if (!pointers.has(e.pointerId)) return;
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (pointers.size === 2 && pinch) {
          const [a, b] = [...pointers.values()];
          const d = Math.hypot(a.x - b.x, a.y - b.y), cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2;
          this.cam.dist = Math.max(3, Math.min(600, pinch.dist * (pinch.d / Math.max(1, d))));
          pan(cx - pinch.cx, cy - pinch.cy);
          pinch.cx = cx; pinch.cy = cy;
          return;
        }
        if (!last) return;
        const dx = e.clientX - last.x, dy = e.clientY - last.y;
        last.x = e.clientX; last.y = e.clientY;
        if (last.button === 2 || last.shift) pan(dx, dy);
        else {
          this.cam.yaw -= dx * 0.008;
          this.cam.pitch = Math.max(0.02, Math.min(Math.PI / 2 - 0.001, this.cam.pitch + dy * 0.008));
          this.request();
        }
      });
      const up = (e) => {
        pointers.delete(e.pointerId);
        if (pointers.size < 2) pinch = null;
        if (pointers.size === 0) last = null;
        else { const p = [...pointers.values()][0]; last = { x: p.x, y: p.y, button: 0 }; }
      };
      el.addEventListener("pointerup", up);
      el.addEventListener("pointercancel", up);
      el.addEventListener("lostpointercapture", up);
      el.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.cam.dist = Math.max(3, Math.min(600, this.cam.dist * Math.exp(e.deltaY * 0.0012)));
        this.request();
      }, { passive: false });
    }
  }

  window.PointViewer = Viewer;
})();
