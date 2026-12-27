/* What a custom view has of expmgr (README, Custom views). The server puts this script into the view's document, before
   the view's own code; the page around the view answers it (web/js/views.js). Protocol version 1, read-only. */
window.expmgr = (() => {
  const AT_ONCE = 32; // requests on the way; the page ends a view that sends it more than it can answer
  const waiting = new Map(), queue = [], alone = window.parent === window;
  let last = 0;
  // The page checks which frame a message comes from; this origin is "null", which names none
  const send = (message) => window.parent.postMessage({ expmgr: 1, ...message }, "*");
  const ask = (method, params) => new Promise((resolve, reject) => {
    if (alone) return reject(new Error("a view gets its data on an experiment's page only"));
    queue.push({ method, params, resolve, reject });
    next();
  });
  const next = () => {
    while (queue.length && waiting.size < AT_ONCE) {
      const { method, params, ...request } = queue.shift();
      try { send({ type: "request", id: ++last, method, params }); waiting.set(last, request); } catch (err) { request.reject(err); }
    }
  };
  addEventListener("message", (ev) => {
    const m = ev.data, request = m?.expmgr === 1 && m.type === "response" && ev.source === window.parent && waiting.get(m.id);
    if (!request) return;
    waiting.delete(m.id);
    if (m.error === undefined) request.resolve(m.result); else request.reject(new Error(m.error));
    next();
  });
  const failed = (error) => { if (!alone) send({ type: "error", message: String(error?.message ?? error) }); };
  addEventListener("error", (ev) => failed(ev.error ?? ev.message));
  addEventListener("unhandledrejection", (ev) => failed(ev.reason));
  return Object.freeze({
    version: 1,
    // {experiments: [name], media_types: [the view's], theme: "light" | "dark", width, height}
    context: () => ask("context"),
    // [{experiment, id, media_type, key, step, wall_time, meta, bytes}], the newest steps first
    listArtifacts: ({ experiment, media_type } = {}) => ask("listArtifacts", { experiment, media_type }),
    // The ArrayBuffer of an entry of that list
    fetchArtifact: ({ experiment, id }) => ask("fetchArtifact", { experiment, id }),
    // Something is drawn: a view that never says so is taken for broken
    ready: () => { if (!alone) send({ type: "ready" }); },
  });
})();
