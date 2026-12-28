"""
The Images tab and a change of tab end to end: the real web UI (index.html and its router) served with a stub API,
driven in headless Chrome (tools/expmgr/dev/browser.py). Skipped without Chrome; no expmgr binary or run state is needed.
"""

import base64
import functools
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPMGR = os.path.join(REPO, "tools", "expmgr")
WEB = os.path.join(EXPMGR, "web")
BROWSER = os.path.join(EXPMGR, "dev", "browser.py")
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

# Two compared runs beside the lead one. The lead logs several images per step (validation samples A and B) and one
# training image, so the kind selector offers "All". `other` has both samples at step 100; `third` never logged
# sample B or D and holds a validation image closer in kind but further in progress than its training image.
IMAGES = {
    "group/lead": [
        {"id": 1, "tag": "Val Sample: A", "step": 100, "bytes": 1},
        {"id": 2, "tag": "Val Sample: B", "step": 100, "bytes": 1},
        {"id": 3, "tag": "Val Sample: A", "step": 200, "bytes": 1},
        {"id": 5, "tag": "Train Sample: None", "step": 8000, "bytes": 1},
        {"id": 4, "tag": "Val Sample: D", "step": 9350, "bytes": 1},
    ],
    "group/other": [
        {"id": 11, "tag": "Val Sample: A", "step": 100, "bytes": 1},
        {"id": 12, "tag": "Val Sample: B", "step": 100, "bytes": 1},
        {"id": 13, "tag": "Val Sample: A", "step": 150, "bytes": 1},
    ],
    "group/third": [
        {"id": 31, "tag": "Val Sample: A", "step": 7480, "bytes": 1},
        {"id": 32, "tag": "Train Sample: X", "step": 8000, "bytes": 1},
    ],
}
EXPERIMENTS = {
    name: {
        "id": name,
        "name": name,
        "group": "group",
        "kind": "managed",
        "status": "finished",
        "branch": f"exp/{name}",
        "progress": {"steps_per_epoch": None},
        "metrics_db": True,
        "alive": False,
    }
    for name in IMAGES
}
COMPARE = {"group/lead": ["group/other", "group/third"]}
FRAME = {"id": 1, "tag": "val/A", "step": 100, "epoch": 0, "sample": "A", "n_points": 2, "bytes": 16, "source": "run"}
# Seconds until the stub answers, by the last part of the path. The Overview asks for the first two one after the other,
# the Point clouds tab at once: opened while the Overview loads, it is drawn and waits for its points when the Overview
# goes on
DELAYS = {"job-kinds": 1, "checkpoints": 1, "points": 2.5}
# Seconds between the headers of an answer and its body, by the last part of the path
BODY_DELAYS = {}
LEDGER = {"experiment": "group/other", "file": "l.db", "bytes": 1, "meta": {"ckpt": "c", "epoch": 0, "split": "val"}}
# What the pages without state of their own here ask for
EMPTY = {
    "/api/job-kinds": [],
    "/api/environments": {},
    "/api/datasets": [],
    "/api/jobs": [],
    "/api/ledgers": [LEDGER],
    "/api/sessions": {"sessions": [], "user": "carol", "admin": True, "allow": [], "can_pair": False},
    "/api/storage": {"experiments": [], "ignored_runs": [], "disk_free": 0},
    "/api/views": [{"id": "v", "title": "V", "media_types": ["toy/table@v1"], "supports_compare": True, "error": None}],
    "/api/compare": {"group/lead": {"series": {"lr-Adam": [[0, 0, 1.0], [1, 1, 0.5]]}, "steps_per_epoch": None}},
}


def _chrome():
    sys.path.insert(0, os.path.dirname(BROWSER))
    try:
        from browser import find_chrome  # pylint: disable=import-outside-toplevel,import-error
    finally:
        sys.path.pop(0)
    path = find_chrome()
    return path if path and os.path.exists(path) else None


class _Server(http.server.ThreadingHTTPServer):
    # Chrome opens 6 connections at once, and a new one for each file. Of the default, 5 may wait: Windows refuses the next
    request_queue_size = 128


class _Handler(http.server.SimpleHTTPRequestHandler):
    """The web directory as files, plus the API routes the Images route of the app calls."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if path.startswith("/api/"):
            return self._api(path)
        super().do_GET()

    def do_DELETE(self):
        """The guard: the point clouds belong to another user. What `other` has only an admin may delete."""
        url = urllib.parse.urlsplit(self.path)
        if url.path.startswith("/api/experiments/group/other/"):
            whose = "group/other belongs to alice (you are bob)"
            return self._json({"error": f"{whose}: only the owner or an admin (carol) can delete it"}, 403)
        if "/pointclouds" in url.path and "force=1" not in url.query.split("&"):
            return self._json({"error": "group/lead belongs to alice (you are bob)\nto delete it anyway: --force"}, 423)
        return self._json({"deleted": 1})

    def _json(self, obj, status=200):
        self._bytes(json.dumps(obj).encode(), "application/json", status)

    def _bytes(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        time.sleep(BODY_DELAYS.get(self.path.rsplit("/", 1)[-1], 0))
        self.wfile.write(body)

    def _api(self, path):
        parts = path.strip("/").split("/")[2:]  # without api and the group
        time.sleep(DELAYS.get(path.rsplit("/", 1)[-1], 0))
        if path in EMPTY:
            return self._json(EMPTY[path])
        if path == "/api/views/v/document":
            return self._bytes(b"<!doctype html>", "text/html")
        if path == "/api/system":
            return self._json(
                {
                    "project": {"summary": [], "jobs": []},
                    "queue": [],
                    "active": [],
                    "interrupted": [],
                    "external_processes": [],
                    "legacy_running": [],
                }
            )
        if path == "/api/groups":
            return self._json([])
        if path == "/api/hosts":
            return self._json([])
        if path == "/api/experiments":
            return self._json(list(EXPERIMENTS.values()))
        if len(parts) >= 2 and f"group/{parts[1]}" in EXPERIMENTS:
            name = f"group/{parts[1]}"
            if len(parts) == 2:
                return self._json(EXPERIMENTS[name])
            if parts[2] == "view":
                return self._json({"compare": COMPARE.get(name, [])})
            if parts[2] == "tags":
                return self._json([{"name": "lr-Adam"}])
            if parts[2] == "artifacts":
                types = {"toy/table@v1": 1} if name == "group/lead" else {}
                return self._json({"types": types, "skipped": None, "artifacts": []})
            if parts[2] == "diff":
                return self._json({"code": "", "config": "", "base_commit": ""})
            if parts[2] == "checkpoints":
                return self._json([])
            if parts[2] == "render-info":
                return self._json({"error": "no checkpoint"})
            if parts[2] == "pointclouds":
                if len(parts) == 3:
                    return self._json([FRAME])
                if parts[4] == "boxes":
                    return self._json({"boxes": {}, "meta": {}, "n_points": FRAME["n_points"]})
                return self._bytes(bytes(FRAME["bytes"]), "application/octet-stream")
            if parts[2] == "images" and len(parts) == 3:
                return self._json(IMAGES[name])
            if parts[2] == "images" and len(parts) == 4:
                return self._bytes(PIXEL, "image/png")
        return self._json({"error": "not found"}, 404)


@pytest.fixture
def web_server():
    if _chrome() is None:
        pytest.skip("needs Chrome")
    httpd = _Server(("127.0.0.1", 0), functools.partial(_Handler, directory=WEB))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _when(selector: str, action: str, timeout: float = 30) -> dict:
    """Wait until `selector` matches, then evaluate `action` with the element as `el`."""
    return {
        "eval": f"""new Promise((ok) => {{ const t0 = Date.now(); const tick = () => {{
          const el = document.querySelector({json.dumps(selector)});
          if (el) ok((() => {{ {action} }})());
          else if (Date.now() - t0 > {timeout * 1000}) ok('absent: ' + location.hash + ' ' + document.body.innerText.slice(0, 300));
          else setTimeout(tick, 200); }}; tick(); }})""",
        "settle": 0.5,
    }


# The chosen image of each panel (by id) and the three captions
SNAP = {
    "eval": """(() => { const id = (k) => { const m = (document.querySelector('#gal-img' + k)?.dataset.want || '')
      .match(/(\\d+)$/); return m ? +m[1] : null; }; const c = (k) => document.querySelector('#gal-cap' + k)?.textContent;
      return JSON.stringify({lead: id(0), other: id(1), third: id(2), caps: [c(0), c(1), c(2)]}); })()""",
    "settle": 0.5,
}
PREV = {"eval": "document.querySelector('#img-prev').click(); 1", "settle": 0.5}


def test_images_gallery_compares_the_same_sample(web_server, tmp_path):
    """Ensure that the compared runs of the Images tab show the lead view's sample at the same or the closest step,
    flag a fallback to another sample in the caption, and never fall back to another image kind."""
    steps = [
        {"device": "desktop"},
        {"goto": f"{web_server}/index.html#/exp/group/lead/images", "settle": 4},
        _when("#gal-cap2", "return 1;"),  # all three panels rendered
        SNAP,  # lead: sample D at step 9350 (the newest image)
        PREV,
        SNAP,  # lead: the training image at step 8000
        PREV,
        SNAP,  # lead: sample A at step 200
        PREV,
        SNAP,  # lead: sample B at step 100
        PREV,
        SNAP,  # lead: sample A at step 100
    ]
    path = tmp_path / "script.json"
    path.write_text(json.dumps(steps), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    snaps = []
    for line in result.stdout.splitlines():
        if not line.startswith("eval: "):
            continue
        value = json.loads(line[len("eval: ") :])  # SNAP returns a JSON string, hence the second parse
        if isinstance(value, str) and value.startswith("{"):
            value = json.loads(value)
        if isinstance(value, dict) and "caps" in value:
            snaps.append(value)
    assert len(snaps) == 5, result.stdout

    # Sample D is missing everywhere: both panels fall back, `third` stays with its validation image (id 31), not the
    # closer-in-progress training image (id 32), and both captions say so
    assert (snaps[0]["lead"], snaps[0]["other"], snaps[0]["third"]) == (4, 13, 31), snaps[0]
    assert all("other sample" in c for c in snaps[0]["caps"][1:]), snaps[0]["caps"]

    # A training image as lead: `third` falls back within the training kind (id 32, same progress) and says "other
    # sample" even though the progress matches exactly
    assert (snaps[1]["lead"], snaps[1]["other"], snaps[1]["third"]) == (5, 13, 32), snaps[1]
    assert "other sample" in snaps[1]["caps"][2] and "same progress" in snaps[1]["caps"][2], snaps[1]["caps"][2]

    # Sample A at step 200: `other` takes its closest image of sample A (id 13) without any fallback hint
    assert (snaps[2]["lead"], snaps[2]["other"], snaps[2]["third"]) == (3, 13, 31), snaps[2]
    assert all("other sample" not in c for c in snaps[2]["caps"]), snaps[2]["caps"]

    # Sample B at step 100: `other` switches to sample B's image of the same step (id 12), not the first image of the
    # step (id 11, sample A) as before; `third` lacks B and flags the fallback
    assert (snaps[3]["lead"], snaps[3]["other"], snaps[3]["third"]) == (2, 12, 31), snaps[3]
    assert snaps[3]["caps"][1].endswith("B · same progress"), snaps[3]["caps"][1]
    assert "other sample" not in snaps[3]["caps"][1] and "other sample" in snaps[3]["caps"][2], snaps[3]["caps"]

    # Sample A at step 100: both panels take sample A's image, `other` at the same step and `third` at its closest,
    # without a fallback hint; the caption counts the images of that sample only
    assert (snaps[4]["lead"], snaps[4]["other"], snaps[4]["third"]) == (1, 11, 31), snaps[4]
    assert all("other sample" not in c for c in snaps[4]["caps"]), snaps[4]["caps"]
    assert snaps[4]["caps"][1].startswith("1 / 2 of this sample · "), snaps[4]["caps"][1]


def test_page_left_while_it_loads_does_not_replace_the_next_one(web_server, tmp_path):
    """Ensure that the Point clouds tab, opened while the Overview still loads, stays on the page when the Overview's
    answers arrive (its elements are gone then, and its error replaced the new page)."""
    page = """JSON.stringify({error: document.querySelector('.msg.err')?.innerText ?? null,
      tab: document.querySelector('.tabs a.active')?.innerText, modes: document.querySelectorAll('#pc-mode option').length})"""
    steps = [
        {"device": "phone"},
        {"goto": f"{web_server}/index.html#/exp/group/lead/overview", "settle": 0},
        _when(".tabs a[href$=pointclouds]", "el.click(); return 1;"),
        _when("#pc-counts:not(:empty)", "return 1;"),  # the frame is shown
        {"eval": page},
    ]
    path = tmp_path / "script.json"
    path.write_text(json.dumps(steps), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False
    )
    evals = [line[len("eval: ") :] for line in result.stdout.splitlines() if line.startswith("eval: ")]
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(json.loads(evals[-1])) == {"error": None, "tab": "Point clouds", "modes": 4}, result.stdout


@pytest.mark.parametrize("button", ["#pc-del", "#pc-del-tag"])
def test_deleting_anothers_point_clouds_asks_first(web_server, tmp_path, button):
    """Ensure that the deletion of another user's point clouds ends with a note when it is not forced, not with an uncaught
    error, and is done when it is."""
    toast = "return document.querySelector('.toast').textContent;"
    gone = {"until": "!document.querySelector('.toast')"}
    steps = [
        {"device": "desktop"},
        {"goto": f"{web_server}/index.html#/exp/group/lead/pointclouds", "settle": 0},
        _when("#pc-counts:not(:empty)", "window.confirm = () => true; return 1;"),
        _when(button, "el.click(); return 1;"),
        _when("#force-no", "const text = el.closest('dialog').innerText; el.click(); return text;"),
        _when(".toast", toast),
        gone,
        _when(button, "el.click(); return 1;"),
        _when("#force-yes", "el.click(); return 1;"),
        _when(".toast", toast),
    ]
    evals = _evals(steps, tmp_path)
    assert "belongs to alice" in evals[2] and "Delete it anyway" in evals[2], evals
    assert evals[3] == "Nothing was changed", evals
    assert evals[-1] in ("Frame deleted", "1 frames deleted"), evals


@pytest.mark.parametrize(
    "page, ready, button",
    [
        ("exp/group/other/pointclouds", "#pc-counts:not(:empty)", "#pc-del"),
        ("exp/group/other/pointclouds", "#pc-counts:not(:empty)", "#pc-del-tag"),
        ("duel", "[data-del-ledger]", "[data-del-ledger]"),
    ],
)
def test_what_only_an_admin_may_delete_offers_no_force(web_server, tmp_path, page, ready, button):
    """Ensure that a refusal which forcing does not help is shown with its whole reason, without a button to force it and
    without an uncaught error."""
    steps = [
        {"device": "desktop"},
        {"goto": f"{web_server}/index.html#/{page}", "settle": 0},
        _when(ready, "window.confirm = () => true; return 1;"),
        _when(button, "el.click(); return 1;"),
        _when("dialog[open]", "return [el.innerText, [...el.querySelectorAll('button')].map((b) => b.innerText)];"),
        {"eval": "document.querySelectorAll('dialog[open], .toast').length"},
        _when("dialog[open] pre", "return el.scrollWidth <= el.clientWidth;"),
    ]
    text, buttons = (evals := _evals(steps, tmp_path))[2]
    assert "group/other belongs to alice (you are bob): only the owner or an admin (carol) can delete" in text, evals
    assert buttons == ["Copy", "Close"] and evals[3:] == [1, True], evals


def test_the_system_page_tells_an_admin(web_server, tmp_path):
    """Ensure that the System page says beside the user's name that they are an admin."""
    steps = [
        {"device": "desktop"},
        {"goto": f"{web_server}/index.html#/system", "settle": 0},
        _when("#sys h3 .faint", "return el.textContent;"),
    ]
    assert _evals(steps, tmp_path) == ["you are carol (admin), says the proxy"]


def _evals(steps: list[dict], tmp_path) -> list:
    """What the steps evaluate to, without an uncaught error. (Chrome itself logs each refused request, which makes the
    exit code 1.)"""
    path = tmp_path / "script.json"
    path.write_text(json.dumps(steps), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False
    )
    assert "ERROR exception" not in result.stdout, result.stdout + result.stderr
    return [json.loads(line[len("eval: ") :]) for line in result.stdout.splitlines() if line.startswith("eval: ")]


# Leaves each page for the Code tab (which has no timers and no charts), first with its first round of requests, then with
# its second and so on, and last once it is loaded. Lists what went on afterwards: another page drawn over the tab,
# timers, chart observers, the listener of a custom view. The page is left as it asks, not after a time, so a slow machine
# leaves it at the same points
LEAVE = """(async () => {
  const CODE = '#/exp/group/lead/code';
  const timers = new Set(), charts = new Set(), views = new Set(), wait = (ms) => new Promise((done) => setTimeout(done, ms));
  // The UI has started (window.expmgr is its last line): the timer of its header is no page's
  while (!window.expmgr || !document.querySelector('.tabs a.active')) await wait(20);
  const { fetch, setInterval, clearInterval, addEventListener, removeEventListener } = window;
  let round = 0, leaveAt = 0, asking = false, pending = 0, last = 0;
  window.fetch = async (...args) => {
    if (!asking) { // the requests sent together are one round
      asking = true;
      setTimeout(() => { asking = false; }, 0);
      if (++round === leaveAt) location.hash = CODE;
    }
    pending++;
    try { // until the body is there: on a slow machine it comes well after the headers
      const r = await fetch(...args);
      await r.clone().arrayBuffer();
      await wait(50);
      return r;
    } finally { pending--; last = performance.now(); }
  };
  window.setInterval = (...args) => { const id = setInterval(...args); timers.add(id); return id; };
  window.clearInterval = (id) => { timers.delete(id); clearInterval(id); };
  window.addEventListener = (type, f, ...rest) => { if (type === 'message') views.add(f); addEventListener(type, f, ...rest); };
  window.removeEventListener = (type, f, ...rest) => { if (type === 'message') views.delete(f); removeEventListener(type, f, ...rest); };
  window.ResizeObserver = class extends ResizeObserver {
    observe(...args) { charts.add(this); super.observe(...args); }
    disconnect() { charts.delete(this); super.disconnect(); }
  };
  const tab = () => document.querySelector('.tabs a.active')?.innerText;
  // Until the page asks for nothing more, and the Code tab is drawn if it is the one shown (10 s: another page is there)
  const open = async (hash) => {
    const start = last = performance.now();
    location.hash = hash;
    const undrawn = () => location.hash === CODE && tab() !== 'Code' && performance.now() - start < 10000;
    do await wait(20); while (pending || performance.now() - last < 300 || undrawn());
  };
  const found = [], rounds = {};
  let most = 0, framed = 0;
  for (const page of PAGES) for (let k = 1, loaded = false; !loaded; k++) {
    round = 0;
    leaveAt = k;
    await open(page);
    loaded = location.hash !== CODE;
    if (loaded) {
      most = Math.max(most, charts.size);
      framed = Math.max(framed, views.size);
      rounds[page] = k - 1;
      leaveAt = 0;
      await open(CODE);
    }
    if (tab() !== 'Code' || location.hash !== CODE || timers.size || charts.size || views.size)
      found.push(`${page} left ${loaded ? 'once loaded' : 'in round ' + k}: tab ${tab()}, ${location.hash}, ${timers.size} timers, ${charts.size} charts, ${views.size} views`);
    timers.forEach((id) => window.clearInterval(id));
    charts.forEach((c) => c.disconnect());
    views.forEach((f) => window.removeEventListener('message', f));
  }
  return JSON.stringify({ found, most, framed, rounds });
})()"""
PAGES = ["#/", "#/data", "#/hosts", "#/system", "#/duel", "#/compare?names=group/lead", "#/exp/group/lead/metrics",
         "#/exp/group/lead/views"]  # fmt: skip


def test_no_page_goes_on_once_it_was_left(web_server, tmp_path, monkeypatch):
    """Ensure that a page left in any round of its requests neither draws over the next one nor leaves it a timer, a
    chart or a custom view."""
    monkeypatch.setattr(sys.modules[__name__], "DELAYS", {})
    monkeypatch.setattr(sys.modules[__name__], "BODY_DELAYS", {"lead": 0.4})  # the Code tab comes as on a slow machine
    steps = [
        {"device": "desktop"},
        {"goto": f"{web_server}/index.html#/exp/group/lead/code", "settle": 0},
        {"eval": LEAVE.replace("PAGES", json.dumps(PAGES))},
    ]
    path = tmp_path / "script.json"
    path.write_text(json.dumps(steps), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    seen = json.loads(json.loads(result.stdout.splitlines()[0][len("eval: ") :]))
    assert seen["most"] > 0, "no page drew a chart: the test does not see them"
    assert seen["framed"] > 0, "no page showed a view: the test does not see them"
    assert not seen["found"], "\n".join(seen["found"])
