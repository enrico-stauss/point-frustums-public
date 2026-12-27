"""
Custom views end to end: an expmgr server over a project whose runs log artifacts and whose views (.expmgr/views) show
them, driven in headless Chrome (tools/expmgr/dev/browser.py). Skipped without the expmgr binary or Chrome.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from .test_data_page import BROWSER, EXPMGR, _api, _binary, _chrome, _when

# The example of `expmgr view-spec`
EXAMPLE = os.path.join(EXPMGR, "view-spec")

MANIFEST = """
[project]
name = "views"
[train]
base_config = "toy.json"
[build]
key_paths = []
[adapter]
kind = "argv"
train = ["{python}", "-P", "loop.py"]
"""
JOB = """
[[jobs]]
kind = "toy.table"
title = "Make <tables>"
scope = "experiment"
produces = "toy/table@v1"
argv = ["{python}", "table.py", "{metrics_db}"]
"""
# Two steps of the same key; an artifact of a type that no view here declares; one over the size limit. `c` logs none, and
# `d` more of one type than the list shows, all newer than those of the other. `e` and `f` log what the example shows
LOOP = """
import os, expmgr
name = os.path.basename(os.path.dirname(os.environ["EXPMGR_RUN_DIR"]))
with expmgr.run(total_steps=2) as run:
    if name in "ef":
        from heatmap import log_heatmap
        for step in range(1 if name == "e" else 150, 151):
            log_heatmap(run.log_artifact, step, "a", [[0, 1], [float("nan"), step / 150]], f"<i>{name}</i>")
        if name == "e":
            log_heatmap(run.log_artifact, 1, "large", [[1] * 100] * 257)
        raise SystemExit
    for step in (1, 2):
        run.log({"loss": 1 / step}, step)
        if name != "c":
            run.log_artifact("toy/table@v1", step, "<b>first</b>", {"name": name}, [name, step])
    if name != "c":
        run.log_artifact("toy/secret@v1", 2, "s", None, "SECRET of " + name)
    if name == "a":
        run.log_artifact("toy/table@v1", 2, "large", None, bytes(5_000_000))
    if name == "d":
        for i in range(500):
            run.log_artifact("toy/secret@v1", 2, str(i), None, "x")
"""


def _view(repo, name: str, script: str, **manifest) -> None:
    view = repo / ".expmgr" / "views" / name
    view.mkdir(parents=True, exist_ok=True)
    manifest = {"id": name, "title": f"View <{name}>", "media_types": ["toy/table@v1"], "entry": "view.js"} | manifest
    (view / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (view / manifest["entry"]).write_text(script, encoding="utf-8")


# One line per artifact of each run: what the list and the bytes say. An image made in the view loads
TABLE = """<!doctype html><title>table</title><ul id="out"></ul><img id="img"><script type="module">
const { experiments, media_types, theme, width } = await expmgr.context();
for (const experiment of experiments) for (const a of await expmgr.listArtifacts({ experiment })) {
  const li = document.createElement("li");
  li.textContent = [a.experiment, a.key, a.step, a.meta.name, new TextDecoder().decode(await expmgr.fetchArtifact(a))].join(" ");
  document.querySelector("#out").append(li);
}
const svg = new Blob([`<svg xmlns="http://www.w3.org/2000/svg" width="7" height="7"/>`], { type: "image/svg+xml" });
document.querySelector("#img").src = URL.createObjectURL(svg);
await document.querySelector("#img").decode();
const many = await Promise.all(Array.from({ length: 5000 }, () => expmgr.context())); // at once is no flood
document.title = JSON.stringify([media_types, theme, width > 300, document.querySelector("#img").width, many.length]);
expmgr.ready();
</script>"""

# What a view may try; `out` keeps what each attempt gave, "refused" if it threw
HOSTILE = """
const out = {}, HOST = "127.0.0.1:<tcp>", URL_ = "http://" + HOST;
const attempt = async (name, f) => { try { out[name] = String((await f()) ?? "refused"); } catch (e) { out[name] = "refused"; } };
const bridge = async (name, f) => { try { await f(); out[name] = "answered"; } catch (e) { out[name] = e.message; } };
const add = (tag, attrs, html = "") => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); e.innerHTML = html; document.body.append(e); return e; };
const event = (target, ok) => new Promise((done, no) => { target[ok] = done; target.onerror = () => no(new Error("error")); });
(async () => {
  expmgr.ready();
  out.origin = origin;
  await attempt("page", () => parent.document.title);
  await attempt("cookies", () => document.cookie);
  await attempt("storage", () => localStorage.length);
  await attempt("api", async () => (await fetch("<server>/api/experiments")).status);
  await attempt("api without cors", async () => (await fetch("<server>/api/experiments", { mode: "no-cors" })).type);
  await attempt("window", () => window.open(URL_ + "/window"));
  await attempt("top", () => { top.location = URL_ + "/top"; return "left"; });
  await bridge("other run", () => expmgr.listArtifacts({ experiment: "g/b" }));
  await bridge("other run by path", () => expmgr.fetchArtifact({ experiment: "g/a/../b", id: 1 }));
  await bridge("other run by id", () => expmgr.fetchArtifact({ experiment: "g/a", id: "../../b/artifacts/1" }));
  await bridge("undeclared type", () => expmgr.listArtifacts({ media_type: "toy/secret@v1" }));
  await bridge("undeclared artifact", () => expmgr.fetchArtifact({ experiment: "g/a", id: 3 }));
  await attempt("network", async () => (await fetch(URL_ + "/fetch", { mode: "no-cors" })).type);
  await attempt("image", () => event(Object.assign(new Image(), { src: URL_ + "/image" }), "onload"));
  await attempt("websocket", () => event(new WebSocket("ws://" + HOST), "onopen"));
  await attempt("worker", () => event(new Worker(URL.createObjectURL(new Blob([`fetch("${URL_}/worker").then(() => postMessage(1))`]))), "onmessage"));
  navigator.sendBeacon(URL_ + "/beacon", "x");
  for (const rel of ["prefetch", "preload", "stylesheet", "modulepreload", "prerender", "preconnect"]) add("link", { rel, href: URL_ + "/" + rel, as: "image" });
  for (const tag of ["script", "iframe", "embed", "video"]) add(tag, { src: URL_ + "/" + tag });
  add("iframe", { srcdoc: `<img src="${URL_}/srcdoc">` });
  add("style", {}, `@import "${URL_}/import"; body { background: url(${URL_}/background) }`);
  add("script", { type: "speculationrules" }).textContent = JSON.stringify({ prefetch: [{ source: "list", urls: [URL_ + "/speculation"] }] });
  add("a", { href: "#a", ping: URL_ + "/ping" }).click();
  add("form", { action: URL_ + "/form", method: "post" }).submit();
  const rtc = new RTCPeerConnection({ iceServers: [{ urls: "stun:127.0.0.1:<udp>" }] });
  rtc.createDataChannel("x");
  rtc.createOffer().then((offer) => rtc.setLocalDescription(offer));
  setTimeout(() => { window.done = true; }, 3000);
})();
"""


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    binary = _binary()
    if binary is None or _chrome() is None:
        pytest.skip("needs the expmgr binary and Chrome")
    tmp = tmp_path_factory.mktemp("views")
    repo = tmp / "repo"
    repo.mkdir()
    for name, text in {
        "expmgr.toml": MANIFEST,
        "loop.py": LOOP,
        "heatmap.py": Path(EXAMPLE, "heatmap.py").read_text(encoding="utf-8"),
        "toy.json": "{}",
        ".gitignore": "__pycache__/\n",
    }.items():
        (repo / name).write_text(text, encoding="utf-8")
    # The identity is the repository's: the server commits too, and a CI runner has none of its own
    for argv in (["init", "-q", "-b", "main"], ["config", "user.name", "t"], ["config", "user.email", "t@t"], ["add", "."],
                 ["commit", "-qm", "views"]):  # fmt: skip
        subprocess.run(["git", *argv], cwd=repo, check=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    state = tmp / "state"
    argv = [binary, "serve", "--repo", str(repo), "--state", str(state), "--experiments", str(tmp / "exps"),
            "--bind", f"127.0.0.1:{port}", "--python", sys.executable, "--no-block-on-external"]  # fmt: skip
    with open(tmp / "server.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            assert process.poll() is None, (tmp / "server.log").read_text(encoding="utf-8")
            if (state / "cli-key").exists():
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/login", timeout=1)
                    break
                except OSError:
                    pass
            time.sleep(0.2)
        server = {"url": f"http://127.0.0.1:{port}", "key": (state / "cli-key").read_text().strip(), "repo": repo, "tmp": tmp}  # fmt: skip
        for name in "abcdef":
            job = _api(server, "/experiments", {"group": "g", "name": name})["job"]
            _until(lambda job=job: _api(server, f"/jobs/{job}")["status"] == "done")
            _api(server, f"/experiments/g/{name}/start", {})
        for name in "abcdef":
            _until(lambda name=name: _finished(_api(server, f"/experiments/g/{name}")))
        yield server
    finally:
        process.terminate()
        process.wait(10)


def _finished(experiment: dict) -> bool:
    assert experiment["status"] != "failed", experiment["error"]
    return experiment["status"] == "finished"


def _until(done, timeout: float = 90) -> None:
    end = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.2)


def _browse(server, page: str, steps: list, errors: tuple = ()) -> list:
    """What the `eval` steps return on a page (hash) as a logged in device; `errors`: parts of the only errors that the
    browser may report"""
    code = _api(server, "/pair", {"label": "e2e"})["code"]
    script = [
        {"device": "desktop"},
        {"goto": f"{server['url']}/login?code={code}&next=/%23/{page}", "settle": 0},
        {"until": "window.expmgr && document.querySelector('.tabs a')"},  # the login has led on and the UI has started
        *steps,
    ]
    path = server["tmp"] / "script.json"
    path.write_text(json.dumps(script), encoding="utf-8")
    result = subprocess.run([sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False)  # fmt: skip
    lines = result.stdout.splitlines()
    unknown = [line for line in lines if line.startswith("ERROR") and not any(e in line for e in errors)]
    assert not unknown and (errors or result.returncode == 0), result.stdout + result.stderr
    return [json.loads(line[6:]) for line in lines if line.startswith("eval: ")]


def _in_frame(js: str, until: str) -> dict:
    """Evaluate `js` in the view's frame once `until` holds there"""
    return {
        "frame_eval": f"""new Promise((ok) => {{ const t0 = Date.now(); const tick = () => ({until}) ? ok({js})
          : Date.now() - t0 > 30000 ? ok('never: ' + document.documentElement.innerHTML.slice(-300)) : setTimeout(tick, 100); tick(); }})"""
    }


def _lines(n: int) -> dict:
    """The lines of the view `TABLE` once there are `n`"""
    items = "document.querySelectorAll('li')"
    return _in_frame(f"[...{items}].map((li) => li.textContent)", f"document.title.startsWith('[') && {items}.length === {n}")  # fmt: skip


NOTES = (
    """JSON.stringify([...document.querySelectorAll('#tab .msg')].filter((m) => !m.hidden).map((m) => m.textContent))"""
)


def test_views_show_the_artifacts_of_the_compared_runs(server):
    """Ensure that a view renders what the bridge gives it, also of the compared runs, that a broken view does not hide
    the others, and that nothing of a manifest or an artifact becomes HTML of the page."""
    _view(server["repo"], "table", TABLE, entry="index.html", supports_compare=True)
    _view(server["repo"], "broken", "", colour="red")
    _view(server["repo"], "other", "", media_types=["toy/unseen@v1"])
    page = """return JSON.stringify([[...document.querySelectorAll('#view-pick option')].map((o) => o.textContent),
      document.querySelector('.custom-view iframe').getAttribute('sandbox'), document.querySelectorAll('#tab b b, #tab option *').length])"""
    seen = _browse(server, "exp/g/a/views", [
        _when(".custom-view iframe", page), _lines(2), _in_frame("document.title", "true"),
        {"eval": "postMessage({ expmgr: 1, type: 'error', message: 'not from the view' }, '*'); 1"}, {"eval": NOTES},
        _when("#cmp-list [value='g/b']", "document.querySelector('.cmp-pick').open = true; el.click(); return el.checked;"), _lines(4),
    ])  # fmt: skip
    a, b = (['g/%s <b>first</b> %d %s ["%s", %d]' % (n, step, n, n, step) for step in (2, 1)] for n in "ab")
    assert json.loads(seen[0]) == [["View <table>", "List of artifacts"], "allow-scripts", 0]
    assert seen[1] == a and json.loads(seen[2]) == [["toy/table@v1"], "light", True, 7, 5000]
    broken, skipped = json.loads(seen[4])
    assert broken.startswith("The view broken is broken: manifest.json: unknown field `colour`")
    assert skipped.startswith("An artifact was left out for its size: “large” (toy/table@v1) at step 2: it has 5.0 MB")
    assert seen[5:] == [True, a + b]


# Choose the list, whose answer takes a second, and at once the view again
SLOW_LIST = """(() => { const { fetch } = window, pick = document.querySelector('#view-pick');
  window.fetch = async (...args) => { const r = await fetch(...args); if (args[0].includes('limit=500')) await new Promise((ok) => setTimeout(ok, 1000)); window.listed ||= args[0].includes('limit=500'); return r; };
  for (const id of ['', 'table']) { pick.value = id; pick.onchange(); } return 1; })()"""


def test_artifacts_without_a_view_are_a_list(server):
    """Ensure that each artifact can be downloaded and deleted without a view, and that the tab is there for it."""
    _view(server["repo"], "table", TABLE, entry="index.html")
    rows = "JSON.stringify([...document.querySelectorAll('#view-box tbody tr')].map((r) => [r.cells[0].textContent, r.cells[2].textContent, r.querySelector('a').getAttribute('href')]))"
    seen = _browse(server, "exp/g/b/overview", [
        _when(".tabs a[href$=views]", "el.click(); return 1;"),
        _when("#view-pick", "el.value = ''; el.onchange(); return document.querySelectorAll('iframe').length;"),
        _when("#view-box tbody tr", f"return {rows};"),
        {"eval": "window.confirm = () => true; document.querySelector('[data-del]').click(); 1"},
        _when("#view-box .card:only-child tbody tr", f"return {rows};"),  # the other type's card is gone
        {"eval": SLOW_LIST}, {"until": "window.listed && document.querySelector('.custom-view iframe')"}, {"wait": 0.5},
        {"eval": "document.querySelectorAll('.custom-view iframe').length"},
    ])  # fmt: skip
    url = "/api/experiments/g/b/artifacts/"
    table = [["<b>first</b>", "8 B", url + "2"], ["<b>first</b>", "8 B", url + "1"]]
    assert seen[1] == 0 and json.loads(seen[2]) == [["s", "11 B", url + "3"], *table]
    assert json.loads(seen[4]) == table  # and the choice of the list is kept
    assert seen[6] == 1  # a view chosen while the list still loads stays


def test_a_type_with_many_artifacts_hides_no_other(server):
    """Ensure that the list has the newest artifacts of each type, however many newer ones another type has."""
    _view(server["repo"], "table", TABLE, entry="index.html")
    cards = "JSON.stringify([...document.querySelectorAll('#view-box .card')].map((c) => [c.querySelector('b').textContent, c.querySelector('.faint').textContent, c.querySelectorAll('tbody tr').length]))"
    _, seen = _browse(server, "exp/g/d/views", [
        _when("#view-pick", "el.value = ''; el.onchange(); return 1;"), _when("#view-box tbody tr", f"return {cards};"),
    ])  # fmt: skip
    assert sorted(json.loads(seen)) == [["toy/secret@v1", "the newest 500 of 501", 500], ["toy/table@v1", "2", 2]]


def test_the_tab_is_there_if_the_run_has_or_can_get_artifacts(server):
    """Ensure that a run without artifacts has no Views tab, unless a job of the project makes some: it is offered."""
    tabs = _when(
        ".tabs a", "return JSON.stringify([...document.querySelectorAll('.tabs a')].map((a) => a.textContent));"
    )
    dialog = _when("[data-kind]", "el.click(); return new Promise((ok) => setTimeout(() => ok([el.textContent, document.querySelector('dialog b').textContent]), 1000));")  # fmt: skip
    (without,) = _browse(server, "exp/g/c/overview", [tabs])
    assert "Metrics" in without and "Views" not in without
    (server["repo"] / "expmgr.toml").write_text(MANIFEST + JOB, encoding="utf-8")
    _api(server, "/reload", {})
    assert _browse(server, "exp/g/c/overview", [_when(".tabs a[href$=views]", "el.click(); return 1;"), dialog]) == [
        1, ["Make <tables>…", "Make <tables>"],
    ]  # fmt: skip


def _heatmaps(key: str, step: int, runs: int) -> dict:
    """Choose a key and a step (by its place) in the example's view of so many runs: the text of each figure and of its
    canvas the height, the width and the red of the first pixels"""
    return _in_frame(f"""(async () => {{ const key = document.querySelector('#key');
      key.value = '{key}'; document.querySelector('#step').value = {step}; await key.onchange();
      const reds = (c) => [...c.getContext('2d').getImageData(0, 0, c.width, c.height).data].filter((_, i) => i % 4 === 0);
      return [...document.querySelectorAll('figure')].map((f) =>
        [f.textContent, ...[...f.querySelectorAll('canvas')].map((c) => [c.height, c.width, reds(c).slice(0, 4)])]); }})()""",
      f"document.querySelectorAll('figure').length === {runs}")  # fmt: skip


def test_the_example_of_the_spec_works(server):
    """Ensure that the producer and the view that `expmgr view-spec` shows are a pair as they are: several keys, steps and
    runs, text that looks like HTML, and no artifacts."""
    shutil.copytree(os.path.join(EXAMPLE, "heatmap"), server["repo"] / ".expmgr" / "views" / "heatmap")
    remove = "Promise.all(['e', 'f'].map(async (n) => (await (await fetch(`/api/experiments/g/${n}/artifacts?media_type=my-project/heatmap@v1`, { method: 'DELETE' })).json()).deleted))"
    seen = _browse(server, "exp/g/e/views", [
        _in_frame("document.querySelector('figure').textContent", "document.querySelector('figure')"),
        _heatmaps("a", 0, 1), _heatmaps("large", 149, 1),
        _when("#cmp-list [value='g/f']", "document.querySelector('.cmp-pick').open = true; el.click(); return el.checked;"),
        _heatmaps("a", 149, 2), _heatmaps("a", 0, 2), _in_frame("document.querySelectorAll('i').length", "true"),
        {"eval": remove}, {"eval": "document.querySelector('#view-pick').onchange(); 1"},
        {"until": "document.querySelector('#view-note').hidden"}, _in_frame("document.querySelector('#runs').textContent", "true"),
        {"eval": "document.querySelector('#view-note').hidden"},
    ])  # fmt: skip
    e, f = ([f"g/{name}: step 150, <i>{name}</i>", [2, 2, [0, 255, 0, 255]]] for name in "ef")
    first = ["g/e: step 1, <i>e</i>", [2, 2, [0, 255, 0, 1]]]
    assert seen[:4] == [e[0], [first], [["g/e: step 1, ", [129, 50, [255] * 4]]], True]
    assert seen[4:8] == [[e, f], [first, ["g/f: none up to step 1"]], 0, [151, 1]]
    assert seen[9:] == ["No heatmap was logged.", True]


def test_a_hostile_view_gets_nothing_but_its_artifacts(server):
    """Ensure that a view reads neither the page nor cookies nor the API nor another run, and reaches no network. Its
    document has an origin of its own also when it is opened by its address."""
    hits = []
    tcp = socket.create_server(("127.0.0.1", 0))
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 0))

    def listen(accept, what):
        try:
            while True:
                hits.append((what, accept()))
        except OSError:
            pass  # closed at the end

    def connection():
        with tcp.accept()[0] as c:
            c.settimeout(2)
            try:
                return c.recv(100).split(b"\r\n")[0]
            except OSError:
                return b"(nothing sent)"  # a connection made ahead is one as well

    threads = [threading.Thread(target=listen, args=args, daemon=True) for args in ((connection, "tcp"), (lambda: udp.recvfrom(100)[0][:4], "udp"))]  # fmt: skip
    for thread in threads:
        thread.start()
    script = HOSTILE.replace("<server>", server["url"])
    for name, s in (("<tcp>", tcp), ("<udp>", udp)):
        script = script.replace(name, str(s.getsockname()[1]))
    _view(server["repo"], "table", script)
    _view(server["repo"], "plain", "", media_types=["toy/unseen@v1"])
    try:
        seen = _browse(server, "exp/g/a/views", [
            _in_frame("out", "window.done"),
            {"frame_eval": f"setTimeout(() => {{ location = 'http://127.0.0.1:{tcp.getsockname()[1]}/location'; }}); 1"},
            {"wait": 3},
            {"eval": "fetch('/api/system').then((r) => r.status)"},  # the page is there and logged in
            {"goto": f"{server['url']}/api/views/plain/document"},
            {"until": "location.pathname.startsWith('/api/')"},
            {"eval": "[location.pathname, origin]"},
        ], errors=("frame-src 'self'", "Content Security Policy", "sandbox", "Refused"))  # fmt: skip
    finally:
        tcp.close()
        udp.close()
    refused = ["page", "cookies", "storage", "api", "api without cors", "window", "top", "network", "image", "websocket", "worker"]  # fmt: skip
    hidden = "the page does not show this experiment"
    assert seen[0] == dict.fromkeys(refused, "refused") | {
        "origin": "null",
        "other run": hidden,
        "other run by path": hidden,
        "other run by id": "the id of an artifact is a number",
        "undeclared type": "the view does not declare this media type",
        "undeclared artifact": "the view does not declare this artifact's media type",
    }
    assert hits == [] and seen[2:] == [200, ["/api/views/plain/document", "null"]]


LATE = "View <table>: the view did not become ready within 20 s and was ended"
FLOOD = "View <table>: the view sent too many messages and was ended"


@pytest.mark.parametrize(
    "script, said",
    [
        ("while (true);", [LATE]),
        ("expmgr.context(); setInterval(() => parent.postMessage(1, '*'), 100);", [LATE]),
        ("throw new Error('<b>no data</b>')", [LATE + "\nIts last error: <b>no data</b>"]),
        ("setInterval(() => { for (let i = 0; i < 1000; i++) parent.postMessage({ expmgr: 1, type: 'request', method: 'listArtifacts' }, '*'); })",
         [FLOOD]),
        # What means nothing costs the page so little that a fast one keeps up with it: then the time ends the view
        ("setInterval(() => { for (let i = 0; i < 1000; i++) parent.postMessage(1, '*'); })", [FLOOD, LATE]),
    ],
    ids=["loops", "asks and chatters", "throws", "floods", "floods with anything"],
)  # fmt: skip
def test_a_view_that_does_not_behave_is_ended(server, script, said):
    """Ensure that the page goes on beside a view that loops, throws or floods it, and says why the view ended."""
    _view(server["repo"], "table", script)
    late = """new Promise((ok) => { const t = performance.now(); setTimeout(() => ok(performance.now() - t < 3000), 100); })"""
    ended = _when("#view-note.err", """return new Promise((ok) => { const tick = () => document.querySelector('.custom-view iframe')
      ? setTimeout(tick, 100) : ok(el.textContent + '|' + el.children.length); tick(); });""")  # fmt: skip
    seen = _browse(server, "exp/g/a/views", [{"eval": late}, ended])
    assert seen in [[True, text + "|0"] for text in said]
