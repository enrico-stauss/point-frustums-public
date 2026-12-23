"""
The Data page end to end: an expmgr server over a repository with a local stream and its copy in a local S3 server
(moto), driven in headless Chrome (tools/expmgr/dev/browser.py). Skipped without the expmgr binary (EXPMGR_BIN, else
tools/expmgr/target/{release,debug}/expmgr), Chrome or moto.
"""

import json
import os
import socket
import subprocess
import sys
import time
import tomllib
import urllib.request

import pytest

from point_frustums.dataloaders import describe
from point_frustums.utils import stream_sync
from test.dataloaders.test_describe import append_chunk, write_build_config, write_state

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPMGR = os.path.join(REPO, "tools", "expmgr")
BROWSER = os.path.join(EXPMGR, "dev", "browser.py")
CHUNK = "train/chunk-0-2.bin"
# Set to a directory to keep screenshots of the steps (phone viewport), e.g. for a review of the page
SHOTS = os.environ.get("E2E_SHOTS")


def _binary():
    candidates = [os.environ.get("EXPMGR_BIN", "")]
    name = "expmgr.exe" if sys.platform == "win32" else "expmgr"
    candidates += [os.path.join(EXPMGR, "target", build, name) for build in ("release", "debug")]
    found = [c for c in candidates if c and os.access(c, os.X_OK)]
    return max(found, key=os.path.getmtime) if found else None


def _chrome():
    sys.path.insert(0, os.path.dirname(BROWSER))
    try:
        from browser import find_chrome  # pylint: disable=import-outside-toplevel,import-error
    finally:
        sys.path.pop(0)
    path = find_chrome()
    return path if path and os.path.exists(path) else None


def _data_jobs() -> str:
    """The jobs that the project's manifest gives the roles of [datasets.jobs], each under another kind (e2e.<role>: the
    page must not depend on the project's names) and without a bucket profile (moto needs none)."""
    with open(os.path.join(REPO, "expmgr.toml"), encoding="utf-8") as f:
        text = f.read()
    blocks = [f"\n[[jobs]]\n{b.split(chr(10) + '#')[0]}\n" for b in text.split("\n[[jobs]]\n")[1:]]
    roles = tomllib.loads(text)["datasets"]["jobs"]
    assert set(roles) == {"build", "sync", "remove"}
    jobs = ""
    for role, kind in roles.items():
        (block,) = [b for b in blocks if tomllib.loads(b)["jobs"][0]["kind"] == kind]
        jobs += block.replace(f'kind = "{kind}"', f'kind = "e2e.{role}"')
    return jobs.replace('"pf-r2-rw"', '""')


ROLES = '[datasets.jobs]\nbuild = "e2e.build"\nsync = "e2e.sync"\nremove = "e2e.remove"\n'


@pytest.fixture
def server(tmp_path, bucket):
    binary, chrome = _binary(), _chrome()
    if binary is None or chrome is None:
        pytest.skip("needs the expmgr binary and Chrome")
    repo = tmp_path / "repo"
    stream = repo / "litdata" / "stream"
    for _ in range(3):
        append_chunk(stream, "train")
    write_state(stream, [1])
    write_build_config(stream)
    # The bucket lacks the last chunk
    stream_sync.sync(str(stream), bucket, chunks=["chunk-0-0.bin", "chunk-0-1.bin"])
    describe.write_descriptor(
        describe.describe(str(stream), remote=bucket, remote_id="r2", dataset_id="e2e/v1"), str(stream / "dataset.json")
    )
    for name in ("point_frustums", "configs"):
        os.symlink(os.path.join(REPO, name), repo / name)
    (repo / ".gitignore").write_text("litdata/\npoint_frustums\nconfigs\n")
    describe_argv = ["{python}", "-m", "point_frustums.dataloaders.describe", "--stream", "litdata/stream", "--remote",
                     bucket, "--remote-id", "r2", "--also", "litdata"]  # fmt: skip
    (repo / "expmgr.toml").write_text(
        f'[project]\nname = "e2e"\n[train]\nmodule = "point_frustums"\nbase_config = "configs/point_frustums.yaml"\n[datasets]\ndescriptors = ["litdata/*/dataset.json"]\ndescribe = {json.dumps(describe_argv)}\n'
        + ROLES
        + _data_jobs()
    )
    for argv in (
        ["init", "-q", "-b", "main"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "e2e"],
    ):
        subprocess.run(["git", *argv], cwd=repo, check=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    state = tmp_path / "state"
    argv = [binary, "serve", "--repo", str(repo), "--state", str(state), "--experiments", str(tmp_path / "exps"),
            "--bind", f"127.0.0.1:{port}", "--python", sys.executable, "--no-block-on-external"]  # fmt: skip
    # (a training on this machine, outside this test's server, must not hold its jobs)
    with open(tmp_path / "server.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            assert process.poll() is None, (tmp_path / "server.log").read_text()
            if (state / "cli-key").exists():
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/login", timeout=1)
                    break
                except OSError:
                    pass
            time.sleep(0.2)
        yield {
            "url": f"http://127.0.0.1:{port}",
            "key": (state / "cli-key").read_text().strip(),
            "log": tmp_path / "server.log",
            "manifest": repo / "expmgr.toml",
        }
    finally:
        process.terminate()
        process.wait(10)


def _api(server, path, body=None):
    headers = {"Authorization": f"Bearer {server['key']}", "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{server['url']}/api{path}", data, headers, method="POST" if data else "GET")
    return json.load(urllib.request.urlopen(request))


def _js(code: str) -> dict:
    return {"eval": code, "settle": 0.3}


def _when(selector: str, action: str, timeout: float = 30) -> dict:
    """A step that waits until `selector` matches (the page renders the card once its data arrived, which a fixed
    settle after the page load does not always cover), then evaluates `action` with the element as `el`. Without it
    the result says what the page showed instead."""
    return {
        "eval": f"""new Promise((ok) => {{ const t0 = Date.now(); const tick = () => {{
          const el = document.querySelector({json.dumps(selector)});
          if (el) ok((() => {{ {action} }})());
          else if (Date.now() - t0 > {timeout * 1000}) ok('absent: ' + location.hash + ' ' + document.body.innerText.slice(0, 300));
          else setTimeout(tick, 200); }}; tick(); }})""",
        "settle": 0.5,
    }


# The chunk boxes are in the group's overlay: open the (only) group first
OPEN_GROUP = _when(".ck-card [data-gopen]", "el.click(); return 1;")


def _box(loc: int) -> str:
    return f"""document.querySelector('.ck-card [data-l="{loc}"][data-c="{CHUNK}"]')"""


def _box_selector(loc: int) -> str:
    return f'.ck-card [data-l="{loc}"][data-c="{CHUNK}"]'


def _shot(name: str) -> list[dict]:
    return [{"shot": os.path.join(SHOTS, f"{name}.png")}] if SHOTS else []


def _wait_for(name: str, steps: int = 40) -> list[dict]:
    """Steps that report the bucket copy's box of the chunk every 1.5 s (the page polls itself, nobody reloads)."""
    out = []
    for i in range(steps):
        out += [
            # Null-safe: a poll reports a box that is not (yet) drawn instead of throwing
            {"eval": f"'r2 box: ' + ({_box(1)}?.className ?? 'absent')", "settle": 1.5},
            *(_shot(f"{name}-{i:02d}") if i % 4 == 0 else []),
        ]
    return out


def _run(server, steps) -> list[str]:
    code = _api(server, "/pair", {"label": "e2e"})["code"]
    script = [
        {"device": "phone" if SHOTS else "desktop"},
        {"goto": f"{server['url']}/login?code={code}&next=/%23/data/e2e/v1", "settle": 3},
    ]
    path = os.path.join(os.path.dirname(server["log"]), "script.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(script + steps, f)
    result = subprocess.run([sys.executable, BROWSER, path], capture_output=True, text=True, timeout=600, check=False)
    assert result.returncode == 0, result.stdout + result.stderr + server["log"].read_text()
    return [json.loads(line[len("eval: ") :]) for line in result.stdout.splitlines() if line.startswith("eval: ")]


def test_sync_and_remove_from_the_data_page(server):
    """Ensure that Sync and Remove on the Data page start one job each, show it pending and then the new state."""
    clicked = """(() => { const b = document.querySelector('[data-sync]'); b.click(); const s = document.querySelector('[data-sync]');
      const seen = {text: s.innerText, disabled: s.disabled}; s.click(); return JSON.stringify(seen); })()"""
    out = _run(
        server,
        [
            OPEN_GROUP,
            _when(
                _box_selector(0),
                "el.dispatchEvent(new MouseEvent('click', {bubbles: true})); return document.querySelector('.ck-sheet').innerText;",
            ),
            *_shot("1-pane"),
            _js(clicked),
            *_shot("2-sync-pressed"),
            *_wait_for("3-sync"),
        ],
    )
    pane, button, seen = out[1], json.loads(out[2]), [s for s in out[3:] if isinstance(s, str)]
    assert "Sync to" in pane and "r2" in pane
    # The button reacts at once and a second click starts nothing
    assert button == {"text": "Starting…", "disabled": True}
    assert any("pending" in s for s in seen), seen
    assert "present" in seen[-1] and "pending" not in seen[-1], json.dumps([seen[-1], _api(server, "/jobs?limit=5")])
    syncs = [j for j in _api(server, "/jobs?limit=50") if j["kind"] == "e2e.sync"]
    assert len(syncs) == 1 and syncs[0]["status"] == "done", syncs

    remove = """(() => { const r2 = [...document.querySelectorAll('[data-tick="remove"]')].find((x) => x.closest('label').innerText.includes('r2'));
      r2.click(); document.querySelector('[data-remove]').click(); return 1; })()"""
    out = _run(
        server,
        [
            OPEN_GROUP,
            _when(_box_selector(0), "el.dispatchEvent(new MouseEvent('click', {bubbles: true})); return 1;"),
            _when('.ck-dd[data-dd="remove"] > summary', "el.click(); return 1;"),
            {"eval": remove, "settle": 0.5},
            # The first confirmation (the local copy keeps the chunk, so no second one)
            _when('dialog [data-i="1"]', "el.click(); return 1;"),
            *_wait_for("4-remove"),
        ],
    )
    seen = [s for s in out if isinstance(s, str)]
    assert any("pending" in s for s in seen), seen
    assert "missing" in seen[-1] and "pending" not in seen[-1], seen
    removes = [j for j in _api(server, "/jobs?limit=50") if j["kind"] == "e2e.remove"]
    assert len(removes) == 1 and removes[0]["status"] == "done", removes


def test_the_build_form_comes_from_the_manifest(server):
    """Ensure that Build opens the form of the job with that role, labelled by the manifest and with the dataset's version."""
    form = """const d = document.querySelector('dialog'); return JSON.stringify({kind: d.querySelector('.dlg-head .mono').innerText,
      labels: [...d.querySelectorAll('.field, .check')].map((x) => x.innerText.trim()), version: d.querySelector('[data-p="version"]').value});"""
    out = _run(
        server, [_when('[data-build="all"]', "el.click(); return 1;"), _when("dialog #jf", form), *_shot("5-build")]
    )
    shown = json.loads(out[1])
    assert (shown["kind"], shown["version"]) == ("e2e.build", "v1.0-trainval")
    build = tomllib.loads(server["manifest"].read_text())["jobs"][0]
    for param in build["params"]:
        assert any(label.startswith(param["label"]) for label in shown["labels"]), (param["label"], shown["labels"])


def test_a_role_without_a_job_has_no_control(server):
    """Ensure that the page shows its chunks and their details, but no action, if the manifest gives no job a role."""
    server["manifest"].write_text(server["manifest"].read_text().replace(ROLES, ""))
    assert _api(server, "/reload", {})["project"]["datasets"]["jobs"] == {"build": None, "sync": None, "remove": None}
    actions = "[data-build], [data-gact], [data-sync], [data-remove], .ck-act"
    out = _run(
        server,
        [
            OPEN_GROUP,
            *_shot("6-no-roles"),
            _when(_box_selector(0), "el.dispatchEvent(new MouseEvent('click', {bubbles: true})); return 1;"),
            _when(
                ".ck-sheet",
                f"return el.innerText + ' actions: ' + document.querySelectorAll({json.dumps(actions)}).length;",
            ),
            *_shot("7-no-roles-pane"),
        ],
    )
    assert "chunk-0-2.bin" in out[-1] and out[-1].endswith("actions: 0"), out[-1]
