"""
What the web UI takes from the project and not from its own code, end to end: the texts and tables of the charts
(`[[charts]]` of expmgr.toml) and the matching rule of the Duel's ledgers. The real web UI is served with stub answers and
driven in headless Chrome (tools/expmgr/dev/browser.py). Skipped without Chrome.
"""

import functools
import json
import subprocess
import sys
import threading

import pytest

from .test_images_gallery import BROWSER, WEB, _chrome, _Handler, _Server, _when

RUN = {"id": 1, "name": "g/a", "group": "g", "kind": "managed", "status": "finished", "metrics_db": True, "progress": {}}  # fmt: skip
TAGS = ["Score/AP/cat", "Score/AP/dog", "Score/Err/cat", "Score/all/val", "Loss/a/train", "Loss/a/val", "Hits/L 0",
        "Hits/L 1", "lr-Adam"]  # fmt: skip
VALUES = {tag: [[0, 0, 0.25 * (i % 4)], [1, 1, 0.25 * (i % 4)]] for i, tag in enumerate(TAGS)}
NONE = {"help": None, "kind": None, "title": None, "label": None, "columns": []}  # as the server serializes an entry
CHARTS = [
    NONE | {"match": "Score/all", "help": "All <b>classes</b>"},
    NONE | {"match": "Score/*/*", "help": "newest", "kind": "table", "title": "By class", "columns": ["Err", "AP"]},
    NONE | {"match": "Hits/L *", "kind": "counters", "title": "Hits/Share", "label": "layer *"},
    NONE | {"match": "Loss/*", "help": "The first that fits"},
    NONE | {"match": "Loss/a", "help": "Never shown"},
]
SUMMARY = [{"key": "all", "tag": "Score/all/val", "label": None, "better": "max", "digits": 3}]

# The ledgers' `evaluation`, by file. The first two are the forms before schema expmgr.ledger/3
RULES = {
    "v1": None,
    "v2": {"rule": "center_distance", "max_distance_m": 2.0, "classes": ["car"], "class_map": {}, "region": None},
    "v3": {"rule": "center_distance", "params": {"max_distance_m": 2.0}, "label": "centres < 2 m", "region": None},
    "far": {"rule": "center_distance", "params": {"max_distance_m": 4.0}, "label": "centres < 4 m", "region": None},
    "iou5": {"rule": "iou_3d", "params": {"car": 0.5, "bus": 0.5}, "label": "<b>IoU</b> ≥ 0.5"},
    "iou5b": {"rule": "iou_3d", "params": {"bus": 0.5, "car": 0.5}, "label": "<b>IoU</b> ≥ 0.5"},
    "iou7": {"rule": "iou_3d", "params": {"car": 0.7, "bus": 0.5}, "label": "IoU ≥ 0.7"},
    "bare": {"rule": "iou_3d", "params": {"car": 0.7, "bus": 0.5}},
}


def ledger(evaluation: dict | None) -> dict:
    """A ledger of one frame with one object that a detection claims, as GET .../ledgers/{file} returns it"""
    meta = {"model": "Toy", "ckpt": "a.ckpt", "epoch": 0, "split": "val", "frames": 1, "classes": ["car"], "probes": False}  # fmt: skip
    box = {"frame": [0], "k": [0], "cls": [0], "score": [0.9], "x": [5.0], "y": [5.0], "w": [2.0], "l": [4.0]}
    return {
        "meta": meta | ({"evaluation": evaluation} if evaluation else {}),
        "frames": {"idx": [0], "sample": ["s"], "scene": ["s"], "n_points": [9]},
        "objects": box | {"npts": [9], "score_ghost": [None], "score_solo": [None]},
        "dets": box | {"obj": [0]},
    }


def answers(charts: list[dict]) -> dict:
    """The API of a project with one run, by path"""
    system = {k: [] for k in ("queue", "active", "interrupted", "external_processes", "legacy_running")}
    run = "/api/experiments/g/a"
    return {
        "/api/system": system | {"project": {"summary": SUMMARY, "charts": charts, "jobs": []}},
        "/api/experiments": [RUN],
        "/api/groups": [],
        "/api/hosts": [],
        "/api/job-kinds": [],
        "/api/jobs": [],
        "/api/ledgers": [{"experiment": "g/a", "file": f, "bytes": 1, "meta": ledger(e)["meta"]} for f, e in RULES.items()],
        "/api/compare": {"g/a": {"series": VALUES, "steps_per_epoch": None}},
        run: RUN,
        f"{run}/tags": [{"name": tag} for tag in TAGS],
        f"{run}/scalars": VALUES,
        f"{run}/view": {},
        f"{run}/artifacts": {"types": {}, "skipped": None, "artifacts": []},
        **{f"{run}/ledgers/{file}": ledger(evaluation) for file, evaluation in RULES.items()},
    }  # fmt: skip


class _Answers(_Handler):
    """The web directory as files and the server's `answers`"""

    def _api(self, path):
        if path in self.server.answers:
            return self._json(self.server.answers[path])
        return self._json({"error": f"no answer to {path}"}, 404)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self._api(self.path)


@pytest.fixture
def web_server():
    if _chrome() is None:
        pytest.skip("needs Chrome")
    httpd = _Server(("127.0.0.1", 0), functools.partial(_Answers, directory=WEB))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


def read(httpd, tmp_path, *pages: tuple[str, str, str]) -> list:
    """What JavaScript finds on each page (hash, the selector to wait for, the expression), loaded anew"""
    steps = [{"device": "desktop"}]
    for i, (page, selector, js) in enumerate(pages):
        steps.append({"goto": f"http://127.0.0.1:{httpd.server_address[1]}/index.html?{i}#/{page}", "settle": 1})
        steps.append(_when(selector, f"return JSON.stringify({js});"))
    path = tmp_path / "script.json"
    path.write_text(json.dumps(steps), encoding="utf-8")
    result = subprocess.run([sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    return [json.loads(json.loads(line[6:])) for line in result.stdout.splitlines() if line.startswith("eval: ")]


# Per chart its title and help text, per group its heading, the cells of the table, and HTML that got into a title
METRICS = """({
  charts: [...document.querySelectorAll('.chart-card')].map((c) => [c.dataset.title, c.querySelector('.chart-info')?.dataset.help ?? '']),
  groups: [...document.querySelectorAll('details.group')].map((d) => d.querySelector('summary').innerText),
  table: [...document.querySelectorAll('details.group tr')].map((r) => [...r.children].map((c) => c.innerText)),
  html: document.querySelectorAll('.chart-card .chart-title b').length })"""


def loaded(*parts: str) -> str:
    """The selector of a page that has all the parts (they load one by one)"""
    return "body" + "".join(f":has({part})" for part in parts)


def test_charts_are_described_by_the_project(web_server, tmp_path):
    """Ensure that help texts and combined charts come from the project's entries, the first that fits, as text."""
    web_server.answers = answers(CHARTS)
    web_server.answers["/api/experiments/g/a/view"] = {"open": ["By class", "Loss", "Hits"]}
    parts = loaded("details[data-table] td", "[data-group=Loss] .chart-card", "[data-group=Hits] .chart-card")
    (seen,) = read(web_server, tmp_path, ("exp/g/a/metrics", parts, METRICS))
    assert seen["charts"] == [
        ["Score/all", "All <b>classes</b>"],
        ["Learning rate", "The learning rate per optimizer parameter group, as the scheduler sets it."],
        ["Loss/a", "The first that fits"],
        ["Hits/Share", ""],
    ]
    assert seen["groups"] == ["By class (newest)", "Loss (1)", "Hits (1)"]
    assert seen["table"] == [["Class", "Err", "AP"], ["cat", "0.500", "0.000"], ["dog", "–", "0.250"]]
    assert seen["html"] == 0


def test_charts_of_a_project_without_descriptions(web_server, tmp_path):
    """Ensure that without entries every metric is a chart of its prefix's group, with no other project's words."""
    web_server.answers = answers([])
    web_server.answers["/api/experiments/g/a/view"] = {"open": ["Score", "Loss", "Hits"]}
    parts = loaded(*(f"[data-group={group}] .chart-card" for group in ("Score", "Loss", "Hits")))
    (seen,) = read(web_server, tmp_path, ("exp/g/a/metrics", parts, METRICS))
    assert [title for title, help_text in seen["charts"] if help_text] == ["Learning rate"]
    lines = ["Score/AP/cat", "Score/AP/dog", "Score/Err/cat", "Loss/a", "Hits/L 0", "Hits/L 1"]
    assert [title for title, _ in seen["charts"]] == ["Score/all", "Learning rate", *lines]
    assert (seen["groups"], seen["table"]) == (["Score (3)", "Loss (1)", "Hits (2)"], [])


def test_the_duel_compares_ledgers_of_one_matching_rule(web_server, tmp_path):
    """Ensure that ledgers of any schema compare by their rule and all its parameters, and that the rule is shown."""
    web_server.answers = answers([])
    pairs = ["v1 v2", "v2 v3", "iou5 iou5b", "v3 far", "iou5 iou7", "v3 iou7", "bare v1"]
    js = """[document.querySelector('#duel-body .msg.err')?.innerText ?? '', document.querySelector('.duel-meta').innerText]"""
    seen = read(web_server, tmp_path, *(
        (f"duel?a=g/a%7C{a}&b=g/a%7C{b}", ".duel-meta", js) for a, b in map(str.split, pairs)
    ))  # fmt: skip
    warnings = {pair: warning for pair, (warning, _) in zip(pairs, seen)}
    rule = "different matching rules"
    assert warnings == {
        "v1 v2": "",
        "v2 v3": "",
        "iou5 iou5b": "",
        "v3 far": f"{rule} (centres < 2 m / centres < 4 m)",
        "iou5 iou7": f"{rule} (<b>IoU</b> ≥ 0.5 / IoU ≥ 0.7)",
        "v3 iou7": f"{rule} (centres < 2 m / IoU ≥ 0.7)",
        "bare v1": f"{rule} (iou_3d (car = 0.7, bus = 0.5) / centre distance < 2 m)",
    }
    found = [meta.split("found = matched by ")[1].split(" at the run's")[0] for _, meta in seen]
    assert found == ["centre distance < 2 m"] * 2 + ["<b>IoU</b> ≥ 0.5", "centres < 2 m", "<b>IoU</b> ≥ 0.5",
                     "centres < 2 m", "iou_3d (car = 0.7, bus = 0.5)"]  # fmt: skip


def test_the_queue_says_the_rule_between_its_users(web_server, tmp_path):
    """Ensure that the queue names the rule that is on (`serve --queue-policy`), and only if several users wait."""

    def hint(policy: str, *owners: str) -> str:
        web_server.answers = answers([])
        web_server.answers["/api/system"]["queue_policy"] = policy
        queued = {"kind": "managed", "status": "queued", "metrics_db": False}
        web_server.answers["/api/experiments"] = [
            RUN | queued | {"name": f"g/{i}", "queue_pos": i, "owner": owner} for i, owner in enumerate(owners)
        ]
        return read(web_server, tmp_path, ("", "#queue li", "document.querySelector('.hint').innerText"))[0]

    assert "least training time lately" in hint("time", "alice", "bob")
    assert "fewest active trainings" in hint("turns", "alice", "bob")
    others = hint("fifo", "alice", "bob") + hint("time", "bob", "bob")
    assert "next is" not in others.lower()


def node(key: str, status: str, *children: dict) -> dict:
    """A node of the tree that POST /config-tree returns: a map with children, else a value"""
    below = sum(c["n"] for c in children) if children else int(status != "same")
    return {"k": key, "p": key, "t": "map" if children else "scalar", "s": status, "n": below, "v": 1, "o": 1, "c": children}  # fmt: skip


# Per row of the config tree its key, where the key starts, and the space between the arrow and the mark (null without)
TREE_ROWS = """[...document.querySelectorAll('#tree summary, #tree .leaf')].map((row) => {
  const left = (el) => el.getBoundingClientRect().left, mark = row.querySelector('.cm[title]');
  const arrow = row.matches('summary') ? parseFloat(getComputedStyle(row, '::before').width) : 0;
  const end = left(row) + parseFloat(getComputedStyle(row).paddingLeft) + arrow;
  return [row.querySelector('.ck').textContent, left(row.querySelector('.ck')), mark && left(mark) - end];
})"""


def test_the_marks_of_the_config_tree_have_their_own_column(web_server, tmp_path):
    """Ensure that the mark of a difference stands beside the arrow of its row, and that the keys of a level align."""
    level = [node(f"{kind}-{s}", s, *([node(f"in-{s}", s)] if kind == "map" else []))
             for kind in ("map", "value") for s in ("same", "changed", "added", "removed")]  # fmt: skip
    web_server.answers = answers([])
    web_server.answers |= {
        "/api/groups": [{"name": "g", "baseline": "g/base"}],
        "/api/experiments/g/a": RUN | {"config_rel": "a.yaml"},
        "/api/experiments/g/a/config": "",
        "/api/experiments/g/a/config-docs": {},
        "/api/config-tree": {"tree": node("", "same", *level), "logged": False},
    }
    (rows,) = read(web_server, tmp_path, ("exp/g/a/config", "#tree .leaf", TREE_ROWS))
    assert len(rows) == 12
    assert all(space >= 0 for _, _, space in rows if space is not None), rows
    assert sum(space is not None for _, _, space in rows) == 9
    assert len({start for key, start, _ in rows if not key.startswith("in-")}) == 1, rows
