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
NONE = {
    "help": None,
    "kind": None,
    "title": None,
    "label": None,
    "columns": [],
    "requires": None,
    "means": [],
    "better": [],
}  # as the server serializes an entry
CHARTS = [
    NONE | {"match": "Score/all", "help": "All <b>classes</b>"},
    NONE
    | {
        "match": "Score/*/*",
        "help": "newest",
        "kind": "table",
        "title": "By class",
        "columns": ["Err", "AP"],
        "requires": "AP",
    },
    NONE | {"match": "Score/AP", "help": "Per class"},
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
        f"{run}/view": {},
        f"{run}/checkpoints": [],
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

    def do_PUT(self):
        """The view settings of an experiment: taken, not kept"""
        self.rfile.read(int(self.headers["Content-Length"]))
        self._json({})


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
        steps.append(_when(selector, f"return Promise.resolve({js}).then((x) => JSON.stringify(x));"))
    path = tmp_path / "script.json"
    path.write_text(json.dumps(steps), encoding="utf-8")
    result = subprocess.run([sys.executable, BROWSER, str(path)], capture_output=True, text=True, timeout=180, check=False)  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    return [json.loads(json.loads(line[6:])) for line in result.stdout.splitlines() if line.startswith("eval: ")]


# Per chart its title and help text, per group its heading, and HTML that got into a title
METRICS = """({
  charts: [...document.querySelectorAll('.chart-card')].map((c) => [c.dataset.title, c.querySelector('.chart-info')?.dataset.help ?? '']),
  groups: [...document.querySelectorAll('details.group')].map((d) => d.querySelector('summary').innerText),
  html: document.querySelectorAll('.chart-card .chart-title b').length })"""


def loaded(*parts: str) -> str:
    """The selector of a page that has all the parts (they load one by one)"""
    return "body" + "".join(f":has({part})" for part in parts)


def test_charts_are_described_by_the_project(web_server, tmp_path):
    """Ensure that help texts and combined charts come from the project's entries, the first that fits, as text."""
    web_server.answers = answers(CHARTS)
    web_server.answers["/api/experiments/g/a/view"] = {"open": ["Score", "Loss", "Hits"]}
    parts = loaded(
        "[data-group=Score] .chart-card",
        "[data-group=Loss] .chart-card",
        "[data-group=Hits] .chart-card",
    )
    (seen,) = read(web_server, tmp_path, ("exp/g/a/metrics", parts, METRICS))
    assert seen["charts"] == [
        ["Score/all", "All <b>classes</b>"],
        ["Learning rate", "The learning rate per optimizer parameter group, as the scheduler sets it."],
        ["Loss/a", "The first that fits"],
        ["Hits/Share", ""],
        ["Score/Err", ""],
        ["Score/AP", "Per class"],
    ]
    assert seen["groups"] == ["Loss (1)", "Hits (1)", "Score (2)"]
    assert seen["html"] == 0


# Per class the dots of a chart from the bottom to the top: [run, newest, hollow, opacity], the curves of a chart of one run
DOTS = """(async () => {
  const card = (title) => document.querySelector(`.chart-card[data-title="${title}"]`);
  const dots = (title) => Object.fromEntries([...card(title).querySelectorAll('[data-row]')].map((g) => [g.dataset.row,
    [...g.querySelectorAll('circle')].map((c) => [c.dataset.run, 'last' in c.dataset, 'empty' in c.dataset, +c.getAttribute('opacity')])]));
  const first = { AP: dots('Score/AP'), Err: dots('Score/Err') };
  const pressed = () => [...document.querySelectorAll('.legend [aria-pressed=true]')].map((b) => [b.closest('.chart-card').dataset.title, b.dataset.label]);
  const click = () => card('Score/AP').querySelector('.legend [data-label="g/a"]').click();
  click();
  const picked = [pressed(), dots('Score/Err')];
  await new Promise((done) => setTimeout(done, 5300));
  const color = (el) => el && getComputedStyle(el).backgroundColor;
  document.querySelector('[data-variant="1"]')?.click();
  await new Promise((done) => setTimeout(done, 700));
  const badges = [...card('Score/AP').querySelectorAll('.chart-title span')].map((s) => s.className);
  return { ...first, picked, badges, then: pressed(), colors: [...card('Score/AP').querySelectorAll('.legend .dot')].map(color) };
})()"""


def test_compared_runs_are_dots_per_class(web_server, tmp_path):
    """Ensure that newer dots lie on older ones across runs, that a class without AP is hollow, and that a run is in front in all charts."""
    web_server.answers = answers(CHARTS)
    web_server.answers["/api/experiments"] = [RUN, RUN | {"id": 2, "name": "g/b"}]
    web_server.answers["/api/experiments/g/a/view"] = {"open": ["Score"], "compare": ["g/b"]}
    web_server.answers["/api/experiments/g/a/tags"] += [{"name": "Score/Err/dog"}, {"name": "Near/AP/cat"}]
    variant = {"of": "Score", "group": "Near", "labels": ["All", "Close"], "help": None}
    web_server.answers["/api/system"]["project"]["metric_variant"] = variant

    def points(*values):
        return [[10 * (i + 1), 0, v] for i, v in enumerate(values)]

    # Run b trained shorter: its newest value (step 20) counts as new as the one of run a (step 30)
    web_server.answers["/api/compare"] = {
        "g/a": {"steps_per_epoch": 10, "series": {"Score/AP/cat": points(0.1, 0.2, 0.3), "Score/AP/dog": points(0, 0, 0.5),
                                                  "Score/Err/cat": points(3, 2, 1), "Score/all/val": points(1, 2), "Score/Err/dog": points(1, 1, None)}},
        "g/b": {"steps_per_epoch": 10, "series": {"Score/AP/cat": points(0, 0), "Score/AP/dog": points(0.1, 0.4),
                                                  "Score/Err/cat": points(1, 1), "Score/all/val": points(2, 1), "Score/Err/dog": points(2, 1)}},
    }  # fmt: skip
    (seen,) = read(web_server, tmp_path, ("exp/g/a/metrics", loaded("[data-title='Score/AP'] circle"), DOTS))
    assert list(seen["AP"]) == ["dog", "cat"], "the rows are in the order of the first run's AP"
    assert [(run, last) for run, last, *_ in seen["AP"]["cat"]] == [
        ("g/a", False),
        ("g/b", False),
        ("g/a", False),
        ("g/a", True),
        ("g/b", True),
    ]
    opacities = [opacity for *_, opacity in seen["AP"]["cat"]]
    assert opacities == sorted(opacities) and opacities[-1] == 1
    assert [dot[:3] for dot in seen["Err"]["cat"] if dot[0] == "g/b"] == [["g/b", True, True]], "hollow, no trail"
    assert [dot[:3] for dot in seen["Err"]["dog"] if dot[0] == "g/a"] == [["g/a", True, True]], "NaN is no newest value"
    pressed, dots = seen["picked"]
    in_front = [["Score/all", "g/a"], ["Score/Err", "g/a"], ["Score/AP", "g/a"]]
    assert pressed == in_front, "the run is in front in the line charts as well"
    assert dots["cat"][-1][0] == "g/a" and dots["cat"][-1][3] == 1 and dots["cat"][0][:2] == ["g/b", True]
    assert dots["cat"][0][3] < 0.2
    assert seen["badges"] == ["set", "sub"], "as on a chart drawn with the switch on"
    assert seen["then"] == [] and len(set(seen["colors"])) == 2


# The charts of a page and the newest value of each curve or dot, before and after a click on the second side of the switch
SWITCH = """(async () => {
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const state = () => ({
    groups: [...document.querySelectorAll('details.group')].map((d) => d.querySelector('summary').innerText),
    charts: Object.fromEntries([...document.querySelectorAll('.chart-card')].map((c) => [c.querySelector('.chart-title').innerText.replace(/\\s+/g, ' '),
      c._chart.opts.series.map((s) => [s.label, s.points.at(-1)?.[1]])])) });
  const first = state();
  document.querySelector('[data-variant="1"]').click();
  // The charts are asked for again: both of the second set are there once the answer is drawn
  const drawn = () => [...document.querySelectorAll('.chart-card')].every((c) => c._chart) && ['Score/AP i close', 'Score/all i close'].every((title) => title in state().charts);
  for (const from = Date.now(); !drawn() && Date.now() - from < 30000;) await wait(50);
  return [first, state()];
})()"""

# The rows of the table, before and after the same click
TABLE = """(() => {
  const rows = () => [...document.querySelectorAll('.class-table tr')].map((r) => [...r.children].map((c) => c.innerText));
  const first = rows();
  document.querySelector('[data-variant="1"]').click();
  return [document.querySelector('.class-table h3').textContent, first, rows()];
})()"""


def test_metrics_logged_twice_are_one_set_of_charts(web_server, tmp_path):
    """Ensure that a second set of metrics is a switch over the charts and the table of the first, not more of them."""
    web_server.answers = answers(CHARTS)
    run = "/api/experiments/g/a"
    variant = {"of": "Score", "group": "Near", "labels": ["All", "Close"], "help": None}
    web_server.answers["/api/system"]["project"]["metric_variant"] = variant
    twins = {"Near/AP/cat": 0.8, "Near/AP/dog": 0.9, "Near/Err/cat": 0.7, "Near/all/val": 0.6, "Near/only/val": 0.1}
    series = VALUES | {tag: [[0, 0, value], [1, 1, value]] for tag, value in twins.items()}
    web_server.answers["/api/compare"] = {"g/a": {"series": series, "steps_per_epoch": None}}
    web_server.answers[f"{run}/tags"] = [{"name": tag, "last_value": points[-1][2]} for tag, points in series.items()]
    web_server.answers[f"{run}/view"] = {"open": ["Score"]}
    (first, second), (title, table, near) = read(
        web_server,
        tmp_path,
        ("exp/g/a/metrics", loaded("[data-group=Score] .chart-card"), SWITCH),
        ("exp/g/a/overview", ".class-table td", TABLE),
    )
    assert first["groups"] == second["groups"] == ["Loss (1)", "Hits (1)", "Near (1)", "Score (2)"]
    assert first["charts"]["Score/AP i"] == [["cat", 0], ["dog", 0.25]]
    assert second["charts"]["Score/AP i close"] == [["cat", 0.8], ["dog", 0.9]]
    assert second["charts"]["Score/all i close"] == [["val", 0.6]], "the key metric on top as well"
    assert second["charts"]["Learning rate i"] == first["charts"]["Learning rate i"]
    assert title == "By class (newest)"
    assert table == [["Class", "Err", "AP"], ["cat", "0.500", "0.000"], ["dog", "–", "0.250"]]
    assert near == [["Class", "Err", "AP"], ["cat", "0.700", "0.800"], ["dog", "–", "0.900"]]


# Per row its class, its label, and per run its value: *value* the best one, (value) one that says nothing
RUNS_TABLE = """(async () => {
  const cell = (c) => (c.classList.contains('best') ? `*${c.innerText}*` : c.classList.contains('nothing') ? `(${c.innerText})` : c.innerText);
  const rows = () => [...document.querySelectorAll('.run-table tbody tr')].map((r) => [r.className, r.children[0].innerText, ...[...r.children].slice(1).map(cell)]);
  const first = rows(), names = [...document.querySelectorAll('.run-table thead th')].map((h) => h.innerText);
  document.querySelector('[data-variant="1"]').click();
  const near = rows();
  document.querySelectorAll('#c-list input:checked').forEach((box) => box.click());
  await new Promise((done) => setTimeout(done, 300));
  return [names, first, near, document.querySelectorAll('.run-table, [data-variant]').length];
})()"""


def test_compared_runs_have_their_metrics_side_by_side(web_server, tmp_path):
    """Ensure that the Overview of Compare has a row per metric and class and marks the best run, by the direction that the run logged."""
    charts = [c | {"means": ["Score/mErr/val", "Score/mAP/val"], "better": ["max", "max"]} if c["kind"] == "table" else c for c in CHARTS]  # fmt: skip
    web_server.answers = answers(charts)
    web_server.answers["/api/experiments"] = [RUN, RUN | {"id": 2, "name": "g/b"}]
    variant = {"of": "Score", "group": "Near", "labels": ["All", "Close"], "help": None}
    web_server.answers["/api/system"]["project"]["metric_variant"] = variant
    web_server.answers["/api/environments"] = {}
    values = {
        "g/a": {"all/val": 0.5, "mErr/val": 0.4, "mAP/val": 0.3, "Err/cat": 0.7, "Err/dog": 0.2, "AP/cat": 0.6, "AP/dog": 0.1},
        "g/b": {"all/val": 0.6, "mErr/val": 0.3, "mAP/val": 0.3, "Err/cat": 0.8, "Err/dog": 0.1, "AP/cat": 0.61, "AP/dog": 0.0},
    }  # fmt: skip
    for run, logged in values.items():
        web_server.answers[f"/api/experiments/{run}/tags"] = [
            # Only run b says that a lower Err is better, against the project's entry
            {"name": f"Score/{t}", "last_value": v, "better": "min" if run == "g/b" and "Err" in t else None}
            for t, v in logged.items()
        ] + [{"name": "Near/mAP/val", "last_value": values[run]["all/val"], "better": None}]
    ((names, table, near, left),) = read(
        web_server, tmp_path, ("compare?names=g/a,g/b&tab=overview", loaded(".run-table td"), RUNS_TABLE)
    )
    assert names == ["Metric", "g/a", "g/b"]
    assert table == [
        ["strong", "all ↑", "0.5000", "*0.6000*"],
        ["strong", "mErr ↓", "0.4000", "*0.3000*"],
        ["sub", "cat", "*0.7000*", "0.8000"],
        ["sub", "dog", "0.2000", "(0.1000)"],
        ["strong", "mAP ↑", "0.3000", "0.3000"],
        ["sub", "cat", "0.6000", "*0.6100*"],
        ["sub", "dog", "*0.1000*", "0.0000"],
    ]
    assert ["strong", "mAP ↑", "0.5000", "*0.6000*"] in near
    assert left == 0, "nothing of the runs stays once none is selected"


# A new validation of run a while its table is folded and shows the second set: the row of all, and whether it is open
NEXT_VALIDATION = """(async () => {
  const send = window.fetch;
  document.querySelector('[data-variant="1"]').click();
  document.querySelector('details.group').open = false;
  window.fetch = async (url, opts) => {
    const answer = await send(url, opts);
    if (!String(url).endsWith('g/a/tags')) return answer;
    return new Response(JSON.stringify((await answer.json()).map((t) => ({ ...t, last_value: 0.9 }))), { headers: { 'Content-Type': 'application/json' } });
  };
  await new Promise((done) => setTimeout(done, 6000));
  return [...document.querySelectorAll('.run-table .strong td')].map((c) => c.textContent).concat(document.querySelector('details.group').open);
})()"""


def test_the_metrics_side_by_side_follow_a_training(web_server, tmp_path):
    """Ensure that the table on Compare shows a new validation of a running experiment, and stays folded and switched."""
    web_server.answers = answers([CHARTS[1]])
    web_server.answers["/api/experiments"] = [RUN | {"status": "running"}, RUN | {"id": 2, "name": "g/b"}]
    variant = {"of": "Score", "group": "Near", "labels": ["All", "Close"], "help": None}
    web_server.answers["/api/system"]["project"]["metric_variant"] = variant
    for run in ("a", "b"):
        web_server.answers[f"/api/experiments/g/{run}/tags"] = [
            {"name": f"{group}/{tag}", "last_value": value}
            for group, value in (("Score", 0.2), ("Near", 0.3))
            for tag in ("AP/cat", "all/val")
        ]
    page = ("compare?names=g/a,g/b&tab=overview", loaded(".run-table td"), NEXT_VALIDATION)
    assert read(web_server, tmp_path, page) == [["0.9000", "0.3000", "–", "–", False]]


# Uses the switch while the refresh of a live run waits for the view settings from before
LATE_VIEW = """(async () => {
  const wait = (ms) => new Promise((done) => setTimeout(done, ms));
  const send = window.fetch;
  let asked;
  const refresh = new Promise((done) => { asked = done; });
  window.fetch = async (url, opts) => {
    const answer = await send(url, opts);
    if (String(url).endsWith('/view') && opts?.method !== 'PUT') { asked(); await wait(1200); }
    return answer;
  };
  await refresh;
  document.querySelector('[data-variant="1"]').click();
  await wait(1800);
  return document.querySelector('[data-variant="1"]').classList.contains('on');
})()"""


def test_a_refresh_does_not_undo_the_switch(web_server, tmp_path):
    """Ensure that the second set of metrics stays on if an older answer with the view settings arrives after the click."""
    web_server.answers = answers(CHARTS)
    run = "/api/experiments/g/a"
    variant = {"of": "Score", "group": "Near", "labels": ["All", "Close"], "help": None}
    web_server.answers["/api/system"]["project"]["metric_variant"] = variant
    web_server.answers[run] = RUN | {"status": "running", "progress": None}
    web_server.answers[f"{run}/tags"].append({"name": "Near/AP/cat", "last_value": 0.1})
    assert read(web_server, tmp_path, ("exp/g/a/overview", ".class-table td", LATE_VIEW)) == [True]


def test_charts_of_a_project_without_descriptions(web_server, tmp_path):
    """Ensure that without entries every metric is a chart of its prefix's group, with no other project's words."""
    web_server.answers = answers([])
    web_server.answers["/api/experiments/g/a/view"] = {"open": ["Score", "Loss", "Hits"]}
    parts = loaded(*(f"[data-group={group}] .chart-card" for group in ("Score", "Loss", "Hits")))
    (seen,) = read(web_server, tmp_path, ("exp/g/a/metrics", parts, METRICS))
    assert [title for title, help_text in seen["charts"] if help_text] == ["Learning rate"]
    lines = ["Score/AP/cat", "Score/AP/dog", "Score/Err/cat", "Loss/a", "Hits/L 0", "Hits/L 1"]
    assert [title for title, _ in seen["charts"]] == ["Score/all", "Learning rate", *lines]
    assert seen["groups"] == ["Score (3)", "Loss (1)", "Hits (2)"]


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
