"""Artifacts: what a run may log, what is left out, and that a job writes them next to its training."""

import contextlib
import json
import os
import subprocess
import sys

import pytest

from test_run import HERE, _db, meta, rows  # noqa: F401  # pylint: disable=unused-import

import expmgr
from expmgr.store import MetricsStore

TYPE = "toy/table@v1"


def stored(db: str) -> list[tuple]:
    """(id, media type, key, step, meta, data) of every artifact"""
    found = rows(db, "SELECT id, media_type, key, step, meta, data FROM artifacts ORDER BY id")
    return [(*row[:4], json.loads(row[4]), bytes(row[5])) for row in found]


def test_an_artifact_is_stored_as_given(db):
    """Ensure that bytes stay as they are, text is UTF-8, and other values are JSON that a browser parses."""
    with expmgr.run() as run:
        run.log_artifact(TYPE, 1, "a", {"unit": "dB"}, b"\x00\xff")
        run.log_artifact(TYPE, 2, "a", None, "é")
        run.log_artifact("toy/other@v12", 3, "b", {"best": float("nan")}, [[1, float("inf")], None])
    assert stored(db) == [
        (1, TYPE, "a", 1, {"unit": "dB"}, b"\x00\xff"),
        (2, TYPE, "a", 2, {}, "é".encode()),
        (3, "toy/other@v12", "b", 3, {"best": None}, b"[[1, null], null]"),
    ]


WRONG = [
    ("toy/table", 1, "a", None, b""),
    ("toy/table@v0", 1, "a", None, b""),
    ("Toy/table@v1", 1, "a", None, b""),
    ("../table@v1", 1, "a", None, b""),
    ("toy/table@v1\n", 1, "a", None, b""),
    (None, 1, "a", None, b""),
    (TYPE, 1, "", None, b""),
    (TYPE, 1, "a" * 201, None, b""),
    (TYPE, 1, 7, None, b""),
    (TYPE, "last", "a", None, b""),
    (TYPE, 1, "a", ["no", "object"], b""),
    (TYPE, 1, "a", {"x": object()}, b""),
    (TYPE, 1, "a", None, object()),
]


@pytest.mark.parametrize("recording", [True, False])
@pytest.mark.parametrize("wrong", WRONG, ids=lambda wrong: repr(wrong)[:40])
def test_a_wrong_argument_raises(db, wrong, recording):
    """Ensure that a mistake in the call shows at once, also in the processes that do not record."""
    with expmgr.run(main=recording) as run:
        with pytest.raises((ValueError, TypeError)):
            run.log_artifact(*wrong)
    assert not recording or stored(db) == []


def test_what_is_too_large_is_left_out_and_counted(db, monkeypatch, capsys):
    """Ensure that a size limit ends no training: the artifact is left out, said once and recorded with its reason."""
    monkeypatch.setenv("EXPMGR_ARTIFACT_MB", "0.001")
    monkeypatch.setenv("EXPMGR_ARTIFACTS_MB", "0.0025")
    with expmgr.run() as run:
        run.log_artifact(TYPE, 1, "fits", None, bytes(990))
        run.log_artifact(TYPE, 2, "large", None, bytes(1000))  # with its meta `{}` over 1000 bytes
        first = meta(db)["artifacts_skipped"]
        run.log_artifact(TYPE, 3, "fits", None, bytes(990))
        run.log_artifact(TYPE, 4, "no room", None, bytes(990))
        run.log_artifact(TYPE, 5, "fits", None, bytes(500))
        monkeypatch.setenv("EXPMGR_ARTIFACT_MB", "1")  # read once, at the start
        run.log_artifact(TYPE, 6, "meta", {"x": "y" * 5000}, b"")
        run.log({"loss": 1}, 6)
    assert [row[2:4] for row in stored(db)] == [("fits", 1), ("fits", 3), ("fits", 5)]
    assert first == {"count": 1, "media_type": TYPE, "key": "large", "step": 2, "bytes": 1002,
                     "reason": "it has 0.0 MB, over 0.001 MB (EXPMGR_ARTIFACT_MB)"}  # fmt: skip
    last = meta(db)["artifacts_skipped"]
    assert (last["count"], last["key"], last["reason"]) == (3, "meta", "its meta has 5009 bytes, over 4096")
    said = [line for line in capsys.readouterr().err.splitlines() if "left out" in line]
    assert len(said) == 1 and "'large'" in said[0]
    assert meta(db)["status"] == "finished"


def test_the_run_is_bounded_by_all_its_artifacts(db, monkeypatch):
    """Ensure that the limit of a run counts what an earlier launch and a job stored, and names its variable."""
    monkeypatch.setenv("EXPMGR_ARTIFACTS_MB", "0.002")
    for _ in range(3):
        with expmgr.run() as run:
            run.log_artifact(TYPE, 1, "a", None, bytes(900))
    assert len(stored(db)) == 2
    assert meta(db)["artifacts_skipped"]["reason"] == "the run's artifacts would pass 0.002 MB (EXPMGR_ARTIFACTS_MB)"


def test_a_resume_drops_later_artifacts(db, monkeypatch):
    """Ensure that a resume, also a second one, leaves no artifact twice, and that no id gets another content."""
    monkeypatch.setenv("EXPMGR_RESUME", "step_2")
    for _ in range(3):
        with expmgr.run() as run:
            run.resumed(2 if rows(db, "SELECT 1 FROM artifacts") else 0)
            for step in range(run.step + 1, 5):
                run.log_artifact(TYPE, step, "a", None, str(step))
    assert [(row[0], row[3]) for row in stored(db)] == [(1, 1), (2, 2), (7, 3), (8, 4)]


def test_a_store_from_before_artifacts_gets_the_table(db):
    """Ensure that a run goes on, and a job writes, in a store that an older expmgr made."""
    with expmgr.run() as run:
        run.log({"loss": 1}, 1)
        run.store._db.execute("DROP TABLE artifacts")  # pylint: disable=protected-access
    with contextlib.closing(MetricsStore(db)) as store:
        assert store.truncate_after(1)["artifacts"] == 0
        assert store.add_artifact(TYPE, 1, "a", None, b"x")
    assert len(stored(db)) == 1


JOB = f"""
import sys
from expmgr.store import MetricsStore
store = MetricsStore(sys.argv[1])
for i in range(20):
    store.add_artifact({TYPE!r}, 1, f"job {{i}}", {{"i": i}}, bytes(1000))
store.close()
"""


def test_a_job_writes_while_the_training_goes_on(db, monkeypatch):
    """Ensure that a job gets into the store of a training that has it open and has just logged a new tag, that its code
    is recorded, and that both together stay within the run's limit."""
    monkeypatch.setenv("EXPMGR_FLUSH_SECS", "1000")
    monkeypatch.setenv("EXPMGR_ARTIFACTS_MB", "0.03")
    code = {"worktree": "/code", "version": "12345678"}
    env = {**os.environ, "PYTHONPATH": os.path.dirname(HERE), "EXPMGR_CODE": json.dumps(code)}
    with expmgr.run() as run:
        run.log({"loss": 1}, 1)
        assert rows(db, "SELECT COUNT(*) FROM scalars") == [
            (0,)
        ]  # buffered: the training does not write again by itself
        # It would wait 30 s for the training's lock and fail
        subprocess.run([sys.executable, "-c", JOB, db], env=env, check=True, timeout=25)
        jobs = [subprocess.Popen([sys.executable, "-c", JOB, db], env=env) for _ in range(2)]
        for i in range(20):
            run.log_artifact(TYPE, 2, f"training {i}", None, bytes(1000))
        assert [job.wait(60) for job in jobs] == [0, 0]
    found = stored(db)
    assert sum(len(json.dumps(row[4])) + len(row[5]) for row in found) <= 30_000
    assert len(found) + meta(db)["artifacts_skipped"]["count"] == 80
    assert all(row[4].get("code") == (code if row[2].startswith("job") else None) for row in found)
