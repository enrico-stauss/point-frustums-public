"""The run's record of the environment it trains in (store meta `environment`) and of its changes between launches."""

import getpass
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr import environment  # noqa: E402
from expmgr.store import MetricsStore  # noqa: E402
from test_expmgr import launch, rows  # noqa: E402

CASES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests", "data", "environment_changes.json")


def add_distribution(site, name: str, version: str | None, directory: str | None = None):
    """An installed distribution below site; without a version its METADATA is broken"""
    info = site / f"{directory or name}-{version or 'broken'}.dist-info"
    info.mkdir(parents=True)
    if version:
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    return info


@pytest.fixture
def store(tmp_path):
    store = MetricsStore(str(tmp_path / "run" / "metrics.db"))
    yield store
    store.close()


def relaunch(monkeypatch, store, **changed) -> None:
    """Record a launch in an environment with the given fields, on top of a base one"""
    base = {"python": "3.14.0", "platform": "Darwin arm64", "lock_sha256": "aa", "key_packages": ["torch"],
            "packages": {"numpy": "2.3.0", "torch": "2.9.0"}}  # fmt: skip
    monkeypatch.setattr(environment, "collect", lambda key_packages: {**base, **changed})
    environment.record(store, key_packages=("torch",))


def test_packages_are_normalized_sorted_and_the_imported_duplicate_wins(tmp_path, monkeypatch):
    """Ensure that names are normalized and sorted, and that the first of two copies on sys.path is recorded."""
    first, second = tmp_path / "first", tmp_path / "second"
    add_distribution(first, "Zoo_Pack.age", "1.0")
    add_distribution(first, "alpha", "2.0")
    add_distribution(second, "zoo-pack-age", "0.9")
    monkeypatch.setattr(sys, "path", [str(first), str(second)])
    assert list(environment.installed_packages().items()) == [("alpha", "2.0"), ("zoo-pack-age", "1.0")]


def test_a_broken_distribution_is_skipped(tmp_path, monkeypatch):
    """Ensure that distributions without readable metadata are left out and the others recorded."""
    add_distribution(tmp_path, "good", "1.0")
    add_distribution(tmp_path, "empty", None)
    (add_distribution(tmp_path, "undecodable", None) / "METADATA").write_bytes(b"Name: \xff\xfe\nVersion: 1\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    found = importlib.metadata.distributions

    class Raising:
        @property
        def metadata(self):
            raise RuntimeError("broken")

    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [Raising(), *found()])
    assert environment.installed_packages() == {"good": "1.0"}


def test_the_lock_is_the_one_of_the_working_directory(tmp_path, monkeypatch):
    """Ensure that the lock's hash is recorded, and null without a lock."""
    monkeypatch.chdir(tmp_path)
    assert environment.collect(())["lock_sha256"] is None
    (tmp_path / "uv.lock").write_bytes(b"version = 1\n")
    assert environment.collect(())["lock_sha256"] == hashlib.sha256(b"version = 1\n").hexdigest()


def test_the_record_does_not_identify_the_machine_or_its_user():
    """Ensure that no path, user or host name and no variable is in the record."""
    os.environ["EXPMGR_TEST_SECRET"] = "a-secret-value"
    try:
        record = environment.collect(("torch",))
    finally:
        del os.environ["EXPMGR_TEST_SECRET"]
    assert set(record) == {"python", "platform", "lock_sha256", "key_packages", "packages"}
    words = json.dumps(record).split('"')
    assert not [w for w in words if "/" in w or "\\" in w or "a-secret-value" in w]
    assert not {getpass.getuser(), socket.gethostname()} & set(words)


def test_changes_match_the_shared_cases():
    """Ensure that a resume finds the same changes, in the same order, as the server between two runs."""
    with open(CASES, encoding="utf-8") as fp:
        for case in json.load(fp):
            assert environment.changes(case["from"], case["to"]) == case["changes"], case["what"]


def test_a_relaunch_in_the_same_environment_is_silent(store, monkeypatch, capsys):
    """Ensure that a first launch and one in the same environment warn of nothing and leave no history."""
    relaunch(monkeypatch, store)
    relaunch(monkeypatch, store)
    assert capsys.readouterr().err == "" and store.get_meta("environment_changes") is None


def test_each_change_is_warned_of_and_kept(store, monkeypatch, capsys):
    """Ensure that a change is one log line, the newest environment replaces the record and the history grows."""
    relaunch(monkeypatch, store)
    relaunch(monkeypatch, store, python="3.14.1", packages={"numpy": "2.3.0", "torch": "2.10.0"})
    assert capsys.readouterr().err == (
        "expmgr: warning: the environment changed since the previous launch of this run: "
        "python 3.14.0 -> 3.14.1, torch 2.9.0 -> 2.10.0\n"
    )
    assert store.get_meta("environment")["packages"]["torch"] == "2.10.0"
    relaunch(
        monkeypatch, store, python="3.14.1", packages={"torch": "2.10.0", **{f"nvidia-{i}": "1" for i in range(9)}}
    )
    line = capsys.readouterr().err
    assert line.count("\n") == 1 and "nvidia-0 1 added" in line and line.endswith("nvidia-7 1 added and 2 more\n")
    first, second = store.get_meta("environment_changes")
    assert [c["name"] for c in first["changes"]] == ["python", "torch"] and first["time"] <= second["time"]
    assert len(second["changes"]) == 10  # all of them, also those the log only counts
    assert second["changes"][-1] == {"name": "numpy", "from": "2.3.0", "to": None}


def test_a_failure_to_collect_does_not_stop_the_launch(store, monkeypatch, capsys):
    """Ensure that a launch whose environment cannot be read goes on, without the previous launch's record."""
    relaunch(monkeypatch, store)

    def fail(key_packages):
        raise RuntimeError("no metadata")

    monkeypatch.setattr(environment, "collect", fail)
    environment.record(store)
    assert "not recorded" in capsys.readouterr().err and store.get_meta("environment") is None


def test_an_unreadable_earlier_record_does_not_stop_the_launch(store, monkeypatch, capsys):
    """Ensure that a launch after a record of another shape goes on."""
    store.set_meta("environment", {"python": "3.14.0"})
    relaunch(monkeypatch, store)
    assert "not recorded" in capsys.readouterr().err


def test_an_unreadable_history_does_not_stop_the_launch(store, monkeypatch, capsys):
    """Ensure that a change after a history of another shape is recorded, in a new history."""
    relaunch(monkeypatch, store)
    store.set_meta("environment_changes", 1)
    relaunch(monkeypatch, store, python="3.14.1")
    assert "python 3.14.0 -> 3.14.1" in capsys.readouterr().err
    assert [len(entry["changes"]) for entry in store.get_meta("environment_changes")] == [1]
    assert store.get_meta("environment")["python"] == "3.14.1"


def test_the_launcher_records_and_a_resume_compares(tmp_path):
    """Ensure that a launch records its environment, a resume warns of a change, and one without a record does not."""
    proc, run_dir, db = launch(tmp_path, max_epochs=2, fail_at_step=12)
    assert proc.returncode != 0 and "environment changed" not in proc.stderr
    meta = lambda key: [json.loads(v) for (v,) in rows(db, "SELECT value FROM meta WHERE key = ?", key)]  # noqa: E731
    (recorded,) = meta("environment")
    assert recorded["python"] == platform.python_version() and recorded["key_packages"] == ["torch"]
    assert recorded["packages"]["torch"] == importlib.metadata.version("torch")

    checkpoints = os.path.join(run_dir, "lightning_logs", "version_0", "checkpoints")
    resume = {"EXPMGR_RESUME": os.path.join(checkpoints, os.listdir(checkpoints)[0])}
    store = MetricsStore(db)
    store.set_meta("environment", {**recorded, "packages": {**recorded["packages"], "torch": "0.1"}})
    store.close()
    proc, _, _ = launch(tmp_path, max_epochs=2, env=resume)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert f"previous launch of this run: torch 0.1 -> {recorded['packages']['torch']}\n" in proc.stderr
    assert meta("environment") == [recorded] and len(meta("environment_changes")[0]) == 1

    # A run from before the record
    store = MetricsStore(db)
    store.delete_meta("environment")
    store.delete_meta("environment_changes")
    store.close()
    proc, _, _ = launch(tmp_path, max_epochs=3, env=resume)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "environment changed" not in proc.stderr
    assert meta("environment") == [recorded] and meta("environment_changes") == []
