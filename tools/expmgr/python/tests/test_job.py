import json

from expmgr import job


def test_progress_and_result_are_written_where_the_environment_says(tmp_path, monkeypatch):
    progress, result = tmp_path / "p.json", tmp_path / "r.json"
    monkeypatch.setenv("EXPMGR_PROGRESS", str(progress))
    monkeypatch.setenv("EXPMGR_RESULT", str(result))
    job.progress(3, 10, unit="frames", phase="eval")
    assert json.loads(progress.read_text()) == {"done": 3, "total": 10, "unit": "frames", "phase": "eval"}
    job.progress(4)
    assert json.loads(progress.read_text()) == {"done": 4, "total": None, "unit": "items"}
    job.result({"ledger": "/x.db"})
    assert json.loads(result.read_text()) == {"ledger": "/x.db"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.json", "r.json"]


def test_outside_of_expmgr_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("EXPMGR_PROGRESS", raising=False)
    monkeypatch.delenv("EXPMGR_RESULT", raising=False)
    monkeypatch.chdir(tmp_path)
    job.progress(1, 2)
    job.result({"a": 1})
    assert not list(tmp_path.iterdir())
