import importlib.util
import json
import os
import tarfile

import pytest
import torch

from point_frustums import ROOT_DIR
from point_frustums.dataloaders import build_jobs, build_streaming
from point_frustums.dataloaders.sampling import write_target_counts
from point_frustums.utils import storage, stream_sync

REPO = os.path.dirname(ROOT_DIR)
EXPMGR_JOB = os.path.join(REPO, "tools", "expmgr", "python", "expmgr", "job.py")


def _write_split(split_dir, chunk_sizes: list[int], counts: bool = True):
    split_dir.mkdir(parents=True, exist_ok=True)
    chunks = [
        {"filename": f"chunk-0-{i}.bin", "chunk_size": n, "chunk_bytes": 10 * n} for i, n in enumerate(chunk_sizes)
    ]
    for chunk in chunks:
        (split_dir / chunk["filename"]).write_bytes(b"")
    (split_dir / "index.json").write_text(json.dumps({"chunks": chunks, "config": {}}))
    if counts:
        n = sum(chunk_sizes)
        write_target_counts(str(split_dir), torch.ones((n, 3), dtype=torch.int64), [f"token-{i}" for i in range(n)])


def _stream(path, parts: dict):
    """A stream with two parts done whose entries say how large they are."""
    _write_split(path / "train", [2, 4])
    _write_split(path / "val", [1])
    state = {"schema": 1, "parts_done": [int(p) for key in parts for p in key.split("-")], "parts": parts}
    state["totals"] = build_streaming.stream_totals(str(path))
    (path / build_streaming.STATE_FILE).write_text(json.dumps(state))
    (path / build_streaming.BUILD_CONFIG_FILE).write_text("dataset: {}\n")


@pytest.fixture
def check_env(tmp_path, monkeypatch):
    """The check in the repository, with a data root and archive sizes that need no network."""
    data_root = tmp_path / "nuscenes"
    data_root.mkdir()
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(build_jobs, "configured_data_root", lambda *args: str(data_root))
    sizes = {}
    monkeypatch.setattr(build_jobs, "archive_bytes", lambda url, **kwargs: sizes.get(url))
    return data_root, sizes


def test_check_build(tmp_path, check_env):
    data_root, sizes = check_env
    output = tmp_path / "stream"
    _stream(output, {"1": {"train": {"bytes": 4e9}, "val": {"bytes": 1e9}}, "2": {"train": {"bytes": 6e9}}})
    sizes[build_streaming.part_url("v1.0-trainval", 4)] = 10_000_000_000
    params = {"parts": ["2", "4"], "output": str(output), "source_dir": "", "num_workers": 2}

    refused = build_jobs.check_build(params)
    assert not refused["ok"] and refused["errors"] == [f"parts 2 of {output} are done already"]

    result = build_jobs.check_build({**params, "parts": ["5", "4"]})
    assert result["ok"] and result["errors"] == []
    assert result["reads"] == [str(data_root)] and result["writes"] == [str(output)]
    # The raw files of the largest part, and the mean stored size of the parts done for each part to build
    assert result["disk"] == [
        {"path": str(data_root), "bytes": round(build_jobs.DEFAULT_ARCHIVE_BYTES * build_jobs.RAW_PER_ARCHIVE_BYTE)},
        {"path": str(output), "bytes": 2 * 5_500_000_000},
    ]
    assert any("parts 5 is unknown" in warning for warning in result["warnings"])
    assert result["estimate_s"] > 2 * build_jobs.OPTIMIZE_S_PER_PART_AND_WORKER / 2
    argv = result["argv"]
    assert argv[:3] == build_jobs.NICE and argv[4:6] == ["-m", "point_frustums.dataloaders.build_streaming"]
    assert argv[argv.index("--parts") + 1] == "4-5" and argv[argv.index("--output") + 1] == str(output)
    assert argv[-2:] == [
        os.path.normpath(os.path.join(REPO, build_jobs.CONFIG)),
        "--data.dataset.version=v1.0-trainval",
    ]
    assert "--source-dir" not in argv

    # A new stream: the default size per part; archives from a directory are read there
    source_dir = tmp_path / "downloads"
    source_dir.mkdir()
    archive = source_dir / build_streaming.part_archive("v1.0-trainval", 1)
    archive.write_bytes(b"x" * 100)
    sizes[archive.as_uri()] = 100
    result = build_jobs.check_build(
        {**params, "parts": ["1"], "output": str(tmp_path / "new"), "source_dir": str(source_dir)}
    )
    assert result["ok"] and result["disk"][1]["bytes"] == build_jobs.DEFAULT_PART_BYTES
    assert result["disk"][0]["bytes"] == round(100 * build_jobs.RAW_PER_ARCHIVE_BYTE)
    assert result["argv"][result["argv"].index("--source-dir") + 1] == str(source_dir)
    assert result["reads"] == [str(data_root), str(source_dir)]


def test_archive_bytes_of_a_file(tmp_path):
    archive = tmp_path / "a b.tgz"
    archive.write_bytes(b"x" * 123)
    assert build_jobs.archive_bytes(archive.as_uri()) == 123
    assert build_jobs.archive_bytes((tmp_path / "missing.tgz").as_uri()) is None


def test_stored_bytes_per_part():
    state = {"parts": {"1-5": {"train": {"bytes": 40}, "val": {"bytes": 10}}, "6": {"train": {"bytes": 10}}}}
    assert build_jobs.stored_bytes_per_part(state) == 10
    assert build_jobs.stored_bytes_per_part({"parts_done": [1]}) == build_jobs.DEFAULT_PART_BYTES


def test_check_build_refuses_without_data_root(tmp_path, check_env, monkeypatch, capsys):
    monkeypatch.setattr(build_jobs, "configured_data_root", lambda *args: None)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"parts": ["1"], "output": str(tmp_path / "new"), "source_dir": "", "num_workers": 2}))
    # A refusal is a result (exit 0), not a failed check
    assert build_jobs.main(["check-build", str(params)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and "no data root" in result["errors"][0]
    params.write_text(json.dumps({"parts": [], "source_dir": ""}))
    assert build_jobs.main(["check-build", str(params)]) == 0
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_check_build_into_a_bucket_with_a_local_copy(tmp_path, check_env, bucket):
    local = tmp_path / "litdata" / "trainval"
    _stream(local, {"1-2": {"train": {"bytes": 4e9}}})
    descriptor = {
        "streams": [{"locations": [{"kind": "local", "uri": str(local)}, {"kind": "s3", "uri": bucket + "/"}]}]
    }
    (local / stream_sync.DESCRIPTOR_FILE).write_text(json.dumps(descriptor))
    params = {"parts": ["3"], "output": bucket, "source_dir": "", "num_workers": 2}

    # The bucket holds no part yet: the local copy is ahead, a build into the bucket would break the prefix
    result = build_jobs.check_build(params, local_streams=str(tmp_path / "litdata"))
    assert not result["ok"] and "holds parts 1-2" in result["errors"][0]
    # A copy that holds the parts, with the build_state.json of a build into the bucket
    for rel in storage.list_files(str(local)):
        storage.write_file(str(local / rel), storage.join(bucket, rel))
    result = build_jobs.check_build(params, local_streams=str(tmp_path / "litdata"))
    assert result["ok"] and result["writes"] == [bucket] and len(result["disk"]) == 1
    assert any("falls behind" in warning for warning in result["warnings"])


def test_verify(tmp_path, monkeypatch, capsys):
    output = tmp_path / "stream"
    _stream(output, {"1": {"train": {"bytes": 60}, "val": {"bytes": 10}}})
    assert build_jobs.verify(str(output)) == {"problems": [], "notes": [], "orphaned": {}, "removed": {}}

    # An interrupted part left a chunk, and the target counts of val do not match its index
    (output / "train" / "chunk-0-9.bin").write_bytes(b"")
    _write_split(output / "val", [1, 1], counts=False)
    result_path = tmp_path / "result.json"
    monkeypatch.setenv("EXPMGR_RESULT", str(result_path))
    assert build_jobs.main(["verify", "--output", str(output)]) == 1
    result = json.loads(result_path.read_text())
    assert result["orphaned"] == {"train": ["chunk-0-9.bin"]} and result["removed"] == {}
    assert any("not in the index" in p for p in result["problems"])
    assert any("does not match" in p for p in result["problems"])
    assert any("totals" in p for p in result["problems"])
    assert json.loads(capsys.readouterr().out) == result

    result = build_jobs.verify(str(output), fix=True)
    assert result["removed"] == {"train": ["chunk-0-9.bin"]} and not (output / "train" / "chunk-0-9.bin").exists()
    assert not any("not in the index" in p for p in result["problems"])


def test_check_verify(tmp_path):
    output = tmp_path / "stream"
    output.mkdir()
    result = build_jobs.check_verify({"output": str(output), "fix": False})
    assert result["ok"] and result["reads"] == [str(output)] and result["writes"] == []
    assert result["argv"][1:] == ["-m", "point_frustums.dataloaders.build_jobs", "verify", "--output", str(output)]
    result = build_jobs.check_verify({"output": str(output), "fix": True})
    assert result["writes"] == [str(output)] and result["argv"][-1] == "--fix"
    assert not build_jobs.check_verify({"output": "s3://b/p", "fix": True})["ok"]
    assert not build_jobs.check_verify({"output": str(tmp_path / "missing"), "fix": False})["ok"]


def test_job_progress(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    monkeypatch.setenv("EXPMGR_PROGRESS", str(path))
    progress = build_streaming.JobProgress(n_parts=2, min_interval_s=0)

    def read():
        return json.loads(path.read_text())

    progress.start(4)
    assert read() == {"done": 0, "total": None, "unit": "bytes", "phase": "part 4: download", "safe_to_cancel": True}
    progress.fetched(30, 100)
    # The other part is assumed to be as large as this one
    assert (read()["done"], read()["total"]) == (30, 200)
    progress.fetched(100, 100)
    progress.update("part 4: optimize", safe_to_cancel=False)
    assert read()["safe_to_cancel"] is False and read()["phase"] == "part 4: optimize"
    progress.part_done()
    progress.start(5)
    progress.fetched(10, 120)
    assert (read()["done"], read()["total"]) == (110, 220)
    progress.fetched(120, 120)
    progress.part_done()
    progress.update("done", safe_to_cancel=True)
    assert read() == {"done": 220, "total": 220, "unit": "bytes", "phase": "done", "safe_to_cancel": True}


@pytest.mark.skipif(not os.path.exists(EXPMGR_JOB), reason="expmgr's job helper is not in this checkout")
def test_job_progress_matches_expmgr(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("expmgr_job", EXPMGR_JOB)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    path = tmp_path / "progress.json"
    monkeypatch.setenv("EXPMGR_PROGRESS", str(path))
    job.progress(5, 10, unit="bytes", phase="part 1: download", safe_to_cancel=True)
    expected = json.loads(path.read_text())
    progress = build_streaming.JobProgress(n_parts=1)
    progress.start(1)
    progress.fetched(5, 10)
    progress.write()
    assert json.loads(path.read_text()) == expected
    assert job.CANCELLED == build_streaming.EXIT_TERMINATED


def test_download_reports_archive_bytes(tmp_path):
    source = tmp_path / "source" / "samples"
    source.mkdir(parents=True)
    (source / "a.bin").write_bytes(os.urandom(200_000))
    archive = tmp_path / "part.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="samples")
    reports = []
    build_streaming.download_and_extract(
        archive.as_uri(), str(tmp_path / "root"), on_progress=lambda n, total: reports.append((n, total))
    )
    size = archive.stat().st_size
    assert reports[-1] == (size, size) and all(total == size for _, total in reports)
    assert [n for n, _ in reports] == sorted(n for n, _ in reports)
    assert storage.exists(str(tmp_path / "root" / "samples" / "a.bin"))
