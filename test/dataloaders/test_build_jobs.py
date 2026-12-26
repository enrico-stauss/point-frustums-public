import importlib.util
import json
import os
import tarfile

import pytest
import torch
import yaml

from point_frustums import ROOT_DIR
from point_frustums.dataloaders import build_jobs, build_streaming, stream_config
from point_frustums.dataloaders.sampling import write_target_counts
from point_frustums.utils import catalog, storage, stream_sync

REPO = os.path.dirname(ROOT_DIR)
EXPMGR_JOB = os.path.join(REPO, "tools", "expmgr", "python", "expmgr", "job.py")


def _write_split(split_dir, chunk_sizes: list[int], counts: bool = True):
    split_dir.mkdir(parents=True, exist_ok=True)
    chunks = [
        {"filename": f"chunk-0-{i}.bin", "chunk_size": n, "chunk_bytes": 10 * n, "dim": None}
        for i, n in enumerate(chunk_sizes)
    ]
    for chunk in chunks:
        (split_dir / chunk["filename"]).write_bytes(b"")
    (split_dir / "index.json").write_text(json.dumps({"chunks": chunks, "config": {}}))
    if counts:
        n = sum(chunk_sizes)
        write_target_counts(str(split_dir), torch.ones((n, 3), dtype=torch.int64), [f"token-{i}" for i in range(n)])


def _stream(path, parts: dict, groups: dict | None = None):
    """A stream with parts done whose entries say how large they are, and a catalog with the groups of its chunks."""
    _write_split(path / "train", [2, 4])
    _write_split(path / "val", [1])
    state = {"schema": 1, "parts_done": [int(p) for key in parts for p in key.split("-")], "parts": parts}
    state["totals"] = build_streaming.stream_totals(str(path))
    (path / build_streaming.STATE_FILE).write_text(json.dumps(state))
    (path / stream_config.BUILD_CONFIG_FILE).write_text("dataset: {version: v1.0-trainval}\n")
    for split, labels in (groups or {"train": ["1", "2"], "val": ["1"]}).items():
        index = (path / split / "index.json").read_bytes()
        counts = torch.load(path / split / "target_counts.pt", weights_only=True)
        cat = catalog.empty()
        catalog.add_chunks(
            cat, index, counts, labels, lambda name, split=split: storage.sha256_file(str(path / split / name))
        )
        catalog.save_at(cat, str(path), split)


@pytest.fixture
def check_env(tmp_path, monkeypatch):
    """The check in the repository, with a data root and archive sizes that need no network."""
    data_root = tmp_path / "nuscenes"
    data_root.mkdir()
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(build_jobs, "configured_data_root", lambda *args, **kwargs: str(data_root))
    sizes = {}
    monkeypatch.setattr(build_jobs, "archive_bytes", lambda url, **kwargs: sizes.get(url))
    return data_root, sizes


def test_check_build(tmp_path, check_env):
    """Ensure that the build check refuses parts the catalog holds and returns the build's argv, locations and space."""
    data_root, sizes = check_env
    output = tmp_path / "stream"
    _stream(output, {"1": {}, "2": {}})
    sizes[build_streaming.part_url("v1.0-trainval", 4)] = 10_000_000_000
    params = {"parts": ["2", "4"], "target": "local", "local": str(output), "source_dir": "", "num_workers": 2}

    refused = build_jobs.check_build(params)
    assert not refused["ok"] and refused["errors"] == [f"parts 2 of {output} are built already; choose parts it lacks"]

    result = build_jobs.check_build({**params, "parts": ["5", "4"]})
    assert result["ok"] and result["errors"] == []
    assert result["reads"] == [str(data_root)] and result["writes"] == [str(output)]
    # The raw files of the largest part, and the mean stored size of the parts in the catalog for each part to build
    assert result["disk"] == [
        {"path": str(data_root), "bytes": round(build_jobs.DEFAULT_ARCHIVE_BYTES * build_jobs.RAW_PER_ARCHIVE_BYTE)},
        {"path": str(output), "bytes": 2 * (20 + 40 + 10) // 2},
    ]
    assert any("parts 5 is unknown" in warning for warning in result["warnings"])
    assert result["estimate_s"] > 2 * build_jobs.OPTIMIZE_S_PER_PART_AND_WORKER / 2
    argv = result["argv"]
    assert argv[:3] == build_jobs.NICE and argv[4:6] == ["-m", "point_frustums.dataloaders.build_streaming"]
    assert argv[argv.index("--parts") + 1] == "4-5" and argv[argv.index("--output") + 1] == str(output)
    # The stream pins its dataset settings: the build reads them from there, not from the training config
    assert "--config" not in argv and "--source-dir" not in argv and "--mirror" not in argv

    # A new stream: the default size per part; archives from a directory are read there
    source_dir = tmp_path / "downloads"
    source_dir.mkdir()
    archive = source_dir / build_streaming.part_archive("v1.0-trainval", 1)
    archive.write_bytes(b"x" * 100)
    sizes[archive.as_uri()] = 100
    result = build_jobs.check_build(
        {**params, "parts": ["1"], "local": str(tmp_path / "new"), "source_dir": str(source_dir)}
    )
    assert result["ok"] and result["disk"][1]["bytes"] == build_jobs.DEFAULT_PART_BYTES
    # A new stream takes the dataset settings of the training config, pinned at its first build
    assert result["argv"][-2:] == [
        os.path.normpath(os.path.join(REPO, build_jobs.CONFIG)),
        "--data.dataset.version=v1.0-trainval",
    ]
    assert result["disk"][0]["bytes"] == round(100 * build_jobs.RAW_PER_ARCHIVE_BYTE)
    assert result["argv"][result["argv"].index("--source-dir") + 1] == str(source_dir)
    assert result["reads"] == [str(data_root), str(source_dir)]


def test_check_build_both_and_mini(tmp_path, check_env):
    """Ensure that target both builds locally with --mirror and writes both, and that mini ignores the parts."""
    data_root, _ = check_env
    output = tmp_path / "stream"
    _stream(output, {"1": {}, "2": {}})
    bucket = "s3://b/stream"
    params = {"parts": ["3"], "target": "both", "local": str(output), "bucket": bucket, "num_workers": 2}
    result = build_jobs.check_build(params)
    assert result["ok"] and result["writes"] == [str(output), bucket]
    assert result["argv"][result["argv"].index("--mirror") + 1] == bucket

    mini = tmp_path / "mini"
    result = build_jobs.check_build({**params, "version": "v1.0-mini", "parts": ["1", "7"], "local": str(mini)})
    assert result["ok"] and "--parts" not in result["argv"] and result["argv"][-1] == "--data.dataset.version=v1.0-mini"
    assert result["writes"] == [str(mini), bucket] and result["disk"] == [
        {"path": str(data_root), "bytes": 0},
        {"path": str(mini), "bytes": 0},
    ]
    # A stream pinned to trainval does not take mini samples
    refused = build_jobs.check_build({**params, "version": "v1.0-mini"})
    assert not refused["ok"] and "holds a v1.0-trainval stream; build v1.0-mini into another" in refused["errors"][0]
    assert not build_jobs.check_build({**params, "target": "both", "bucket": str(tmp_path)})["ok"]


def test_check_build_chunk_size_and_keep_raw(tmp_path, check_env):
    """Ensure that the chunk size and keep_raw reach the build, and that another size than the stream's is refused."""
    data_root, sizes = check_env
    output = tmp_path / "stream"
    _stream(output, {"1": {}, "2": {}})
    for part in (3, 4):
        sizes[build_streaming.part_url("v1.0-trainval", part)] = 10_000_000_000
    params = {"parts": ["3", "4"], "target": "local", "local": str(output), "num_workers": 2}

    result = build_jobs.check_build(params)
    assert result["ok"] and result["argv"][result["argv"].index("--chunk-bytes") + 1] == "64MB"
    assert "--keep-raw" not in result["argv"]
    # Kept raw files add up over the parts
    kept = build_jobs.check_build({**params, "keep_raw": True, "chunk_bytes": "128MB"})
    assert (
        kept["ok"] and "--keep-raw" in kept["argv"] and kept["argv"][kept["argv"].index("--chunk-bytes") + 1] == "128MB"
    )
    assert kept["disk"][0] == {
        "path": str(data_root),
        "bytes": round(2 * 10_000_000_000 * build_jobs.RAW_PER_ARCHIVE_BYTE),
    }
    assert not build_jobs.check_build({**params, "chunk_bytes": "1GB"})["ok"]

    # A stream pinned to 64MB takes no other size
    (output / stream_config.BUILD_CONFIG_FILE).write_text(yaml.safe_dump({"chunk_bytes": "64MB"}))
    assert build_jobs.check_build({**params, "chunk_bytes": "64MB"})["ok"]
    refused = build_jobs.check_build({**params, "chunk_bytes": "128MB"})
    assert not refused["ok"] and "is built with chunk_bytes 64MB" in refused["errors"][0]


def test_check_build_of_an_existing_stream_reads_no_training_config(tmp_path, check_env):
    """Ensure that a stream with pinned dataset settings is built from them, a new one from the training config."""
    params = {"parts": ["5"], "target": "local", "local": str(tmp_path / "new"), "num_workers": 2}
    result = build_jobs.check_build(params)
    assert result["ok"] and "--config" in result["argv"], result
    output = tmp_path / "stream"
    _stream(output, {"1": {}})  # pins its dataset (build_config.yaml)
    result = build_jobs.check_build({**params, "local": str(output)})
    assert result["ok"], result
    assert "--config" not in result["argv"] and not any(a.startswith("--data.") for a in result["argv"]), result


def test_stored_bytes_per_part():
    """Ensure that the stored size per part is the mean over the parts the groups of the catalogs cover."""
    chunk = {"bytes": 10}
    cats = {"train": {"chunks": {"a": {**chunk, "group": "1-5"}, "b": {**chunk, "group": "6"}}},
            "val": {"chunks": {"c": {**chunk, "group": None}, "d": {"bytes": 40, "group": "6"}}}}  # fmt: skip
    assert build_jobs.stored_bytes_per_part(cats) == 60 // 6
    assert build_jobs.stored_bytes_per_part({}) == build_jobs.DEFAULT_PART_BYTES


def test_check_build_refuses_without_data_root(tmp_path, check_env, monkeypatch, capsys):
    """Ensure that a missing data root and missing parts are refusals, not failed checks."""
    monkeypatch.setattr(build_jobs, "configured_data_root", lambda *args, **kwargs: None)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"parts": ["1"], "local": str(tmp_path / "new"), "source_dir": "", "num_workers": 2}))
    # A refusal is a result (exit 0), not a failed check
    assert build_jobs.main(["check-build", str(params)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and "no data root" in result["errors"][0]
    params.write_text(json.dumps({"parts": [], "source_dir": ""}))
    assert build_jobs.main(["check-build", str(params)]) == 0
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_check_build_into_a_bucket_warns_about_parts_of_other_copies(tmp_path, check_env, bucket):
    """Ensure that a build into the bucket reads its catalog and warns about parts another known copy holds."""
    local = tmp_path / "litdata" / "trainval"
    _stream(local, {"1-2": {}}, groups={"train": ["1-2", "1-2"], "val": ["1-2"]})
    descriptor = {"streams": [{"locations": [
        {"kind": "local", "uri": str(local), "parts": ["1-2"]}, {"kind": "s3", "uri": bucket + "/", "parts": []}]}]}  # fmt: skip
    (local / stream_sync.DESCRIPTOR_FILE).write_text(json.dumps(descriptor))
    params = {"parts": ["2", "3"], "target": "bucket", "bucket": bucket, "source_dir": "", "num_workers": 2}
    result = build_jobs.check_build(params, local_streams=str(tmp_path / "litdata"))
    assert result["ok"] and result["writes"] == [bucket] and len(result["disk"]) == 1
    assert any(w.startswith(f"{local} holds parts 2: copy them with data.sync") for w in result["warnings"])
    stream_sync.sync(str(local), bucket)
    result = build_jobs.check_build(params, local_streams=str(tmp_path / "litdata"))
    assert not result["ok"] and "parts 2 of" in result["errors"][0]


def test_check_sync(tmp_path, bucket):
    """Ensure that the sync check runs the sync dry: refusals before the start, the space and the argv of a selection."""
    local = tmp_path / "stream"
    _stream(local, {"1": {}, "2": {}})
    params = {"src": str(local), "dst": bucket, "splits": "train", "groups": "2", "chunks": "val/chunk-0-0.bin"}
    result = build_jobs.check_sync(params)
    assert result["ok"] and result["reads"] == [str(local)] and result["writes"] == [bucket] and "disk" not in result
    assert result["argv"][1:] == ["-m", "point_frustums.utils.stream_sync", str(local), bucket, "--splits", "train",
                                  "--groups", "2", "--chunks", "val/chunk-0-0.bin"]  # fmt: skip
    with_profile = build_jobs.check_sync({**params, "profile": "pf-r2-rw"})
    assert with_profile["argv"][-2:] == ["--profile", "pf-r2-rw"]
    stream_sync.sync(str(local), bucket)
    down = tmp_path / "down"
    result = build_jobs.check_sync({"src": bucket, "dst": str(down), "splits": "", "groups": "", "chunks": ""})
    assert result["ok"] and result["disk"] == [{"path": str(down), "bytes": 20 + 40 + 10}]
    assert result["argv"][-2:] == [bucket, str(down)]
    assert any("copies nothing" in w for w in build_jobs.check_sync({"src": str(local), "dst": bucket})["warnings"])
    (down / "val").mkdir(parents=True)
    (down / "val" / "index.json").write_text("{}")
    refused = build_jobs.check_sync({"src": bucket, "dst": str(down)})
    assert not refused["ok"] and "catalog init" in refused["errors"][0]
    assert not build_jobs.check_sync({"src": str(local), "dst": str(down)})["ok"]


def test_check_remove_and_remove(tmp_path, bucket, capsys):
    """Ensure that removal lists the chunks without other copy, refuses them by default and deletes only what it may."""
    streams = tmp_path / "litdata"
    local = streams / "trainval"
    _stream(local, {"1": {}, "2": {}})
    stream_sync.sync(str(local), bucket, groups=["2"])
    descriptor = {"streams": [{"locations": [{"kind": "local", "uri": str(local)}, {"kind": "s3", "uri": bucket}]}]}
    (local / stream_sync.DESCRIPTOR_FILE).write_text(json.dumps(descriptor))
    params = {"location": str(local), "splits": "", "groups": "", "chunks": "", "allow_last_copy": False}

    refused = build_jobs.check_remove(params, local_streams=str(streams))
    assert not refused["ok"] and refused["errors"][0].startswith(f"2 chunks have no other copy than {local}: ")
    assert "train/chunk-0-0.bin, val/chunk-0-0.bin; copy them first with data.sync" in refused["errors"][0]
    result = build_jobs.check_remove({**params, "groups": "2"}, local_streams=str(streams))
    assert result["ok"] and result["writes"] == [str(local)] and result["reads"] == []
    assert result["argv"][2:] == ["point_frustums.dataloaders.build_jobs", "remove", "--location", str(local),
                                  "--groups", "2", "--local-streams", str(streams)]  # fmt: skip
    allowed = build_jobs.check_remove({**params, "allow_last_copy": True}, local_streams=str(streams))
    assert allowed["ok"] and allowed["argv"][-1] == "--allow-last-copy" and "deleted for good" in allowed["warnings"][0]
    assert not build_jobs.check_remove({**params, "chunks": "nothing.bin"}, local_streams=str(streams))["ok"]

    # The job's command checks again before it deletes
    assert build_jobs.main(["remove", "--location", str(local), "--local-streams", str(streams)]) == 2
    assert (local / "train" / "chunk-0-0.bin").exists()
    assert build_jobs.main(result["argv"][3:]) == 0
    assert json.loads(capsys.readouterr().out)["removed"] == {"train": ["chunk-0-1.bin"]}
    assert not (local / "train" / "chunk-0-1.bin").exists() and (local / "train" / "chunk-0-0.bin").exists()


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

    progress.start("part 4")
    assert read() == {"done": 0, "total": None, "unit": "bytes", "phase": "part 4: download", "safe_to_cancel": True}
    progress.fetched(30, 100)
    # The other part is assumed to be as large as this one
    assert (read()["done"], read()["total"]) == (30, 200)
    progress.fetched(100, 100)
    progress.update("part 4: optimize", safe_to_cancel=False)
    assert read()["safe_to_cancel"] is False and read()["phase"] == "part 4: optimize"
    progress.part_done()
    progress.start("part 5")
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
    progress.start("part 1")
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
