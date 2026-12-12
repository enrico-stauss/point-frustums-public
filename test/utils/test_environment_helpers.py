import io

import pytest
import yaml

from point_frustums.utils.environment_helpers import data_root_getter, require_data_root, stored_data_root


class Stdin(io.StringIO):
    def __init__(self, tty: bool):
        super().__init__()
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


def test_missing_data_root_without_tty_returns_none(tmp_path, monkeypatch):
    """Under nohup or on a DDP rank, a missing root must not prompt (input() raises an EOFError or blocks)"""
    root_dir = tmp_path / "package"
    monkeypatch.setattr("sys.stdin", Stdin(tty=False))
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("input() called without a terminal"))
    assert data_root_getter("NuScenes", "v1.0-mini", root_dir=str(root_dir)) is None
    assert not (tmp_path / ".data-root.yaml").exists()
    with pytest.raises(RuntimeError, match="NuScenes/v1.0-mini"):
        require_data_root(None, "NuScenes", "v1.0-mini")


def test_missing_data_root_with_tty_prompts(tmp_path, monkeypatch):
    root_dir, data_root = tmp_path / "package", tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr("sys.stdin", Stdin(tty=True))
    monkeypatch.setattr("builtins.input", lambda *_: str(data_root))
    assert data_root_getter("NuScenes", "v1.0-mini", root_dir=str(root_dir)) == str(data_root)
    with open(tmp_path / ".data-root.yaml", encoding="utf-8") as f:
        assert yaml.safe_load(f) == {"NuScenes": {"v1.0-mini": str(data_root)}}


def test_stored_data_root_is_read_without_rewriting_the_file(tmp_path, monkeypatch):
    """The ranks of a DDP training read the file at the same time: a lookup must not rewrite it"""
    file = tmp_path / ".data-root.yaml"
    file.write_text(yaml.dump({"NuScenes": {"v1.0-mini": "/data/nuscenes"}}))
    mtime = file.stat().st_mtime_ns
    monkeypatch.setattr("sys.stdin", Stdin(tty=False))
    assert data_root_getter("NuScenes", "v1.0-mini", root_dir=str(tmp_path / "package")) == "/data/nuscenes"
    assert require_data_root("/data/nuscenes", "NuScenes", "v1.0-mini") == "/data/nuscenes"
    assert file.stat().st_mtime_ns == mtime


def test_stored_data_root_needs_the_dataset_on_this_machine(tmp_path, monkeypatch):
    """Tests that need the raw dataset skip on this: no file, no entry or no dataset is None, and nothing prompts"""
    root_dir, data_root = str(tmp_path / "package"), tmp_path / "data"
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("input() called"))
    assert stored_data_root("NuScenes", "v1.0-mini", root_dir) is None
    (tmp_path / ".data-root.yaml").write_text(yaml.dump({"NuScenes": {"v1.0-mini": str(data_root)}}))
    assert stored_data_root("NuScenes", "v1.0-trainval", root_dir) is None
    assert stored_data_root("NuScenes", "v1.0-mini", root_dir) is None
    (data_root / "v1.0-mini").mkdir(parents=True)
    assert stored_data_root("NuScenes", "v1.0-mini", root_dir) == str(data_root)
    assert not (tmp_path / "package").exists()
