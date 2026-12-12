"""DDP: a 2-rank CPU fit (gloo) under the launcher, with the ExpmgrLogger; only the global rank 0 writes the store."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr.launch import config_args, is_global_zero  # noqa: E402
from expmgr.lightning import ExpmgrCallback  # noqa: E402
from test_expmgr import rows  # noqa: E402
from test_logger import SCALARS_PER_TAG_STEP  # noqa: E402
from toy import EXPMGR_LOGGER, write_config  # noqa: E402

# The hardware as a second --config, as the remote executor passes it
OVERLAY = """trainer:
  accelerator: cpu
  devices: 2
  strategy: ddp
"""


def test_is_global_zero(monkeypatch):
    for key in ("RANK", "LOCAL_RANK", "NODE_RANK"):
        monkeypatch.delenv(key, raising=False)
    assert is_global_zero()
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("NODE_RANK", "0")
    assert is_global_zero()
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert not is_global_zero()
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("NODE_RANK", "1")
    assert not is_global_zero()


def test_config_args():
    argv = ["launch.py", "fit", "--config", "a.yaml", "--trainer.max_epochs", "2", "--config=b.yaml", "--config"]
    assert config_args(argv) == ["a.yaml", "b.yaml"]


def test_callback_writes_on_global_zero_only():
    class Store:
        def __getattr__(self, name):
            raise AssertionError(f"rank > 0 wrote {name}")

    callback = ExpmgrCallback(store=Store())  # type: ignore[arg-type]
    trainer = SimpleNamespace(is_global_zero=False, global_step=0, current_epoch=0, interrupted=False)
    callback.on_fit_start(trainer, None)
    callback.on_train_batch_end(trainer, None, None, None, 0)
    callback.on_exception(trainer, None, RuntimeError("x"))
    callback.on_fit_end(trainer, None)


def test_two_rank_cpu_fit(tmp_path):
    run_dir = str(tmp_path / "run")
    config = write_config(str(tmp_path / "experiment.yaml"), run_dir, max_epochs=2, loggers=EXPMGR_LOGGER)
    overlay = tmp_path / "launch-overrides.yaml"
    overlay.write_text(OVERLAY)
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE")}
    env.update(EXPMGR_RUN_DIR=run_dir, EXPMGR_HEARTBEAT_SECS="0", EXPMGR_FLUSH_SECS="0",
               PYTHONPATH=os.pathsep.join([os.path.dirname(HERE), HERE]))  # fmt: skip
    proc = subprocess.run(
        [sys.executable, "-P", "-m", "expmgr.launch", "fit", "--config", config, "--config", str(overlay)],
        env=env, capture_output=True, text=True, timeout=600, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-4000:]
    db = os.path.join(run_dir, "metrics.db")
    meta = {k: json.loads(v) for k, v in rows(db, "SELECT key, value FROM meta")}
    assert meta["status"] == "finished" and meta["exit_code"] == 0
    # Every --config in order; `config` stays the experiment's, not the overlay
    assert [c["path"] for c in meta["configs"]] == [config, str(overlay)]
    assert meta["configs"][1]["text"] == OVERLAY
    with open(config, encoding="utf-8") as fp:
        assert meta["config"] == fp.read()
    assert meta["schedule"]["num_training_batches"] == 4  # 64 samples, batch 8, sharded over 2 ranks
    kinds = [k for (k,) in rows(db, "SELECT kind FROM events ORDER BY rowid")]
    assert kinds.count("fit_start") == 1 and kinds.count("fit_end") == 1 and kinds.count("val_end") == 2
    assert rows(db, SCALARS_PER_TAG_STEP) == [(0,)]
    assert rows(db, "SELECT MAX(step) FROM progress WHERE phase = 'train'")[0][0] == 8
    # One version directory for both ranks
    assert os.listdir(os.path.join(run_dir, "lightning_logs")) == ["version_0"]
