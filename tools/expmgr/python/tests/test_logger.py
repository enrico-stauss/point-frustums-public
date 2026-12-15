"""ExpmgrLogger and ExpmgrCallback as configurable Lightning components: in and outside expmgr, with and without
TensorBoard, appended by the launcher or listed in the config."""

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr.lightning import ExpmgrCallback, ExpmgrLogger, SQLiteLogger  # noqa: E402
from expmgr.pointcloud import decode_points  # noqa: E402
from test_expmgr import launch, rows  # noqa: E402
from toy import EXPMGR_CALLBACK, EXPMGR_LOGGER, TENSORBOARD, TOY_FRAMES, ToyData, ToyFrames, ToyModel  # noqa: E402

# Steps at which the training loss was written more than once (a second logger on the same store); "epoch" is logged
# by training and validation at the same step anyway
SCALARS_PER_TAG_STEP = (
    "SELECT COUNT(*) FROM (SELECT step FROM scalars JOIN tags ON tags.id = tag_id WHERE name = 'Loss/sum/train' "
    "GROUP BY step HAVING COUNT(*) > 1)"
)


@pytest.fixture
def no_expmgr_env(monkeypatch):
    for key in ("EXPMGR_DB", "EXPMGR_RUN_DIR"):
        monkeypatch.delenv(key, raising=False)


def fit(root, loggers, callbacks=(), max_epochs=1):
    from pytorch_lightning import Trainer

    trainer = Trainer(accelerator="cpu", max_epochs=max_epochs, log_every_n_steps=2, logger=loggers,
                      callbacks=list(callbacks), default_root_dir=str(root), enable_progress_bar=False,
                      enable_model_summary=False)  # fmt: skip
    trainer.fit(ToyModel(), datamodule=ToyData())
    return trainer


def checkpoints(directory):
    return os.listdir(os.path.join(directory, "checkpoints"))


def test_alias():
    assert SQLiteLogger is ExpmgrLogger


def test_outside_expmgr_writes_into_the_version_directory(tmp_path, no_expmgr_env):
    for version in (0, 1):
        logger = ExpmgrLogger(save_dir=str(tmp_path), flush_secs=0)
        fit(tmp_path, [logger])
        log_dir = os.path.join(tmp_path, "lightning_logs", f"version_{version}")
        assert logger.log_dir == log_dir and logger.path == os.path.join(log_dir, "metrics.db")
        # The first (only) logger decides where the checkpoints land
        assert checkpoints(log_dir)
        db = logger.path
        assert rows(db, "SELECT COUNT(*) FROM scalars")[0][0] > 0
        assert json.loads(rows(db, "SELECT value FROM meta WHERE key = 'hparams'")[0][0])["lr"] == 0.05
        assert rows(db, SCALARS_PER_TAG_STEP) == [(0,)]


@pytest.mark.parametrize("callback", [True, False])
@pytest.mark.parametrize("expmgr_first", [True, False])
def test_outside_expmgr_next_to_tensorboard_shares_the_version(tmp_path, no_expmgr_env, expmgr_first, callback):
    from pytorch_lightning.loggers import TensorBoardLogger

    os.makedirs(tmp_path / "lightning_logs" / "version_0")  # an earlier run
    expmgr = ExpmgrLogger(save_dir=str(tmp_path), flush_secs=0)
    tensorboard = TensorBoardLogger(save_dir=str(tmp_path))
    # TensorBoard picks its version lazily: the store must not create version_1 before (the callback writes from
    # on_fit_start on, the logger its hyperparameters)
    fit(tmp_path, [expmgr, tensorboard] if expmgr_first else [tensorboard, expmgr],
        [ExpmgrCallback()] if callback else [])  # fmt: skip
    version = os.path.join(tmp_path, "lightning_logs", "version_1")
    assert sorted(os.listdir(tmp_path / "lightning_logs")) == ["version_0", "version_1"]
    assert tensorboard.log_dir == expmgr.log_dir == version
    assert os.path.isfile(os.path.join(version, "metrics.db")) and checkpoints(version)
    if callback:
        kinds = [k for (k,) in rows(expmgr.path, "SELECT kind FROM events ORDER BY rowid")]
        assert kinds[0] == "fit_start" and kinds[-1] == "fit_end"


def test_callback_without_logger_fails_clearly(tmp_path, no_expmgr_env):
    with pytest.raises(RuntimeError, match="no ExpmgrLogger"):
        fit(tmp_path, False, [ExpmgrCallback()])


def test_media(tmp_path, no_expmgr_env):
    import torch
    from matplotlib.figure import Figure

    logger = ExpmgrLogger(path=str(tmp_path / "m.db"), save_dir=str(tmp_path))
    logger.log_image("png", b"\x89PNG bytes", step=3)
    figure = Figure()
    figure.add_subplot().plot([0, 1], [1, 0])
    logger.log_image("figure", figure, step=4)
    points = torch.tensor([[1.0, 2.0, 3.0, 100.0], [-1.0, 0.5, 0.0, 7.0]])
    corners = np.zeros((1, 8, 3)) + 1.0
    logger.log_pointcloud("val/0", 5, points, {"gt": {"corners": corners, "classes": [2]},
                                               "det": {"corners": torch.tensor(corners), "classes": torch.tensor([1]),
                                                       "scores": [0.9], "velocities": [[1.0, -2.0]]}},
                          source="val", sample="token", epoch=0, meta={"classes": ["a", "b", "c"]})  # fmt: skip
    logger.save()
    db = logger.path
    images = dict(rows(db, "SELECT tag, data FROM images"))
    assert images["png"] == b"\x89PNG bytes" and images["figure"][:4] == b"\x89PNG"
    ((step, source, sample, n, meta, blob, boxes),) = rows(
        db, "SELECT step, source, sample, n_points, meta, points, boxes FROM pointclouds"
    )
    assert (step, source, sample, n) == (5, "val", "token", 2)
    assert np.allclose(decode_points(blob), points.numpy(), atol=0.01)
    meta, boxes = json.loads(meta), json.loads(boxes)
    assert meta["classes"] == ["a", "b", "c"] and meta["sample_token"] == "token" and meta["n_points_raw"] == 2
    assert meta["channels"] == ["intensity"] and meta["region"] is None and meta["dataset"] is None
    assert boxes["gt"] == [{"c": 2, "k": [100] * 24}]
    assert boxes["det"] == [{"c": 1, "k": [100] * 24, "s": 0.9, "v": [100, -200]}]


def test_pointcloud_channels_region_and_dataset(tmp_path, no_expmgr_env):
    logger = ExpmgrLogger(path=str(tmp_path / "m.db"), save_dir=str(tmp_path))
    points = np.array([[1.0, 2.0, 3.0, 100.0, 20.0, 9.0], [-1.0, 0.5, 0.0, 7.0, 40.0, 9.0]])
    region = {"kind": "azimuth_range", "min_deg": -40, "max_deg": 40}
    logger.log_pointcloud("val/0", 1, points, source="val", channels=["intensity", "age"], region=region,
                          dataset="kitti/object")  # fmt: skip
    # Region and dataset in the meta (as a writer for older packages passes them) count the same
    logger.log_pointcloud("val/1", 1, points[:, :3], source="val", meta={"region": region, "dataset": "kitti/object"})
    with pytest.raises(ValueError, match="2 channels named"):
        logger.log_pointcloud("val/2", 1, points[:, :4], source="val", channels=["intensity", "age"])
    logger.save()
    (meta0, blob0), (meta1, blob1) = rows(logger.path, "SELECT meta, points FROM pointclouds ORDER BY tag")
    meta0, meta1 = json.loads(meta0), json.loads(meta1)
    assert meta0["channels"] == ["intensity", "age"] and meta1["channels"] == []
    for meta in (meta0, meta1):
        assert meta["region"] == region and meta["dataset"] == "kitti/object"
    assert np.allclose(decode_points(blob0, 2), points[:, :5], atol=0.01)
    assert np.allclose(decode_points(blob1, 0), points[:, :3], atol=0.01)


@pytest.mark.parametrize("frames", [True, False])
def test_frames_come_from_the_project_through_the_logger(tmp_path, no_expmgr_env, frames):
    logger = ExpmgrLogger(save_dir=str(tmp_path), flush_secs=0)
    fit(tmp_path, [logger], [ExpmgrCallback(heartbeat_secs=0), *([ToyFrames()] if frames else [])], max_epochs=2)
    db = logger.path
    # The callback logs progress and events only, whatever the batch holds
    kinds = [k for (k,) in rows(db, "SELECT kind FROM events ORDER BY rowid")]
    assert kinds[0] == "fit_start" and kinds[-1] == "fit_end" and kinds.count("val_end") == 2
    assert rows(db, "SELECT MAX(step) FROM progress WHERE phase = 'train'")[0][0] == 16
    assert rows(db, "SELECT COUNT(*) FROM images") == [(0,)]
    clouds = rows(db, "SELECT tag, step, source, sample, n_points FROM pointclouds ORDER BY step")
    assert clouds == ([("toy/0", 8, "val", "toy", 8), ("toy/0", 16, "val", "toy", 8)] if frames else [])


# --- under the launcher ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "loggers,callbacks",
    [(TENSORBOARD, ""), (EXPMGR_LOGGER, ""), (TENSORBOARD + EXPMGR_LOGGER, EXPMGR_CALLBACK)],
    ids=["appended", "logger-configured", "both-configured"],
)
def test_launch_logs_once(tmp_path, loggers, callbacks):
    proc, run_dir, db = launch(tmp_path, max_epochs=2, loggers=loggers, callbacks=callbacks)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert rows(db, SCALARS_PER_TAG_STEP) == [(0,)]
    assert rows(db, "SELECT COUNT(*) FROM events WHERE kind = 'fit_start'") == [(1,)]
    assert rows(db, "SELECT MAX(step) FROM progress WHERE phase = 'train'")[0][0] == 16
    # One store per run, the version directory holds the checkpoints (TensorBoard's events too, if configured)
    assert not os.path.exists(os.path.join(run_dir, "lightning_logs", "version_0", "metrics.db"))
    assert checkpoints(os.path.join(run_dir, "lightning_logs", "version_0"))


def test_resume_with_expmgr_logger_only(tmp_path):
    proc, run_dir, db = launch(tmp_path, max_epochs=2, fail_at_step=12, loggers=EXPMGR_LOGGER)
    assert proc.returncode != 0
    version = os.path.join(run_dir, "lightning_logs", "version_0")
    (ckpt,) = [os.path.join(version, "checkpoints", f) for f in checkpoints(version)]
    assert rows(db, "SELECT MAX(step) FROM progress")[0][0] > 8

    proc, _, db = launch(tmp_path, max_epochs=2, loggers=EXPMGR_LOGGER, env={"EXPMGR_RESUME": ckpt})
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert sorted(os.listdir(os.path.join(run_dir, "lightning_logs"))) == ["version_0"]
    assert rows(db, SCALARS_PER_TAG_STEP) == [(0,)]
    steps = [s for (s,) in rows(db, "SELECT step FROM scalars JOIN tags ON tags.id = tag_id "
                                    "WHERE name = 'Loss/sum/train' ORDER BY step")]  # fmt: skip
    assert steps == sorted(set(steps)) and steps[-1] == 15
    assert rows(db, "SELECT COUNT(*) FROM progress WHERE phase = 'train' AND step = 12")[0][0] == 1


def test_continue_in_truncates_a_store_of_its_own(tmp_path, monkeypatch):
    from jsonargparse import Namespace

    from expmgr.launch import continue_in
    from expmgr.store import MetricsStore

    monkeypatch.setenv("EXPMGR_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.delenv("EXPMGR_DB", raising=False)
    own = str(tmp_path / "own.db")
    store = MetricsStore(own)
    store.add_scalars({"a": 1.0}, step=8)
    store.add_scalars({"a": 2.0}, step=9)
    store.close()
    logger = Namespace(class_path="expmgr.lightning.ExpmgrLogger",
                       init_args=Namespace(path=own, save_dir=None, name="lightning_logs", version=None))  # fmt: skip
    config = Namespace(ckpt_path=None, trainer=Namespace(logger=[logger]))
    continue_in(config, {"path": "x.ckpt", "step": 8, "epoch": 0, "version": 3})
    assert logger.init_args.version == 3 and config.ckpt_path == "x.ckpt"
    assert rows(own, "SELECT step FROM scalars") == [(8,)]


def test_launch_ignores_the_deprecated_frame_options(tmp_path):
    env = {"EXPMGR_VAL_SAMPLES": "0,1", "EXPMGR_TRAIN_PC_EVERY": "1", "EXPMGR_MAX_POINTS": "5"}
    proc, _, db = launch(tmp_path, max_epochs=1, callbacks=TOY_FRAMES, env=env)
    assert proc.returncode == 0, proc.stderr[-3000:]
    notes = [line for line in proc.stderr.splitlines() if "deprecated and ignored" in line]
    assert len(notes) == 1 and all(name in notes[0] for name in env)
    # Only the project's frame (max_points of the env not applied); the appended callback logs progress
    assert rows(db, "SELECT tag, source, n_points FROM pointclouds") == [("toy/0", "val", 8)]
    assert rows(db, "SELECT COUNT(*) FROM progress")[0][0] > 0


@pytest.mark.parametrize("loggers", [EXPMGR_LOGGER + TENSORBOARD, TENSORBOARD + EXPMGR_LOGGER, TENSORBOARD],
                         ids=["expmgr-first", "tensorboard-first", "appended"])  # fmt: skip
def test_config_lands_in_the_version_directory_and_a_second_fit_does_not_collide(tmp_path, loggers):
    for version in (0, 1):
        proc, run_dir, _ = launch(tmp_path, max_epochs=1, loggers=loggers)
        assert proc.returncode == 0, proc.stderr[-3000:]
        assert os.path.isfile(os.path.join(run_dir, "lightning_logs", f"version_{version}", "config.yaml"))
        assert not os.path.exists(os.path.join(run_dir, "config.yaml"))
