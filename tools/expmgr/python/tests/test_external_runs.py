"""The runs in external services: named at the launch, continued by a resume. The stand-ins below have the class names and
the arguments of Lightning's loggers, so that no service's package is needed; W&B itself runs offline."""

import glob
import json
import os
import re
import sys

import pytest
import yaml
from jsonargparse import Namespace
from pytorch_lightning.loggers.logger import DummyExperiment, Logger, rank_zero_experiment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from expmgr.external_runs import ENV, META, name_runs, new_id, prepare  # noqa: E402
from expmgr.launch import continue_in  # noqa: E402
from expmgr.store import MetricsStore  # noqa: E402
from test_expmgr import launch, rows  # noqa: E402
from toy import TENSORBOARD  # noqa: E402


class StandIn(Logger):
    """Logs nothing"""

    name = "toy"
    version = None

    def log_metrics(self, metrics, step=None):
        pass

    def log_hyperparams(self, params, *args, **kwargs):
        pass


class WandbLogger(StandIn):
    """Notes the id that each rank passes it in `<save_dir>/rank<N>`"""

    def __init__(self, id: str | None = None, version: str | None = None, save_dir: str = ".",
                 resume: str | None = None, fork_from: str | None = None):  # fmt: skip
        super().__init__()
        with open(os.path.join(save_dir, f"rank{os.environ.get('LOCAL_RANK', 0)}"), "w", encoding="utf-8") as fp:
            fp.write(str(id))


class MLFlowLogger(StandIn):
    """Gets a new id from the service when it creates its run, as Lightning's does"""

    def __init__(self, run_id: str | None = None):
        super().__init__()
        self.run_id = run_id

    @property
    @rank_zero_experiment
    def experiment(self):
        self.run_id = self.run_id or os.urandom(16).hex()
        return DummyExperiment()


class NeptuneLogger(StandIn):
    def __init__(self, **neptune_run_kwargs):
        super().__init__()


class ProjectWandbLogger(WandbLogger):
    pass


class FixedWandbLogger(WandbLogger):
    def __init__(self, project: str = "p"):
        super().__init__()


class UnknownLogger(StandIn):
    def __init__(self, version: int | None = None):
        super().__init__()


def entry(cls, **init_args):
    return Namespace(class_path=f"{__name__}.{cls.__name__}", init_args=Namespace(**init_args))


def wandb_entry(cls=WandbLogger, **init_args):
    return entry(cls, **{"id": None, "version": None, "resume": None, "fork_from": None, **init_args})


def external_runs(db):
    return json.loads(rows(db, f"SELECT value FROM meta WHERE key = '{META}'")[0][0])


def the_checkpoint(run_dir):
    (ckpt,) = glob.glob(os.path.join(run_dir, "**", "*.ckpt"), recursive=True)
    return ckpt


def test_new_id():
    """Ensure that an id names group and experiment, keeps to the services' characters and length, and is unique."""
    run_dir = os.path.join("x", "my group", "a#b%c:dä", "run")
    first = new_id(run_dir, 128)
    assert re.fullmatch(r"my-group-a-b-c-d-[0-9a-f]{8}", first)
    assert new_id(run_dir, 128) != first
    long = new_id(os.path.join("x", "g" * 200, "n", "run"), 36)
    assert re.fullmatch(r"g{27}-[0-9a-f]{8}", long)
    assert re.fullmatch(r"[0-9a-f]{8}", new_id("run", 36))
    assert re.fullmatch(r"[0-9a-f]{8}", new_id(run_dir, 9))
    assert re.fullmatch(r"[0-9a-f]{5}", new_id(run_dir, 5))


@pytest.mark.parametrize("cls", [WandbLogger, ProjectWandbLogger])
def test_wandb_continues_by_id(cls):
    """Ensure that W&B, a subclass too, gets a new id at the launch and the same one, to be resumed, at the resume."""
    first, again = wandb_entry(cls), wandb_entry(cls)
    ids, unnamed = name_runs([first], {}, os.path.join("g", "a", "run"))
    assert ids == {"WandbLogger": first.init_args.id} and first.init_args.id.startswith("g-a-") and not unnamed
    assert name_runs([again], ids, None) == (ids, [])
    assert again.init_args.id == first.init_args.id and again.init_args.resume == "allow"
    assert again.init_args.version is None


def test_each_logger_of_a_service_has_its_own_id():
    """Ensure that two loggers of one service do not share an id, and keep theirs in a resume."""
    ids, _ = name_runs([wandb_entry(), wandb_entry()], {}, os.path.join("g", "a", "run"))
    assert set(ids) == {"WandbLogger", "WandbLogger 2"} and len(set(ids.values())) == 2
    again = [wandb_entry(), wandb_entry()]
    name_runs(again, ids, None)
    assert [e.init_args.id for e in again] == list(ids.values())


@pytest.mark.parametrize("arg", ["id", "version"])
def test_an_id_in_the_config_wins(arg):
    """Ensure that an id in the config is recorded and neither replaced at the launch nor at a resume."""
    for recorded, run_dir in (({}, "g/a/run"), ({"WandbLogger": "other"}, None)):
        logger = wandb_entry(**{arg: "mine", "resume": "must"})
        assert name_runs([logger], recorded, run_dir) == ({"WandbLogger": "mine"}, [])
        assert logger == wandb_entry(**{arg: "mine", "resume": "must"})


def test_a_run_chosen_in_another_way_is_left_alone():
    """Ensure that W&B gets no id where it excludes one, nor a subclass that takes none."""
    fork, fixed = wandb_entry(fork_from="x?_step=1"), entry(FixedWandbLogger, project="p")
    assert name_runs([fork, fixed], {}, "g/a/run") == ({}, ["WandbLogger", "WandbLogger 2"])
    assert fork == wandb_entry(fork_from="x?_step=1") and fixed == entry(FixedWandbLogger, project="p")


def test_neptune_takes_the_id_through_its_kwargs():
    """Ensure that Neptune gets an id of at most 36 characters as custom_run_id, and none next to a with_id."""
    logger = Namespace(class_path=f"{__name__}.NeptuneLogger")
    ids, _ = name_runs([logger], {}, os.path.join("g" * 50, "a", "run"))
    assert logger.dict_kwargs == {"custom_run_id": ids["NeptuneLogger"]} and len(ids["NeptuneLogger"]) == 36
    chosen = Namespace(class_path=f"{__name__}.NeptuneLogger", dict_kwargs={"with_id": "RUN-1"})
    assert name_runs([chosen], {}, "g/a/run") == ({"NeptuneLogger": "RUN-1"}, [])
    assert chosen.dict_kwargs == {"with_id": "RUN-1"}


def test_resume_of_a_run_without_recorded_ids(tmp_path, monkeypatch, capsys):
    """Ensure that a run from before the ids were recorded leaves W&B and unknown loggers alone and says so once."""
    monkeypatch.setenv(ENV, "")
    monkeypatch.setenv("EXPMGR_RUN_DIR", str(tmp_path))
    loggers = [wandb_entry(), entry(UnknownLogger, version=None)]
    config = Namespace(ckpt_path=None, trainer=Namespace(logger=loggers))
    continue_in(config, {"path": "x.ckpt", "step": 8, "epoch": 0, "version": 1})
    callback = prepare(loggers, str(tmp_path / "metrics.db"), str(tmp_path), resumed=True, global_zero=True)
    assert loggers == [wandb_entry(), entry(UnknownLogger, version=None)]
    assert callback is not None and callback.keys == ["WandbLogger"]
    err = capsys.readouterr().err
    assert err.count("a new external run starts") == 1 and err.count("UnknownLogger") == 1


def test_a_launch_without_a_resume_gets_a_new_id(tmp_path, monkeypatch):
    """Ensure that only a resume takes the recorded ids: another launch into the same directory is another run."""
    monkeypatch.setenv(ENV, "")
    db, ids = str(tmp_path / "metrics.db"), []
    for resumed in (False, True, False):
        prepare([wandb_entry()], db, str(tmp_path), resumed=resumed, global_zero=True)
        ids.append(external_runs(db)["WandbLogger"])
    assert ids[0] == ids[1] != ids[2]


def test_mlflow_continues_the_run_the_service_named(tmp_path):
    """Ensure that the id MLflow gave its run is recorded, and that the resume passes it."""
    loggers = TENSORBOARD + "  - class_path: test_external_runs.MLFlowLogger\n"
    proc, run_dir, db = launch(tmp_path, max_epochs=2, fail_at_step=12, loggers=loggers)
    assert "toy failure" in proc.stderr, proc.stderr[-3000:]
    ids = external_runs(db)
    assert re.fullmatch("[0-9a-f]{32}", ids["MLFlowLogger"])
    proc, _, db = launch(tmp_path, max_epochs=2, loggers=loggers, env={"EXPMGR_RESUME": the_checkpoint(run_dir)})
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert external_runs(db) == ids
    with open(os.path.join(run_dir, "lightning_logs", "version_0", "config.yaml"), encoding="utf-8") as fp:
        assert yaml.safe_load(fp)["trainer"]["logger"][1]["init_args"]["run_id"] == ids["MLFlowLogger"]


def test_ddp_ranks_get_one_id(tmp_path, monkeypatch):
    """Ensure that a rank started by Lightning's subprocess launcher gets the id of rank 0."""
    for key in ("RANK", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    loggers = TENSORBOARD + "  - class_path: test_external_runs.WandbLogger\n    init_args:\n      save_dir: x\n"
    proc, run_dir, db = launch(tmp_path, max_epochs=1, loggers=loggers, callbacks="  devices: 2\n  strategy: ddp\n")
    assert proc.returncode == 0, proc.stderr[-3000:]
    for rank in (0, 1):
        with open(os.path.join(run_dir, f"rank{rank}"), encoding="utf-8") as fp:
            assert fp.read() == external_runs(db)["WandbLogger"]


WANDB = """  - class_path: pytorch_lightning.loggers.WandbLogger
    init_args:
      project: toy
      offline: true
"""


@pytest.mark.parametrize("first", ["tensorboard", "wandb"])
def test_wandb_offline(tmp_path, first):
    """Ensure that a resume continues the W&B run, also from a checkpoint outside version_N (W&B as the first logger),
    TensorBoard its version directory, and that another experiment gets a W&B run of its own."""
    pytest.importorskip("wandb")
    env = {f"WANDB_{key}_DIR": str(tmp_path / key.lower()) for key in ("CONFIG", "CACHE", "DATA")}
    # The address answers nothing: no request could leave this machine even if W&B ignored the offline mode
    env.update(WANDB_MODE="offline", WANDB_ERROR_REPORTING="false", WANDB_BASE_URL="http://127.0.0.1:9")
    loggers = TENSORBOARD + WANDB if first == "tensorboard" else WANDB + TENSORBOARD
    a, b = tmp_path / "g" / "a", tmp_path / "g" / "b"
    a.mkdir(parents=True)
    b.mkdir()

    def wandb_ids(run_dir):
        return [re.sub(r"^offline-run-\d+_\d+-", "", os.path.basename(d))
                for d in sorted(glob.glob(os.path.join(run_dir, "wandb", "offline-run-*")))]  # fmt: skip

    proc, run_dir, db = launch(a, max_epochs=2, fail_at_step=12, loggers=loggers, env=env)
    assert "toy failure" in proc.stderr, proc.stderr[-3000:]
    run_id = external_runs(db)["WandbLogger"]
    assert re.fullmatch("g-a-[0-9a-f]{8}", run_id) and wandb_ids(run_dir) == [run_id]
    ckpt = the_checkpoint(run_dir)
    assert ("version_0" in ckpt) == (first == "tensorboard")

    proc, _, db = launch(a, max_epochs=2, loggers=loggers, env={**env, "EXPMGR_RESUME": ckpt})
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert wandb_ids(run_dir) == [run_id, run_id] and external_runs(db) == {"WandbLogger": run_id}
    if first == "tensorboard":
        assert os.listdir(os.path.join(run_dir, "lightning_logs")) == ["version_0"]

    proc, other_dir, db = launch(b, max_epochs=1, loggers=loggers, env=env)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert len(wandb_ids(other_dir)) == 1 and wandb_ids(other_dir) != [run_id]

    # A run from before the ids were recorded: W&B names a new one, which is recorded for the next resume
    store = MetricsStore(db)
    store.delete_meta(META)
    store.close()
    resume = {**env, "EXPMGR_RESUME": the_checkpoint(other_dir)}
    proc, _, _ = launch(b, max_epochs=2, loggers=loggers, env=resume)
    assert proc.returncode == 0, proc.stderr[-3000:]
    old, new = wandb_ids(other_dir)
    assert new not in (old, "0", "1") and external_runs(db) == {"WandbLogger": new}
    assert "a new external run starts" in proc.stderr
