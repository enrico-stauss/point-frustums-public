"""
Entry point of an expmgr experiment: the LightningCLI of point-frustums (`python -m point_frustums fit ...`) with
- all output (trainer.default_root_dir and the save_dir of the configured loggers) redirected into EXPMGR_RUN_DIR,
- the SQLiteLogger appended to the configured loggers (TensorBoard stays the first one, so checkpoints and the saved
  config.yaml land where they always did),
- the ExpmgrCallback appended to the callbacks.

    EXPMGR_RUN_DIR=<run dir> python -m expmgr.launch fit --config <worktree>/experiment.yaml

Environment: EXPMGR_RUN_DIR (required), EXPMGR_DB (default <run dir>/metrics.db), EXPMGR_VAL_SAMPLES (comma separated
validation sample indices, default 0,1000,2000), EXPMGR_TRAIN_PC_EVERY (global steps, default 2000, 0 disables),
EXPMGR_MAX_POINTS (default 60000), EXPMGR_HEARTBEAT_SECS (default 5).
"""

import os
import sys
import time

from pytorch_lightning.cli import LightningCLI

from .lightning import ExpmgrCallback, SQLiteLogger, parse_indices
from .store import MetricsStore


def run_dir() -> str:
    path = os.environ.get("EXPMGR_RUN_DIR")
    if not path:
        raise SystemExit("EXPMGR_RUN_DIR is not set")
    return os.path.abspath(path)


def db_path() -> str:
    return os.environ.get("EXPMGR_DB") or os.path.join(run_dir(), "metrics.db")


def redirect_outputs(config, directory: str) -> None:
    """Point trainer.default_root_dir and every configured logger's save_dir into the run directory"""
    trainer = config.trainer
    trainer.default_root_dir = directory
    loggers = trainer.logger
    if loggers is None or isinstance(loggers, bool):
        return
    for logger in loggers if isinstance(loggers, list) else [loggers]:
        init_args = getattr(logger, "init_args", None)
        if init_args is not None and "save_dir" in init_args:
            init_args.save_dir = directory


class ExpmgrCLI(LightningCLI):
    def before_instantiate_classes(self) -> None:
        config = self.config[self.subcommand] if self.subcommand else self.config
        redirect_outputs(config, run_dir())

    def instantiate_trainer(self, **kwargs):
        trainer = super().instantiate_trainer(**kwargs)
        logger = SQLiteLogger(db_path(), flush_secs=float(os.environ.get("EXPMGR_FLUSH_SECS", "5")))
        trainer.loggers = [*trainer.loggers, logger]
        trainer.callbacks.append(
            ExpmgrCallback(
                logger.experiment,
                heartbeat_secs=float(os.environ.get("EXPMGR_HEARTBEAT_SECS", "5")),
                val_samples=parse_indices(os.environ.get("EXPMGR_VAL_SAMPLES"), (0, 1000, 2000)),
                train_every_n_steps=int(os.environ.get("EXPMGR_TRAIN_PC_EVERY", "2000")),
                max_points=int(os.environ.get("EXPMGR_MAX_POINTS", "60000")),
            )
        )
        return trainer


def main(args: list[str] | None = None) -> int:
    directory = run_dir()
    os.makedirs(directory, exist_ok=True)
    store = MetricsStore(db_path())
    store.set_meta("launched", time.time())
    store.set_meta("command", sys.argv)
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            try:
                with open(sys.argv[i + 1], encoding="utf-8") as fp:
                    store.set_meta("config", fp.read())
            except OSError:
                pass
    store.close()
    code = 0
    try:
        ExpmgrCLI(parser_kwargs={"parser_mode": "omegaconf"}, args=args)
    except SystemExit as exit_:
        code = exit_.code if isinstance(exit_.code, int) else (0 if exit_.code is None else 1)
        raise
    except BaseException:
        code = 1
        raise
    finally:
        store = MetricsStore(db_path())
        store.set_meta("exit_code", code)
        if store.get_meta("status") in (None, "running"):
            store.set_meta("status", "finished" if code == 0 else "failed")
        store.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
