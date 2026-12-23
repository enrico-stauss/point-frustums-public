"""
Entry point of an expmgr experiment: the LightningCLI of point-frustums (`python -m point_frustums fit ...`) with
- all output (trainer.default_root_dir and the save_dir of the configured loggers) redirected into EXPMGR_RUN_DIR,
- the ExpmgrLogger appended to the configured loggers unless the config lists one (as appended, TensorBoard stays the
  first logger, so checkpoints and the saved config.yaml land where they always did),
- the ExpmgrCallback appended to the callbacks unless the config lists one,
- the config saved as config.yaml into the first logger's version directory whatever that logger is
  (`SaveConfigToLoggerDir`).

    EXPMGR_RUN_DIR=<run dir> python -m expmgr.launch fit --config <worktree>/experiment.yaml

Environment: EXPMGR_RUN_DIR (required), EXPMGR_DB (default <run dir>/metrics.db), EXPMGR_HEARTBEAT_SECS (default 5),
EXPMGR_FLUSH_SECS (default 5). Deprecated and ignored (a note on stderr): EXPMGR_VAL_SAMPLES, EXPMGR_TRAIN_PC_EVERY,
EXPMGR_MAX_POINTS; frames come from the project's own callback (point-frustums: `LogFrames`, whose init args they are
now).

Resume (EXPMGR_RESUME=<checkpoint>, set by the server's Resume): the newest checkpoint of the given one's directory that
loads (a crash can leave the last one written half) is passed as `ckpt_path`; the loggers continue in the version
directory of the checkpoint (so checkpoints keep replacing each other there and TensorBoard drops the events after it)
and what the metrics store holds after the checkpoint's step is deleted, since those steps run again (the analogue of
TensorBoard's purge_step; for an ExpmgrLogger configured with a store of its own path too). The loggers of external
services (W&B, MLflow) continue their run by its recorded id (see external_runs.py).

DDP: Lightning starts the ranks > 0 by running this module again (LOCAL_RANK set). Only the global rank 0 writes the
run's records (launch meta, its `environment` (environment.py), the resume truncation, the exit status); the other ranks
only train.

Meta `configs` holds every `--config` in order ({path, text}); meta `config` stays the text of the first one, the
experiment's resolved config, so overlays passed after it (e.g. the hardware of a remote host) do not replace it.
"""

import glob
import os
import re
import sys
import time

from pytorch_lightning.cli import LightningCLI, SaveConfigCallback

from . import environment, external_runs, interrupt_on_break
from .lightning import ExpmgrCallback, ExpmgrLogger
from .store import MetricsStore

# The frame settings of the ExpmgrCallback before frames moved into the project's callback
DEPRECATED_ENV = ("EXPMGR_VAL_SAMPLES", "EXPMGR_TRAIN_PC_EVERY", "EXPMGR_MAX_POINTS")


def run_dir() -> str:
    path = os.environ.get("EXPMGR_RUN_DIR")
    if not path:
        raise SystemExit("EXPMGR_RUN_DIR is not set")
    return os.path.abspath(path)


def db_path() -> str:
    return os.environ.get("EXPMGR_DB") or os.path.join(run_dir(), "metrics.db")


def is_global_zero() -> bool:
    """Whether this process is the global rank 0, from the env of the launchers (Lightning's subprocess launcher sets
    LOCAL_RANK and NODE_RANK for the ranks it starts, torchrun RANK); a process without them is a single one"""
    return all(os.environ.get(key, "0") == "0" for key in ("RANK", "LOCAL_RANK", "NODE_RANK"))


def config_args(argv: list[str]) -> list[str]:
    """The paths of all `--config` arguments, in order"""
    paths = []
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            paths.append(argv[i + 1])
        elif arg.startswith("--config="):
            paths.append(arg[len("--config=") :])
    return paths


def configured_loggers(config) -> list:
    """The entries of trainer.logger (none for Lightning's default logger)"""
    loggers = config.trainer.logger
    if loggers is None or isinstance(loggers, bool):
        return []
    return loggers if isinstance(loggers, list) else [loggers]


def redirect_outputs(config, directory: str) -> None:
    """Point trainer.default_root_dir and every configured logger's save_dir into the run directory"""
    config.trainer.default_root_dir = directory
    for logger in configured_loggers(config):
        init_args = getattr(logger, "init_args", None)
        if init_args is not None and "save_dir" in init_args:
            init_args.save_dir = directory


def resume_checkpoint(path: str) -> dict:
    """The newest loadable checkpoint among `path` and the other checkpoints of its directory:
    {path, step, epoch, version (of lightning_logs/version_N, or None)}"""
    import torch  # pylint: disable=import-outside-toplevel

    others = sorted(glob.glob(os.path.join(os.path.dirname(path), "*.ckpt")), key=os.path.getmtime, reverse=True)
    errors = []
    for candidate in [path, *[c for c in others if os.path.abspath(c) != os.path.abspath(path)]]:
        try:
            state = torch.load(candidate, map_location="cpu", weights_only=False)
            step, epoch = int(state["global_step"]), int(state.get("epoch", -1))
        except Exception as error:  # pylint: disable=broad-except
            errors.append(f"{candidate}: {error!r}")
            continue
        match = re.search(r"version_(\d+)", os.path.relpath(candidate, run_dir()))
        if errors:
            print("expmgr: unusable checkpoints skipped:\n  " + "\n  ".join(errors), file=sys.stderr)
        return {"path": candidate, "step": step, "epoch": epoch, "version": int(match.group(1)) if match else None}
    raise SystemExit("expmgr: no loadable checkpoint to resume from:\n  " + "\n  ".join(errors))


def continue_in(config, resume: dict) -> None:
    """Resume from the checkpoint; the loggers with version directories go on in the checkpoint's"""
    config.ckpt_path = resume["path"]
    if resume["version"] is None:
        return
    for logger in configured_loggers(config):
        names = external_runs.class_names(external_runs.configured_class(logger))
        init_args = getattr(logger, "init_args", None)
        if not names & external_runs.VERSIONED or init_args is None or "version" not in init_args:
            continue
        init_args.version = resume["version"]
        if "TensorBoardLogger" in names and "purge_step" in init_args:
            # Events after the checkpoint are logged again (the checkpoint's own step keeps its validation)
            init_args.purge_step = resume["step"] + 1
        elif "ExpmgrLogger" in names:
            # main() truncates the run's store; a store elsewhere is truncated here
            path = init_args.get("path")
            if path and is_global_zero() and os.path.abspath(path) != os.path.abspath(db_path()):
                store = MetricsStore(path)
                store.truncate_after(resume["step"])
                store.close()


class SaveConfigToLoggerDir(SaveConfigCallback):
    """Saves config.yaml into the first logger's own directory (`<save_dir>/<name>/version_N`) whatever its type.
    Lightning's `Trainer.log_dir` is that directory only for a TensorBoardLogger or CSVLogger first, for any other logger
    its save_dir: with an ExpmgrLogger first, config.yaml would land in the run directory, out of reach of the importer,
    and the next fit into the same directory would refuse to overwrite it. Without a logger directory, as Lightning."""

    def setup(self, trainer, pl_module, stage: str) -> None:
        log_dir = getattr(trainer.logger, "log_dir", None)
        if log_dir is None:
            super().setup(trainer, pl_module, stage)
            return
        # Rank 0's directory for all ranks, as `Trainer.log_dir` does; SaveConfigCallback reads only `log_dir` from the
        # view and the rest from the trainer
        super().setup(_LogDirView(trainer, trainer.strategy.broadcast(log_dir)), pl_module, stage)


class _LogDirView:
    """A trainer whose `log_dir` is the given one"""

    def __init__(self, trainer, log_dir: str):
        self._trainer = trainer
        self.log_dir = log_dir

    def __getattr__(self, name: str):
        return getattr(self._trainer, name)


class ExpmgrCLI(LightningCLI):
    resume: dict | None = None
    record_external_runs: external_runs.RecordExternalRuns | None = None

    def before_instantiate_classes(self) -> None:
        config = self.config[self.subcommand] if self.subcommand else self.config
        redirect_outputs(config, run_dir())
        if self.resume is not None:
            continue_in(config, self.resume)
        self.record_external_runs = external_runs.prepare(configured_loggers(config), db_path(), run_dir(),
                                                          resumed=self.resume is not None,
                                                          global_zero=is_global_zero())  # fmt: skip

    def instantiate_trainer(self, **kwargs):
        trainer = super().instantiate_trainer(**kwargs)
        # A configured ExpmgrLogger (or any logger writing into the run's store) is the one: a second one would
        # duplicate every scalar
        if not any(isinstance(lg, ExpmgrLogger) or _same_path(getattr(lg, "path", None), db_path())
                   for lg in trainer.loggers):  # fmt: skip
            version = None if self.resume is None else self.resume["version"]
            logger = ExpmgrLogger(db_path(), save_dir=run_dir(), version=version,
                                  flush_secs=float(os.environ.get("EXPMGR_FLUSH_SECS", "5")))  # fmt: skip
            trainer.loggers = [*trainer.loggers, logger]
        if not any(isinstance(cb, ExpmgrCallback) for cb in trainer.callbacks):
            # The store comes from the ExpmgrLogger (in setup)
            trainer.callbacks.append(ExpmgrCallback(heartbeat_secs=float(os.environ.get("EXPMGR_HEARTBEAT_SECS", "5"))))
        if self.record_external_runs is not None:
            trainer.callbacks.append(self.record_external_runs)
        return trainer


def _same_path(a: str | None, b: str) -> bool:
    return isinstance(a, str) and os.path.abspath(a) == os.path.abspath(b)


def warn_deprecated_env() -> None:
    names = [name for name in DEPRECATED_ENV if os.environ.get(name)]
    if names:
        print(f"expmgr: {', '.join(names)} deprecated and ignored: frames are logged by the project's own callback "
              "(point-frustums: point_frustums.logging.LogFrames, set them as its init args in the config)",
              file=sys.stderr)  # fmt: skip


def main(args: list[str] | None = None) -> int:
    interrupt_on_break()
    if not is_global_zero():
        # A DDP rank > 0: the same checkpoint and version as rank 0, nothing written into the store
        if os.environ.get("EXPMGR_RESUME"):
            ExpmgrCLI.resume = resume_checkpoint(os.environ["EXPMGR_RESUME"])
        ExpmgrCLI(parser_kwargs={"parser_mode": "omegaconf"}, args=args, save_config_callback=SaveConfigToLoggerDir,
                  **({"save_config_kwargs": {"overwrite": True}} if ExpmgrCLI.resume else {}))  # fmt: skip
        return 0
    warn_deprecated_env()
    directory = run_dir()
    os.makedirs(directory, exist_ok=True)
    store = MetricsStore(db_path())
    store.set_meta("launched", time.time())
    store.set_meta("command", sys.argv)
    configs = []
    for path in config_args(sys.argv):
        try:
            with open(path, encoding="utf-8") as fp:
                configs.append({"path": path, "text": fp.read()})
        except OSError:
            configs.append({"path": path, "text": None})
    store.set_meta("configs", configs)
    if configs and configs[0]["text"] is not None:
        store.set_meta("config", configs[0]["text"])
    environment.record(store, key_packages=("torch",))
    # The record of an earlier launch of this run (a resume) must not describe this one
    store.delete_meta("exit_code")
    store.delete_meta("status")
    kwargs = {}
    if os.environ.get("EXPMGR_RESUME"):
        ExpmgrCLI.resume = resume_checkpoint(os.environ["EXPMGR_RESUME"])
        deleted = store.truncate_after(ExpmgrCLI.resume["step"])
        store.add_event("resume", ExpmgrCLI.resume["step"], ExpmgrCLI.resume["epoch"],
                        {"checkpoint": os.path.relpath(ExpmgrCLI.resume["path"], directory), "deleted": deleted})  # fmt: skip
        print(f"expmgr: resuming from {ExpmgrCLI.resume['path']} (step {ExpmgrCLI.resume['step']})", file=sys.stderr)
        # The config.yaml of the version directory exists already
        kwargs["save_config_kwargs"] = {"overwrite": True}
    store.close()
    code = 0
    try:
        ExpmgrCLI(parser_kwargs={"parser_mode": "omegaconf"}, args=args, save_config_callback=SaveConfigToLoggerDir,
                  **kwargs)  # fmt: skip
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
