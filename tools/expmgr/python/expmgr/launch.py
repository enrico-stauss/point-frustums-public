"""
Entry point of an expmgr experiment: the LightningCLI of point-frustums (`python -m point_frustums fit ...`) with
- all output (trainer.default_root_dir and the save_dir of the configured loggers) redirected into EXPMGR_RUN_DIR,
- the ExpmgrLogger appended to the configured loggers unless the config lists one (as appended, TensorBoard stays the
  first logger, so checkpoints and the saved config.yaml land where they always did),
- the ExpmgrCallback appended to the callbacks unless the config lists one.

    EXPMGR_RUN_DIR=<run dir> python -m expmgr.launch fit --config <worktree>/experiment.yaml

Environment: EXPMGR_RUN_DIR (required), EXPMGR_DB (default <run dir>/metrics.db), EXPMGR_HEARTBEAT_SECS (default 5),
EXPMGR_FLUSH_SECS (default 5). Deprecated and ignored (a note on stderr): EXPMGR_VAL_SAMPLES, EXPMGR_TRAIN_PC_EVERY,
EXPMGR_MAX_POINTS; frames come from the project's own callback (point-frustums: `LogFrames`, whose init args they are
now).

Resume (EXPMGR_RESUME=<checkpoint>, set by the server's Resume): the newest checkpoint of the given one's directory that
loads (a crash can leave the last one written half) is passed as `ckpt_path`; the loggers continue in the version
directory of the checkpoint (so checkpoints keep replacing each other there and TensorBoard drops the events after it)
and what the metrics store holds after the checkpoint's step is deleted, since those steps run again (the analogue of
TensorBoard's purge_step; for an ExpmgrLogger configured with a store of its own path too).
"""

import glob
import os
import re
import sys
import time

from pytorch_lightning.cli import LightningCLI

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
    """Resume from the checkpoint, logging into its version directory"""
    config.ckpt_path = resume["path"]
    loggers = config.trainer.logger
    if loggers is None or isinstance(loggers, bool) or resume["version"] is None:
        return
    for logger in loggers if isinstance(loggers, list) else [loggers]:
        init_args = getattr(logger, "init_args", None)
        if init_args is None or "version" not in init_args:
            continue
        init_args.version = resume["version"]
        class_path = str(getattr(logger, "class_path", ""))
        if class_path.endswith("TensorBoardLogger"):
            # Events after the checkpoint are logged again (the checkpoint's own step keeps its validation)
            init_args.purge_step = resume["step"] + 1
        elif class_path.endswith(("ExpmgrLogger", "SQLiteLogger")):
            # main() truncates the run's store; a store elsewhere is truncated here
            path = init_args.get("path")
            if path and os.path.abspath(path) != os.path.abspath(db_path()):
                store = MetricsStore(path)
                store.truncate_after(resume["step"])
                store.close()


class ExpmgrCLI(LightningCLI):
    resume: dict | None = None

    def before_instantiate_classes(self) -> None:
        config = self.config[self.subcommand] if self.subcommand else self.config
        redirect_outputs(config, run_dir())
        if self.resume is not None:
            continue_in(config, self.resume)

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
    warn_deprecated_env()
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
        ExpmgrCLI(parser_kwargs={"parser_mode": "omegaconf"}, args=args, **kwargs)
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
