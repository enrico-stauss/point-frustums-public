"""
What a training reports about itself in its store, whatever framework it uses (none is imported here). `expmgr.run` is
the whole of it for a plain loop:

    with expmgr.run(total_steps=n, steps_per_epoch=k) as run:
        state = load(run.resume) if run.resume else init()
        if run.resume:
            run.resumed(state.step)                       # what is logged again is dropped first
        while state.step < n and not run.should_stop:     # the server's Stop, Ctrl+C
            state, loss = update(state, next(batches))
            run.log({"loss/train": loss}, state.step)     # scalars and the heartbeat
        save(state)

The Lightning launcher and callback (launch.py, lightning.py) call the same methods of `Run` from their hooks.

Meta: `launched`, `command`, `configs` (the `--config` files) and `config` (the first of them; once `config_logged` is
true, what `log_config` got, as JSON), `environment`, `schedule` ({total_steps, steps_per_epoch, epochs,
eval_every_steps}, those that are known), `status` (running, then finished, interrupted or failed), `pid`, `started`,
`ended`, `executor`, `exit_code`, `datasets`. Events: `fit_start`, `resume`, `val_start`, `val_end`, `fit_end`,
`exception`.

A process that is killed leaves the status `running` and no exit code, which the server takes for a lost run that can be
resumed; the scalars of its last seconds (EXPMGR_FLUSH_SECS) are gone.

Environment, set by the server: EXPMGR_RUN_DIR (the store is its `metrics.db`), EXPMGR_RESUME (the checkpoint to go on
from), EXPMGR_EXECUTOR and what a host's executor adds. By hand: EXPMGR_DB (another store), EXPMGR_HEARTBEAT_SECS and
EXPMGR_FLUSH_SECS (default 5), the size limits of artifacts.py.
"""

import contextlib
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Iterator, Mapping
from typing import Any

from . import artifacts, environment
from .plain import plain
from .rundata import record_datasets
from .store import MetricsStore

STOP_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK")


def store_path() -> str | None:
    """The store of the run that expmgr launched; None outside expmgr"""
    if os.environ.get("EXPMGR_DB"):
        return os.environ["EXPMGR_DB"]
    if os.environ.get("EXPMGR_RUN_DIR"):
        return os.path.join(os.path.abspath(os.environ["EXPMGR_RUN_DIR"]), "metrics.db")
    return None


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


def exit_code(error: BaseException) -> int:
    """The exit code of a process that this exception ends"""
    if not isinstance(error, SystemExit):
        return 1
    return error.code if isinstance(error.code, int) else int(error.code is not None)


def _seconds(variable: str) -> float:
    return float(os.environ.get(variable, "5"))


class Run:
    """
    The record of a run, written into `store`.

    A plain loop gets one from `expmgr.run` and uses `resume`, `resumed`, `should_stop`, `stop`, `log`, `evaluating`,
    `datasets`, `define_metrics`, `log_artifact`, `log_config`, `scheduled` and, for images and events of its own, `store`. The other methods
    are for what drives the training: `expmgr.run` or a framework's hooks.
    """

    def __init__(self, store: MetricsStore, heartbeat_secs: float = 5.0, total_steps: int | None = None,
                 steps_per_epoch: float | None = None):  # fmt: skip
        self.store = store
        self.heartbeat_secs = heartbeat_secs
        self.total_steps = total_steps
        self.steps_per_epoch = steps_per_epoch
        # The checkpoint to go on from, if this launch resumes the run
        self.resume = os.environ.get("EXPMGR_RESUME") or None
        self.step: int | None = None
        self.stop_signal: int | None = None
        self._told_to_stop = False
        self._last_beat = 0.0
        self._beat_step: int | None = None

    # --- a plain loop --------------------------------------------------------------------------------------------------
    @property
    def should_stop(self) -> bool:
        """Whether the training was asked to stop: save a checkpoint and end"""
        return self._told_to_stop or self.stop_signal is not None

    def stop(self) -> None:
        """Ask the training to stop as a signal does, so that its early end counts as `interrupted`. For a process that
        learns from another one that it got the signal: only the main one records, and the signal may not reach it"""
        self._told_to_stop = True

    def scheduled(self, total_steps: int | None = None, *, steps_per_epoch: float | None = None,
                  eval_every_steps: int | None = None) -> None:  # fmt: skip
        """The schedule, for a loop that knows it only inside the block: the arguments of `expmgr.run`, in their place"""
        schedule = _schedule(total_steps, steps_per_epoch, eval_every_steps)
        self.total_steps, self.steps_per_epoch = total_steps, steps_per_epoch
        self.store.set_meta("schedule", schedule)

    def log_config(self, config: Any) -> None:
        """
        The config that the run really uses, where the `--config` file is not all of it (Hydra, tyro, argparse, defaults in
        the code). The server shows and compares it instead of the file, which stays what a fork starts from. The last call
        counts, and each launch logs its own.

        :param config: a mapping, dataclass or namespace of anything (see `expmgr.plain`)
        :raise TypeError: for a config without names
        """
        values = plain(config)
        if not isinstance(values, dict):
            raise TypeError(
                f"expmgr: log_config takes a mapping, a dataclass or a namespace, not {type(config).__name__}"
            )
        self.store.set_meta("config", json.dumps(values))
        self.store.set_meta("config_logged", True)

    def resumed(self, step: int, epoch: int | None = None, checkpoint: str | None = None) -> None:
        """
        The training goes on from the checkpoint of `step`: what the store holds after it is dropped, as it is logged
        again. An earlier launch that ended before its checkpoint, or a new store, leaves nothing to drop.
        """
        self.step = int(step)
        path, root = checkpoint or self.resume, os.environ.get("EXPMGR_RUN_DIR")
        if path and root:
            with contextlib.suppress(ValueError):  # Windows: a checkpoint on another drive keeps its path
                path = os.path.relpath(path, root)
        deleted = self.store.truncate_after(self.step)
        self.store.add_event("resume", self.step, self._epoch() if epoch is None else epoch,
                             {"checkpoint": path, "deleted": deleted})  # fmt: skip

    def log(self, values: Mapping[str, Any], step: int) -> None:
        """
        The scalars of a step, and the sign of life that progress, speed and ETA come from.

        :param values: anything `float()` takes, also a tensor or array of one element. Converting one waits for its
            device: log every n-th step where that costs, or `{}` for the sign of life alone
        :param step: the steps done so far, this one included
        """
        self.step = int(step)
        epoch = self._epoch()
        scalars = dict(values)  # the store makes them floats
        if scalars and epoch is not None:
            # Runs are compared epoch by epoch
            scalars.setdefault("epoch", epoch)
        self.store.add_scalars(scalars, self.step)
        self.beat(self.step, epoch)

    def define_metrics(self, better: Mapping[str, str]) -> None:
        """Which direction of a scalar is better, per tag "max" or "min": Compare marks the best value of the runs"""
        self.store.define_metrics(better)

    def log_artifact(self, media_type: str, step: int, key: str, meta: dict | None = None, data: Any = b"") -> None:
        """
        Data of any other kind (an overlay, a spectrogram, a table), shown by a view of the project (README, Custom views).

        :param media_type: what a view reads it as, `<project>/<name>@v<version>`
        :param key: what it shows, e.g. a sample's name: the same key at another step or in another run is the same thing
        :param meta: a small JSON object
        :param data: bytes, a string, or a value for JSON
        :raise ValueError, TypeError: for wrong arguments. One that is too large (see artifacts.py) is left out instead
        """
        self.store.add_artifact(media_type, step, key, meta, data)

    @contextlib.contextmanager
    def evaluating(self, step: int) -> Iterator[None]:
        """Around an evaluation: its duration counts for the ETA (`eval_every_steps`) and not for the speed"""
        self.step = int(step)
        self.store.add_event("val_start", self.step, self._epoch())
        self.beat(self.step, self._epoch(), "val", force=True)
        yield
        self.store.add_event("val_end", self.step, self._epoch())

    def datasets(self, datasets: list[dict]) -> None:
        """The datasets the run trains on (see `expmgr.rundata.record_datasets`, also for what is refused)"""
        record_datasets(self.store, datasets, self.step, self._epoch())

    def _epoch(self) -> int | None:
        """The epoch (from 0) that the current step belongs to; None for a training without epochs"""
        if not self.steps_per_epoch or self.step is None:
            return None
        return max(0, math.ceil(self.step / self.steps_per_epoch) - 1)

    # --- what drives the training -----------------------------------------------------------------------------------------
    def launched(self, key_packages: tuple[str, ...] = ()) -> None:
        """The process: its command, configs and environment"""
        self.store.set_meta("launched", time.time())
        self.store.set_meta("command", sys.argv)
        configs = []
        for path in config_args(sys.argv):
            try:
                with open(path, encoding="utf-8") as fp:
                    configs.append({"path": path, "text": fp.read()})
            except OSError:
                configs.append({"path": path, "text": None})
        self.store.set_meta("configs", configs)
        self.store.delete_meta("config_logged")
        if configs and configs[0]["text"] is not None:
            self.store.set_meta("config", configs[0]["text"])
        environment.record(self.store, key_packages)
        # The record of an earlier launch of this run (a resume) must not describe this one
        self.store.delete_meta("exit_code")
        self.store.delete_meta("status")

    def started(self, step: int | None = None, epoch: int | None = None, hardware: dict | None = None) -> None:
        """
        The training begins.

        :param hardware: what the framework knows of its devices, for the record of where the run trains
        """
        executor = {"name": os.environ.get("EXPMGR_EXECUTOR", "local"), **(hardware or {})}
        # On a host: its alias, and its driver and CUDA toolkit as its last check found them
        host = {"host_alias": "EXPMGR_HOST_ALIAS", "driver": "EXPMGR_GPU_DRIVER", "cuda": "EXPMGR_CUDA"}
        executor.update({key: os.environ[var] for key, var in host.items() if os.environ.get(var)})
        self.store.set_meta("status", "running")
        self.store.set_meta("pid", os.getpid())
        self.store.set_meta("started", time.time())
        self.store.set_meta("executor", executor)
        self.store.add_event("fit_start", step, epoch)

    def beat(self, step: int, epoch: int | None, phase: str = "train", batch: int | None = None,
             batches: int | None = None, force: bool = False) -> None:  # fmt: skip
        """A heartbeat, at most every `heartbeat_secs` unless forced"""
        now = time.time()
        if force or now - self._last_beat >= self.heartbeat_secs:
            self._last_beat, self._beat_step = now, step
            self.store.add_progress(step, -1 if epoch is None else epoch, phase, batch, batches, now)

    def ended(self, status: str, step: int | None, epoch: int | None) -> None:
        """The training returned: `finished`, `interrupted` (stopped before its last step) or `failed`"""
        data: dict[str, Any] = {"status": status}
        if self.stop_signal is not None:
            data["signal"] = self.stop_signal
        self.store.add_event("fit_end", step, epoch, data)
        self.store.set_meta("status", status)
        self.store.set_meta("ended", time.time())

    def failed(self, error: BaseException, step: int | None, epoch: int | None) -> None:
        """The training raised: the server shows the message as its error"""
        self.store.add_event("exception", step, epoch,
                             {"type": type(error).__name__, "message": str(error)[:2000],
                              "traceback": "".join(traceback.format_exception(error))[-8000:]})  # fmt: skip
        self.store.set_meta("status", "interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        self.store.set_meta("ended", time.time())

    def exited(self, code: int) -> None:
        """The process ends with this exit code; it is the status of a training that did not get to record one"""
        self.store.set_meta("exit_code", code)
        if self.store.get_meta("status") in (None, "running"):
            self.store.set_meta("status", "finished" if code == 0 else "failed")

    def closed(self, error: BaseException | None) -> None:
        """The end of the `with` block of `expmgr.run`, by an exception or without one"""
        at = self.step, self._epoch()
        if self.step is not None and self.step != self._beat_step:
            self.beat(*at, force=True)
        if error is not None and not isinstance(error, SystemExit):
            self.failed(error, *at)
        elif error is not None and exit_code(error) != 0:
            self.ended("failed", *at)
        else:
            done = self.total_steps is not None and (self.step or 0) >= self.total_steps
            self.ended("interrupted" if self.should_stop and not done else "finished", *at)
        if error is not None:
            # After a normal end the process goes on and may still fail: there, only its own exit code tells
            self.exited(exit_code(error))


class _NoStore:
    """Takes everything and keeps nothing: outside expmgr, and in every process but the main one"""

    # A wrong argument is one wherever the loop runs
    add_artifact = staticmethod(artifacts.encode)

    def __getattr__(self, name: str):
        return lambda *args, **kwargs: None


@contextlib.contextmanager
def _stop_signals(run: Run) -> Iterator[None]:
    """The first stop signal becomes `run.should_stop`, the next one acts as it would without expmgr. All of them, as the
    adapter names the one that the server sends (on Windows it is always a console break)"""
    owner = os.getpid()
    before: dict[int, Any] = {}

    def restore():
        while before:
            signal.signal(*before.popitem())

    def stop(signum, _frame):
        run.stop_signal = int(signum)
        restore()
        if signum == signal.SIGTERM and os.getpid() != owner:
            os.kill(os.getpid(), signum)  # a forked worker: its parent ends it so

    if threading.current_thread() is threading.main_thread():
        for signum in (getattr(signal, name) for name in STOP_SIGNALS if hasattr(signal, name)):
            # An ignored one stays so (nohup)
            if signal.getsignal(signum) not in (None, signal.SIG_IGN):
                before[signum] = signal.signal(signum, stop)
    try:
        yield
    finally:
        restore()


def _schedule(total_steps: int | None, steps_per_epoch: float | None, eval_every_steps: int | None) -> dict:
    given = {"total_steps": total_steps, "steps_per_epoch": steps_per_epoch, "eval_every_steps": eval_every_steps}
    for name, value in given.items():
        if value is not None and not 0 < value < math.inf:
            raise ValueError(f"expmgr.run: {name} is a number above 0, or None if it is not known, not {value!r}")
    schedule: dict[str, float] = {}
    if total_steps:
        schedule["total_steps"] = int(total_steps)
    if steps_per_epoch:
        schedule["steps_per_epoch"] = float(steps_per_epoch)
        if total_steps:
            schedule["epochs"] = math.ceil(total_steps / steps_per_epoch)
    if eval_every_steps:
        schedule["eval_every_steps"] = int(eval_every_steps)
    return schedule


@contextlib.contextmanager
def run(total_steps: int | None = None, *, steps_per_epoch: float | None = None, eval_every_steps: int | None = None,
        main: bool | None = None, path: str | None = None) -> Iterator[Run]:  # fmt: skip
    """
    Record the training in the `with` block (see the module's docstring), from its start to how it ended: finished,
    stopped before its last step, or failed with its exception, which is raised again.

    Outside expmgr nothing is stored, unless `path` names a store; the loop stays the same, `should_stop` included.

    :param total_steps: the steps of the whole training, for progress and ETA
    :param steps_per_epoch: without it the run has no epochs: it is shown and compared by its steps
    :param eval_every_steps: every how many steps the loop evaluates (in `evaluating`), for the ETA
    :param main: whether this process records; the others only train. Default: the global rank 0 by the launcher's
        variables (RANK, LOCAL_RANK, NODE_RANK); without such variables e.g. `jax.process_index() == 0`
    :param path: the store of a run outside expmgr
    :raise ValueError: for a number of steps that is not above 0, before anything is recorded
    """
    schedule = _schedule(total_steps, steps_per_epoch, eval_every_steps)
    path = store_path() or path
    recording = path is not None and (is_global_zero() if main is None else main)
    with contextlib.closing(MetricsStore(path, _seconds("EXPMGR_FLUSH_SECS")) if recording else _NoStore()) as store:
        record = Run(store, _seconds("EXPMGR_HEARTBEAT_SECS"), total_steps, steps_per_epoch)  # type: ignore[arg-type]
        if recording:
            record.launched()
            store.set_meta("schedule", schedule)
            record.started()
        error: BaseException | None = None
        try:
            with _stop_signals(record):
                yield record
        except BaseException as caught:
            error = caught
            raise
        finally:
            record.closed(error)
