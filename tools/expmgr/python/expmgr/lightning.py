"""
Lightning integration: `ExpmgrLogger` (scalars, hyperparameters, images and point clouds into the run's MetricsStore)
and `ExpmgrCallback` (progress heartbeats, fit/epoch/validation events, the schedule for the ETA).

Both can be configured (`trainer.logger`, `trainer.callbacks`); `expmgr.launch` adds each one the config lacks, so the
experiment's code needs no changes. Both are generic: expmgr does not extract frames from a model or a batch. A project
that wants frames in the viewer pushes them through the logger's media API (`log_pointcloud`, `log_image`) from a
callback of its own; without one the UI shows progress and scalars only.
"""

import functools
import os
import sys
import time
import traceback
from argparse import Namespace
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.loggers import Logger
from pytorch_lightning.utilities import rank_zero_only

from .pointcloud import encode_boxes, encode_points
from .rundata import datasets_record
from .store import MetricsStore


class ExpmgrLogger(Logger):
    """
    Scalars, hyperparameters, images and point clouds into a MetricsStore (the run's `metrics.db`), usable like any
    Lightning logger (`trainer.logger` in the config) and appended by `expmgr.launch` if the config has none.

    The directory layout is the one of the TensorBoardLogger, `<save_dir>/<name>/version_N`, so if this is the first
    logger the checkpoints land in `version_N/checkpoints` and the resume of `expmgr.launch` finds the version there.
    Under expmgr (EXPMGR_DB or EXPMGR_RUN_DIR set) the store is the run's one `metrics.db` (the versions of a resumed run
    are merged by `MetricsStore.truncate_after`); outside expmgr it is `<log_dir>/metrics.db`.

    :param path: the store, default $EXPMGR_DB, else $EXPMGR_RUN_DIR/metrics.db, else `<log_dir>/metrics.db`
    :param save_dir: default $EXPMGR_RUN_DIR, else the working directory (the default of trainer.default_root_dir; a
        logger does not see the trainer, so set it explicitly if default_root_dir is set)
    :param name: the subdirectory of save_dir holding the versions
    :param version: the version (directory version_N), default the next free one as the TensorBoardLogger picks it
    :param flush_secs: maximum delay of buffered scalars
    """

    def __init__(self, path: str | None = None, save_dir: str | None = None, name: str = "lightning_logs",
                 version: int | str | None = None, flush_secs: float = 5.0):  # fmt: skip
        super().__init__()
        self._save_dir = os.path.abspath(save_dir or os.environ.get("EXPMGR_RUN_DIR") or os.getcwd())
        self._name = name
        # Fixed now, before any logger creates its version directory: a TensorBoardLogger in the same directory picks
        # the next free version lazily, the two agree as long as both choose before either directory exists
        self._version = _next_version(os.path.join(self._save_dir, name)) if version is None else version
        self._path = path or _expmgr_db() or os.path.join(self.log_dir, "metrics.db")
        self._flush_secs = flush_secs
        self._store: _LazyStore | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> int | str:
        return self._version

    @property
    def save_dir(self) -> str:
        return self._save_dir

    @property
    def log_dir(self) -> str:
        version = self._version if isinstance(self._version, str) else f"version_{self._version}"
        return os.path.join(self._save_dir, self._name, version)

    @property
    def path(self) -> str:
        """The metrics store (`metrics.db`)"""
        return self._path

    @property
    @rank_zero_only
    def experiment(self) -> MetricsStore:
        """The store, opened at its first use"""
        if self._store is None:
            self._store = _LazyStore(self._path, self._flush_secs)
        return self._store  # type: ignore[return-value]

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, Any], step: int | None = None):
        values = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.item()
            try:
                values[key] = float(value)
            except (TypeError, ValueError):
                continue
        self.experiment.add_scalars(values, step=0 if step is None else step)

    @rank_zero_only
    def log_hyperparams(self, params: dict[str, Any] | Namespace, *args, **kwargs):
        if isinstance(params, Namespace):
            params = vars(params)
        self.experiment.set_meta("hparams", _jsonable(params))

    @rank_zero_only
    def log_image(self, tag: str, image, step: int):
        """
        :param image: PNG bytes or a matplotlib Figure (rendered here, the figure is not closed)
        """
        if not isinstance(image, (bytes, bytearray)):
            image = _figure_png(image)
        self.experiment.add_image(tag, int(step), bytes(image))

    @rank_zero_only
    def log_pointcloud(self, tag: str, step: int, points, boxes: dict[str, dict] | None = None, *, source: str,
                       sample: str | None = None, epoch: int | None = None, max_points: int = 60000,
                       meta: dict | None = None, channels: Sequence[str] | None = None, region: dict | None = None,
                       dataset: str | None = None):  # fmt: skip
        """
        A point cloud frame for the web viewer, encoded by `expmgr.pointcloud` (see there for the format).

        :param points: [N, >=3] (numpy or torch) x, y, z in m and then the channels (values in 0..255); uniformly
            subsampled to max_points
        :param boxes: per group ("gt", "det", ...) a dict with "corners" [M, 8, 3] in m (pytorch3d corner order),
            "classes" [M], optionally "scores" [M] and "velocities" [M, 2+] in m/s
        :param source: what the frame is from, e.g. "train" or "val"
        :param sample: the sample's identifier (e.g. the nuScenes sample token)
        :param meta: stored with the frame, e.g. {"classes": [names of the class indices]}
        :param channels: the names of the stored columns after x, y, z (the viewer colours by any of them); default:
            ["intensity"] if there is a fourth column; further columns are not stored
        :param region: the annotated region (None: everything), e.g. {"kind": "azimuth_range", "min_deg": -40,
            "max_deg": 40} (degrees from x towards y); the viewer dims the points and boxes outside
        :param dataset: the id of the dataset the frame is from
        """
        points = _numpy(points)
        if channels is None:
            channels = ["intensity"] if points.shape[1] > 3 else []
        if points.shape[1] < 3 + len(channels):
            raise ValueError(
                f"log_pointcloud({tag!r}): {len(channels)} channels named but the points have "
                f"{points.shape[1] - 3} columns after x, y, z; name as many channels as there are"
            )
        values = points[:, 3 : 3 + len(channels)] if channels else None
        blob, n_points = encode_points(points[:, :3], values, max_points)
        encoded = {}
        for group, b in (boxes or {}).items():
            optional = {k: _numpy(b[k]) for k in ("scores", "velocities") if b.get(k) is not None}
            encoded[group] = encode_boxes(_numpy(b["corners"]), _numpy(b["classes"]).astype(int).tolist(),
                                          optional.get("scores"), optional.get("velocities"))  # fmt: skip
        meta = {"corner_order": "pytorch3d", "quant": 100, "n_points_raw": int(points.shape[0]),
                "sample_token": sample, "region": region, "dataset": dataset, **(meta or {}),
                "channels": list(channels)}  # fmt: skip
        self.experiment.add_pointcloud(tag=tag, step=int(step), epoch=epoch, source=source, sample=sample,
                                       n_points=n_points, meta=meta, points=blob, boxes=encoded)  # fmt: skip

    @rank_zero_only
    def save(self):
        if self._store is not None and self._store.opened:
            self._store.flush()

    @rank_zero_only
    def finalize(self, status: str):
        if self._store is not None and self._store.opened:
            self._store.set_meta("logger_status", status)
            self._store.flush()


class _LazyStore:
    """
    A MetricsStore that opens at the first use of one of its methods. Lightning touches the `experiment` of every logger
    in turn in its setup; opening the store there (outside expmgr in version_N) would make a TensorBoardLogger listed
    after this logger, which picks its version lazily, see version_N taken and choose version_N+1.
    """

    def __init__(self, path: str, flush_secs: float):
        self._args = (path, flush_secs)
        self._store: MetricsStore | None = None

    @property
    def opened(self) -> bool:
        return self._store is not None

    def __getattr__(self, name: str):
        if name.startswith("_"):  # not a store method (copy, pickle, or _store before __init__)
            raise AttributeError(name)
        if self._store is None:
            self._store = MetricsStore(*self._args)
        return getattr(self._store, name)


SQLiteLogger = ExpmgrLogger  # the name before it became configurable, kept for one release


def _expmgr_db() -> str | None:
    if os.environ.get("EXPMGR_DB"):
        return os.environ["EXPMGR_DB"]
    if os.environ.get("EXPMGR_RUN_DIR"):
        return os.path.join(os.path.abspath(os.environ["EXPMGR_RUN_DIR"]), "metrics.db")
    return None


def _next_version(root: str) -> int:
    """The next free version_N in root, as the TensorBoardLogger numbers them"""
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    versions = [int(n[8:]) for n in names
                if n.startswith("version_") and n[8:].isdigit() and os.path.isdir(os.path.join(root, n))]  # fmt: skip
    return max(versions) + 1 if versions else 0


def _numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _figure_png(figure) -> bytes:
    # pylint: disable=import-outside-toplevel
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    buffer = io.BytesIO()
    FigureCanvasAgg(figure).print_png(buffer)  # independent of the pyplot backend of the process
    return buffer.getvalue()


def _jsonable(value: Any, depth: int = 0) -> Any:
    if depth > 20:
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, Namespace):
        return _jsonable(vars(value), depth + 1)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _executor_record(trainer: Trainer) -> dict:
    """Where the run trains (A11, the cost record): the executor that launched it, the accelerator and the number and
    type of the GPUs it uses (none on a CPU); on a host also its alias, its driver and CUDA toolkit (as its last check
    found them, passed by the server) and the CUDA torch was built for"""
    device = trainer.strategy.root_device
    gpus = 0 if device.type == "cpu" else trainer.num_devices * trainer.num_nodes
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    record = {"name": os.environ.get("EXPMGR_EXECUTOR", "local"), "accelerator": device.type, "gpus": gpus,
              "gpu_name": gpu_name}  # fmt: skip
    host = {"host_alias": "EXPMGR_HOST_ALIAS", "driver": "EXPMGR_GPU_DRIVER", "cuda": "EXPMGR_CUDA"}
    record.update({key: os.environ[var] for key, var in host.items() if os.environ.get(var)})
    if device.type == "cuda":
        record["torch_cuda"] = torch.version.cuda
    return record


def _global_zero_only(hook):
    """A callback hook that runs on the global rank 0 only: the store is rank 0's (the logger's `experiment` is None on
    the other ranks, and a store given explicitly must not be written by every rank)"""

    @functools.wraps(hook)
    def wrapped(self, trainer: Trainer, *args, **kwargs):
        if trainer.is_global_zero:
            return hook(self, trainer, *args, **kwargs)
        return None

    return wrapped


class ExpmgrCallback(Callback):
    """
    Progress heartbeats, fit/epoch/validation events and the schedule for the ETA; generic, it reads nothing of the
    model or the batch. Frames (point clouds, images) are the project's: its own callback pushes them through
    `ExpmgrLogger.log_pointcloud` / `log_image` (point-frustums: `point_frustums.logging.LogFrames`).

    Usable from a config (`trainer.callbacks`): without a store it writes into the store of the first ExpmgrLogger of
    the trainer. Under DDP only the global rank 0 writes.

    :param store: the run's MetricsStore (shared with the ExpmgrLogger), default the store of the first ExpmgrLogger
    :param heartbeat_secs: minimum interval between two progress heartbeats
    """

    def __init__(self, store: MetricsStore | None = None, heartbeat_secs: float = 5.0):
        self._store = store
        self._logger: ExpmgrLogger | None = None
        self.heartbeat_secs = heartbeat_secs
        self._last_beat = 0.0

    @property
    def store(self) -> MetricsStore:
        if self._store is None:
            if self._logger is None:
                raise RuntimeError("ExpmgrCallback: no store given and no ExpmgrLogger among the trainer's loggers")
            return self._logger.experiment
        return self._store

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str):
        if self._store is None:
            self._logger = next((lg for lg in trainer.loggers if isinstance(lg, ExpmgrLogger)), None)
            if self._logger is None:
                raise RuntimeError("ExpmgrCallback: no store given and no ExpmgrLogger among the trainer's loggers")

    # --- schedule and events ----------------------------------------------------------------------------------------
    @_global_zero_only
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        self.store.set_meta("status", "running")
        self.store.set_meta("pid", os.getpid())
        self.store.set_meta("started", time.time())
        self.store.set_meta("executor", _executor_record(trainer))
        self.store.add_event("fit_start", trainer.global_step, trainer.current_epoch)

    @_global_zero_only
    def on_train_start(self, trainer: Trainer, pl_module: LightningModule):
        # The dataloaders (and with them num_training_batches) are set up only now
        self.store.set_meta(
            "schedule",
            {
                "max_epochs": trainer.max_epochs,
                "max_steps": trainer.max_steps,
                "num_training_batches": _finite_int(trainer.num_training_batches),
                "estimated_stepping_batches": _finite_int(trainer.estimated_stepping_batches),
                "accumulate_grad_batches": trainer.accumulate_grad_batches,
                "check_val_every_n_epoch": trainer.check_val_every_n_epoch,
                "val_check_interval": trainer.val_check_interval,
                "log_every_n_steps": trainer.log_every_n_steps,
                "start_epoch": trainer.current_epoch,
                "start_step": trainer.global_step,
            },
        )
        self._record_datasets(trainer)

    def _record_datasets(self, trainer: Trainer):
        """Meta `datasets`: the streams of the config's data block (`expmgr.rundata`), with the chunks of a selection if
        the data module names them (`selected_chunks()`). A resume keeps the record of the first start; if the data
        changed since, an event `datasets_changed` holds what it continues on"""
        try:
            selected_chunks = getattr(trainer.datamodule, "selected_chunks", None)
            selected = selected_chunks() if callable(selected_chunks) else None
            record = datasets_record(self.store.get_meta("config"), selected=selected)
        except Exception as error:  # pylint: disable=broad-except
            print(f"expmgr: the datasets of the run are not recorded: {error!r}", file=sys.stderr)
            return
        if not record:
            return
        before = self.store.get_meta("datasets")
        if before is None:
            self.store.set_meta("datasets", record)
        elif before != record:
            self.store.add_event("datasets_changed", trainer.global_step, trainer.current_epoch, {"datasets": record})

    @_global_zero_only
    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule):
        self.store.add_event("train_epoch_start", trainer.global_step, trainer.current_epoch)

    @_global_zero_only
    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        self.store.add_event("train_epoch_end", trainer.global_step, trainer.current_epoch)

    @_global_zero_only
    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        batches = sum(_finite_int(n) or 0 for n in trainer.num_val_batches)
        self.store.add_event("val_start", trainer.global_step, trainer.current_epoch, {"batches": batches})

    @_global_zero_only
    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        self.store.add_event("val_end", trainer.global_step, trainer.current_epoch)

    @_global_zero_only
    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule):
        status = "interrupted" if trainer.interrupted else "finished"
        self.store.add_event("fit_end", trainer.global_step, trainer.current_epoch, {"status": status})
        self.store.set_meta("status", status)
        self.store.set_meta("ended", time.time())

    @_global_zero_only
    def on_exception(self, trainer: Trainer, pl_module: LightningModule, exception: BaseException):
        status = "interrupted" if isinstance(exception, KeyboardInterrupt) else "failed"
        self.store.add_event("exception", trainer.global_step, trainer.current_epoch,
                             {"type": type(exception).__name__, "message": str(exception)[:2000],
                              "traceback": "".join(traceback.format_exception(exception))[-8000:]})  # fmt: skip
        self.store.set_meta("status", status)
        self.store.set_meta("ended", time.time())

    # --- heartbeats ---------------------------------------------------------------------------------------------------
    def _beat(self, trainer: Trainer, phase: str, batch_idx: int, batches: int | None, force: bool = False):
        now = time.time()
        if force or now - self._last_beat >= self.heartbeat_secs:
            self._last_beat = now
            self.store.add_progress(trainer.global_step, trainer.current_epoch, phase, batch_idx, batches, now)

    @_global_zero_only
    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int):
        self._beat(trainer, "train", batch_idx + 1, _finite_int(trainer.num_training_batches))

    @_global_zero_only
    def on_validation_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int,
                                dataloader_idx: int = 0):  # fmt: skip
        if trainer.sanity_checking:
            return
        batches = sum(_finite_int(n) or 0 for n in trainer.num_val_batches)
        self._beat(trainer, "val", batch_idx + 1, batches)


def _finite_int(value) -> int | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return int(value) if value == value and abs(value) != float("inf") else None
