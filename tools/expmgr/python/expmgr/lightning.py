"""
Lightning integration: `ExpmgrLogger` (scalars, hyperparameters, images and point clouds into the run's MetricsStore)
and `ExpmgrCallback` (progress heartbeats, fit/epoch/validation events, the schedule for the ETA, point cloud frames and
their images).

Both can be configured (`trainer.logger`, `trainer.callbacks`); `expmgr.launch` adds each one the config lacks, so the
experiment's code needs no changes. Point
clouds of the point-frustums model are extracted with `frame_from_batch` (boxes with their velocities); every logged
frame is also logged as a bird's-eye view image (`bev_image`, the model's own plot with the velocity arrows). For other
models the callback only logs progress.
"""

import os
import time
import traceback
from argparse import Namespace
from typing import Any

import numpy as np
import torch
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.loggers import Logger
from pytorch_lightning.utilities import rank_zero_only

from .pointcloud import encode_boxes, encode_points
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
                       meta: dict | None = None):  # fmt: skip
        """
        A point cloud frame for the web viewer, encoded by `expmgr.pointcloud` (see there for the format).

        :param points: [N, >=3] (numpy or torch) x, y, z in m and optionally the intensity (0..255) as fourth column;
            uniformly subsampled to max_points
        :param boxes: per group ("gt", "det", ...) a dict with "corners" [M, 8, 3] in m (pytorch3d corner order),
            "classes" [M], optionally "scores" [M] and "velocities" [M, 2+] in m/s
        :param source: what the frame is from, e.g. "train" or "val"
        :param sample: the sample's identifier (e.g. the nuScenes sample token)
        :param meta: stored with the frame, e.g. {"classes": [names of the class indices]}
        """
        points = _numpy(points)
        blob, n_points = encode_points(points[:, :3], points[:, 3] if points.shape[1] > 3 else None, max_points)
        encoded = {}
        for group, b in (boxes or {}).items():
            optional = {k: _numpy(b[k]) for k in ("scores", "velocities") if b.get(k) is not None}
            encoded[group] = encode_boxes(_numpy(b["corners"]), _numpy(b["classes"]).astype(int).tolist(),
                                          optional.get("scores"), optional.get("velocities"))  # fmt: skip
        meta = {"corner_order": "pytorch3d", "quant": 100, "n_points_raw": int(points.shape[0]),
                "sample_token": sample, **(meta or {})}  # fmt: skip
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


class ExpmgrCallback(Callback):
    """
    Usable from a config (`trainer.callbacks`): without a store it writes into the store of the first ExpmgrLogger of
    the trainer.

    :param store: the run's MetricsStore (shared with the ExpmgrLogger), default the store of the first ExpmgrLogger
    :param heartbeat_secs: minimum interval between two progress heartbeats
    :param val_samples: indices of the validation samples whose point clouds are logged at every validation
    :param train_every_n_steps: log the point cloud of the first sample of a training batch every n global steps
        (0: never)
    :param max_points: points per logged frame
    """

    def __init__(self, store: MetricsStore | None = None, heartbeat_secs: float = 5.0, val_samples: tuple[int, ...] = (0, 1000),
                 train_every_n_steps: int = 0, max_points: int = 60000):  # fmt: skip
        self._store = store
        self._logger: ExpmgrLogger | None = None
        self.heartbeat_secs = heartbeat_secs
        self.val_samples = set(val_samples)
        self.train_every_n_steps = train_every_n_steps
        self.max_points = max_points
        self._last_beat = 0.0
        self._val_batch_size: int | None = None
        self._pointcloud_errors = 0
        self._image_errors = 0
        self._last_train_frame_step = -1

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
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        self.store.set_meta("status", "running")
        self.store.set_meta("pid", os.getpid())
        self.store.set_meta("started", time.time())
        self.store.add_event("fit_start", trainer.global_step, trainer.current_epoch)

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

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule):
        self.store.add_event("train_epoch_start", trainer.global_step, trainer.current_epoch)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        self.store.add_event("train_epoch_end", trainer.global_step, trainer.current_epoch)

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        batches = sum(_finite_int(n) or 0 for n in trainer.num_val_batches)
        self.store.add_event("val_start", trainer.global_step, trainer.current_epoch, {"batches": batches})

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.sanity_checking:
            return
        self.store.add_event("val_end", trainer.global_step, trainer.current_epoch)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule):
        status = "interrupted" if trainer.interrupted else "finished"
        self.store.add_event("fit_end", trainer.global_step, trainer.current_epoch, {"status": status})
        self.store.set_meta("status", status)
        self.store.set_meta("ended", time.time())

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

    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int):
        self._beat(trainer, "train", batch_idx + 1, _finite_int(trainer.num_training_batches))
        step = trainer.global_step
        if self.train_every_n_steps and step % self.train_every_n_steps == 0 and step != self._last_train_frame_step:
            self._last_train_frame_step = step
            with torch.no_grad():
                detections = None
                try:
                    if isinstance(outputs, dict) and "network_output" in outputs:
                        ego = [sample["velocity"] for sample in batch["metadata"]]
                        detections = pl_module.get_detections(output=outputs["network_output"], ego_velocities=ego)
                except Exception:  # pylint: disable=broad-except
                    detections = None
                self._log_frame(trainer, pl_module, batch, 0, detections, "train", "train")

    def on_validation_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int,
                                dataloader_idx: int = 0):  # fmt: skip
        if trainer.sanity_checking:
            return
        batches = sum(_finite_int(n) or 0 for n in trainer.num_val_batches)
        self._beat(trainer, "val", batch_idx + 1, batches)
        if not self.val_samples or not isinstance(batch, dict) or "metadata" not in batch:
            return
        size = len(batch["metadata"])
        if self._val_batch_size is None:
            self._val_batch_size = size
        for i in range(size):
            index = batch_idx * self._val_batch_size + i
            if index in self.val_samples:
                detections = outputs.get("detections") if isinstance(outputs, dict) else None
                self._log_frame(trainer, pl_module, batch, i, detections, f"val/{index}", "val")

    # --- point clouds -------------------------------------------------------------------------------------------------
    def _log_frame(self, trainer, pl_module, batch, i, detections, tag, source):
        if self._pointcloud_errors >= 3:
            return
        try:
            frame = frame_from_batch(pl_module, batch, i, detections, self.max_points)
        except Exception as error:  # pylint: disable=broad-except
            self._pointcloud_errors += 1
            self.store.add_event(
                "pointcloud_error", trainer.global_step, trainer.current_epoch, {"message": repr(error)}
            )
            return
        if frame is not None:
            self.store.add_pointcloud(tag=tag, step=trainer.global_step, epoch=trainer.current_epoch, source=source,
                                      **frame)  # fmt: skip
        self._log_image(trainer, batch, i, detections, source)

    def _log_image(self, trainer, batch, i, detections, source):
        """The bird's-eye view of the same frame (Images tab), tagged like the images the model logs to TensorBoard"""
        if self._image_errors >= 3:
            return
        try:
            png = bev_image(batch, i, detections)
        except Exception as error:  # pylint: disable=broad-except
            self._image_errors += 1
            self.store.add_event("image_error", trainer.global_step, trainer.current_epoch, {"message": repr(error)})
            return
        if png is not None:
            prefix = "Train Sample" if source == "train" else "Sample"
            token = batch["metadata"][i].get("sample_token")
            self.store.add_image(f"{prefix}: {token}", trainer.global_step, png)


def _finite_int(value) -> int | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return int(value) if value == value and abs(value) != float("inf") else None


# --- point-frustums specific frame extraction ----------------------------------------------------------------------
def class_names(pl_module) -> list[str]:
    try:
        return [label.name for label in pl_module.annotations.classes.labels]
    except Exception:  # pylint: disable=broad-except
        return []


def denormalized_points(batch: dict, i: int) -> torch.Tensor:
    """The lidar points of sample i on the CPU, de-normalized (the sensor frame)"""
    points = batch["lidar"]["LIDAR_TOP"][i].detach().float().cpu().clone()
    normalization = batch["metadata"][i].get("augmentations", {}).get("Normalize", {}).get("lidar")
    if normalization is not None:
        channels = list(normalization["channels"])
        mean = torch.as_tensor(normalization["mean"]).to("cpu", points.dtype)
        std = torch.as_tensor(normalization["std"]).to("cpu", points.dtype)  # metadata tensors follow the batch device
        points[:, channels] = points[:, channels] * std + mean
    return points


def frame_from_batch(pl_module, batch: dict, i: int, detections: list | None, max_points: int,
                     max_detections: int = 300, min_score: float = 0.05) -> dict | None:  # fmt: skip
    """
    Extract a frame (sample i of a point-frustums batch): the de-normalized points (sensor frame), the targets and the
    detections (as boxes with corners). Returns the keyword arguments of MetricsStore.add_pointcloud without tag/step.
    """
    from point_frustums.geometry.utils import get_corners_3d  # pylint: disable=import-outside-toplevel

    lidar = batch.get("lidar")
    if not lidar or "LIDAR_TOP" not in lidar:
        return None
    points = denormalized_points(batch, i)
    metadata = batch["metadata"][i]
    blob, n_points = encode_points(points[:, :3].numpy(), points[:, 3].numpy() if points.shape[1] > 3 else None,
                                   max_points)  # fmt: skip

    boxes = {"gt": [], "det": []}
    targets = batch.get("targets")
    if targets is not None and targets[i] is not None and targets[i]["center"].numel():
        t = {k: v.detach().float().cpu() for k, v in targets[i].items() if isinstance(v, torch.Tensor)}
        boxes["gt"] = encode_boxes(get_corners_3d(t["center"], t["wlh"], t["orientation"]).numpy(),
                                   t["class"].long().tolist(), velocities=_velocities(t))  # fmt: skip
    d = top_detections(detections, i, max_detections, min_score)
    if d is not None and d["center"].numel():
        boxes["det"] = encode_boxes(
            get_corners_3d(d["center"], d["wlh"], d["orientation"]).numpy(),
            d["class"].long().tolist(),
            d["score"].tolist(),
            velocities=_velocities(d),
        )
    meta = {"classes": class_names(pl_module), "corner_order": "pytorch3d", "quant": 100,
            "n_points_raw": int(points.shape[0]), "sample_token": metadata.get("sample_token"),
            "scene": metadata.get("scene_name")}  # fmt: skip
    return {"sample": metadata.get("sample_token"), "n_points": n_points, "meta": meta, "points": blob,
            "boxes": boxes}  # fmt: skip


def _velocities(boxes: dict):
    velocity = boxes.get("velocity")
    return None if velocity is None else velocity.numpy()


def top_detections(detections: list | None, i: int, max_detections: int = 300, min_score: float = 0.05) -> dict | None:
    """The detections of sample i on the CPU, the max_detections highest scores of at least min_score"""
    if detections is None or detections[i] is None:
        return None
    d = {k: v.detach().float().cpu() for k, v in detections[i].items() if isinstance(v, torch.Tensor)}
    if not d.get("score", torch.empty(0)).numel():
        return d
    order = torch.argsort(d["score"], descending=True)
    order = order[d["score"][order] >= min_score][:max_detections]
    return {k: v[order] if v.shape[:1] == d["score"].shape else v for k, v in d.items()}


def bev_image(batch: dict, i: int, detections: list | None, max_detections: int = 300,
              min_score: float = 0.05) -> bytes | None:  # fmt: skip
    """
    The bird's-eye view of sample i as a PNG, drawn by the model's own plot_pointcloud_bev (the points, the targets and
    the detections with their velocity arrows), None if the frame or the plot is not available.
    """
    lidar, targets = batch.get("lidar"), batch.get("targets")
    if not lidar or "LIDAR_TOP" not in lidar or targets is None or targets[i] is None:
        return None
    # pylint: disable=import-outside-toplevel
    import io

    from matplotlib import pyplot
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from point_frustums.utils.plotting import plot_pointcloud_bev

    points = denormalized_points(batch, i)
    t = {k: v.detach().float().cpu() for k, v in targets[i].items() if isinstance(v, torch.Tensor)}
    d = top_detections(detections, i, max_detections, min_score)
    fig = plot_pointcloud_bev(points=points, targets=t, detections=d)
    try:
        buffer = io.BytesIO()
        FigureCanvasAgg(fig).print_png(buffer)  # independent of the pyplot backend of the process
        return buffer.getvalue()
    finally:
        pyplot.close(fig)


def parse_indices(value: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None or value.strip() == "":
        return default
    return tuple(int(v) for v in value.replace(" ", "").split(",") if v != "")
