"""
The callbacks that log everything that is not a scalar: point cloud frames, the chart layout and the model watching.
They build logger-neutral payloads (media.py) and hand them to the writer of each configured logger (writers.py), so a
logger is added or removed in the config only. They run on rank 0 only.
"""

from collections.abc import Sequence

from loguru import logger
from pytorch_lightning import Callback, LightningModule, Trainer

from .frames import build_frame, dataset_id
from .media import Layout, Watch
from .writers import log_media, writer_for


class LogFrames(Callback):
    """
    Log point cloud frames (the points, the targets and the detections) of training and validation samples. The model
    provides the inputs of a sample with `frame_inputs(batch, i, outputs) -> (points, targets, detections)`; one with
    frustums also has `frame_frustums(points, detections) -> Frustums` for the frustum view.

    :param train_every_n_steps: log the first sample of a training batch every n global steps (0: never)
    :param val_samples: the indices of the validation samples logged at every validation
    :param max_points: the points per frame, subsampled uniformly beyond (None: all)
    :param max_detections: the detections per frame, those with the highest scores
    :param min_score: the minimum score of a logged detection
    """

    MAX_ERRORS = 3

    def __init__(
        self,
        train_every_n_steps: int = 0,
        val_samples: Sequence[int] = (0,),
        max_points: int | None = 60000,
        max_detections: int = 300,
        min_score: float = 0.05,
    ):
        self.train_every_n_steps = train_every_n_steps
        self.val_samples = set(val_samples)
        self.max_points = max_points
        self.max_detections = max_detections
        self.min_score = min_score
        self._last_train_step = -1
        self._val_batch_size: int | None = None
        self._errors = 0

    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int):
        step = trainer.global_step
        # With gradient accumulation, several batches share a global step: log only the first of them
        if not self.train_every_n_steps or step % self.train_every_n_steps or step == self._last_train_step:
            return
        self._last_train_step = step
        self._log(trainer, pl_module, batch, 0, outputs, source="train")

    def on_validation_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int,
                                dataloader_idx: int = 0):  # fmt: skip
        if trainer.sanity_checking or not self.val_samples:
            return
        size = len(batch["metadata"])
        if self._val_batch_size is None:
            # The first batch is a full one: the index of a sample is batch_idx * batch size + its position
            self._val_batch_size = size
        for i in range(size):
            index = batch_idx * self._val_batch_size + i
            if index in self.val_samples:
                self._log(trainer, pl_module, batch, i, outputs, source="val", index=index)

    def _log(self, trainer: Trainer, pl_module: LightningModule, batch, i: int, outputs, source: str, index=None):
        if not trainer.is_global_zero or self._errors >= self.MAX_ERRORS or not hasattr(pl_module, "frame_inputs"):
            return
        # Skip the extraction (and the detections of a training batch) if no logger takes frames
        if not any(writer_for(lg) is not None for lg in trainer.loggers):
            return
        try:
            points, targets, detections = pl_module.frame_inputs(batch, i, outputs)
            annotations = getattr(pl_module, "annotations", None)
            frame = build_frame(
                points,
                targets,
                detections,
                batch["metadata"][i],
                source=source,
                class_names=[label.name for label in annotations.classes.labels] if annotations is not None else [],
                coos=getattr(annotations, "coos", None),
                index=index,
                epoch=trainer.current_epoch,
                max_points=self.max_points,
                max_detections=self.max_detections,
                min_score=self.min_score,
                dataset=dataset_id(trainer.datamodule),
                frustums=getattr(pl_module, "frame_frustums", None),
            )
            log_media(trainer.loggers, frame, trainer.global_step)
        except Exception as error:  # pylint: disable=broad-except
            # A frame is not worth a failed training
            self._errors += 1
            logger.warning(f"Logging the {source} frame failed ({self._errors}/{self.MAX_ERRORS}): {error!r}")


class LogLayout(Callback):
    """
    Log the grouping of the scalars into charts once at the start of the fit (TensorBoard's custom scalars): the train
    and validation loss of each `pl_module.loss_ids()` and the metric groups of `pl_module.nds_train.metric_groups()`.
    """

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        if not trainer.is_global_zero:
            return
        groups = {}
        if hasattr(pl_module, "loss_ids"):
            groups["Losses"] = {f"Loss/{k}": [f"Loss/{k}/train", f"Loss/{k}/val"] for k in pl_module.loss_ids()}
        nds = getattr(pl_module, "nds_train", None)
        if hasattr(nds, "metric_groups"):
            groups.update(nds.metric_groups())
        if groups:
            log_media(trainer.loggers, Layout(groups))


class WatchModel(Callback):
    """Let the loggers that can (wandb) track the gradients and parameters of `pl_module.model`; no-op for others"""

    def __init__(self, log_freq: int = 100):
        self.log_freq = log_freq

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        if trainer.is_global_zero:
            log_media(trainer.loggers, Watch(getattr(pl_module, "model", pl_module), self.log_freq))
