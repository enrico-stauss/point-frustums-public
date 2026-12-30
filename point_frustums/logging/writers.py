"""
One writer per logger type: it turns the logger-neutral payloads (media.py) into the calls of its logger. The writer of
a logger is looked up by the logger's class name (its own or a base class's), so neither TensorBoard, nor wandb, nor
expmgr is imported before a logger of that type exists. Loggers without a writer are skipped silently.

Extend from outside with `WRITERS["MyLogger"] = MyWriter`.
"""

import os
from collections.abc import Iterable

import numpy as np
from matplotlib import pyplot
from pytorch_lightning.utilities import rank_zero_only

from point_frustums.utils.plotting import COLORS, create_boxes_log, plot_pointcloud_bev

from .frustums import log_frustums
from .media import Frame, Layout, TargetAssignment3D, Watch


class Writer:
    """The base writer: every payload it has no `write_<kind>` method for is skipped"""

    def __init__(self, logger):
        self.logger = logger

    def write(self, payload, step: int = 0) -> bool:
        method = getattr(self, f"write_{payload.kind}", None)
        if method is None:
            return False
        method(payload, step)
        return True


class TensorBoardWriter(Writer):
    def write_frame(self, frame: Frame, step: int):
        if frame.targets is None:
            return
        fig = plot_pointcloud_bev(points=frame.points, targets=frame.targets, detections=frame.detections)
        # add_figure closes the figure
        self.logger.experiment.add_figure(frame.tag, fig, step)

    def write_layout(self, layout: Layout, step: int):
        groups = {category: {chart: ["Multiline", tags] for chart, tags in charts.items()}
                  for category, charts in layout.groups.items()}  # fmt: skip
        self.logger.experiment.add_custom_scalars(groups)


class WandbWriter(Writer):
    """Kept for a later return of wandb; wandb is imported only when a WandbLogger is configured"""

    def write_frame(self, frame: Frame, step: int):
        import wandb  # pylint: disable=import-outside-toplevel
        from matplotlib import colormaps  # pylint: disable=import-outside-toplevel

        boxes, velocities = [], []
        for box_set, color in ((frame.targets, COLORS["MintGreen"]), (frame.detections, COLORS["Red"])):
            if box_set is not None:
                b, v = create_boxes_log(box_set, color.tolist())
                boxes.extend(b)
                velocities.extend(v)
        for box in boxes:
            label = box["label"]
            box["label"] = frame.class_names[label] if label < len(frame.class_names) else str(label)
        points = frame.points[frame.points[:, 2] >= frame.lower_z_threshold]
        intensity_rgb = colormaps["plasma"](points[:, 3].numpy() / 255)[:, :3] * 255
        points = np.concatenate((points[:, :3].numpy(), intensity_rgb), axis=1)
        pointcloud = wandb.Object3D.from_point_cloud(
            point_cloud_type="lidar/beta", points=points, boxes=np.array(boxes), vectors=np.array(velocities)
        )
        self.logger.experiment.log({frame.tag: pointcloud, "trainer/global_step": step}, commit=False)

    def write_watch(self, watch: Watch, step: int):
        self.logger.experiment.watch(watch.module, log_freq=watch.log_freq, log="all")
        self.logger.experiment.log_code(
            ".", include_fn=lambda p: os.path.relpath(p).split("/")[0] in ("configs", "point_frustums")
        )

    def write_target_assignment(self, assignment: TargetAssignment3D, step: int):
        import wandb  # pylint: disable=import-outside-toplevel

        boxes = [{"corners": corners, "label": i, "color": COLORS["MintGreen"].tolist()}
                 for i, corners in enumerate(assignment.target_corners.cpu().tolist())]  # fmt: skip
        target_index = assignment.target_index.cpu().tolist()
        boxes += [{"corners": corners, "label": str(target_index[i]), "color": COLORS["Red"].tolist()}
                  for i, corners in enumerate(assignment.assigned_corners.cpu().tolist())]  # fmt: skip
        pointcloud = wandb.Object3D(
            {"type": "lidar/beta", "points": np.array([[0.0, 0.0, 0.0]]), "boxes": np.array(boxes)}
        )
        self.logger.experiment.log({"Pointcloud": pointcloud}, commit=True)


def _box_arrays(boxes: dict | None, scores: bool) -> dict | None:
    """The boxes as plain arrays: corners [M, 8, 3] in m (pytorch3d order), classes, scores and velocities [M, 2]"""
    # pylint: disable=import-outside-toplevel
    from point_frustums.geometry.utils import get_corners_3d

    if boxes is None or not boxes["center"].numel():
        return None
    arrays = {
        "corners": get_corners_3d(boxes["center"], boxes["wlh"], boxes["orientation"]).numpy(),
        "classes": boxes["class"].long().tolist(),
    }
    if scores and "score" in boxes:
        arrays["scores"] = boxes["score"].tolist()
    if "velocity" in boxes:
        arrays["velocities"] = boxes["velocity"][:, :2].numpy()
    return arrays


def box_groups(frame: Frame) -> dict[str, dict]:
    """The boxes of a frame as arrays, the groups "gt" and "det" (each only if it has boxes): {"corners", "classes",
    ("scores",) "velocities"}"""
    groups = {"gt": _box_arrays(frame.targets, scores=False), "det": _box_arrays(frame.detections, scores=True)}
    return {group: arrays for group, arrays in groups.items() if arrays is not None}


class ExpmgrWriter(Writer):
    """
    For expmgr's ExpmgrLogger (log_pointcloud, log_image): the frame as a point cloud for the 3D viewer, its bird's-eye
    view as an image, and what the model's frustums hold as an artifact for the project's own view (frustums.py).
    """

    def write_frame(self, frame: Frame, step: int):
        key = "train" if frame.source == "train" else f"val/{frame.index}"
        boxes = box_groups(frame)
        self.logger.log_pointcloud(
            key,
            step,
            frame.points.numpy(),
            boxes,
            source=frame.source,
            sample=frame.sample,
            epoch=frame.epoch,
            meta={
                "classes": frame.class_names,
                "scene": frame.scene,
                "n_points_raw": frame.n_points_raw,
                "region": frame.region,
                "dataset": frame.dataset,
            },
            channels=list(frame.channels),
        )
        if frame.targets is not None and hasattr(self.logger, "log_image"):
            fig = plot_pointcloud_bev(points=frame.points, targets=frame.targets, detections=frame.detections)
            try:
                self.logger.log_image(frame.tag, fig, step)
            finally:
                pyplot.close(fig)
        log_frustums(getattr(self.logger, "experiment", None), step, key, frame, boxes)


WRITERS: dict[str, type[Writer]] = {
    "TensorBoardLogger": TensorBoardWriter,
    "WandbLogger": WandbWriter,
    "ExpmgrLogger": ExpmgrWriter,
}


def writer_for(logger) -> Writer | None:
    """The writer registered for the logger's class or one of its base classes; else an ExpmgrWriter for any logger
    with expmgr's media API (log_pointcloud), else None"""
    for cls in type(logger).__mro__:
        if cls.__name__ in WRITERS:
            return WRITERS[cls.__name__](logger)
    # Looked up on the class: a DummyLogger (fast_dev_run) answers every attribute with a no-op
    if callable(getattr(type(logger), "log_pointcloud", None)):
        return ExpmgrWriter(logger)
    return None


@rank_zero_only
def log_media(loggers: Iterable, payload, step: int = 0) -> int:
    """Hand the payload to the writer of every logger; returns the number of loggers that wrote it"""
    written = 0
    for logger in loggers:
        writer = writer_for(logger)
        if writer is not None and writer.write(payload, step):
            written += 1
    return written
