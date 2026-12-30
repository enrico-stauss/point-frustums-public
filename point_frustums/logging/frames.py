"""
Build a Frame from one sample of a batch: the points are de-normalized once here (with the Normalize augmentation's
parameters from the sample's metadata), all loggers then share the same frame.
"""

import json
import os
from collections.abc import Callable, Mapping, Sequence

import torch

from .media import Frame, Frustums


def denormalized_points(points: torch.Tensor, metadata: Mapping) -> torch.Tensor:
    """The points of a sample on the CPU, in float32 and de-normalized (in the frame of the annotations)"""
    points = points.detach().float().cpu().clone()
    normalization = metadata.get("augmentations", {}).get("Normalize", {}).get("lidar")
    if normalization is not None:
        channels = list(normalization["channels"])
        # The metadata tensors follow the batch to its device
        mean = torch.as_tensor(normalization["mean"]).to("cpu", points.dtype)
        std = torch.as_tensor(normalization["std"]).to("cpu", points.dtype)
        points[:, channels] = points[:, channels] * std + mean
    return points


def dataset_id(datamodule) -> str | None:
    """
    The id of the data a frame is from: the id in the stream's expmgr descriptor (`<stream>/dataset.json`) if the
    stream is local and has one, else `<name>/<version>` of the dataset config; the ledger names its data the same way
    """
    stream = getattr(datamodule, "streaming_data_root", None)
    if stream and os.path.isdir(stream):
        try:
            with open(os.path.join(stream, "dataset.json"), encoding="utf-8") as fp:
                return json.load(fp)["id"]
        except (OSError, ValueError, KeyError):
            pass
    name = getattr(getattr(datamodule, "dataset", None), "name", None)
    return None if name is None else f"{name}/{getattr(datamodule.dataset, 'version', '')}".lower()


def lower_z_threshold(coos: str | None, metadata: Mapping) -> float:
    """Roughly the height of the ground: 0.1 m above the EGO frame's origin, which lies on the ground"""
    if coos == "EGO":
        return 0.1
    if coos == "LIDAR_TOP":
        return 0.1 - float(metadata["LIDAR_TOP"]["translation"][-1])
    return 0.0


def front_deg(coos: str | None, metadata: Mapping) -> float | None:
    """The azimuth of the car's front: +x in the EGO frame, +y in that of the lidar. None for another frame and for a
    sample that an augmentation turned or mirrored"""
    if {"RandomRotate", "RandomFlipHorizontal"} & set(metadata.get("augmentations", {})):
        return None
    return {"EGO": 0.0, "LIDAR_TOP": 90.0}.get(coos)


def boxes_to_cpu(boxes: Mapping | None) -> dict[str, torch.Tensor] | None:
    if boxes is None:
        return None
    return {k: v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu()
            for k, v in boxes.items() if isinstance(v, torch.Tensor)}  # fmt: skip


def top_detections(detections: Mapping | None, max_detections: int = 300, min_score: float = 0.05) -> dict | None:
    """The detections on the CPU with a score of at least min_score, at most the max_detections best ones"""
    d = boxes_to_cpu(detections)
    if d is None or "score" not in d or not d["score"].numel():
        return d
    order = torch.argsort(d["score"], descending=True)
    order = order[d["score"][order] >= min_score][:max_detections]
    return {k: v[order] if v.shape[:1] == d["score"].shape else v for k, v in d.items()}


def subsample(points: torch.Tensor, max_points: int | None, seed: int = 0) -> torch.Tensor:
    """At most max_points points, drawn uniformly with a fixed seed (the same points for the same sample)"""
    if max_points is None or len(points) <= max_points:
        return points
    g = torch.Generator().manual_seed(seed)
    keep = torch.randperm(len(points), generator=g)[:max_points].sort().values
    return points[keep]


def build_frame(
    points: torch.Tensor,
    targets: Mapping | None,
    detections: Mapping | None,
    metadata: Mapping,
    *,
    source: str,
    class_names: Sequence[str] = (),
    coos: str | None = None,
    index: int | None = None,
    epoch: int | None = None,
    max_points: int | None = None,
    max_detections: int = 300,
    min_score: float = 0.05,
    dataset: str | None = None,
    frustums: Callable[[torch.Tensor, dict | None], Frustums] | None = None,
) -> Frame:
    """
    :param points: the (normalized) points of the sample as the model received them
    :param metadata: the sample's metadata (sample token, scene, augmentations log, sensor calibration)
    :param coos: the frame of the annotations ("EGO", "LIDAR_TOP"), for the ground height
    :param dataset: the id of the dataset (`dataset_id`)
    :param frustums: the model's `frame_frustums`, if it has one; it gets all points and the detections of the frame
    """
    points = denormalized_points(points, metadata)
    detections = top_detections(detections, max_detections, min_score)
    return Frame(
        points=subsample(points, max_points),
        targets=boxes_to_cpu(targets),
        detections=detections,
        class_names=list(class_names),
        source=source,
        sample=metadata.get("sample_token"),
        scene=metadata.get("scene_name"),
        index=index,
        epoch=epoch,
        lower_z_threshold=lower_z_threshold(coos, metadata),
        n_points_raw=len(points),
        dataset=dataset,
        front_deg=front_deg(coos, metadata),
        frustums=None if frustums is None else frustums(points, detections),
    )
