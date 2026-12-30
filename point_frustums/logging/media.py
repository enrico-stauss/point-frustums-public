"""
Logger-neutral payloads: what the models and the logging callbacks produce, independent of the logger that writes it.
Scalars are not among them, they go through `LightningModule.log` to every logger.
"""

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass
class Frustums:
    """
    What the encoder bins of a frame (frustums.py), all on the CPU
    :param stats: [5, H, W] the statistics of the points per frustum (frustums.STATS), 0 where there is none
    :param count: [H, W] the number of points per frustum
    :param grid: {"azimuth_deg": [from, to], "polar_deg": [from, to], "splits": [W, H]}
    :param min_range: the range from which on points count (m)
    :param cells: [M, 4] the featuremap cell that predicted each detection of the frame: azimuth and polar angle of its
        center, width and height (deg); None without detections
    """

    stats: torch.Tensor
    count: torch.Tensor
    grid: dict[str, list]
    min_range: float
    cells: torch.Tensor | None = None


@dataclass
class Frame:
    """
    One sample of a batch as it is logged: the de-normalized points and the boxes on the CPU.
    :param points: [N, C] (x, y, z, intensity, ...) in the frame of the annotations
    :param targets: the target boxes (class, center, wlh, orientation, velocity, ...) or None
    :param detections: the detections with their scores, at most the top-k, or None
    :param class_names: the class name of each class index
    :param source: "train" or "val"
    :param index: the index of the sample in the validation split (None for training frames)
    :param epoch: the training epoch the frame was logged in
    :param lower_z_threshold: points below this height are the ground (hidden by the 3D viewers)
    :param n_points_raw: the number of points before the subsampling to max_points
    :param channels: the names of the point columns after x, y, z that are logged (in this order, values in 0..255)
    :param region: the annotated region (None: everything), e.g. {"kind": "azimuth_range", "min_deg", "max_deg"}
    :param dataset: the id of the dataset the sample is from
    :param front_deg: the azimuth of the car's front (None: unknown, e.g. of a rotated training sample)
    :param frustums: what the encoder bins of all points; None for a model without frustums
    """

    points: torch.Tensor
    targets: dict[str, torch.Tensor] | None
    detections: dict[str, torch.Tensor] | None
    class_names: list[str]
    source: Literal["train", "val"]
    sample: str | None = None
    scene: str | None = None
    index: int | None = None
    epoch: int | None = None
    lower_z_threshold: float = 0.0
    n_points_raw: int = 0
    channels: tuple[str, ...] = ("intensity",)
    region: dict | None = None
    dataset: str | None = None
    front_deg: float | None = None
    frustums: Frustums | None = None

    kind = "frame"

    @property
    def tag(self) -> str:
        return f"{'Train' if self.source == 'train' else 'Val'} Sample: {self.sample}"


@dataclass
class Layout:
    """
    Groups of scalar tags that belong in one chart: {category: {chart: [tag, ...]}}, e.g.
    {"Losses": {"Loss/sum": ["Loss/sum/train", "Loss/sum/val"]}}
    """

    groups: dict[str, dict[str, list[str]]]

    kind = "layout"


@dataclass
class Watch:
    """The model whose gradients and parameters the logger tracks"""

    module: torch.nn.Module
    log_freq: int = 100

    kind = "watch"


@dataclass
class TargetAssignment3D:
    """The target boxes and the boxes of the feature vectors assigned to them (corners [M, 8, 3])"""

    target_corners: torch.Tensor
    assigned_corners: torch.Tensor
    target_index: torch.Tensor

    kind = "target_assignment"
