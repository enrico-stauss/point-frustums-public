"""
What the encoder bins of a frame, per frustum, for the project's view of expmgr (.expmgr/views/frustums): the artifact
`point-frustums/frustums@v1`.

Its data is zlib compressed and holds, little-endian and without padding, for a grid of H polar rows (from the top) and
W azimuth columns:
- float16 [5, H, W]: the statistics STATS of the points in each frustum, 0 (never NaN) where there is none
- uint16 [H, W]: the number of points
- the rest: JSON {"gt": [box], "det": [box]} with the boxes of expmgr's `encode_boxes` ("c": class, "k": 24 corner
  coordinates in cm, "s": score of a detection); a detection has its pyramid level ("l") and the featuremap cell that
  predicted it as well ("cell": azimuth and polar angle of its center, width and height, in degrees)

The meta names the grid ({"azimuth_deg": [from, to], "polar_deg": [from, to], "splits": [W, H]}), the statistics, the
range from which on points count (`min_range`, m), the azimuth of the car's front (`front_deg`, null if unknown), the
classes, the sample and its scene.
"""

import json
import zlib
from typing import TYPE_CHECKING

import torch

from .media import Frame

if TYPE_CHECKING:
    from point_frustums.models.backbones.frustum_encoder import FrustumEncoder

MEDIA_TYPE = "point-frustums/frustums@v1"
STATS = ("intensity_mean", "intensity_std", "range_mean", "range_std", "range_min")
# Nearer points are mostly returns from the car itself. The encoder gets them, the view leaves them out
MIN_RANGE = 2.0


def frustum_statistics(
    points: torch.Tensor, encoder: "FrustumEncoder", min_range: float = MIN_RANGE
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    :param points: The de-normalized points of a frame with the input channels of the encoder [N, C]
    :param encoder: Its field of view and its binning are used
    :param min_range: Nearer points are left out (m)
    :return: The statistics STATS [5, H, W] (float16, 0 for a frustum without points) and the number of points [H, W]
    """
    d = encoder.discretize
    points = encoder.filter_fov(points)
    points = points[points[:, :3].norm(dim=-1) >= min_range]
    index = encoder.get_frustum_index(points)
    count = torch.bincount(index, minlength=d.n_splits)
    # In float64: a frustum near the sensor holds hundreds of points with nearly the same range
    values = torch.stack((points[:, encoder.channels_in.index("intensity")], points[:, :3].norm(dim=-1))).double()
    empty = values.new_zeros((2, d.n_splits))
    n = count.clamp(min=1)
    mean = empty.index_add(1, index, values) / n
    std = (empty.index_add(1, index, (values - mean[:, index]).square()) / n).sqrt()
    nearest = empty[1].scatter_reduce(0, index, values[1], reduce="amin", include_self=False)
    limit = torch.finfo(torch.float16).max
    stats = torch.stack((mean[0], std[0], mean[1], std[1], nearest)).nan_to_num(0.0).clamp(-limit, limit)
    return stats.half().view(-1, d.n_splits_pol, d.n_splits_azi), count.view(d.n_splits_pol, d.n_splits_azi)


def encode_frustums(frame: Frame, boxes: dict[str, dict]) -> tuple[dict, bytes]:
    """
    :param frame: A frame with `frustums`
    :param boxes: Its boxes as arrays (`writers.box_groups`)
    :return: The meta and the data of the artifact
    """
    # Only a run under expmgr gets here
    from expmgr.pointcloud import encode_boxes  # pylint: disable=import-outside-toplevel

    f = frame.frustums
    groups = {group: encode_boxes(b["corners"], b["classes"], b.get("scores")) for group, b in boxes.items()}
    if f.cells is not None:
        for box, level, cell in zip(groups.get("det", ()), frame.detections["level"].tolist(), f.cells.tolist()):
            box |= {"l": level, "cell": [round(angle, 4) for angle in cell]}
    meta = {
        "grid": f.grid,
        "stats": list(STATS),
        "min_range": f.min_range,
        "front_deg": frame.front_deg,
        "classes": frame.class_names,
        "sample": frame.sample,
        "scene": frame.scene,
    }
    count = f.count.clamp(max=65535).numpy().astype("<u2")
    data = f.stats.numpy().astype("<f2").tobytes() + count.tobytes()
    data += json.dumps({"gt": [], "det": [], **groups}, separators=(",", ":")).encode()
    return meta, zlib.compress(data)


def log_frustums(store, step: int, key: str, frame: Frame, boxes: dict[str, dict]) -> bool:
    """
    Into expmgr's store (MetricsStore; None for a logger without one), as an artifact.
    :return: False if the frame is of a model without frustums, or the store takes no artifacts (expmgr's package is
        from before them)
    """
    if frame.frustums is None or not hasattr(store, "add_artifact"):
        return False
    return store.add_artifact(MEDIA_TYPE, step, key, *encode_frustums(frame, boxes))
