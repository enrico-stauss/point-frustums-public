from typing import Optional

import numpy as np
import torch
from matplotlib import figure, pyplot
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon, Arrow

from point_frustums.geometry.utils import get_corners_3d
from point_frustums.utils.custom_types import Boxes, Targets

COLORS = {
    "Blue": np.array([65, 47, 215]),
    "DarkBlue": np.array([22, 1, 43]),
    "Yellow": np.array([254, 239, 58]),
    "Red": np.array([231, 52, 50]),
    "Green": np.array([40, 238, 133]),
    "LightBlue": np.array([153, 204, 255]),
    "MintGreen": np.array([179, 255, 204]),
}


def get_bev_bbox(center: torch.Tensor, wlh: torch.Tensor, orientation: torch.Tensor) -> PatchCollection:
    device = center.device
    boxes_corners = (
        wlh[:, [1, 0]][:, None, :]
        .repeat(1, 4, 1)
        .mul(torch.tensor([[1, -1], [1, 1], [-1, 1], [-1, -1]], device=device, dtype=torch.float32)[None, ...])
        .mul(0.5)
    )

    assert orientation.ndim == 3 and orientation.size(1) == 3 and orientation.size(2) == 3
    rotation_matrices = orientation[:, :2, :2]

    # [N, 2, 2] x [N, 4, 2]
    boxes_corners = torch.einsum("ijk,ilk->ilj", rotation_matrices, boxes_corners)
    boxes_corners += center[:, None, [0, 1]]
    boxes_corners = boxes_corners.cpu()

    boxes_polygons = []
    for j in range(boxes_corners.size(0)):
        box_corners = boxes_corners[j, ...]
        boxes_polygons.append(Polygon(box_corners))

    return PatchCollection(boxes_polygons, alpha=0.6, linewidth=0.1)


def get_bev_velocity_arrows(velocity: torch.Tensor, center: torch.Tensor) -> PatchCollection:
    velocity, center = velocity.cpu(), center.cpu()
    velocities_arrows = []
    for i in range(velocity.size(0)):
        x, y = center[i, ..., [0, 1]].tolist()
        v_x, v_y = velocity[i, ..., [0, 1]].tolist()
        velocities_arrows.append(Arrow(x, y, v_x, v_y))

    return PatchCollection(velocities_arrows, alpha=1, linewidth=0.1)


def _white_grid(ax, x_label, y_label):
    ax.spines["bottom"].set_color("white")
    ax.spines["top"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.spines["right"].set_color("white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.grid(alpha=0.1)
    ax.title.set_color("white")
    ax.tick_params(axis="x", colors="white")
    ax.tick_params(axis="y", colors="white")
    ax.set_xlabel(x_label, c="white")
    ax.set_ylabel(y_label, c="white")
    return ax


def plot_pointcloud_bev(
    points: torch.Tensor,
    targets: Targets,
    ego_velocity: Optional[torch.Tensor] = None,
    detections: Optional[dict[str, torch.Tensor]] = None,
    figure_size: tuple[float, float] = (5.0, 5.0),
    plotting_range: int = 50,
    white_grid: bool = False,
) -> figure:
    fig, ax = pyplot.subplots(figsize=figure_size)

    bboxes_tg = get_bev_bbox(targets["center"], targets["wlh"], targets["orientation"])
    velocities_tg = get_bev_velocity_arrows(targets["velocity"], targets["center"])
    bboxes_tg.set(color=COLORS["Green"] / 255, alpha=0.8, edgecolor=COLORS["MintGreen"] / 255, linewidth=0.4)
    velocities_tg.set(color=COLORS["MintGreen"] / 255, alpha=1, linewidth=0.01)
    ax.add_collection(bboxes_tg)
    ax.add_collection(velocities_tg)

    mean_x, mean_y = points.mean(dim=0)[[0, 1]].tolist()
    ax.scatter(points[:, 0], points[:, 1], s=0.1, alpha=0.6, color=COLORS["Yellow"] / 255, marker=".", lw=0)

    if ego_velocity is not None:
        v_x, v_y = ego_velocity[[0, 1]].tolist()
        ego_velocity_arrow = PatchCollection([Arrow(mean_x, mean_y, v_x, v_y)], alpha=1, linewidth=0.1)
        ego_velocity_arrow.set(color=COLORS["Blue"] / 255, alpha=0.8, linewidth=0.05)

    if detections is not None:
        bboxes_gt = get_bev_bbox(detections["center"], detections["wlh"], detections["orientation"])
        velocities_gt = get_bev_velocity_arrows(detections["velocity"], detections["center"])
        bboxes_gt.set(color=COLORS["Red"] / 255, alpha=0.4, edgecolor=COLORS["Red"] / 255, linewidth=0.2)
        velocities_gt.set(color=COLORS["Red"] / 255, alpha=0.6, linewidth=0.01)
        ax.add_collection(bboxes_gt)
        ax.add_collection(velocities_gt)

    ax.set_xlim((mean_x - plotting_range, mean_x + plotting_range))
    ax.set_ylim((mean_y - plotting_range, mean_y + plotting_range))

    x_label, y_label = "x [m]", "y [m]"
    if white_grid:
        _white_grid(ax, x_label=x_label, y_label=y_label)
    else:
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

    return fig


def create_boxes_log(boxes: Boxes, color: tuple[int, int, int]) -> tuple[list[dict], list[dict]]:
    n_boxes = boxes["class"].numel()
    if n_boxes == 0:
        return [], []

    corners = get_corners_3d(boxes["center"], boxes["wlh"], boxes["orientation"]).tolist()
    labels = boxes["class"].tolist()
    centers = boxes["center"].tolist()

    scores = None
    if "scores" in boxes:
        scores = boxes["score"].tolist()

    velocities = torch.nan_to_num(boxes["velocity"])
    if velocities.size(1) == 2:
        velocities = torch.nn.functional.pad(velocities, (0, 1, 0, 0))
    vel_end = (boxes["center"] + velocities).tolist()

    box_list = []
    velocity_list = []

    for i in range(n_boxes):
        box = {"corners": corners[i], "label": labels[i], "color": color}
        if scores is not None:
            box["score"] = scores[i]
        box_list.append(box)
        velocity_list.append({"start": centers[i], "end": vel_end[i]})
    return box_list, velocity_list
