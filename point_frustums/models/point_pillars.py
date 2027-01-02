"""
PointPillars (Lang et al., 2019, http://arxiv.org/abs/1812.05784) as a reference detector for the point frustums models.

- Pillar feature net: every point is decorated with its offsets to the arithmetic mean of the points of its pillar and to
  the pillar center, a linear layer with batch norm and ReLU follows, max pooling over the points of each pillar.
- The pillar features are scattered to the BEV pseudo image, a 2D backbone computes levels at increasing strides, each
  level is upsampled back to the resolution of the pseudo image and the levels are concatenated.
- SSD head (1x1 convolutions): per BEV cell one anchor per class and rotation (0, pi/2) with the mean size of the class,
  classification (sigmoid focal loss), box residuals (smooth L1, the angle as sine of the difference), a direction
  classifier, the velocity (relative to the ego velocity) and the attribute.
- Anchors are matched by the IoU of the axis-aligned BEV rectangles (the targets rotated to the nearest axis) with class
  specific thresholds; each target gets its best anchor in addition.

The data pipeline, the NMS, the NDS metric and the logging are the same as for PointFrustums.
"""

from math import isfinite, pi
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from point_frustums.config_dataclasses.point_frustums import Logging, Predictions
from point_frustums.geometry.rotation_matrix import rotation_matrix_to_yaw, rz_from_yaw
from point_frustums.geometry.utils import get_corners_3d
from point_frustums.metrics.detection.featuremap_level_assignments import FeaturemapLevelAssignments
from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES, NuScenesDetectionScore
from point_frustums.ops.nms import nms_3d
from point_frustums.utils.custom_types import Targets

from .base_runtime import Detection3DRuntime
from .point_frustums import PointFrustums
from .training.ema import EMAMixin

# Per class (in the order of the annotations) the mean size (w, l, h) and the mean height of the center (LIDAR_TOP),
#   evaluated on 300 random training frames
NUSCENES_ANCHOR_SIZES = [
    [0.645, 0.703, 1.754],  # pedestrian
    [1.989, 4.666, 1.754],  # car
    [3.053, 11.248, 3.411],  # bus
    [0.626, 1.714, 1.322],  # bicycle
    [2.530, 6.850, 2.848],  # truck
    [3.000, 13.490, 4.139],  # trailer
    [2.945, 6.731, 3.135],  # construction_vehicle
    [0.381, 0.389, 1.017],  # traffic_cone
    [2.462, 0.525, 1.024],  # barrier
    [0.727, 2.032, 1.435],  # motorcycle
]
NUSCENES_ANCHOR_Z = [-0.744, -0.905, -0.167, -0.974, -0.223, 0.550, 0.033, -1.182, -1.141, -0.544]
# Per class (positive, negative) IoU thresholds, as in the mmdetection3d PointPillars config for nuScenes
NUSCENES_IOU_THRESHOLDS = [
    [0.6, 0.4],  # pedestrian
    [0.6, 0.45],  # car
    [0.55, 0.4],  # bus
    [0.5, 0.35],  # bicycle
    [0.55, 0.4],  # truck
    [0.5, 0.35],  # trailer
    [0.5, 0.35],  # construction_vehicle
    [0.6, 0.4],  # traffic_cone
    [0.55, 0.4],  # barrier
    [0.5, 0.35],  # motorcycle
]


def limit_period(x: torch.Tensor, offset: float = 0.0, period: float = pi) -> torch.Tensor:
    """Map x to [offset, offset + period)"""
    return x - torch.floor((x - offset) / period) * period


class PillarFeatureNet(nn.Module):
    def __init__(self, n_cells: int, extent: float, n_channels: int = 64):
        """
        :param n_cells: The number of pillars along x and y
        :param extent: The grid covers [-extent, extent) along x and y (meters)
        :param n_channels: The number of channels of the pillar features
        """
        super().__init__()
        self.n_cells = n_cells
        self.extent = extent
        self.cell = 2 * extent / n_cells
        # x, y, z, intensity, timestamp, the offsets to the pillar mean (x, y, z) and to the pillar center (x, y)
        self.linear = nn.Linear(10, n_channels, bias=False)
        self.norm = nn.BatchNorm1d(n_channels)
        self.n_channels = n_channels

    def forward(self, points: list[torch.Tensor]) -> torch.Tensor:
        """
        :param points: Per sample [N, C] with the channels x, y, z, intensity, timestamp, ... (z, intensity and timestamp
            are normalized by the data pipeline)
        :return: The pseudo image [B, C, n_cells (y), n_cells (x)]
        """
        n = self.n_cells
        xyz, index = [], []
        for i, p in enumerate(points):
            ix = torch.floor((p[:, 0] + self.extent) / self.cell).long()
            iy = torch.floor((p[:, 1] + self.extent) / self.cell).long()
            keep = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            xyz.append(p[keep, :5])
            index.append(i * n * n + iy[keep] * n + ix[keep])
        p = torch.cat(xyz, dim=0)
        index = torch.cat(index, dim=0)
        n_pillars = len(points) * n * n

        count = torch.zeros(n_pillars, device=p.device, dtype=p.dtype).index_add_(0, index, torch.ones_like(p[:, 0]))
        mean = torch.zeros(n_pillars, 3, device=p.device, dtype=p.dtype).index_add_(0, index, p[:, :3])
        mean = mean / count.clamp(min=1)[:, None]
        cell = index % (n * n)
        center_x = (cell % n).to(p.dtype) * self.cell + self.cell / 2 - self.extent
        center_y = torch.div(cell, n, rounding_mode="floor").to(p.dtype) * self.cell + self.cell / 2 - self.extent
        features = torch.cat(
            (
                p[:, :2] / self.extent,
                p[:, 2:5],
                (p[:, :2] - mean[index, :2]) / self.cell,
                p[:, [2]] - mean[index, 2:3],
                ((p[:, 0] - center_x) / self.cell)[:, None],
                ((p[:, 1] - center_y) / self.cell)[:, None],
            ),
            dim=1,
        )
        features = F.relu(self.norm(self.linear(features)))
        # Max over the points of each pillar; empty pillars stay 0 (the features are >= 0 after the ReLU)
        pillars = torch.zeros(n_pillars, self.n_channels, device=p.device, dtype=features.dtype)
        pillars = pillars.scatter_reduce(
            0, index[:, None].expand(-1, self.n_channels), features, reduce="amax", include_self=True
        )
        return pillars.view(len(points), n, n, self.n_channels).permute(0, 3, 1, 2).contiguous()


def conv_bn_relu(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)
    )


class PillarsBackbone(nn.Module):
    def __init__(self, n_channels_in: int, channels: list[int], n_convs: list[int], strides: list[int], n_up: int):
        """
        :param channels: The number of channels of each level
        :param n_convs: The number of 3x3 convolutions of each level (the first one with the stride of the level)
        :param strides: The stride of each level w.r.t. the previous level
        :param n_up: The number of channels of each level after upsampling to the resolution of the pseudo image
        """
        super().__init__()
        self.levels = nn.ModuleList()
        self.up = nn.ModuleList()
        c_in, total = n_channels_in, 1
        for c, k, s in zip(channels, n_convs, strides, strict=True):
            total *= s
            self.levels.append(nn.Sequential(conv_bn_relu(c_in, c, s), *[conv_bn_relu(c, c) for _ in range(k - 1)]))
            if total == 1:
                up = nn.Conv2d(c, n_up, 1, bias=False)
            else:
                up = nn.ConvTranspose2d(c, n_up, total, stride=total, bias=False)
            self.up.append(nn.Sequential(up, nn.BatchNorm2d(n_up), nn.ReLU(inplace=True)))
            c_in = c
        self.n_channels_out = n_up * len(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for level, up in zip(self.levels, self.up):
            x = level(x)
            out.append(up(x))
        return torch.cat(out, dim=1)


class AnchorHead(nn.Module):
    N_BOX = 7  # dx, dy, dz, dw, dl, dh, dyaw

    def __init__(self, n_channels_in: int, n_anchors: int, n_attributes: int, prior: float = 0.01):
        super().__init__()
        self.n_anchors = n_anchors
        self.outputs = {
            "class": 1,
            "box": self.N_BOX,
            "direction": 2,
            "velocity": 2,
            "attribute": n_attributes,
        }
        self.convs = nn.ModuleDict({k: nn.Conv2d(n_channels_in, n_anchors * c, 1) for k, c in self.outputs.items()})
        nn.init.constant_(self.convs["class"].bias, -torch.log(torch.tensor((1 - prior) / prior)).item())

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """:return: Per output [B, H * W * n_anchors, C] in the order (y, x, anchor)"""
        b, _, h, w = x.shape
        out = {}
        for key, conv in self.convs.items():
            y = conv(x).view(b, self.n_anchors, self.outputs[key], h, w)
            out[key] = y.permute(0, 3, 4, 1, 2).reshape(b, h * w * self.n_anchors, self.outputs[key])
        out["class"] = out["class"][..., 0]
        return out

    @torch.no_grad()
    def dominant_level(self, x: torch.Tensor, n_levels: int) -> torch.Tensor:
        """
        The class logit is linear in the features, so it is a sum over the concatenated levels. The part of each level is
        taken relative to its mean over the frame: what it adds everywhere says nothing about a location.
        :return: Per anchor [B, H * W * n_anchors] the level that adds most to its class logit
        """
        x = x - x.mean(dim=(2, 3), keepdim=True)
        weights = self.convs["class"].weight.chunk(n_levels, dim=1)
        parts = [F.conv2d(level, weight) for level, weight in zip(x.chunk(n_levels, dim=1), weights, strict=True)]
        return torch.stack(parts).argmax(dim=0).permute(0, 2, 3, 1).flatten(1)

    @torch.no_grad()
    def dominant_level_at(
        self, x: torch.Tensor, sample: torch.Tensor, anchor: torch.Tensor, n_levels: int
    ) -> torch.Tensor:
        """
        `dominant_level` of a few anchors only, cheap enough for every training step.
        :param sample: [P] The index in the batch
        :param anchor: [P] The index of the anchor in the order of the outputs
        """
        features = x.flatten(2)[sample, :, anchor // self.n_anchors] - x.mean(dim=(2, 3))[sample]
        parts = features * self.convs["class"].weight[anchor % self.n_anchors].flatten(1)
        return parts.unflatten(1, (n_levels, -1)).sum(dim=-1).argmax(dim=-1)


class PointPillarsModel(nn.Module):
    def __init__(
        self,
        n_cells: int = 120,
        extent: float = 51.2,
        n_channels_pillars: int = 64,
        channels: list[int] | None = None,
        n_convs: list[int] | None = None,
        strides: list[int] | None = None,
        n_up: int = 64,
        n_classes: int = 10,
        n_attributes: int = 8,
        n_rotations: int = 2,
        sensor: str = "LIDAR_TOP",
    ):
        """
        :param n_cells: The number of pillars along x and y
        :param extent: The grid covers [-extent, extent) along x and y (meters)
        :param n_channels_pillars: The number of channels of the pillar features (pseudo image)
        :param channels: The number of channels of each level of the 2D backbone
        :param n_convs: The number of 3x3 convolutions of each level
        :param strides: The stride of each level w.r.t. the previous level
        :param n_up: The number of channels of each level after upsampling to the resolution of the pseudo image
        :param n_classes: One anchor per class and rotation
        :param n_rotations: The number of anchor rotations (in [0, pi))
        """
        super().__init__()
        self.sensor = sensor
        self.n_cells, self.extent = n_cells, extent
        self.n_classes, self.n_rotations = n_classes, n_rotations
        self.pillars = PillarFeatureNet(n_cells=n_cells, extent=extent, n_channels=n_channels_pillars)
        self.backbone = PillarsBackbone(
            n_channels_pillars,
            channels=channels or [64, 96, 128, 128],
            n_convs=n_convs or [3, 4, 4, 4],
            strides=strides or [1, 2, 2, 2],
            n_up=n_up,
        )
        self.head = AnchorHead(
            self.backbone.n_channels_out, n_anchors=n_classes * n_rotations, n_attributes=n_attributes
        )

    def forward(self, lidar: dict[str, list[torch.Tensor]], camera=None, radar=None) -> dict[str, torch.Tensor]:
        features = self.backbone(self.pillars(lidar[self.sensor]))
        output = self.head(features)
        if self.training:
            # The levels of the positive anchors, which are known only after the assignment
            output["features"] = features.detach()
        else:
            output["level"] = self.head.dominant_level(features, n_levels=len(self.backbone.levels))
        return output


class PointPillars(EMAMixin, Detection3DRuntime):  # pylint: disable=too-many-ancestors
    LOSSES = ("class", "box", "direction", "velocity", "attribute")

    def __init__(
        self,
        *args,
        model: PointPillarsModel,
        predictions: Predictions,
        logging: Logging,
        anchor_sizes: list[list[float]] | None = None,
        anchor_z: list[float] | None = None,
        iou_thresholds: list[list[float]] | None = None,
        direction_offset: float = pi / 4,
        loss_weights: dict[str, float] | None = None,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        box_beta: float = 1 / 9,
        lr: float = 1e-3,
        lr_schedule: Literal["one_cycle", "constant"] = "one_cycle",
        warmup_steps: int = 0,
        optimizer: Literal["adamw", "muon"] = "adamw",
        weight_decay: float = 0.01,
        ema_decay: float = 0.0,
        final_div_factor: float = 1e4,
        **kwargs,
    ):
        """
        :param anchor_sizes: Per class the anchor size (w, l, h), in the order of the annotations' classes
        :param anchor_z: Per class the height of the anchor centers
        :param iou_thresholds: Per class the (positive, negative) BEV IoU thresholds of the anchor matching; anchors in
            between are ignored by the classification loss
        :param direction_offset: The boundary of the two bins of the direction classifier (yaw)
        :param loss_weights: The weights of the losses class, box, direction, velocity and attribute
        :param focal_alpha: alpha of the sigmoid focal loss of the classification
        :param focal_gamma: gamma of the sigmoid focal loss of the classification
        :param box_beta: beta of the smooth L1 loss of the box residuals and the velocity
        :param lr: The peak learning rate of the one cycle schedule or the constant learning rate
        :param lr_schedule: "one_cycle" or "constant" (linear warmup over warmup_steps), as for PointFrustums
        :param warmup_steps: The number of steps of the linear warmup of the constant schedule
        :param optimizer: "adamw" for all parameters, or "muon": Muon for the hidden weight matrices (see
            muon_parameters) and AdamW for the rest, as for PointFrustums
        :param weight_decay: Decoupled weight decay passed to the optimizer
        :param ema_decay: Exponential moving average decay for model parameters in (0, 1); 0 disables EMA
        :param final_div_factor: The one cycle schedule ends at lr / 50 / final_div_factor
        """
        super().__init__(*args, model=model, **kwargs)
        if not isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay}.")
        self.predictions = predictions
        self.logging = logging
        self.lr, self.lr_schedule, self.warmup_steps = lr, lr_schedule, warmup_steps
        # Read by the shared configure_optimizers of PointFrustums
        self.optimizer_name, self.final_div_factor = optimizer, final_div_factor
        self.weight_decay = float(weight_decay)
        self._init_ema(ema_decay)
        self.direction_offset = direction_offset
        self.focal_alpha, self.focal_gamma, self.box_beta = focal_alpha, focal_gamma, box_beta
        self.loss_weights = {"class": 1.0, "box": 2.0, "direction": 0.2, "velocity": 0.4, "attribute": 0.2}
        self.loss_weights.update(loss_weights or {})

        sizes = torch.tensor(anchor_sizes or NUSCENES_ANCHOR_SIZES, dtype=torch.float)
        z = torch.tensor(anchor_z or NUSCENES_ANCHOR_Z, dtype=torch.float)
        thresholds = torch.tensor(iou_thresholds or NUSCENES_IOU_THRESHOLDS, dtype=torch.float)
        assert len(sizes) == len(z) == len(thresholds) == model.n_classes
        self.register_buffer("iou_thresholds", thresholds, persistent=False)
        self._register_anchors(sizes, z)

        self.nds_train: NuScenesDetectionScore | None = None
        self.nds_val: NuScenesDetectionScore | None = None
        # The NDS of the official evaluation's class ranges (comparable across models with different extents)
        self.nds_val_range: NuScenesDetectionScore | None = None
        self._annotations = None
        self._train_losses: dict[str, list[torch.Tensor]] = {}
        self.level_assignment_count = FeaturemapLevelAssignments(num_levels=len(self.model.backbone.levels))
        self._assignment_stats: dict[str, list[torch.Tensor]] = {"positives": [], "missed": [], "in_grid": []}

    def _register_anchors(self, sizes: torch.Tensor, z: torch.Tensor) -> None:
        """The anchors [H * W * A, 7] (x, y, z, w, l, h, yaw) in the order of the head outputs and their class"""
        m = self.model
        cell = 2 * m.extent / m.n_cells
        centers = torch.arange(m.n_cells, dtype=torch.float) * cell + cell / 2 - m.extent
        cy, cx = torch.meshgrid(centers, centers, indexing="ij")
        rotations = torch.arange(m.n_rotations, dtype=torch.float) * pi / m.n_rotations
        a_class = torch.arange(m.n_classes).repeat_interleave(m.n_rotations)
        a_yaw = rotations.repeat(m.n_classes)
        n_cells, n_anchors = m.n_cells * m.n_cells, len(a_class)
        anchors = torch.cat(
            (
                cx.reshape(-1, 1, 1).expand(-1, n_anchors, 1),
                cy.reshape(-1, 1, 1).expand(-1, n_anchors, 1),
                z[a_class].reshape(1, -1, 1).expand(n_cells, -1, 1),
                sizes[a_class].reshape(1, -1, 3).expand(n_cells, -1, 3),
                a_yaw.reshape(1, -1, 1).expand(n_cells, -1, 1),
            ),
            dim=-1,
        ).reshape(-1, 7)
        self.register_buffer("anchors", anchors, persistent=False)
        self.register_buffer("anchors_class", a_class.repeat(n_cells), persistent=False)

    # Shared with PointFrustums: the annotations, checkpoint hooks, logging of the losses, the frame inputs, optimizers
    annotations = PointFrustums.annotations
    on_save_checkpoint = PointFrustums.on_save_checkpoint
    on_load_checkpoint = PointFrustums.on_load_checkpoint
    _writes_logs = PointFrustums._writes_logs
    _post_loss = PointFrustums._post_loss
    frame_inputs = PointFrustums.frame_inputs
    _warmup_factor = PointFrustums._warmup_factor
    _define_metrics = PointFrustums._define_metrics
    configure_optimizers = PointFrustums.configure_optimizers

    def muon_parameters(self) -> list[nn.Parameter]:
        """The hidden weight matrices updated by Muon, by the rule of PointFrustums.muon_parameters: the weights of the
        linear and convolution layers except the input layer (the linear layer of the pillar feature net) and the
        output layers (the 1x1 convolutions of the anchor head), which stay with AdamW."""
        excluded = {id(p) for p in self.model.pillars.linear.parameters()}
        excluded.update(id(p) for p in self.model.head.convs.parameters())
        weights = [m.weight for m in self.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
        return [p for p in weights if id(p) not in excluded]

    on_train_start = PointFrustums.on_train_start

    def setup(self, *args, **kwargs):
        self.trainer.fit_loop.setup_data()
        self.nds_val = NuScenesDetectionScore(self.annotations)
        self.nds_val_range = NuScenesDetectionScore(
            self.annotations, class_ranges=NUSCENES_CLASS_RANGES, tag="MetricRange"
        )
        self.nds_train = NuScenesDetectionScore(self.annotations)

    def loss_ids(self) -> list[str]:
        """The ids of the logged losses (`Loss/<id>/<mode>`)"""
        return list(self.LOSSES) + ["sum"]

    # --- Anchors: matching, encoding, decoding ---

    @staticmethod
    def _bev_rectangles(center: torch.Tensor, wlh: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Axis-aligned BEV rectangles [N, 4] (x0, y0, x1, y1) of the boxes rotated to the nearest axis"""
        along_x = torch.cos(yaw).abs() >= torch.sin(yaw).abs()
        dx = torch.where(along_x, wlh[:, 1], wlh[:, 0]) / 2
        dy = torch.where(along_x, wlh[:, 0], wlh[:, 1]) / 2
        return torch.stack((center[:, 0] - dx, center[:, 1] - dy, center[:, 0] + dx, center[:, 1] + dy), dim=-1)

    @staticmethod
    def _iou_aligned(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """IoU [N, M] of axis-aligned rectangles (x0, y0, x1, y1)"""
        lt = torch.maximum(a[:, None, :2], b[None, :, :2])
        rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
        inter = (rb - lt).clamp(min=0).prod(dim=-1)
        area_a = (a[:, 2:] - a[:, :2]).prod(dim=-1)
        area_b = (b[:, 2:] - b[:, :2]).prod(dim=-1)
        return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-6)

    @torch.no_grad()
    def assign(self, targets: Targets) -> torch.Tensor:
        """
        :return: Per anchor the index of its target, -1 for background and -2 for ignored anchors
        """
        index = torch.full_like(self.anchors_class, -1)
        n_targets = targets["class"].shape[0]
        if n_targets == 0:
            return index
        yaw = rotation_matrix_to_yaw(targets["orientation"])
        rect_t = self._bev_rectangles(targets["center"], targets["wlh"], yaw)
        rect_a = self._bev_rectangles(self.anchors[:, :2], self.anchors[:, 3:6], self.anchors[:, 6])
        in_grid = (targets["center"][:, :2].abs() < self.model.extent).all(dim=1)
        positives = torch.zeros(n_targets, dtype=torch.long, device=index.device)
        for c in targets["class"].unique().tolist():
            idx_t = torch.nonzero(targets["class"] == c)[:, 0]
            idx_a = torch.nonzero(self.anchors_class == c)[:, 0]
            iou = self._iou_aligned(rect_a[idx_a], rect_t[idx_t])
            best_iou, best_t = iou.max(dim=1)
            pos_thr, neg_thr = self.iou_thresholds[c]
            assigned = torch.full_like(idx_a, -1)
            assigned[best_iou >= neg_thr] = -2
            assigned[best_iou >= pos_thr] = idx_t[best_t[best_iou >= pos_thr]]
            # Each target in the grid gets its best anchor; small targets (cones) can lie between the anchors of a
            #   coarse grid without any overlap, then the nearest anchor is taken
            distance = torch.cdist(self.anchors[idx_a, :2], targets["center"][idx_t, :2])
            best_a = (iou - 1e-3 * distance).argmax(dim=0)
            valid = in_grid[idx_t]
            assigned[best_a[valid]] = idx_t[valid]
            index[idx_a] = assigned
        fg = index >= 0
        positives.index_add_(0, index[fg], torch.ones_like(index[fg]))
        if self._trainer is not None and self._trainer.training:
            self._assignment_stats["positives"].append(positives[in_grid].float())
            self._assignment_stats["missed"].append((positives[in_grid] == 0).float().sum()[None])
            self._assignment_stats["in_grid"].append(in_grid.float().mean()[None])
        return index

    def _encode_box(self, anchors: torch.Tensor, center: torch.Tensor, wlh: torch.Tensor, yaw: torch.Tensor):
        diagonal = torch.linalg.norm(anchors[:, 3:5], dim=-1)  # pylint: disable=not-callable
        return torch.stack(
            (
                (center[:, 0] - anchors[:, 0]) / diagonal,
                (center[:, 1] - anchors[:, 1]) / diagonal,
                (center[:, 2] - anchors[:, 2]) / anchors[:, 5],
                torch.log(wlh[:, 0] / anchors[:, 3]),
                torch.log(wlh[:, 1] / anchors[:, 4]),
                torch.log(wlh[:, 2] / anchors[:, 5]),
                yaw - anchors[:, 6],
            ),
            dim=-1,
        )

    def _decode_box(self, anchors: torch.Tensor, box: torch.Tensor, direction: torch.Tensor):
        """:return: center [N, 3], wlh [N, 3], yaw [N]"""
        diagonal = torch.linalg.norm(anchors[:, 3:5], dim=-1)  # pylint: disable=not-callable
        center = torch.stack(
            (
                box[:, 0] * diagonal + anchors[:, 0],
                box[:, 1] * diagonal + anchors[:, 1],
                box[:, 2] * anchors[:, 5] + anchors[:, 2],
            ),
            dim=-1,
        )
        wlh = torch.exp(box[:, 3:6].clamp(max=4)) * anchors[:, 3:6]
        yaw = limit_period(box[:, 6] + anchors[:, 6] - self.direction_offset, 0, pi)
        yaw = yaw + self.direction_offset + pi * direction.argmax(dim=-1).to(yaw.dtype)
        return center, wlh, yaw

    def _direction_target(self, yaw: torch.Tensor) -> torch.Tensor:
        return (limit_period(yaw - self.direction_offset, 0, 2 * pi) >= pi).long()

    # --- Losses ---

    def get_losses(
        self, output: dict[str, torch.Tensor], targets: list[Targets], ego_velocities: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        labels, valid, fg_anchor, fg_sample, fg_target = [], [], [], [], []
        for i, t in enumerate(targets):
            index = self.assign(t)
            labels.append((index >= 0).float())
            valid.append(index != -2)
            fg = torch.nonzero(index >= 0)[:, 0]
            fg_anchor.append(fg)
            fg_sample.append(torch.full_like(fg, i))
            fg_target.append(index[fg])
        labels, valid = torch.stack(labels), torch.stack(valid)
        fg_anchor, fg_sample, fg_target = torch.cat(fg_anchor), torch.cat(fg_sample), torch.cat(fg_target)
        n = max(1, len(fg_anchor))
        if self._trainer is not None and self._trainer.training:
            self._count_levels(output["features"], fg_sample, fg_anchor)

        losses = {
            "class": sigmoid_focal_loss(
                output["class"][valid], labels[valid], alpha=self.focal_alpha, gamma=self.focal_gamma, reduction="sum"
            )
            / n
        }
        zero = output["class"].sum() * 0
        if len(fg_anchor) == 0:
            losses.update({k: zero for k in self.LOSSES if k != "class"})
            return losses

        def gather(key: str) -> torch.Tensor:
            return torch.cat([t[key][fg_target[fg_sample == i]] for i, t in enumerate(targets)], dim=0)

        anchors = self.anchors[fg_anchor]
        yaw = rotation_matrix_to_yaw(gather("orientation"))
        box_t = self._encode_box(anchors, gather("center"), gather("wlh"), yaw)
        box_p = output["box"][fg_sample, fg_anchor]
        # The angle as the sine of the difference: sin(p - t) = sin(p) cos(t) - cos(p) sin(t)
        p, t = box_p[:, 6], box_t[:, 6]
        box_p = torch.cat((box_p[:, :6], (torch.sin(p) * torch.cos(t))[:, None]), dim=-1)
        box_t = torch.cat((box_t[:, :6], (torch.cos(p) * torch.sin(t))[:, None]), dim=-1)
        losses["box"] = F.smooth_l1_loss(box_p, box_t, beta=self.box_beta, reduction="sum") / n
        losses["direction"] = (
            F.cross_entropy(output["direction"][fg_sample, fg_anchor], self._direction_target(yaw), reduction="sum") / n
        )

        ego = torch.stack([v[:2] for v in ego_velocities])[fg_sample]
        velocity_t = gather("velocity")[:, :2] - ego
        velocity_p = output["velocity"][fg_sample, fg_anchor]
        finite = torch.isfinite(velocity_t).all(dim=-1)
        losses["velocity"] = (
            F.smooth_l1_loss(velocity_p[finite], velocity_t[finite], beta=self.box_beta, reduction="sum") / n
            if finite.any()
            else zero
        )
        attribute_t = gather("attribute").long()
        losses["attribute"] = (
            F.cross_entropy(output["attribute"][fg_sample, fg_anchor], attribute_t, ignore_index=-1, reduction="sum")
            / n
        )
        return losses

    def sum_losses(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.stack([self.loss_weights[k] * v for k, v in losses.items()]).sum()

    # --- Detections ---

    @property
    def detection_levels(self) -> dict[Literal["names", "rule"], list[str] | str]:
        names = [f"l{i}" for i in range(len(self.model.backbone.levels))]
        return {"names": names, "rule": "the backbone level that adds most to the class score"}

    def get_detections(
        self, output: dict[str, torch.Tensor], ego_velocities: list[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        score = torch.sigmoid(output["class"].detach())
        detections = []
        for i, ego in enumerate(ego_velocities):
            candidates = torch.nonzero(score[i] >= self.predictions.score_threshold)[:, 0]
            candidates = candidates[score[i, candidates].argsort(descending=True)[: self.predictions.top_k]]
            anchors = self.anchors[candidates]
            center, wlh, yaw = self._decode_box(
                anchors, output["box"][i, candidates].detach(), output["direction"][i, candidates].detach()
            )
            orientation = rz_from_yaw(yaw)
            labels = self.anchors_class[candidates]
            keep = nms_3d(
                labels=labels,
                scores=score[i, candidates],
                boxes=get_corners_3d(centers=center, wlh=wlh, orientation=orientation),
                iou_threshold=self.predictions.nms_threshold,
            )
            keep = torch.nonzero(keep)[:, 0][: self.predictions.n_detections]
            idx = candidates[keep]
            detections.append(
                {
                    "score": score[i, idx],
                    "class": labels[keep],
                    "attribute": output["attribute"][i, idx].detach().argmax(dim=-1),
                    "center": center[keep],
                    "wlh": wlh[keep],
                    "orientation": orientation[keep],
                    "velocity": output["velocity"][i, idx].detach() + ego[None, :2],
                }
            )
            # Only evaluated outside of the training
            if "level" in output:
                detections[-1]["level"] = output["level"][i, idx]
        return detections

    # --- Steps ---

    def _count_levels(self, features: torch.Tensor, sample: torch.Tensor, anchor: torch.Tensor) -> None:
        """Count the positive anchors per backbone level: the one that adds most to the score of the anchor's class"""
        n_levels = len(self.model.backbone.levels)
        level = self.model.head.dominant_level_at(features, sample, anchor, n_levels)
        self.level_assignment_count.update(F.one_hot(level, n_levels).sum(dim=0))

    def _log_assignments(self) -> None:
        if not self.trainer.training or not self._writes_logs():
            return
        # Cumulative and summed over the ranks, as in PointFrustums
        counts = self.level_assignment_count.compute()
        self.log_dict({f"TargetAssignments/Level {k}": v for k, v in enumerate(counts)}, reduce_fx="sum")
        stats = {k: torch.cat(v) for k, v in self._assignment_stats.items() if v}
        if "positives" in stats and stats["positives"].numel() > 0:
            self.log("TargetAssignments/Positives per Target", stats["positives"].mean())
        if "missed" in stats:
            self.log("TargetAssignments/Missed Targets", stats["missed"].sum())
        if "in_grid" in stats:
            self.log("TargetAssignments/Share of Targets in the Grid", stats["in_grid"].mean())
        self._assignment_stats = {k: [] for k in self._assignment_stats}

    def _step(self, batch) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[torch.Tensor]]:
        output = self.model(lidar=batch.get("lidar"), camera=batch.get("camera"), radar=batch.get("radar"))
        ego_velocities = [sample["velocity"] for sample in batch["metadata"]]
        losses = self.get_losses(output=output, targets=batch.get("targets"), ego_velocities=ego_velocities)
        losses["sum"] = self.sum_losses(losses)
        return output, losses, ego_velocities

    def training_step(self, batch, batch_idx) -> dict[str, Any]:
        output, losses, _ = self._step(batch)
        self._log_assignments()
        return {"loss": losses["sum"], "losses": losses, "network_output": output}

    def on_train_batch_end(self, outputs, batch: Any, batch_idx: int):
        self._ema_update_after_step()
        self._post_loss(step_output=outputs, batch=batch, mode="train")
        ego_velocities = [sample["velocity"] for sample in batch["metadata"]]
        detections = self.get_detections(output=outputs["network_output"], ego_velocities=ego_velocities)
        self.nds_train.update(detections, batch["targets"])
        if self._writes_logs():
            nds = self.nds_train.compute()
            self.log_dict(self.nds_train.log_dict(nds, mode="train"), batch_size=len(batch["metadata"]))
            del nds
            self.nds_train.reset()
        super().on_train_batch_end(outputs, batch, batch_idx)

    def validation_step(self, batch, batch_idx) -> dict[str, Any]:
        output, losses, ego_velocities = self._step(batch)
        detections = self.get_detections(output=output, ego_velocities=ego_velocities)
        self.nds_val.update(batch_detections=detections, batch_targets=batch["targets"])
        self.nds_val_range.update(batch_detections=detections, batch_targets=batch["targets"])
        return {"losses": losses, "detections": detections}

    def on_validation_batch_end(self, outputs, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        self._post_loss(step_output=outputs, batch=batch, mode="val")
        super().on_validation_batch_end(outputs, batch, batch_idx, dataloader_idx)

    def on_validation_epoch_end(self) -> None:
        nds = self.nds_val.compute()
        self.log_dict(self.nds_val.log_dict(nds, mode="val"), on_epoch=True)
        self.nds_val.reset()
        nds = self.nds_val_range.compute()
        self.log_dict(self.nds_val_range.log_dict(nds, mode="val"), on_epoch=True)
        self.nds_val_range.reset()

    def test_step(self, batch, batch_idx):
        pass
