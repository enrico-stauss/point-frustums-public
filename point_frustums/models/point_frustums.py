# pylint: disable=too-many-lines
from copy import deepcopy
from math import exp, isclose, prod
from typing import Any, Literal

import torch
from torch import nn, optim
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.logging import Frustums, TargetAssignment3D, log_media
from point_frustums.logging.frustums import MIN_RANGE, frustum_statistics
from point_frustums.config_dataclasses.point_frustums import (
    Logging,
    Losses,
    ModelOutputSpecification,
    Predictions,
    TargetAssignment,
)
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch, sph_to_cart_torch
from point_frustums.geometry.quaternion import rotate_2d
from point_frustums.geometry.rotation_matrix import (
    rotation_matrix_from_rotation_6d,
    rotation_matrix_from_spherical_coordinates,
    rotation_matrix_to_rotation_6d,
)
from point_frustums.geometry.utils import (
    angle_to_neg_pi_to_pi,
    get_corners_3d,
    get_featuremap_projection_boundaries,
    iou_vol_3d,
)
from point_frustums.metrics.detection.featuremap_level_assignments import (
    FeaturemapLevelAssignments,
    MissedTargets,
    PreassignmentOutflows,
)
from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES, NuScenesDetectionScore
from point_frustums.ops.nms import nms_3d
from point_frustums.ops.sinkhorn import sinkhorn_unbalanced_ti_batch
from point_frustums.utils.custom_types import Targets

from .backbones import PointFrustumsBackbone
from .base_models import Detection3DModel
from .base_runtime import Detection3DRuntime
from .heads import PointFrustumsHead
from .necks import PointFrustumsNeck
from .necks.spherical_coos_fpn import downsample_radial_map, fill_radial_map
from .training.ema import ModelEMA
from .training.losses import vfl
from .training.optimizers import MuonAdamW
from .training.target_assignment import dynamic_k, limit_positives_to_k, match_target_projection_to_receptive_field


class PointFrustumsModel(Detection3DModel):
    def __init__(
        self,
        backbone: PointFrustumsBackbone,
        neck: PointFrustumsNeck,
        head: PointFrustumsHead,
        radial_anchor: Literal["none", "min", "tfe"] | bool = False,
        radial_anchor_fill_steps: int = 2,
    ):
        super().__init__(backbone, neck, head)
        if isinstance(radial_anchor, bool):
            self.radial_anchor: Literal["none", "min", "tfe"] = "min" if radial_anchor else "none"
        else:
            self.radial_anchor = radial_anchor
        self.radial_anchor_fill_steps = radial_anchor_fill_steps

    def forward(
        self,
        lidar: dict[str, list[torch.Tensor]],
        camera: dict[str, torch.Tensor] | None = None,
        radar: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        fpn = self.neck.fpn
        depth_aware = getattr(fpn, "depth_aware", False)
        target_sensor = self.neck.target_sensor

        neck_radial_maps = None
        anchor_maps = None
        if self.radial_anchor == "tfe":
            # Single encoder pass: produces both features and differentiable attention-weighted radial map
            lidar_feats = {}
            raw_radial = None
            for sensor, data in lidar.items():
                if sensor == target_sensor:
                    lidar_feats[sensor], raw_radial = self.backbone.lidar.forward_with_radial(data)
                else:
                    lidar_feats[sensor] = self.backbone.forward_lidar(data)
            camera_feats = (
                {s: self.backbone.forward_camera(d) for s, d in camera.items()} if camera is not None else None
            )
            radar_feats = {s: self.backbone.forward_radar(d) for s, d in radar.items()} if radar is not None else None
            if depth_aware and raw_radial is not None:
                neck_radial_maps = downsample_radial_map(raw_radial.detach(), fpn.layers, fpn.extra_layers)
            if raw_radial is not None:
                filled_radial = fill_radial_map(raw_radial, steps=self.radial_anchor_fill_steps)
                all_anchors = downsample_radial_map(filled_radial, fpn.layers, fpn.extra_layers)
                anchor_maps = {layer: all_anchors[layer] for layer in self.head.layers_in}
        else:
            if self.radial_anchor == "min" or depth_aware:
                raw_radial = self.backbone.lidar.compute_radial_map(lidar[target_sensor])
                if depth_aware:
                    neck_radial_maps = downsample_radial_map(raw_radial, fpn.layers, fpn.extra_layers)
                if self.radial_anchor == "min":
                    filled_radial = fill_radial_map(raw_radial, steps=self.radial_anchor_fill_steps)
                    all_anchors = downsample_radial_map(filled_radial, fpn.layers, fpn.extra_layers)
                    anchor_maps = {layer: all_anchors[layer] for layer in self.head.layers_in}
            lidar_feats, camera_feats, radar_feats = self.backbone(lidar=lidar, camera=camera, radar=radar)

        features = self.neck(lidar=lidar_feats, camera=camera_feats, radar=radar_feats, radial_maps=neck_radial_maps)
        out = self.head(features=features)
        if anchor_maps is not None:
            out["radial_anchor"] = anchor_maps
        return out


class PointFrustums(Detection3DRuntime):  # pylint: disable=too-many-ancestors
    def __init__(
        self,
        *args,
        model: PointFrustumsModel,
        target_assignment: TargetAssignment,
        losses: Losses,
        predictions: Predictions,
        logging: Logging,
        lr: float = 5e-3,
        lr_schedule: Literal["one_cycle", "constant"] = "one_cycle",
        warmup_steps: int = 0,
        optimizer: Literal["adamw", "muon"] = "adamw",
        weight_decay: float = 0.01,
        ema_decay: float = 0.0,
        final_div_factor: float = 1e4,
        **kwargs,
    ):
        """
        :param lr: The peak learning rate of the one cycle schedule or the constant learning rate
        :param lr_schedule: "one_cycle" anneals over trainer.max_epochs, so a run cannot be extended on resumption;
            "constant" ramps up linearly over warmup_steps and keeps the learning rate constant after that, a run can be
            resumed with more epochs and a different lr
        :param warmup_steps: The number of steps of the linear warmup of the constant schedule
        :param optimizer: "adamw" for all parameters, or "muon": Muon for the hidden weight matrices (linear and
            convolution weights except the input layer of the frustum encoder and the output layers of the heads) and
            AdamW for the rest, with the same learning rate, weight decay and schedule (see MuonAdamW)
        :param weight_decay: Decoupled weight decay passed to the optimizer
        :param ema_decay: Exponential moving average decay for model parameters in (0, 1); 0 disables EMA. When active,
            shadow weights are updated after each optimizer step, swapped in for validation/test/predict and analysis,
            and saved in the checkpoint without altering state_dict keys
        :param final_div_factor: The one cycle schedule ends at lr / 50 / final_div_factor
        """
        super().__init__(*args, model=model, **kwargs)
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}.")
        self.lr = lr
        self.lr_schedule = lr_schedule
        self.warmup_steps = warmup_steps
        self.optimizer_name = optimizer
        self.weight_decay = float(weight_decay)
        self.ema_decay = float(ema_decay)
        self._ema: ModelEMA | None = ModelEMA(self.model, decay=self.ema_decay) if self.ema_decay > 0.0 else None
        self.final_div_factor = final_div_factor
        self.discretization = deepcopy(self.model.backbone.lidar.discretize)
        self.strides = deepcopy(self.model.neck.fpn.strides)
        self.fpn_layers = deepcopy(self.model.neck.fpn.layers)
        self.fpn_extra_layers = deepcopy(self.model.neck.fpn.extra_layers)
        self.target_assignment = target_assignment
        self.losses = losses
        self.predictions = predictions
        self.logging = logging
        self.featuremap_parametrization = self._register_featuremap_parametrization()

        self.nds_train: NuScenesDetectionScore | None = None
        self.nds_val: NuScenesDetectionScore | None = None
        # The NDS of the official evaluation's class ranges (comparable across models with different extents)
        self.nds_val_range: NuScenesDetectionScore | None = None
        self._annotations = None

        self.featuremap_assignment_count = FeaturemapLevelAssignments(num_levels=len(self.model.neck.fpn.strides))
        self.preassignment_outflows = PreassignmentOutflows()
        self.missed_targets = MissedTargets()
        # The dynamic k of each target, the number of positives and their IoUs of the current training step
        self._assignment_stats: dict[str, list[torch.Tensor]] = {"k": [], "positives": [], "iou": []}
        # The train losses of the steps since the last write of the loggers (their mean is logged)
        self._train_losses: dict[str, list[torch.Tensor]] = {}
        self._register_featuremap_arange()
        self._register_featuremap_bounds()
        self.register_buffer("top_k", torch.tensor(self.predictions.top_k, dtype=torch.long), persistent=False)
        self.register_buffer(
            "n_detections", torch.tensor(self.predictions.n_detections, dtype=torch.long), persistent=False
        )

    def _register_featuremap_bounds(self) -> None:
        featuremap_bounds = torch.tensor([0] + self.featuremap_parametrization.layer_sizes_flat).cumsum(0)
        self.register_buffer("_fm_idx_bounds_lower", featuremap_bounds[None, :-1])
        self.register_buffer("_fm_idx_bounds_upper", featuremap_bounds[None, 1:])

    def _register_featuremap_arange(self) -> None:
        self.register_buffer("_fm_arange", torch.arange(self.featuremap_parametrization.total_size))

    def setup(self, *args, **kwargs):
        # Required to access the dataloader at setup time:
        # https://github.com/Lightning-AI/pytorch-lightning/issues/10430#issuecomment-1487753339
        self.trainer.fit_loop.setup_data()
        self.nds_val = NuScenesDetectionScore(self.annotations)
        self.nds_val_range = NuScenesDetectionScore(
            self.annotations, class_ranges=NUSCENES_CLASS_RANGES, tag="MetricRange"
        )
        self.nds_train = NuScenesDetectionScore(self.annotations)

    @property
    def annotations(self) -> Annotations:
        """
        Access the Annotations config class of the (NuScenes) DataModules dataset object.
        :return:
        """
        if self._annotations is None:
            self._annotations = self.trainer.datamodule.dataset.annotations  # NOQA: Unresolved attribute reference...
        return self._annotations

    def loss_ids(self) -> list[str]:
        """The ids of the logged losses (`Loss/<id>/<mode>`)"""
        return self.losses.losses + ["sum"]

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["Annotations"] = self.annotations.serialize()
        if self._ema is None:
            return
        # Always persist live weights in state_dict even if a callback saves during a validation swap
        if self._ema.is_applied and self._ema.backup is not None:
            state_dict = checkpoint.get("state_dict")
            if state_dict is not None:
                for name, tensor in self._ema.backup.items():
                    key = f"model.{name}"
                    if key in state_dict:
                        state_dict[key] = tensor.detach().clone()
        checkpoint["ema"] = self._ema.state_dict()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self._annotations = Annotations(**checkpoint["Annotations"])
        if self._ema is None:
            return
        if "ema" in checkpoint:
            self._ema.load_state_dict(checkpoint["ema"])
        else:
            # Older checkpoint without EMA state: start shadow weights from the loaded live weights
            self._ema.reset(self.model)

    def _evaluate_receptive_fields(self) -> tuple[dict[str, float], dict[str, float]]:
        def get_rf(k: list, s: list) -> int:
            """
            https://distill.pub/2019/computing-receptive-fields/#other-network-operations
            Araujo, et al., "Computing Receptive Fields of Convolutional Neural Networks", Distill, 2019.
            :param k:
            :param s:
            :return:
            """
            n_layers = len(k)
            assert n_layers == len(s)

            r = 0
            for n_layers in range(n_layers):
                r += (k[n_layers] - 1) * prod(s[0:n_layers])
            return int(r + 1)

        def get_erf(rf: int) -> float:
            """
            arXiv:1701.04128
            :param rf:
            :return:
            """
            return rf * exp(-0.43)

        layers = []

        kernels = {}
        strides_pol = {}
        strides_azi = {}

        _kernels_prev = []
        _strides_pol_prev = []
        _strides_azi_prev = []

        for layer, specs in self.fpn_layers.items():
            layers.append(layer)
            kernels[layer] = _kernels_prev + specs.n_blocks * [3]
            layer_stride_pol, layer_stride_azi = specs.stride
            strides_pol[layer] = _strides_pol_prev + [layer_stride_pol] + (specs.n_blocks - 1) * [1]
            strides_azi[layer] = _strides_azi_prev + [layer_stride_azi] + (specs.n_blocks - 1) * [1]

            _kernels_prev = kernels[layer]
            _strides_pol_prev = strides_pol[layer]
            _strides_azi_prev = strides_azi[layer]

        for extra_layer, specs in self.fpn_extra_layers.items():
            layers.append(extra_layer)
            kernels[extra_layer] = _kernels_prev + [3]
            strides_pol[extra_layer] = _strides_pol_prev + [specs.stride[0]]
            strides_azi[extra_layer] = _strides_azi_prev + [specs.stride[1]]

            _kernels_prev = kernels[extra_layer]
            _strides_pol_prev = strides_pol[extra_layer]
            _strides_azi_prev = strides_azi[extra_layer]

        n = min(self.model.head.n_convolutions_classification, self.model.head.n_convolutions_regression)
        for layer in layers:
            kernels[layer].extend(n * [3])
            strides_pol[layer].extend(n * [1])
            strides_azi[layer].extend(n * [1])

        receptive_fields_pol = {layer: get_erf(get_rf(kernels[layer], strides_pol[layer])) for layer in layers}
        receptive_fields_azi = {layer: get_erf(get_rf(kernels[layer], strides_azi[layer])) for layer in layers}

        return receptive_fields_pol, receptive_fields_azi

    def _register_featuremap_parametrization(self) -> ModelOutputSpecification:
        """
        Register the parameter-set that describe the geometric relation between feature vectors and spherical
        coordinates. They are used to map targets to the feature map and predictions back.
        Those parameters need not be optimized but are required (on the correct device) to run the model and shall
        therefore be registered as buffers.

        Torch does not currently provide adequate methods to do so.
        Requirement specification:
        - Parameters need to be managed automatically together with the model (device, fp precision, etc.)
        - Multi-layer featuremaps require a sequence of parameters (one for each layer)
        - Parameters should possibly be grouped semantically
        Possible approaches:
        - Combine parameters into dedicated module -> But: the purpose of a Module is a different one
        - Use a NestedTensor -> But: NestedTensor is still in prototype stage
        - Use BufferDict -> But: not yet available
        Temporary solution:
        - Iteratively register all parameters on the top level and separately
        - Keep a reference to each parameter in a regular dict

        :return:
        """
        layers_rfs_pol, layers_rfs_azi = self._evaluate_receptive_fields()
        layers_rfs = list(zip(layers_rfs_pol.values(), layers_rfs_azi.values()))
        reference_boxes_centered = 0.5 * torch.tensor(layers_rfs).repeat(1, 2) * torch.tensor([-1, -1, 1, 1])

        discretize = self.discretization

        size_per_layer = []
        size_per_layer_flat = []
        feat_rfs_center = []
        for layer, stride in self.strides.items():
            assert isclose(discretize.n_splits_pol % stride[0], 0), (
                f"The polar input featuremap resolution {discretize.n_splits_pol} is not divisible by the stride "
                f"{stride[0]} on layer {layer}."
            )
            assert isclose(discretize.n_splits_azi % stride[1], 0), (
                f"The azimuthal input featuremap resolution {discretize.n_splits_azi} is not divisible by the "
                f"stride {stride[1]} on layer {layer}."
            )
            size_per_layer.append((int(discretize.n_splits_pol / stride[0]), int(discretize.n_splits_azi / stride[1])))
            size_per_layer_flat.append(int(discretize.n_splits / prod(stride)))

            # Get the node position w.r.t. the original input data shape, in units of frustums where the frustum i spans
            #   [i, i + 1). The (circularly/zero padded, odd-sized) strided convolutions and the strided 1x1 shortcut
            #   sample the input at every stride-th frustum, hence node k of a layer with stride s is centered on the
            #   frustum s * k, i.e. at s * k + 0.5 (and not at the center s * k + s / 2 of the s frustums it summarizes).
            nodes_pol = torch.arange(0, discretize.n_splits_pol - 1e-8, step=stride[0]) + 0.5
            nodes_azi = torch.arange(0, discretize.n_splits_azi - 1e-8, step=stride[1]) + 0.5

            # Create meshgrid representation for easy indexing (in row-major ordering)
            nodes_azi, nodes_pol = torch.meshgrid(nodes_azi, nodes_pol, indexing="xy")
            nodes_azi, nodes_pol = nodes_azi.flatten(), nodes_pol.flatten()
            # Merge to obtain the [x, y] coordinates of the centers
            feat_rfs_center.append(torch.stack((nodes_azi, nodes_pol), dim=1))

        feat_rfs_center = torch.cat(feat_rfs_center, dim=0)
        self.register_buffer("feat_rfs_centers", feat_rfs_center)

        feat_rfs = reference_boxes_centered.repeat_interleave(torch.tensor(size_per_layer_flat), dim=0)
        feat_rfs += feat_rfs_center.repeat(1, 2)
        self.register_buffer("feat_rfs", feat_rfs)

        feat_rfs_sizes = torch.tensor(layers_rfs).repeat_interleave(torch.tensor(size_per_layer_flat), dim=0)
        self.register_buffer("feat_rfs_sizes", feat_rfs_sizes)

        # Scale and shift the grid centers to angular coordinates; the same positions as used for the target matching
        feat_center_pol_azi = feat_rfs_center[:, [1, 0]] * torch.tensor([discretize.delta_pol, discretize.delta_azi])
        feat_center_pol_azi += torch.tensor([discretize.fov_pol[0], discretize.fov_azi[0]])
        self.register_buffer("feat_center_pol_azi", feat_center_pol_azi)

        return ModelOutputSpecification(
            strides=list(self.strides.values()),
            layer_sizes=size_per_layer,
            layer_sizes_flat=size_per_layer_flat,
            total_size=sum(size_per_layer_flat),
        )

    @property
    def receptive_fields(self):
        """
        The bounding box corresponding to the receptive field of the feature vector.
        :return:
        """
        return self.get_buffer("feat_rfs")

    @property
    def receptive_fields_sizes(self):
        """
        The receptive field size of the feature vector.
        :return:
        """
        return self.get_buffer("feat_rfs_sizes")

    @property
    def receptive_fields_centers(self):
        """
        The featuremap coordinate/index corresponding to the featuremap location.
        :return:
        """
        return self.get_buffer("feat_rfs_centers")

    @property
    def feature_vectors_angular_centers(self) -> torch.Tensor:
        """
        The {theta, phi}-coordinate corresponding to the featuremap location.
        :return:
        """
        return self.get_buffer("feat_center_pol_azi")

    @staticmethod
    def _one_hot(label: torch.Tensor, num_classes: int, index: torch.Tensor | None = None) -> torch.Tensor:
        assert label.dim() == 1
        one_hot = F.one_hot(label.clip(min=0), num_classes=num_classes)  # pylint: disable=not-callable
        if index is not None:
            one_hot = one_hot[index, ...]
            mask = torch.ge(index, torch.zeros_like(index))
            one_hot[~mask, :] = 0
        return one_hot.float()

    def _encode_center(
        self,
        x: torch.Tensor,
        *,
        idx_feat: torch.Tensor | None = None,
        radial_anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encode the M spherical center coordinates w.r.t. the angular position of the feature vectors. Scale the angular
        delta furthermore with the distance. When radial_anchor is provided, encode the radial coordinate as the
        residual relative to the frustum's reference depth.
        :param x:
        :param idx_feat:
        :param radial_anchor: Optional per-feature reference radial distance [..., 1] or [...]
        :return:
        """
        center_pol_azi = self.feature_vectors_angular_centers
        if idx_feat is not None:
            center_pol_azi = center_pol_azi[idx_feat, :]
        x = x.clone()
        r = x[..., 0]
        x[..., 1] = (x[..., 1] - center_pol_azi[..., 0]) * r
        # Wrap the azimuthal delta to (-pi, pi]: targets close to the +-pi ambiguity can be assigned to feature vectors on
        #   the opposite side of the featuremap (see match_target_projection_to_receptive_field)
        x[..., 2] = angle_to_neg_pi_to_pi(x[..., 2] - center_pol_azi[..., 1]) * r
        if radial_anchor is not None:
            x[..., 0] = r - radial_anchor.squeeze(-1)
        return x

    def _decode_center(
        self,
        x: torch.Tensor,
        idx_feat: torch.Tensor | None = None,
        radial_anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Decode the M spherical center coordinates w.r.t. the angular position of the feature vectors. Scale the angular
        delta furthermore with the distance.
        :param x:
        :param idx_feat:
        :param radial_anchor: Optional per-feature reference radial distance [..., 1]
        :return:
        """
        center_pol_azi = self.feature_vectors_angular_centers
        if idx_feat is not None:
            center_pol_azi = center_pol_azi[idx_feat, :]
        rad, pol, azi = x.detach().tensor_split(3, dim=-1)
        if radial_anchor is not None:
            rad = rad + radial_anchor.detach()
        rad = rad.clamp(min=1e-3)
        return torch.cat((rad, pol / rad + center_pol_azi[..., [0]], azi / rad + center_pol_azi[..., [1]]), dim=-1)

    @staticmethod
    def _encode_wlh(x: torch.Tensor) -> torch.Tensor:
        return x.log()

    @staticmethod
    def _decode_wlh(x: torch.Tensor) -> torch.Tensor:
        return x.exp()

    def _encode_orientation(self, x: torch.Tensor, *, idx_feat: torch.Tensor | None = None) -> torch.Tensor:
        """
        Encode the provided M orientation matrices w.r.t. the angular coordinates on the featuremap and subsequently in
        form of the 6D encoding suggested in: http://arxiv.org/abs/1812.07035
        :param x: The orientation matrices [M, 3, 3]
        :param idx_feat: The indices of the feature vectors corresponding to the provided orientations [M]
        :return:
        """
        theta, phi = self.feature_vectors_angular_centers.unbind(dim=-1)
        if idx_feat is not None:
            theta = theta[idx_feat]
            phi = phi[idx_feat]
        # Transpose along the last 2 dimensions to invert the direction of rotation
        rotation_matrices = rotation_matrix_from_spherical_coordinates(theta, phi).transpose(-1, -2)
        x = torch.einsum("...ij,...jk->...ik", rotation_matrices, x)
        return rotation_matrix_to_rotation_6d(x)

    def _decode_orientation(self, x: torch.Tensor, idx_feat: torch.Tensor | None = None) -> torch.Tensor:
        """
        Decode the provided M vectors encoded in form of the 6D encoding (http://arxiv.org/abs/1812.07035) to the
        matrix form and then rotate them back according to the angular coordinates on the featuremap.
        :param x: The encoded representation of the orientation [M, 6]
        :param idx_feat: The indices of the feature vectors corresponding to the provided orientations [M]
        :return:
        """
        theta, phi = self.feature_vectors_angular_centers.unbind(dim=-1)
        if idx_feat is not None:
            theta = theta[idx_feat]
            phi = phi[idx_feat]
        x = rotation_matrix_from_rotation_6d(x)
        rotation_matrices = rotation_matrix_from_spherical_coordinates(theta, phi)
        return torch.einsum("...ij,...jk->...ik", rotation_matrices, x)

    def _encode_velocity(
        self, x: torch.tensor, ego_velocity: torch.Tensor, *, idx_feat: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Encode the velocity as [normal, tangential] velocity by rotating it by the negative of the azimuthal position.
        :param x:
        :param ego_velocity:
        :param idx_feat:
        :return:
        """
        x = x - ego_velocity
        phi = self.feature_vectors_angular_centers[:, 1]
        if idx_feat is not None:
            phi = phi[idx_feat]
        # Invert the rotation by negating the sign of phi, this is possible only in the 2D case
        return rotate_2d(phi=-phi, x=x[..., [0, 1]])

    def _decode_velocity(
        self, x: torch.Tensor, ego_velocity: torch.Tensor, idx_feat: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Decode the [normal, tangential] velocity into cartesian [x, y] components by rotating it by the azimuthal
        position.
        :param x:
        :param ego_velocity:
        :param idx_feat:
        :return:
        """
        phi = self.feature_vectors_angular_centers[:, 1]
        if idx_feat is not None:
            phi = phi[idx_feat]

        x = rotate_2d(phi=phi, x=x)
        return x + ego_velocity[..., [0, 1]]

    def _assign_target_index_to_features(
        self,
        targets: list[Targets],
        target_labels: list[torch.Tensor],
        target_corners: list[torch.Tensor],
        feat_labels: torch.Tensor,
        feat_centers: torch.Tensor,
        feat_corners: torch.Tensor,
    ) -> list[torch.Tensor]:
        """
        Assign a target to each feature vector of the concatenated featuremaps, by optimal transport, for each sample of
        the batch. The transport problems of all samples are built and solved together.
        :param targets: Per sample
        :param target_labels: Per sample, one-hot
        :param target_corners: Per sample
        :param feat_labels: [B, N, n_classes]
        :param feat_centers: [B, N, 3]
        :param feat_corners: [B, N, 8, 3]
        :return: Per sample, an integer tensor where -1 represents background and all values >= 0 correspond to one of
            the targets.
        """
        problems = self._optimal_transport_problems(
            targets, target_labels, target_corners, feat_labels, feat_centers, feat_corners
        )
        plans, _ = sinkhorn_unbalanced_ti_batch(
            [problem for problem, _, _ in problems.values()],
            reg=self.target_assignment.epsilon,
            reg_m=tuple(self.target_assignment.rho),
            stop_thr=self.target_assignment.threshold,
            max_iter=self.target_assignment.max_iter,
        )
        plans = dict(zip(problems, plans))
        indices = []
        for i in range(len(targets)):
            if i not in problems:
                if self.trainer.training and target_labels[i].numel() > 0:
                    self.missed_targets(target_labels[i].shape[0])
                indices.append(torch.full((self.featuremap_parametrization.total_size,), -1, device=self.device))
                continue
            _, binary_pre_mapping, k = problems[i]
            indices.append(
                self._match_transport_plan(plans[i], binary_pre_mapping, k, target_corners[i], feat_corners[i])
            )
        return indices

    def _optimal_transport_problems(
        self,
        targets: list[Targets],
        target_labels: list[torch.Tensor],
        target_corners: list[torch.Tensor],
        feat_labels: torch.Tensor,
        feat_centers: torch.Tensor,
        feat_corners: torch.Tensor,
    ) -> dict[int, tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]]:
        """
        The unbalanced transport problems of a batch (the derivation and references:
        point_frustums/ops/csrc/sinkhorn/ReadMe.md). The targets of all samples are concatenated, so that each column of
        the [N, T] matrices belongs to one target and reads the feature vectors of that target's sample; every quantity
        is per column, which lets one pass build the problems of all samples.
        :return: Per sample with at least one target and one pre-mapped feature vector: the demand [N], supply [T + 1]
            and cost [N, T + 1], the receptive field pre-mapping [N, T] and the dynamic k of each target [T].
        """
        n_targets = [labels.shape[0] for labels in target_labels]
        if sum(n_targets) == 0:
            return {}
        sample = torch.repeat_interleave(
            torch.arange(len(n_targets), device=self.device), torch.tensor(n_targets, device=self.device)
        )
        batch_targets = {key: torch.cat([t[key] for t in targets]) for key in ("center", "wlh", "orientation", "class")}
        projections = get_featuremap_projection_boundaries(
            centers=batch_targets["center"],
            wlh=batch_targets["wlh"],
            orientation=batch_targets["orientation"],
            fov_pol=self.discretization.fov_pol,
            fov_azi=self.discretization.fov_azi,
            delta_pol=self.discretization.delta_pol,
            delta_azi=self.discretization.delta_azi,
        )
        binary_pre_mapping = match_target_projection_to_receptive_field(
            targets_projections=projections,
            rf_centers=self.receptive_fields_centers,
            rf_sizes=self.receptive_fields_sizes,
            layer_sizes_flat=self.featuremap_parametrization.layer_sizes_flat,
            base_featuremap_width=self.discretization.n_splits_azi,
            upper_bound_multiplier=self.target_assignment.upper_bound_multiplier,
            lower_bound_multiplier=self.target_assignment.lower_bound_multiplier,
        )
        if not binary_pre_mapping.any():
            return {}
        cost, cost_background, iou = self._assignment_cost(
            sample,
            batch_targets,
            torch.cat(target_corners),
            binary_pre_mapping,
            feat_labels,
            feat_centers,
            feat_corners,
        )
        # Based on the IoU, evaluate how many predictions each of the targets can supply, constrain by min_k and top_k
        k = dynamic_k(
            iou=iou,
            n_candidates=binary_pre_mapping.sum(dim=0),
            strategy=self.target_assignment.dynamic_k,
            min_k=self.target_assignment.min_k,
            max_k=self.target_assignment.max_k,
            quality_mass=self.target_assignment.quality_mass,
            # The predicted probability of the class of each target [N, T]
            probability=feat_labels.detach().sigmoid()[sample, :, batch_targets["class"]].T,
            quality_exponents=tuple(self.target_assignment.quality_exponents),
        )
        # The supply left for the background class of each sample
        total_size = self.featuremap_parametrization.total_size
        unassigned_supply = total_size - torch.zeros(len(n_targets), device=self.device).index_add(0, sample, k)
        # A sample without any pre-mapped feature vector has no problem: all its feature vectors are background
        premapped = torch.zeros(len(n_targets), device=self.device).index_add(
            0, sample, binary_pre_mapping.any(dim=0).float()
        )
        solve = [i for i, any_premapped in enumerate((premapped > 0).tolist()) if any_premapped]
        assert (unassigned_supply[solve] > 0).all(), (
            f"Target supply ({(total_size - unassigned_supply[solve]).tolist()}) must be smaller than "
            f"total_size ({total_size})."
        )

        # Set the demand to ones as each prediction requires to be assigned to exactly one class (object or background)
        demand = torch.ones((total_size,), device=self.device).float()
        offsets = [0, *torch.tensor(n_targets).cumsum(dim=0).tolist()]
        problems = {}
        for i in solve:
            columns = slice(offsets[i], offsets[i + 1])
            supply = torch.cat((k[columns], unassigned_supply[i, None]))
            cost_i = torch.cat((cost[:, columns], cost_background[i, :, None]), dim=1)
            problems[i] = (demand, supply, cost_i), binary_pre_mapping[:, columns], k[columns]
        return problems

    def _assignment_cost(
        self,
        sample: torch.Tensor,
        targets: Targets,
        target_corners: torch.Tensor,
        binary_pre_mapping: torch.Tensor,
        feat_labels: torch.Tensor,
        feat_centers: torch.Tensor,
        feat_corners: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The transport cost between the feature vectors and the concatenated targets of a batch.
        :param sample: The sample of each target [T]
        :param targets: The concatenated targets of all samples
        :param target_corners: The concatenated corners of all samples' targets [T, 8, 3]
        :param binary_pre_mapping: [N, T]
        :return: The cost of the targets [N, T], the cost of the background class [B, N], and the IoU [N, T] (zero
            outside the pre-mapping)
        """
        # The pairs of feature vectors and targets in the pre-mapping, and the sample of each pair
        idx_feat, idx_target = torch.nonzero(binary_pre_mapping).unbind(-1)
        idx_sample = sample[idx_target]

        # Evaluate pairwise IoU between the matched subset of predictions corresponding targets
        iou = torch.zeros_like(binary_pre_mapping, dtype=torch.float)
        iou[idx_feat, idx_target] = iou_vol_3d(feat_corners[idx_sample, idx_feat], target_corners[idx_target])[0]
        # The cartesian distances between predictions and mapped targets, normalized by a factor based on the target box
        #   size, and squashed to the range [0, 1) by tanh; the empirical factor kappa shifts the relevant range into the
        #   dynamic range of tanh
        distance = (feat_centers[idx_sample, idx_feat] - targets["center"][idx_target]).norm(dim=-1)
        distance = distance.div(targets["wlh"][idx_target].norm(dim=-1)).div(self.target_assignment.kappa).tanh()
        center_distance = torch.zeros_like(binary_pre_mapping, dtype=torch.float)
        center_distance[idx_feat, idx_target] = distance

        # The focal loss summed over the classes, against the one-hot label of each target: since each class contributes
        #   its loss against 0 or 1, it is the loss against all-zero labels plus, for the target's class, the difference
        #   of its loss against 1 and against 0. This avoids broadcasting the loss to [N, T, n_classes]. The class is
        #   clipped as in `_one_hot`, which builds the labels of the losses.
        loss_negative = sigmoid_focal_loss(feat_labels, torch.zeros_like(feat_labels), reduction="none")
        loss_positive = sigmoid_focal_loss(feat_labels, torch.ones_like(feat_labels), reduction="none")
        loss_background = loss_negative.sum(dim=-1)
        loss_difference = loss_positive - loss_negative
        target_class = targets["class"].clip(min=0)
        cost_classification = loss_background[sample].T + loss_difference[sample, :, target_class].T

        # The focal loss against the all-zero labels is the classification cost of the supplementary background class;
        #   shift by the factors beta and gamma to ensure that the pre-assigned background will have no smaller cost
        #   than any point on the foreground ever
        cost_background = loss_background.tanh() + self.target_assignment.beta + self.target_assignment.gamma + 1e-1

        # Outside its pre-mapping, a target costs at least as much as the costliest pre-mapped pair of its sample
        cost_classification = cost_classification.tanh()
        column_max = cost_classification.masked_fill(~binary_pre_mapping, -torch.inf).amax(dim=0)
        sample_max = column_max.new_full((feat_labels.shape[0],), -torch.inf)
        min_fg_cost = sample_max.scatter_reduce(0, sample, column_max, reduce="amax") + 1e-2
        cost_classification = torch.where(
            binary_pre_mapping, cost_classification, cost_classification.clamp(min=min_fg_cost[sample])
        )

        # Initialize to the bias which ensures that the background is never assigned lower cost than the foreground
        cost = (self.target_assignment.beta + self.target_assignment.gamma) * (~binary_pre_mapping).float() + 2e-1
        cost += self.target_assignment.alpha * cost_classification
        cost += self.target_assignment.beta * (1 - iou)
        cost += self.target_assignment.gamma * center_distance
        return cost, cost_background, iou

    def _match_transport_plan(
        self,
        pi: torch.Tensor,
        binary_pre_mapping: torch.Tensor,
        k: torch.Tensor,
        target_corners: torch.Tensor,
        feat_corners: torch.Tensor,
    ) -> torch.Tensor:
        """
        The target of each feature vector of one sample from its transport plan.
        :param pi: The transport plan [N, T + 1], the last column is the background
        :return: An integer tensor where -1 represents background and all values >= 0 correspond to one of the targets.
        """
        # Rescale s.t. the maximum pi for each target equals 1.
        scale_factor, _ = pi.max(dim=0)
        pi = pi / scale_factor[None, :]
        # Select the target with the highest value of PI for each patch (if the last row -> background)
        _, match_index = pi.max(dim=1)

        # Assign entries that matched the last/background row to the background i.e. -1
        foreground_index = match_index != binary_pre_mapping.shape[1]
        match_index[~foreground_index] = -1
        if self.target_assignment.limit_positives_to_k:
            match_index = limit_positives_to_k(match_index, pi[:, :-1], k)
            foreground_index = match_index >= 0

        if self.trainer.training:
            self._assignment_stats["k"].append(k.detach())
            self.preassignment_outflows((~binary_pre_mapping[foreground_index, match_index[foreground_index]]).sum())
            self.missed_targets(binary_pre_mapping.shape[1] - (match_index.unique().numel() - 1))

        if self.logging.render_target_assignment:
            # Only loggers with a 3D viewer (wandb) take it, the others skip it
            log_media(
                self.loggers,
                TargetAssignment3D(
                    target_corners=target_corners,
                    assigned_corners=feat_corners[foreground_index, ...],
                    target_index=match_index[foreground_index],
                ),
                self.global_step,
            )

        return match_index

    def _assign_points_in_box(self, targets: Targets, assignment: dict[str, torch.Tensor] | None) -> torch.Tensor:
        """
        Assign a target to each feature vector as range view detectors do (see TargetAssignment.strategy): a feature
        vector is foreground if the input frustum it is centered on observes a lidar point of the target. Each target
        is assigned to the single layer whose range interval (TargetAssignment.level_ranges) contains the distance of
        its center. Apply to a single sample from the batch.
        :param targets:
        :param assignment: The output of the AssignFrustumsToTargets augmentation (frustum, target and radial)
        :return: An integer tensor where -1 represents background and all values >= 0 correspond to one of the targets.
        """
        index = torch.full((self.featuremap_parametrization.total_size,), -1, device=self.device)
        if assignment is None:
            raise ValueError("The points_in_box target assignment requires the AssignFrustumsToTargets augmentation.")
        if not self.target_assignment.level_ranges:
            raise ValueError("The points_in_box target assignment requires TargetAssignment.level_ranges.")
        d = self.discretization
        expected = torch.tensor([d.n_splits_azi, d.n_splits_pol, *d.fov_azi_deg, *d.fov_pol_deg])
        if not torch.allclose(assignment["discretization"].cpu().float(), expected.float()):
            raise ValueError(
                f"The discretization of AssignFrustumsToTargets {assignment['discretization'].tolist()} does not match "
                f"the discretization of the model {expected.tolist()}."
            )
        frustum, target, radial = assignment["frustum"], assignment["target"], assignment["radial"]
        if frustum.numel() == 0:
            return index

        row = torch.div(frustum, d.n_splits_azi, rounding_mode="floor")
        col = torch.remainder(frustum, d.n_splits_azi)
        target_range = targets["center"].norm(dim=-1)[target]
        spec = self.featuremap_parametrization
        layers = list(self.strides.keys())
        offsets = torch.cumsum(torch.tensor([0, *spec.layer_sizes_flat]), dim=0).tolist()

        nodes, node_targets, node_radial = [], [], []
        for layer, (range_min, range_max) in self.target_assignment.level_ranges.items():
            i_layer = layers.index(layer)
            (stride_pol, stride_azi), (height, width) = spec.strides[i_layer], spec.layer_sizes[i_layer]
            mask = (target_range >= range_min) & (target_range < range_max)
            # Node k of a layer with stride s is centered on the input frustum s * k: map each frustum to the closest
            #   node (circular along the azimuth)
            node_row = torch.round(row[mask] / stride_pol).long().clamp(max=height - 1)
            node_col = torch.remainder(torch.round(col[mask] / stride_azi).long(), width)
            nodes.append(offsets[i_layer] + node_row * width + node_col)
            node_targets.append(target[mask])
            node_radial.append(radial[mask])
        nodes, node_targets, node_radial = torch.cat(nodes), torch.cat(node_targets), torch.cat(node_radial)

        # If several frustums of different targets map to the same node, the closest point decides
        closest = torch.full(index.shape, torch.inf, device=self.device).scatter_reduce(
            0, nodes, node_radial, reduce="amin"
        )
        keep = node_radial == closest[nodes]
        index[nodes[keep]] = node_targets[keep]

        if self.trainer.training:
            self.missed_targets(targets["center"].shape[0] - (index.unique().numel() - 1))
        return index

    @staticmethod
    def _broadcast_targets(targets: list[torch.Tensor], indices: list[torch.Tensor]) -> torch.Tensor:
        """
        Index-select targets that correspond to the foreground predictions and concatenate samples from the batch.
        :param targets:
        :param indices:
        :return:
        """
        return torch.cat([t[i, ...] for i, t in zip(indices, targets)], dim=0)

    def _loss_center(
        self,
        predictions_center_fg: torch.Tensor,
        foreground_idx: torch.Tensor,
        targets_center: list[torch.Tensor],
        targets_indices_fg: list[torch.Tensor],
        radial_anchor_fg: torch.Tensor | None = None,
    ) -> dict[Literal["center_radial", "center_polar", "center_azimuthal"], torch.Tensor]:
        """
        Evaluate the Smooth L1 loss on each of the coordinate components.

        Firstly, broadcast the targets to match the predictions that were assigned foreground, then apply the encoding
        to the targets and lastly compute the loss. Adding radial_anchor_fg to the predicted radial offset (rather than
        subtracting from the target) allows gradients to flow through differentiable anchors (e.g. TFE readout depth).
        :param predictions_center_fg:
        :param foreground_idx:
        :param targets_center:
        :param targets_indices_fg:
        :param radial_anchor_fg:
        :return:
        """
        # Evaluate the loss imposed on the center coordinate
        targets_center_fg = cart_to_sph_torch(self._broadcast_targets(targets_center, targets_indices_fg))
        targets_center_fg = self._encode_center(targets_center_fg, idx_feat=foreground_idx)
        pred_radial = predictions_center_fg[..., 0]
        if radial_anchor_fg is not None:
            pred_radial = pred_radial + radial_anchor_fg.squeeze(-1)
        center_radial = F.smooth_l1_loss(
            input=pred_radial,
            target=targets_center_fg[..., 0],
            reduction="sum",
            **self.losses.center_radial.kwargs,
        )
        center_polar = F.smooth_l1_loss(
            input=predictions_center_fg[..., 1],
            target=targets_center_fg[..., 1],
            reduction="sum",
            **self.losses.center_polar.kwargs,
        )
        center_azimuthal = F.smooth_l1_loss(
            input=predictions_center_fg[..., 2],
            target=targets_center_fg[..., 2],
            reduction="sum",
            **self.losses.center_azimuthal.kwargs,
        )
        return {"center_radial": center_radial, "center_polar": center_polar, "center_azimuthal": center_azimuthal}

    def _loss_wlh(
        self,
        predictions_wlh_fg: torch.Tensor,
        targets_wlh: list[torch.Tensor],
        targets_indices_fg: list[torch.Tensor],
    ) -> dict[Literal["wlh"], torch.Tensor]:
        targets_wlh_fg = self._encode_wlh(self._broadcast_targets(targets_wlh, targets_indices_fg))
        wlh = F.smooth_l1_loss(
            predictions_wlh_fg,
            targets_wlh_fg,
            reduction="sum",
            **self.losses.wlh.kwargs,
        )
        return {"wlh": wlh}

    def _loss_orientation(
        self,
        predictions_orientation_fg: torch.Tensor,
        foreground_idx: torch.Tensor,
        targets_orientation: list[torch.Tensor],
        targets_indices_fg: list[torch.Tensor],
    ) -> dict[Literal["orientation"], torch.Tensor]:
        targets_orientation_fg = self._broadcast_targets(targets_orientation, targets_indices_fg)
        targets_orientation_fg = self._encode_orientation(targets_orientation_fg, idx_feat=foreground_idx)
        orientation = nn.functional.smooth_l1_loss(
            predictions_orientation_fg,
            targets_orientation_fg,
            reduction="sum",
            **self.losses.orientation.kwargs,
        )
        return {"orientation": orientation}

    def _loss_velocity(
        self,
        predictions_velocity_fg: torch.Tensor,
        ego_velocities: list[torch.Tensor],
        foreground_idx: torch.Tensor,
        targets_velocity: list[torch.Tensor],
        targets_indices_fg: list[torch.Tensor],
    ) -> dict[Literal["velocity"], torch.Tensor]:
        targets_velocity_fg = self._broadcast_targets(targets_velocity, targets_indices_fg)

        # Broadcast the ego velocity per sample to match the foreground vector
        ego_velocities = [v[None, :].repeat(i.numel(), 1) for i, v in zip(targets_indices_fg, ego_velocities)]
        ego_velocities = torch.cat(ego_velocities, dim=0)

        targets_velocity_fg = self._encode_velocity(targets_velocity_fg, ego_velocities, idx_feat=foreground_idx)

        # Make sure that NaN velocity values which may be introduced by the dataloader are filtered out
        data_nan = torch.isnan(targets_velocity_fg)
        targets_velocity_fg = targets_velocity_fg[~data_nan]
        predictions_velocity_fg = predictions_velocity_fg[~data_nan]

        velocity = nn.functional.smooth_l1_loss(
            predictions_velocity_fg,
            targets_velocity_fg,
            reduction="sum",
            **self.losses.velocity.kwargs,
        )

        return {"velocity": velocity}

    def _log_featuremap_assignments(self, indices: torch.Tensor) -> None:
        if not self.trainer.training:
            return

        lower, upper = self.get_buffer("_fm_idx_bounds_lower"), self.get_buffer("_fm_idx_bounds_upper")
        assignments = (indices[:, None] >= lower) * (indices[:, None] < upper)
        self.featuremap_assignment_count(assignments.sum(dim=0))
        # The counters are cumulative; the per-step statistics are averaged over all steps since the last write
        if not self._writes_logs():
            return
        # compute() sums the counters of all ranks under DDP (a collective: every rank writes at the same step)
        counts = self.featuremap_assignment_count.compute()
        self.log_dict({f"TargetAssignments/Level {k}": v for k, v in enumerate(counts)}, reduce_fx="sum")
        missed_targets = self.missed_targets.compute()
        outflows = self.preassignment_outflows.compute()
        self.log("TargetAssignments/Missed Targets", missed_targets, reduce_fx="sum")
        self.log("TargetAssignments/Number of Outflows", outflows, reduce_fx="sum")
        # Per step: the mean dynamic k, the mean number of positives per target and the mean IoU of the positives.
        #   Under DDP, these (and their epoch means) are those of rank 0: without sync_dist, as a collective in this
        #   data-dependent branch would deadlock when one rank has no values
        stats = {key: torch.cat(values) for key, values in self._assignment_stats.items() if values}
        names = {"k": "Dynamic k", "positives": "Positives per Target", "iou": "IoU of Positives"}
        for key, values in stats.items():
            if values.numel() > 0:
                self.log(
                    f"TargetAssignments/{names[key]}",
                    values.float().mean(),
                    on_step=True,
                    on_epoch=True,
                    batch_size=values.numel(),
                )
        self._assignment_stats = {key: [] for key in self._assignment_stats}

    @staticmethod
    def _flatten_output_channels_last(output: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        # Flatten the last 2 dimensions of all predictions featuremaps, swap dimensions  and concatenate
        output_flat = {}
        for head, layers in output.items():
            output_flat[head] = torch.cat([x.flatten(start_dim=2).transpose(-2, -1) for x in layers.values()], dim=-2)
        return output_flat

    def get_losses(
        self,
        output: dict[
            Literal["class", "attribute", "center", "wlh", "orientation", "velocity", "vfl"], dict[str, torch.Tensor]
        ],
        targets: list[Targets],
        ego_velocities: list[torch.Tensor],
        frustum_assignments: list[dict[str, torch.Tensor] | None] | None = None,
    ) -> dict[str, torch.Tensor]:
        output = self._flatten_output_channels_last(output=output)

        targets_indices = []
        indices = []
        foreground = []
        targets_label = []
        targets_attribute = []
        targets_iou = []
        batch_size = output["class"].shape[0]
        # Decode boxes, assign targets and build target tensors without autograd (losses read raw `output` below)
        with torch.no_grad():
            feat_center_decoded = sph_to_cart_torch(
                self._decode_center(output["center"], radial_anchor=output.get("radial_anchor"))
            )
            feat_wlh_decoded = self._decode_wlh(output["wlh"])
            feat_orientation_decoded = self._decode_orientation(output["orientation"])

            feat_corners = get_corners_3d(
                centers=feat_center_decoded,
                wlh=feat_wlh_decoded,
                orientation=feat_orientation_decoded,
            )

            all_target_labels = [self._one_hot(t["class"], self.annotations.n_classes) for t in targets]
            all_target_corners = [get_corners_3d(t["center"], t["wlh"], t["orientation"]) for t in targets]
            if self.target_assignment.strategy == "points_in_box":
                assigned = [
                    self._assign_points_in_box(
                        targets=targets[i],
                        assignment=frustum_assignments[i] if frustum_assignments is not None else None,
                    )
                    for i in range(batch_size)
                ]
            else:
                assigned = self._assign_target_index_to_features(
                    targets=targets,
                    target_labels=all_target_labels,
                    target_corners=all_target_corners,
                    feat_labels=output["class"],
                    feat_centers=feat_center_decoded,
                    feat_corners=feat_corners,
                )
            for i in range(batch_size):
                index, target_labels, target_corners = assigned[i], all_target_labels[i], all_target_corners[i]
                indices.append(index)
                fg = torch.ge(index, 0)
                foreground.append(fg)
                target_indices = index[fg]
                targets_indices.append(target_indices)

                if target_labels.numel() == 0:
                    targets_label.append(target_labels.new_full(index.shape + (self.annotations.n_classes,), 0).float())
                    targets_attribute.append(
                        targets[i]["attribute"].new_full(index.shape + (self.annotations.n_attributes,), 0).float()
                    )
                    targets_iou.append(target_labels.new_full(index.shape + (self.annotations.n_classes,), 0).float())
                    continue

                target_labels = target_labels[index, :]
                target_labels[~fg, :] = 0
                targets_label.append(target_labels)
                targets_attribute.append(self._one_hot(targets[i]["attribute"], self.annotations.n_attributes, index))
                iou = torch.zeros_like(index, dtype=torch.float)
                iou[fg] = iou_vol_3d(feat_corners[i, fg, ...], target_corners[target_indices, ...])[0]
                if self.trainer.training:
                    self._assignment_stats["positives"].append(
                        torch.bincount(target_indices, minlength=targets[i]["class"].shape[0])
                    )
                    self._assignment_stats["iou"].append(iou[fg])
                # Take the one-hot encoded and broadcasted target labels from this sample and scale with the IoU
                targets_iou.append(targets_label[-1] * iou[:, None])

            foreground = torch.stack(foreground, dim=0)
            foreground_idx = foreground.nonzero()[:, 1]
            targets_label = torch.stack(targets_label, dim=0)
            targets_attribute = torch.stack(targets_attribute, dim=0)
            targets_iou = torch.stack(targets_iou, dim=0)

        self._log_featuremap_assignments(foreground_idx)

        # Evaluate the losses that are applied to the entire featuremap (class/attribute/IoU)
        losses = {
            "class": sigmoid_focal_loss(output["class"], targets_label, reduction="sum", **self.losses.label.kwargs),
            "attribute": sigmoid_focal_loss(
                output["attribute"], targets_attribute, reduction="sum", **self.losses.attribute.kwargs
            ),
            "vfl": vfl(output["vfl"], targets_iou, reduction="sum", **self.losses.vfl.kwargs),
        }

        # Evaluate the losses that are applied only to the foreground (center/wlh/orientation/velocity)
        if len(foreground_idx) != 0:
            # Evaluate the loss imposed on the center coordinate
            losses.update(
                self._loss_center(
                    predictions_center_fg=output["center"][foreground, ...],
                    foreground_idx=foreground_idx,
                    targets_center=[t["center"] for t in targets],
                    targets_indices_fg=targets_indices,
                    radial_anchor_fg=output["radial_anchor"][foreground, ...] if "radial_anchor" in output else None,
                )
            )
            # Evaluate the loss imposed on the size
            losses.update(
                self._loss_wlh(
                    predictions_wlh_fg=output["wlh"][foreground, ...],
                    targets_wlh=[t["wlh"] for t in targets],
                    targets_indices_fg=targets_indices,
                )
            )
            # Evaluate the loss imposed on the orientation
            losses.update(
                self._loss_orientation(
                    predictions_orientation_fg=output["orientation"][foreground, ...],
                    foreground_idx=foreground_idx,
                    targets_orientation=[t["orientation"] for t in targets],
                    targets_indices_fg=targets_indices,
                )
            )
            # Evaluate the loss imposed on the velocity
            losses.update(
                self._loss_velocity(
                    predictions_velocity_fg=output["velocity"][foreground, ...],
                    ego_velocities=ego_velocities,
                    foreground_idx=foreground_idx,
                    targets_velocity=[t["velocity"] for t in targets],
                    targets_indices_fg=targets_indices,
                )
            )

        n = max(1, len(foreground_idx))
        losses = {loss: value / n for loss, value in losses.items()}
        return losses  # NOQA: Expected type 'dict[Literal[...], torch.Tensor]', got 'dict[str, torch.Tensor]' instead

    def sum_losses(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        loss = []
        for key, val in losses.items():
            if key == "class":
                key = "label"
            loss_config = getattr(self.losses, key)
            if not loss_config.active or self.trainer.current_epoch < loss_config.from_epoch:
                continue
            loss.append(loss_config.weight * val)
        return torch.stack(loss, dim=0).sum(dim=0)

    @staticmethod
    def _subset_sample_mask(score: torch.Tensor, sample_mask: torch.Tensor, top_k: torch.Tensor) -> torch.Tensor:
        score = score.clone()
        score[~sample_mask] = 0
        sample_mask[score.argsort(descending=True)[top_k:]] = False
        return sample_mask

    @property
    def detection_levels(self) -> dict[Literal["names", "rule"], list[str] | str]:
        return {"names": list(self.strides), "rule": "the pyramid level whose head predicted the box"}

    @torch.no_grad()
    def get_detections(
        self,
        output: dict[
            Literal["class", "attribute", "center", "wlh", "orientation", "velocity", "vfl"], dict[str, torch.Tensor]
        ],
        ego_velocities: list[torch.Tensor],
    ) -> list[
        dict[
            Literal["score", "class", "attribute", "center", "wlh", "orientation", "velocity", "level", "feature"],
            torch.Tensor,
        ]
    ]:
        """
        Select confident outputs are detections and transform to the coordinate system of the training targets.
        :param output:
        :param ego_velocities:
        :return:
        """
        output = self._flatten_output_channels_last(output=output)

        score_vfl_factor = self.predictions.score_vfl_factor
        loss_config = self.losses.vfl
        if not loss_config.active or self.trainer.current_epoch < loss_config.from_epoch:
            score_vfl_factor = 0.0

        score = torch.sigmoid(output["class"] + score_vfl_factor * output["vfl"])
        batch_size = score.shape[0]

        # Get the indices of outputs that surpass the confidence threshold:
        # -> column 0: the sample index
        # -> column 1: the featuremap index
        # -> column 2: the class label index
        indices = torch.ge(score, self.predictions.score_threshold).nonzero().unbind(-1)

        # Subset the network outputs
        output = {head: tensor[indices[0], indices[1], ...] for head, tensor in output.items()}

        # Decode the box quantities
        attribute = output["attribute"]
        center = sph_to_cart_torch(
            self._decode_center(output["center"], idx_feat=indices[1], radial_anchor=output.get("radial_anchor"))
        )
        wlh = self._decode_wlh(output["wlh"])
        orientation = self._decode_orientation(output["orientation"], idx_feat=indices[1])
        # Broadcast the ego_velocities to match the subset of predictions
        n_per_sample = [torch.eq(indices[0], i).count_nonzero() for i, _ in enumerate(ego_velocities)]
        ego_velocity = torch.cat([v[None, :].repeat(n, 1) for v, n in zip(ego_velocities, n_per_sample)], dim=0)
        velocity = self._decode_velocity(output["velocity"], ego_velocity=ego_velocity, idx_feat=indices[1])
        level = torch.ge(indices[1][:, None], self._fm_idx_bounds_upper).sum(dim=-1)

        # Subset and flatten the score, now corresponds to the columns of indices
        score = score[indices]
        batch_detections = []
        for sample_index in range(batch_size):
            sample_detections = {}

            sample_mask = torch.eq(indices[0], sample_index)
            # Subset sample output to the configured number of top predictions that should be considered for NMS
            sample_mask = self._subset_sample_mask(score, sample_mask, top_k=torch.min(sample_mask.sum(), self.top_k))

            # Subset the sample subset by performing NMS and then selecting only the top duplicate-free detections
            boxes = get_corners_3d(
                centers=center[sample_mask, ...],
                wlh=wlh[sample_mask, ...],
                orientation=orientation[sample_mask, ...],
            )
            # Write NMS results directly to the sample mask
            sample_mask[sample_mask.clone()] = nms_3d(
                labels=indices[2][sample_mask],
                scores=score[sample_mask],
                boxes=boxes,
                iou_threshold=self.predictions.nms_threshold,
            )

            # Subset the duplicate-free outputs to the configured number of detections
            sample_mask = self._subset_sample_mask(score, sample_mask, torch.min(sample_mask.sum(), self.n_detections))

            # The score already corresponds to the detections subset
            sample_detections["score"] = score[sample_mask]
            # The class and center are in the intermediate sample top subset format
            sample_detections["class"] = indices[2][sample_mask]
            sample_detections["center"] = center[sample_mask, ...]
            # The remaining quantities are the subset of the network output that surpasses the initial score threshold
            sample_detections["attribute"] = attribute[sample_mask, ...].max(dim=-1).indices
            sample_detections["wlh"] = wlh[sample_mask, ...]
            sample_detections["orientation"] = orientation[sample_mask, ...]
            sample_detections["velocity"] = velocity[sample_mask, ...]
            sample_detections["level"] = level[sample_mask]
            sample_detections["feature"] = indices[1][sample_mask]

            batch_detections.append(sample_detections)

        return batch_detections  # NOQA: Cannot infer return type Tensor in the above lines

    def _writes_logs(self) -> bool:
        """Whether the loggers write the values logged in this training step (every `log_every_n_steps`-th step)"""
        # pylint: disable=protected-access
        # With gradient accumulation, should_update_logs holds for every batch of the optimizer step that is written,
        #   but Lightning writes only after its last batch: aggregate until then
        return self.trainer._logger_connector.should_update_logs and not self.trainer.fit_loop._should_accumulate()

    def _post_loss(self, step_output, batch, mode: Literal["train", "val"]):
        if mode != "train":
            # The epoch mean over the batches of all ranks (each one validates its shard of the split)
            for key, value in step_output["losses"].items():
                self.log(f"Loss/{key}/{mode}", value, batch_size=len(batch["metadata"]), sync_dist=True)
            return
        # Lightning writes only every log_every_n_steps-th step: log the mean over the steps since the last write
        for key, value in step_output["losses"].items():
            self._train_losses.setdefault(key, []).append(value.detach())
        if not self._writes_logs():
            return
        n_steps = len(next(iter(self._train_losses.values())))
        for key, values in self._train_losses.items():
            self.log(f"Loss/{key}/train", torch.stack(values).mean(), batch_size=n_steps * len(batch["metadata"]))
        self._train_losses = {}

    @torch.no_grad()
    def frame_inputs(self, batch, i: int, outputs) -> tuple[torch.Tensor, Targets | None, dict | None]:
        """
        The (normalized) points, the targets and the detections of sample i of a batch, for the logging of frames
        (point_frustums.logging.LogFrames). The training steps return no detections: decoded here from the network
        output (for the whole batch, which is fine at the rate frames are logged).
        """
        detections = outputs.get("detections") if isinstance(outputs, dict) else None
        if detections is None and isinstance(outputs, dict) and "network_output" in outputs:
            ego_velocities = [sample["velocity"] for sample in batch["metadata"]]
            detections = self.get_detections(output=outputs["network_output"], ego_velocities=ego_velocities)
        targets = batch.get("targets")
        return (
            batch["lidar"]["LIDAR_TOP"][i],
            targets[i] if targets is not None else None,
            detections[i] if detections is not None else None,
        )

    @torch.no_grad()
    def frame_frustums(self, points: torch.Tensor, detections: dict | None) -> Frustums:
        """
        What the encoder bins of a frame and the featuremap cell that predicted each of its detections, for the frustum
        view (point_frustums.logging.frustums). PointPillars has no frustums: it does not share this.
        :param points: The de-normalized points on the CPU
        :param detections: Of `get_detections`, on the CPU
        """
        d = self.discretization
        stats, count = frustum_statistics(points, self.model.backbone.lidar)
        cells = None
        if detections is not None:
            # A cell spans the stride of its level around its center (in frustums; the strides are polar, azimuthal)
            strides = torch.tensor(list(self.strides.values()), dtype=torch.float32)[detections["level"]].flip(-1)
            centers = self.feat_rfs_centers.float().cpu()[detections["feature"]]
            delta = torch.tensor([d.delta_azi, d.delta_pol]).rad2deg()
            cells = torch.cat(
                (torch.tensor([d.fov_azi_deg[0], d.fov_pol_deg[0]]) + centers * delta, strides * delta), 1
            )
        grid = {
            "azimuth_deg": list(d.fov_azi_deg),
            "polar_deg": list(d.fov_pol_deg),
            "splits": [d.n_splits_azi, d.n_splits_pol],
        }
        return Frustums(stats=stats, count=count, grid=grid, min_range=MIN_RANGE, cells=cells)

    TRAIN_STEP_OUTPUT = dict[Literal["loss", "losses", "network_output"], Any]

    def training_step(self, batch, batch_idx) -> TRAIN_STEP_OUTPUT:
        network_output = self.model(lidar=batch.get("lidar"), camera=batch.get("camera"), radar=batch.get("radar"))
        # Put the EGO velocity per sample into a list
        ego_velocities = [sample["velocity"] for sample in batch["metadata"]]
        # Evaluate the losses and sum
        losses = self.get_losses(
            output=network_output,
            targets=batch.get("targets"),
            ego_velocities=ego_velocities,
            frustum_assignments=[sample.get("frustum_assignment") for sample in batch["metadata"]],
        )
        losses["sum"] = self.sum_losses(losses)
        return {"loss": losses["sum"], "losses": losses, "network_output": network_output}

    def on_train_batch_end(self, outputs: TRAIN_STEP_OUTPUT, batch: Any, batch_idx: int):
        self._post_loss(step_output=outputs, batch=batch, mode="train")
        ego_velocities = [sample["velocity"] for sample in batch["metadata"]]
        # Extract the detections from the network output and decode; the train metrics are evaluated over all steps
        #   since the last write of the loggers
        detections = self.get_detections(output=outputs["network_output"], ego_velocities=ego_velocities)
        self.nds_train.update(detections, batch["targets"])
        if self._writes_logs():
            nds = self.nds_train.compute()
            self.log_dict(self.nds_train.log_dict(nds, mode="train"), batch_size=len(batch["metadata"]))
            del nds
            self.nds_train.reset()
        # Release the MPS cache last (see BaseRuntime), after the detections of this batch were evaluated
        super().on_train_batch_end(outputs, batch, batch_idx)

    VAL_STEP_OUTPUT = dict[Literal["losses", "detections", "network"], Any]

    def validation_step(self, batch, batch_idx) -> VAL_STEP_OUTPUT:
        network_output = self.model(lidar=batch.get("lidar"), camera=batch.get("camera"), radar=batch.get("radar"))
        # Put the EGO velocity per sample into a list
        ego_velocities = [sample["velocity"] for sample in batch["metadata"]]
        # Evaluate the losses and sum
        losses = self.get_losses(
            output=network_output,
            targets=batch.get("targets"),
            ego_velocities=ego_velocities,
            frustum_assignments=[sample.get("frustum_assignment") for sample in batch["metadata"]],
        )
        losses["sum"] = self.sum_losses(losses)
        detections = self.get_detections(output=network_output, ego_velocities=ego_velocities)
        self.nds_val.update(batch_detections=detections, batch_targets=batch["targets"])
        self.nds_val_range.update(batch_detections=detections, batch_targets=batch["targets"])
        return {"losses": losses, "detections": detections}

    def on_validation_batch_end(self, outputs: VAL_STEP_OUTPUT, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        self._post_loss(step_output=outputs, batch=batch, mode="val")
        super().on_validation_batch_end(outputs, batch, batch_idx, dataloader_idx)

    def on_validation_epoch_end(self) -> None:
        # compute() gathers the states of all ranks, so the values (and the checkpoint monitor) agree on every rank
        nds = self.nds_val.compute()
        self.log_dict(self.nds_val.log_dict(nds, mode="val"), on_epoch=True)
        self.nds_val.reset()
        nds = self.nds_val_range.compute()
        self.log_dict(self.nds_val_range.log_dict(nds, mode="val"), on_epoch=True)
        self.nds_val_range.reset()

    def test_step(self, batch, batch_idx):
        pass

    def _warmup_factor(self, step: int) -> float:
        return min(1.0, (step + 1) / self.warmup_steps) if self.warmup_steps > 0 else 1.0

    def muon_parameters(self) -> list[nn.Parameter]:
        """The hidden weight matrices updated by Muon: all linear and convolution weights except those of the input
        layer (the first linear layer of the lidar backbone) and of the output layers of the heads (the last module of
        each head), which stay with AdamW as in the reference implementation."""
        excluded = set()
        first = next(m for m in self.model.backbone.modules() if isinstance(m, (nn.Linear, nn.Conv2d)))
        excluded.update(id(p) for p in first.parameters())
        for head in (*self.model.head.head_classification, *self.model.head.head_regression):
            excluded.update(id(p) for p in head[-1].parameters())
        # Only the weights of linear and convolution layers: other matrices such as the row queries of the TFE (an
        # embedding table) stay with AdamW
        weights = [m.weight for m in self.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
        return [p for p in weights if id(p) not in excluded]

    def configure_optimizers(self, *args, **kwargs):
        weight_decay = getattr(self, "weight_decay", 0.01)
        if self.optimizer_name == "muon":
            muon = self.muon_parameters()
            muon_ids = {id(p) for p in muon}
            groups = [
                {"params": muon, "use_muon": True},
                {"params": [p for p in self.parameters() if id(p) not in muon_ids], "use_muon": False},
            ]
            optimizer = MuonAdamW(groups, lr=self.lr, weight_decay=weight_decay)
        else:
            optimizer = optim.AdamW(params=self.parameters(), lr=self.lr, weight_decay=weight_decay, amsgrad=False)
        if self.lr_schedule == "one_cycle":
            # The optimizer steps of the whole fit: the batches per rank (the sampler is sharded under DDP) by
            #   accumulate_grad_batches (rounded up), limit_train_batches and max_steps
            lr_scheduler = optim.lr_scheduler.OneCycleLR(
                optimizer=optimizer,
                max_lr=self.lr,
                total_steps=self.trainer.estimated_stepping_batches,
                div_factor=50,
                final_div_factor=self.final_div_factor,
            )
        elif self.lr_schedule == "constant":
            lr_scheduler = optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=self._warmup_factor)
        else:
            raise ValueError(f"Unknown lr_schedule '{self.lr_schedule}'")
        lr_scheduler_config = {
            "scheduler": lr_scheduler,
            "interval": "step",
        }
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    def _define_metrics(self) -> None:
        """Tell the loggers that take it (expmgr's) which direction of the detection metrics is better"""
        for logger in self.trainer.loggers:
            if hasattr(logger, "define_metrics"):
                logger.define_metrics(self.nds_val.better() | self.nds_val_range.better())

    def on_train_start(self) -> None:
        self._define_metrics()
        # On resumption, the optimizer and scheduler states restore the learning rate of the checkpoint; apply the
        #   configured one instead so that a resumed run can continue with a different (e.g. decayed) learning rate
        if self.lr_schedule != "constant":
            return
        for config in self.trainer.lr_scheduler_configs:
            scheduler = config.scheduler
            scheduler.base_lrs = [self.lr] * len(scheduler.base_lrs)
            for group in scheduler.optimizer.param_groups:
                group["initial_lr"] = self.lr
                # LambdaLR sets lr = base_lr * lr_lambda(last_epoch) on each step
                group["lr"] = self.lr * self._warmup_factor(scheduler.last_epoch)

    def use_ema_weights(self) -> None:
        """Swap EMA shadow parameters into self.model when EMA is enabled."""
        if self._ema is not None:
            self._ema.apply(self.model)

    def restore_live_weights(self) -> None:
        """Restore live training parameters after use_ema_weights()."""
        if self._ema is not None:
            self._ema.restore(self.model)

    def on_before_zero_grad(self, optimizer) -> None:
        # Runs once per optimizer step (after step, before zero_grad), even under gradient accumulation
        if self._ema is not None:
            self._ema.update(self.model)

    def on_validation_start(self) -> None:
        self.use_ema_weights()

    def on_validation_end(self) -> None:
        self.restore_live_weights()

    def on_test_start(self) -> None:
        self.use_ema_weights()

    def on_test_end(self) -> None:
        self.restore_live_weights()

    def on_predict_start(self) -> None:
        self.use_ema_weights()

    def on_predict_end(self) -> None:
        self.restore_live_weights()
