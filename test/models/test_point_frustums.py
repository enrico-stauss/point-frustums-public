from functools import partial
from math import pi
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from point_frustums.config_dataclasses.fpn import ConfigFPNLayer
from point_frustums.config_dataclasses.point_frustums import (
    ConfigDiscretize,
    Loss,
    Losses,
    Predictions,
    TargetAssignment,
)
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch, sph_to_cart_torch
from point_frustums.geometry.rotation_matrix import random_rotation_matrix
from point_frustums.models import point_frustums as pf_module
from point_frustums.models.point_frustums import PointFrustums

# pylint: disable=protected-access


class TestPointFrustumsCoders:
    n = 1000
    module_mock = Mock()
    module_mock.feature_vectors_angular_centers = torch.arange(0, 2 * n).reshape((n, 2)) / n
    module_mock.discretization.delta_pol = 0.01
    module_mock.discretization.delta_azi = 0.01

    def test_center_coder(self):
        points_cartesian: torch.Tensor = torch.rand((self.n, 3))
        points_spherical = cart_to_sph_torch(points_cartesian)
        points_encoded = PointFrustums._encode_center(self.module_mock, points_spherical)
        points_decoded = PointFrustums._decode_center(self.module_mock, points_encoded)
        assert torch.allclose(points_spherical, points_decoded, atol=1e-6)

    def test_velocity_coder(self):
        ego_velocity = torch.rand(1, 3).repeat((self.n, 1))
        velocities_cartesian: torch.Tensor = torch.rand((self.n, 3))
        velocities_encoded = PointFrustums._encode_velocity(self.module_mock, velocities_cartesian, ego_velocity)
        velocities_decoded = PointFrustums._decode_velocity(self.module_mock, velocities_encoded, ego_velocity)
        assert torch.allclose(velocities_cartesian[:, [0, 1]], velocities_decoded, atol=1e-6)

    def test_orientation_coder(self):
        rotation_matrices = random_rotation_matrix(self.n)
        orientation_encoded = PointFrustums._encode_orientation(self.module_mock, rotation_matrices)
        orientation_decoded = PointFrustums._decode_orientation(self.module_mock, orientation_encoded)
        assert torch.allclose(rotation_matrices, orientation_decoded, atol=1e-6)

    def test_wlh_coder(self):
        wlh = torch.rand((self.n, 3))
        wlh_encoded = PointFrustums._encode_wlh(wlh)
        wlh_decoded = PointFrustums._decode_wlh(wlh_encoded)
        assert torch.allclose(wlh, wlh_decoded, atol=1e-6)


def _runtime_mock() -> Mock:
    """Shared 2-layer PointFrustums mock (8x4 frustums, strides 2 and 4 -> 10 feature vectors)."""
    m = Mock()
    layer_cfg = {"n_channels": 1, "downsampling_horizontal": True, "downsampling_vertical": True}
    m.fpn_layers = {
        "l0": ConfigFPNLayer(n_blocks=2, **layer_cfg),
        "l1": ConfigFPNLayer(n_blocks=2, **layer_cfg),
    }
    m.fpn_extra_layers = {}
    m.model.head.n_convolutions_classification = 4
    m.model.head.n_convolutions_regression = 4
    m.discretization = ConfigDiscretize(n_splits_pol=4, n_splits_azi=8, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100))
    m.strides = {"l0": (2, 2), "l1": (4, 4)}
    m._evaluate_receptive_fields = partial(PointFrustums._evaluate_receptive_fields, self=m)
    m.register_buffer = partial(setattr, m)
    m.featuremap_parametrization = PointFrustums._register_featuremap_parametrization(m)
    PointFrustums._register_featuremap_bounds(m)
    m.feature_vectors_angular_centers = m.feat_center_pol_azi
    m.device = torch.device("cpu")
    m.annotations.n_classes, m.annotations.n_attributes = 3, 2
    m.predictions = Predictions(score_vfl_factor=0.3, score_threshold=0.1, top_k=10, n_detections=5)
    m.top_k, m.n_detections = torch.tensor(10), torch.tensor(5)
    m.losses = Losses(
        label=Loss(), attribute=Loss(), vfl=Loss(), center_radial=Loss(), center_polar=Loss(), center_azimuthal=Loss()
    )
    m.target_assignment = TargetAssignment(strategy="optimal_transport")
    m.trainer.current_epoch, m.trainer.training = 0, False
    for name in (
        "_encode_center",
        "_decode_center",
        "_encode_orientation",
        "_decode_orientation",
        "_encode_velocity",
        "_decode_velocity",
        "_loss_center",
        "_loss_wlh",
        "_loss_orientation",
        "_loss_velocity",
    ):
        setattr(m, name, partial(getattr(PointFrustums, name), m))
    for name in (
        "_flatten_output_channels_last",
        "_subset_sample_mask",
        "_one_hot",
        "_broadcast_targets",
        "_encode_wlh",
        "_decode_wlh",
    ):
        setattr(m, name, getattr(PointFrustums, name))
    return m


class TestPointFrustumsLosses:
    module_mock = _runtime_mock()

    def test_center_los(self):
        """
        Test that the center loss equals zero for a well-defined case of 3 targets, located in the upper-left and
        lower-right frustum of the PointFrustums mock.
        :return:
        """
        # Set the foreground_idx to decide where predictions were made
        #   -> the first index corresponds to the upper left of the pseudo image
        #   -> The input frustums are 45° (azimuthal) x 10° (polar) wide.
        #   -> Node k of a layer with stride s is centered on the input frustum s * k (the strided convolutions sample
        #      every s-th frustum), i.e. at the center of that frustum.
        #   -> l0 (stride 2, 4x2 nodes): index 0 is centered on the input frustum (0, 0) at [-7/8 pi, 65°] and index 7
        #      (row 1, column 3) on the input frustum (2, 6) at [5/8 pi, 85°].
        #   -> l1 (stride 4, 2x1 nodes): index 8 (the first of l1) is centered on the input frustum (0, 0) at
        #      [-7/8 pi, 65°].
        foreground_idx = torch.tensor([0, 7, 8], dtype=torch.long)
        # Create some sample predictions (relative to the frustum center) in the upper-left frustum for layer l0 and l1
        predictions = torch.tensor([[10, 0, 0], [5, 0, 0], [10, 0, 0]], dtype=torch.float)
        # Create some sample targets (in absolute, cartesian coordinates)
        targets = sph_to_cart_torch(
            torch.tensor(
                [
                    [10, torch.deg2rad(torch.tensor(65)), -7 / 8 * pi],  # upper-left (l0)
                    [10, torch.deg2rad(torch.tensor(65)), -7 / 8 * pi],  # upper-left (l1)
                    [5, torch.deg2rad(torch.tensor(85)), 5 / 8 * pi],  # lower-right (l0)
                ],
                dtype=torch.float,
            )
        )
        # Set the mapping from target indices to foreground predictions
        targets_indices_foreground = torch.tensor([0, 2, 1], dtype=torch.long)
        # Compute the loss
        losses = PointFrustums._loss_center(
            self.module_mock,
            predictions_center_fg=predictions,
            foreground_idx=foreground_idx,
            targets_center=[targets],
            targets_indices_fg=[targets_indices_foreground],
        )
        zero = torch.tensor(0.0)
        assert torch.allclose(losses["center_radial"], zero)
        assert torch.allclose(losses["center_polar"], zero)
        assert torch.allclose(losses["center_azimuthal"], zero)

        # Second case, the predictions were inaccurate, we'd expect all losses to be nozero
        predictions = torch.tensor([[11, 0.5, 0], [4, 0, 0.2], [10, 1, 0]], dtype=torch.float)
        losses = PointFrustums._loss_center(
            self.module_mock,
            predictions_center_fg=predictions,
            foreground_idx=foreground_idx,
            targets_center=[targets],
            targets_indices_fg=[targets_indices_foreground],
        )
        assert not torch.isclose(losses["center_radial"], zero).any()
        assert not torch.isclose(losses["center_polar"], zero).any()
        assert not torch.isclose(losses["center_azimuthal"], zero).any()

    def test_focal_loss_kwargs(self, monkeypatch):
        """Ensure that get_losses forwards losses.label.kwargs and losses.attribute.kwargs to sigmoid_focal_loss."""
        flat = {"class": torch.zeros(1, 2, 3), "attribute": torch.zeros(1, 2, 2), "vfl": torch.zeros(1, 2, 3)}
        flat.update({"center": None, "wlh": None, "orientation": None})
        mock = Mock()
        mock.annotations.n_classes, mock.annotations.n_attributes = 3, 2
        mock.target_assignment.strategy = "optimal_transport"
        mock.losses.label.kwargs = {"alpha": 0.75, "gamma": 3.0}
        mock.losses.attribute.kwargs = {"alpha": 0.1, "gamma": 0.5}
        mock.losses.vfl.kwargs = {}
        mock._flatten_output_channels_last.return_value = flat
        mock._one_hot.return_value = torch.empty(0, 3)
        mock._assign_target_index_to_features.return_value = [torch.tensor([-1, -1])]

        calls: list[tuple[torch.Tensor, dict]] = []

        def spy_focal_loss(inputs, _targets, **kwargs):
            calls.append((inputs, kwargs))
            return inputs.sum() * 0

        monkeypatch.setattr("point_frustums.models.point_frustums.sph_to_cart_torch", lambda x: x)
        monkeypatch.setattr("point_frustums.models.point_frustums.get_corners_3d", lambda *a, **kw: None)
        monkeypatch.setattr("point_frustums.models.point_frustums.sigmoid_focal_loss", spy_focal_loss)
        empty = torch.empty(0, dtype=torch.long)
        targets = [{"class": empty, "attribute": empty, "center": None, "wlh": None, "orientation": None}]
        PointFrustums.get_losses(mock, output={}, targets=targets, ego_velocities=[])

        assert len(calls) == 2
        assert calls[0][0] is flat["class"] and calls[0][1] == {"reduction": "sum", "alpha": 0.75, "gamma": 3.0}
        assert calls[1][0] is flat["attribute"] and calls[1][1] == {"reduction": "sum", "alpha": 0.1, "gamma": 0.5}


class TestPointsInBoxAssignment:
    """The points_in_box target assignment: from the frustums observing a target to the feature vectors."""

    module_mock = Mock()
    layer_config_kwargs = {"n_channels": 1, "downsampling_horizontal": True, "downsampling_vertical": False}
    module_mock.fpn_layers = {
        "l0": ConfigFPNLayer(n_blocks=1, n_channels=1, downsampling_horizontal=False, downsampling_vertical=False),
        "l1": ConfigFPNLayer(n_blocks=1, **layer_config_kwargs),
    }
    module_mock.fpn_extra_layers = {}
    module_mock.model.head.n_convolutions_classification = 1
    module_mock.model.head.n_convolutions_regression = 1
    # 8 azimuthal x 4 polar frustums; l0 has stride 1 (4x8 nodes), l1 the stride (1, 2) (4x4 nodes)
    module_mock.discretization = ConfigDiscretize(
        n_splits_pol=4, n_splits_azi=8, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100)
    )
    module_mock.strides = {"l0": (1, 1), "l1": (1, 2)}
    module_mock._evaluate_receptive_fields = partial(PointFrustums._evaluate_receptive_fields, self=module_mock)
    module_mock.register_buffer = partial(setattr, module_mock)
    module_mock.featuremap_parametrization = PointFrustums._register_featuremap_parametrization(module_mock)
    module_mock.device = torch.device("cpu")
    module_mock.trainer.training = False
    module_mock.target_assignment.level_ranges = {"l0": (0.0, 15.0), "l1": (15.0, 80.0)}

    def assign(self, centers, frustum, target, radial):
        assignment = {
            "frustum": torch.tensor(frustum),
            "target": torch.tensor(target),
            "radial": torch.tensor(radial, dtype=torch.float),
            "discretization": torch.tensor([8, 4, -180, 180, 60, 100]),
        }
        return PointFrustums._assign_points_in_box(self.module_mock, {"center": torch.tensor(centers)}, assignment)

    def test_layers_by_range_and_closest_point(self):
        # Target 0 at 10 m -> l0 (stride 1): the frustums 9 (row 1, column 1) and 10 map to the l0 nodes 9 and 10
        # Target 1 at 20 m -> l1 (stride 2, offset 32): the frustum 20 (row 2, column 4) maps to the node
        #   32 + 2 * 4 + 2 = 42, the frustum 21 (column 5) to the closest node column round(2.5) = 2 as well; target 2
        #   (also at 20 m) has a closer point in the frustum 21 and wins the node 42
        index = self.assign(
            centers=[[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]],
            frustum=[9, 10, 20, 21],
            target=[0, 0, 1, 2],
            radial=[9.0, 9.5, 19.0, 18.0],
        )
        assert index.shape == (32 + 16,)
        assert index[9] == 0 and index[10] == 0
        assert index[42] == 2
        assert (index >= 0).sum() == 3

    def test_azimuth_wraps_to_the_first_node(self):
        # The last column (7) is closest to the node column round(3.5) = 4 -> wraps to 0 on the 4 columns of l1
        index = self.assign(centers=[[20.0, 0.0, 0.0]], frustum=[7], target=[0], radial=[19.0])
        assert index[32 + 0] == 0


class TestPointFrustumsAutograd:
    """Autograd boundaries of PointFrustums.get_detections and get_losses."""

    @staticmethod
    def _sample_output() -> dict[str, dict[str, torch.Tensor]]:
        # l0 is 2x4 (8 nodes), l1 is 1x2 (2 nodes); constant values per channel with grad enabled
        specs = {
            "class": [2.0, 2.0, 2.0],
            "attribute": [0.5, 0.5],
            "vfl": [1.0, 1.0, 1.0],
            "center": [10.0, 0.0, 0.0],
            "wlh": [0.5, 0.5, 0.5],
            "orientation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "velocity": [0.25, 0.25],
        }
        shapes = {"l0": (1, 2, 4), "l1": (1, 1, 2)}
        return {
            head: {
                layer: torch.tensor(vals).view(1, -1, 1, 1).expand(b, -1, h, w).clone().requires_grad_(True)
                for layer, (b, h, w) in shapes.items()
            }
            for head, vals in specs.items()
        }

    def test_get_detections_does_not_build_autograd_graph(self):
        """Ensure that get_detections returns detached tensors with no autograd graph when grad is enabled."""
        m = _runtime_mock()
        with torch.enable_grad():
            detections = PointFrustums.get_detections(
                m, output=self._sample_output(), ego_velocities=[torch.tensor([0.5, 0.0, 0.0])]
            )

        assert len(detections) == 1 and detections[0]["score"].numel() > 0
        for key, tensor in detections[0].items():
            assert not tensor.requires_grad and tensor.grad_fn is None, f"detection[{key!r}] built autograd graph"

    def test_detections_name_the_level_that_predicted_them(self):
        """Ensure that a detection's level is the pyramid level of the feature vector it comes from."""
        m = _runtime_mock()
        m.predictions = Predictions(score_threshold=0.1, top_k=10, n_detections=10, nms_threshold=1.0)
        m.n_detections = torch.tensor(10)
        output = {head: {k: v.detach() for k, v in levels.items()} for head, levels in self._sample_output().items()}
        for head in ("class", "vfl"):
            output[head] = {k: torch.full_like(v, -10) for k, v in output[head].items()}
        # The last feature vector of l0 (index 7) and the first of l1 (index 8), each as a class of its own
        output["class"]["l0"][0, 0, 1, 3] = 2.0
        output["class"]["l1"][0, 1, 0, 0] = 1.0
        detections = PointFrustums.get_detections(m, output=output, ego_velocities=[torch.zeros(3)])[0]
        assert dict(zip(detections["class"].tolist(), detections["level"].tolist(), strict=True)) == {0: 0, 1: 1}

    def test_get_losses_decodes_boxes_without_autograd_and_preserves_loss_gradients(self, monkeypatch):
        """Ensure that get_losses decodes boxes for assignment and IoU without autograd while keeping loss gradients."""
        m = _runtime_mock()
        output = self._sample_output()
        targets = [
            {
                "class": torch.tensor([1]),
                "attribute": torch.tensor([0]),
                "center": torch.tensor([[10.0, 1.0, 0.5]]),
                "wlh": torch.tensor([[2.0, 4.0, 1.5]]),
                "orientation": torch.eye(3).unsqueeze(0),
                "velocity": torch.tensor([[1.0, -0.5, 0.0]]),
            }
        ]
        recorded: dict[str, tuple[bool, object]] = {}

        def fake_assign(*, feat_centers, feat_corners, **_kwargs):
            recorded["assign_centers"] = (feat_centers.requires_grad, feat_centers.grad_fn)
            recorded["assign_corners"] = (feat_corners.requires_grad, feat_corners.grad_fn)
            index = torch.full((m.featuremap_parametrization.total_size,), -1, dtype=torch.long)
            index[0] = 0
            return [index]

        m._assign_target_index_to_features = fake_assign
        real_iou = pf_module.iou_vol_3d

        def spy_iou(boxes_1, boxes_2, *args, **kwargs):
            recorded["iou_boxes"] = (boxes_1.requires_grad, boxes_1.grad_fn)
            return real_iou(boxes_1, boxes_2, *args, **kwargs)

        monkeypatch.setattr(pf_module, "iou_vol_3d", spy_iou)

        with torch.enable_grad():
            losses = PointFrustums.get_losses(
                m, output=output, targets=targets, ego_velocities=[torch.tensor([0.5, 0.0, 0.0])]
            )
            total_loss = PointFrustums.sum_losses(m, losses)

        assert recorded == {
            "assign_centers": (False, None),
            "assign_corners": (False, None),
            "iou_boxes": (False, None),
        }
        assert set(losses) == {
            "class",
            "attribute",
            "vfl",
            "center_radial",
            "center_polar",
            "center_azimuthal",
            "wlh",
            "orientation",
            "velocity",
        }
        assert all(v.requires_grad for v in losses.values())

        total_loss.backward()
        for head, layers in output.items():
            assert layers["l0"].grad is not None and torch.isfinite(layers["l0"].grad).all()
            assert layers["l0"].grad.abs().sum() > 0, f"head {head!r} received an all-zero gradient"


def test_top_k_and_n_detections_follow_device_moves():
    """Ensure that top_k and n_detections are non-persistent buffers that move with the module across devices."""

    class StubModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))
            discretize = ConfigDiscretize(
                n_splits_pol=4, n_splits_azi=8, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100)
            )
            layer = ConfigFPNLayer(n_blocks=1, n_channels=1, downsampling_horizontal=True, downsampling_vertical=True)
            self.backbone = SimpleNamespace(lidar=SimpleNamespace(discretize=discretize))
            self.neck = SimpleNamespace(
                fpn=SimpleNamespace(strides={"l0": (2, 2)}, layers={"l0": layer}, extra_layers={})
            )
            self.head = SimpleNamespace(n_convolutions_classification=1, n_convolutions_regression=1)

    module = PointFrustums(
        model=StubModel(),
        target_assignment=Mock(),
        losses=Mock(),
        predictions=Predictions(top_k=50, n_detections=10),
        logging=Mock(),
    )

    assert module.top_k.device.type == "cpu"
    assert module.n_detections.device.type == "cpu"
    assert int(module.top_k) == 50
    assert int(module.n_detections) == 10

    buffers = dict(module.named_buffers())
    assert "top_k" in buffers and "n_detections" in buffers
    assert "top_k" not in module.state_dict() and "n_detections" not in module.state_dict()

    module.to("meta")
    assert module.top_k.device.type == "meta"
    assert module.n_detections.device.type == "meta"
