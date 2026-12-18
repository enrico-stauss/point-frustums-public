from functools import partial
from math import pi
from unittest.mock import Mock

import torch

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


class TestPointFrustumsLosses:
    # Instantiate the mocking object
    module_mock = Mock()
    # Define the config to use for the mocked PointFrustums model
    #   -> 2 layers with 2 blocks each and downsampling in both directions
    #   -> Heads with 4 convolutional layers
    #   -> Discretization azimuthal [-180, 180]: 8 splits and polar [60, 100]: 4 splits
    #   -> A stride of 2 for the first layer and 4 for the second layer
    layer_config_kwargs = {"n_channels": 1, "downsampling_horizontal": True, "downsampling_vertical": True}
    module_mock.fpn_layers = {
        "l0": ConfigFPNLayer(n_blocks=2, **layer_config_kwargs),
        "l1": ConfigFPNLayer(n_blocks=2, **layer_config_kwargs),
    }
    module_mock.fpn_extra_layers = {}
    module_mock.model.head.n_convolutions_classification = 4
    module_mock.model.head.n_convolutions_regression = 4
    module_mock.discretization = ConfigDiscretize(
        n_splits_pol=4, n_splits_azi=8, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100)
    )
    module_mock.strides = {"l0": (2, 2), "l1": (4, 4)}

    # Patch the properties to access the angular receptive field center coordinates
    module_mock._evaluate_receptive_fields = partial(PointFrustums._evaluate_receptive_fields, self=module_mock)
    module_mock.register_buffer = partial(setattr, module_mock)
    fm_params = PointFrustums._register_featuremap_parametrization(module_mock)
    module_mock.feature_vectors_angular_centers = module_mock.feat_center_pol_azi

    layer_sizes = fm_params.layer_sizes_flat
    angular_centers = module_mock.feature_vectors_angular_centers.split_with_sizes(layer_sizes, dim=0)

    module_mock._broadcast_targets = PointFrustums._broadcast_targets
    module_mock._encode_center = partial(PointFrustums._encode_center, module_mock)
    module_mock.losses.center_radial.kwargs = {}
    module_mock.losses.center_polar.kwargs = {}
    module_mock.losses.center_azimuthal.kwargs = {}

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
    """Autograd boundaries of PointFrustums.get_detections, get_losses and training_step."""

    @staticmethod
    def _make_runtime() -> Mock:
        m = Mock()
        layer_cfg = {"n_channels": 1, "downsampling_horizontal": True, "downsampling_vertical": True}
        m.fpn_layers = {
            "l0": ConfigFPNLayer(n_blocks=2, **layer_cfg),
            "l1": ConfigFPNLayer(n_blocks=2, **layer_cfg),
        }
        m.fpn_extra_layers = {}
        m.model.head.n_convolutions_classification = 2
        m.model.head.n_convolutions_regression = 2
        m.discretization = ConfigDiscretize(
            n_splits_pol=4, n_splits_azi=8, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 100)
        )
        m.strides = {"l0": (2, 2), "l1": (4, 4)}
        m._evaluate_receptive_fields = partial(PointFrustums._evaluate_receptive_fields, self=m)
        m.register_buffer = partial(setattr, m)
        m.featuremap_parametrization = PointFrustums._register_featuremap_parametrization(m)
        m.feature_vectors_angular_centers = m.feat_center_pol_azi
        m.device = torch.device("cpu")
        m.annotations.n_classes = 3
        m.annotations.n_attributes = 2
        m.predictions = Predictions(score_vfl_factor=0.3, score_threshold=0.1, top_k=10, n_detections=5)
        m.top_k = torch.tensor(m.predictions.top_k)
        m.n_detections = torch.tensor(m.predictions.n_detections)
        m.losses = Losses(label=Loss(), attribute=Loss(), vfl=Loss())
        m.target_assignment = TargetAssignment(strategy="optimal_transport")
        m.trainer.current_epoch = 0
        m.trainer.training = False

        m._flatten_output_channels_last = PointFrustums._flatten_output_channels_last
        m._subset_sample_mask = PointFrustums._subset_sample_mask
        m._one_hot = PointFrustums._one_hot
        m._broadcast_targets = PointFrustums._broadcast_targets
        m._encode_center = partial(PointFrustums._encode_center, m)
        m._decode_center = partial(PointFrustums._decode_center, m)
        m._encode_wlh = PointFrustums._encode_wlh
        m._decode_wlh = PointFrustums._decode_wlh
        m._encode_orientation = partial(PointFrustums._encode_orientation, m)
        m._decode_orientation = partial(PointFrustums._decode_orientation, m)
        m._encode_velocity = partial(PointFrustums._encode_velocity, m)
        m._decode_velocity = partial(PointFrustums._decode_velocity, m)
        m._loss_center = partial(PointFrustums._loss_center, m)
        m._loss_wlh = partial(PointFrustums._loss_wlh, m)
        m._loss_orientation = partial(PointFrustums._loss_orientation, m)
        m._loss_velocity = partial(PointFrustums._loss_velocity, m)
        m._log_featuremap_assignments = Mock()
        m.get_losses = partial(PointFrustums.get_losses, m)
        m.sum_losses = partial(PointFrustums.sum_losses, m)
        return m

    @staticmethod
    def _make_network_output(requires_grad: bool = True) -> dict[str, dict[str, torch.Tensor]]:
        # l0 is 2x4 (8 nodes), l1 is 1x2 (2 nodes) -> 10 nodes total
        shapes = {"l0": (1, 2, 4), "l1": (1, 1, 2)}

        def make(channels: int, fill: float) -> dict[str, torch.Tensor]:
            out = {}
            for layer, (b, h, w) in shapes.items():
                t = torch.full((b, channels, h, w), fill, dtype=torch.float32)
                if requires_grad:
                    t.requires_grad_(True)
                out[layer] = t
            return out

        center = {}
        orientation = {}
        for layer, (b, h, w) in shapes.items():
            c = torch.zeros((b, 3, h, w), dtype=torch.float32)
            c[:, 0, :, :] = 10.0  # radial distance > 0
            # Non-degenerate 6D orientation (first two columns of identity)
            o = torch.zeros((b, 6, h, w), dtype=torch.float32)
            o[:, 0, :, :] = 1.0
            o[:, 4, :, :] = 1.0
            if requires_grad:
                c.requires_grad_(True)
                o.requires_grad_(True)
            center[layer] = c
            orientation[layer] = o

        return {
            "class": make(3, 2.0),  # sigmoid(2.0) > 0.1 so detections pass threshold
            "attribute": make(2, 0.5),
            "vfl": make(3, 1.0),
            "center": center,
            "wlh": make(3, 0.5),
            "orientation": orientation,
            "velocity": make(2, 0.25),
        }

    @staticmethod
    def _make_targets() -> list[dict[str, torch.Tensor]]:
        return [
            {
                "class": torch.tensor([1], dtype=torch.long),
                "attribute": torch.tensor([0], dtype=torch.long),
                "center": torch.tensor([[10.0, 1.0, 0.5]], dtype=torch.float32),
                "wlh": torch.tensor([[2.0, 4.0, 1.5]], dtype=torch.float32),
                "orientation": torch.eye(3, dtype=torch.float32).unsqueeze(0),
                "velocity": torch.tensor([[1.0, -0.5, 0.0]], dtype=torch.float32),
            }
        ]

    def test_get_detections_does_not_build_autograd_graph(self):
        """Ensure that get_detections returns detached tensors with no autograd graph when grad is enabled."""
        m = self._make_runtime()
        output = self._make_network_output(requires_grad=True)
        ego_velocities = [torch.tensor([0.5, 0.0, 0.0], dtype=torch.float32)]

        with torch.enable_grad():
            detections = PointFrustums.get_detections(m, output=output, ego_velocities=ego_velocities)

        assert len(detections) == 1
        assert detections[0]["score"].numel() > 0
        for key, tensor in detections[0].items():
            assert not tensor.requires_grad, f"detection[{key!r}] unexpectedly requires_grad"
            assert tensor.grad_fn is None, f"detection[{key!r}] unexpectedly has grad_fn={tensor.grad_fn}"

    def test_get_losses_decodes_boxes_without_autograd_and_preserves_loss_gradients(self, monkeypatch):
        """Ensure that get_losses decodes boxes for assignment and IoU without autograd while keeping loss gradients."""
        m = self._make_runtime()
        output = self._make_network_output(requires_grad=True)
        targets = self._make_targets()
        ego_velocities = [torch.tensor([0.5, 0.0, 0.0], dtype=torch.float32)]

        recorded: dict[str, tuple[bool, object]] = {}

        def fake_assign(*, feat_centers, feat_corners, **_kwargs):
            recorded["assign_feat_centers"] = (feat_centers.requires_grad, feat_centers.grad_fn)
            recorded["assign_feat_corners"] = (feat_corners.requires_grad, feat_corners.grad_fn)
            index = torch.full((m.featuremap_parametrization.total_size,), -1, dtype=torch.long)
            index[0] = 0
            return [index]

        m._assign_target_index_to_features = fake_assign

        real_iou_vol_3d = pf_module.iou_vol_3d

        def spy_iou_vol_3d(boxes_1, boxes_2, *args, **kwargs):
            recorded["iou_boxes_1"] = (boxes_1.requires_grad, boxes_1.grad_fn)
            return real_iou_vol_3d(boxes_1, boxes_2, *args, **kwargs)

        monkeypatch.setattr(pf_module, "iou_vol_3d", spy_iou_vol_3d)

        with torch.enable_grad():
            losses = PointFrustums.get_losses(m, output=output, targets=targets, ego_velocities=ego_velocities)
            total_loss = PointFrustums.sum_losses(m, losses)

        assert recorded["assign_feat_centers"] == (False, None)
        assert recorded["assign_feat_corners"] == (False, None)
        assert recorded["iou_boxes_1"] == (False, None)

        expected_losses = {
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
        assert set(losses) == expected_losses
        for name, val in losses.items():
            assert val.requires_grad, f"loss[{name!r}] lost requires_grad"

        total_loss.backward()
        for head, layers in output.items():
            assert layers["l0"].grad is not None, f"head {head!r} did not receive a gradient"
            assert torch.isfinite(layers["l0"].grad).all()
            assert layers["l0"].grad.abs().sum() > 0, f"head {head!r} received an all-zero gradient"

    def test_training_step_detaches_returned_network_output(self):
        """Ensure that training_step returns detached network_output tensors while keeping loss gradients intact."""
        m = self._make_runtime()
        leaves = self._make_network_output(requires_grad=True)

        def fake_model(**_kwargs):
            return {head: {layer: t * 1.0 for layer, t in layers.items()} for head, layers in leaves.items()}

        m.model = fake_model

        def fake_assign(**_kwargs):
            index = torch.full((m.featuremap_parametrization.total_size,), -1, dtype=torch.long)
            index[0] = 0
            return [index]

        m._assign_target_index_to_features = fake_assign
        batch = {
            "lidar": None,
            "targets": self._make_targets(),
            "metadata": [{"velocity": torch.tensor([0.5, 0.0, 0.0], dtype=torch.float32)}],
        }

        with torch.enable_grad():
            step_out = PointFrustums.training_step(m, batch=batch, batch_idx=0)

        assert step_out["loss"].requires_grad
        assert step_out["loss"].grad_fn is not None
        for name, val in step_out["losses"].items():
            assert not val.requires_grad, f"losses[{name!r}] still requires_grad"
            assert val.grad_fn is None, f"losses[{name!r}] still has grad_fn"
        for head, layers in step_out["network_output"].items():
            for layer, tensor in layers.items():
                assert not tensor.requires_grad, f"network_output[{head!r}][{layer!r}] still requires_grad"
                assert tensor.grad_fn is None, f"network_output[{head!r}][{layer!r}] still has grad_fn"

        step_out["loss"].backward()
        for head, layers in leaves.items():
            assert layers["l0"].grad is not None, f"leaf head {head!r} did not receive a gradient"
