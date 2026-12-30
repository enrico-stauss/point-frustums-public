from copy import deepcopy as deepcp

import pytest
import torch

from point_frustums.augmentations import RandomFlipHorizontal, RandomRotate, RandomScale, RandomTranslate
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.geometry.rotation_matrix import rotation_matrix_from_axis_angle

# The lidar channels are [x, y, z, intensity, timestamp, radial, polar, azimuthal]
MAPPING = {"x": 0, "y": 1, "z": 2, "azimuthal": 7}


def make_sample(n_boxes: int = 6, n_points_per_box: int = 50):
    """Boxes with a random yaw and points sampled inside of them, plus points in the surrounding."""
    torch.manual_seed(0)
    center = torch.cat([torch.rand(n_boxes, 2) * 60 - 30, torch.rand(n_boxes, 1) * 2 - 1], dim=1)
    wlh = torch.rand(n_boxes, 3) * 3 + 0.5
    yaw = torch.rand(n_boxes) * 2 * torch.pi - torch.pi
    orientation = rotation_matrix_from_axis_angle(axis=torch.tensor([[0, 0, 1.0]]).expand(n_boxes, 3), angle=yaw)
    # Points inside the boxes: in the box frame (x: length, y: width, z: height), rotated and moved to the center
    local = (torch.rand(n_boxes, n_points_per_box, 3) - 0.5) * 0.98 * wlh[:, None, [1, 0, 2]]
    inside = torch.einsum("bij,bnj->bni", orientation, local) + center[:, None, :]
    xyz = torch.cat([inside.reshape(-1, 3), torch.rand(500, 3) * 80 - 40], dim=0)
    lidar = torch.cat([xyz, torch.rand(xyz.shape[0], 2), cart_to_sph_torch(xyz)], dim=1)
    targets = {
        "class": torch.zeros(n_boxes, dtype=torch.long),
        "center": center,
        "wlh": wlh,
        "orientation": orientation,
        "attribute": torch.zeros(n_boxes, dtype=torch.long),
        # A velocity equal to the center vector must be transformed like the center
        "velocity": center.clone(),
    }
    metadata = {"velocity": center[0].clone()}
    return lidar, targets, metadata


def points_in_boxes(xyz: torch.Tensor, targets: dict) -> torch.Tensor:
    """[N, B] mask of the points that are inside each box."""
    local = torch.einsum("bji,nbj->nbi", targets["orientation"], xyz[:, None, :] - targets["center"][None])
    half_size = targets["wlh"][:, [1, 0, 2]] / 2
    return (local.abs() <= half_size[None]).all(dim=-1)


def apply(augmentation, lidar, targets, metadata):
    if hasattr(augmentation, "refresh"):
        augmentation.probability = 1.0
        augmentation.refresh()
    lidar_out, _, _, targets_out, metadata_out = augmentation(
        lidar={"LIDAR_TOP": lidar.clone()},
        camera=None,
        radar=None,
        targets={k: v.clone() for k, v in targets.items()},
        metadata={k: v.clone() for k, v in metadata.items() if isinstance(v, torch.Tensor)},
    )
    return lidar_out["LIDAR_TOP"], targets_out, metadata_out


AUGMENTATIONS = {
    "flip": lambda: RandomFlipHorizontal(apply_to=["lidar", "targets"], dimension_mapping_lidar=MAPPING, probability=1),
    "rotate": lambda: RandomRotate(apply_to=["lidar", "targets"], dimension_mapping_lidar=MAPPING, probability=1),
}


@pytest.mark.parametrize("name", AUGMENTATIONS)
def test_points_stay_in_their_boxes(name: str):
    lidar, targets, metadata = make_sample()
    mask = points_in_boxes(lidar[:, :3], targets)
    assert mask[:300].any(dim=1).all()
    for _ in range(5):
        lidar_aug, targets_aug, _ = apply(AUGMENTATIONS[name](), lidar, targets, metadata)
        # Each point is inside the same boxes as before; the box sizes and the range of the points do not change
        assert torch.equal(points_in_boxes(lidar_aug[:, :3], targets_aug), mask)
        torch.testing.assert_close(targets_aug["wlh"], targets["wlh"])
        torch.testing.assert_close(lidar_aug[:, 2:7], lidar[:, 2:7])
        # The orientation remains a proper rotation about the z-axis
        rot = targets_aug["orientation"]
        torch.testing.assert_close(rot @ rot.transpose(1, 2), torch.eye(3).expand_as(rot), atol=1e-5, rtol=0)
        torch.testing.assert_close(torch.linalg.det(rot), torch.ones(len(rot)), atol=1e-5, rtol=0)
        torch.testing.assert_close(rot[:, 2, 2], torch.ones(len(rot)), atol=1e-5, rtol=0)


@pytest.mark.parametrize("name", AUGMENTATIONS)
def test_spherical_coordinates_and_velocities_are_consistent(name: str):
    lidar, targets, metadata = make_sample()
    lidar_aug, targets_aug, metadata_aug = apply(AUGMENTATIONS[name](), lidar, targets, metadata)
    # The spherical coordinates match the transformed cartesian ones
    torch.testing.assert_close(lidar_aug[:, 5:], cart_to_sph_torch(lidar_aug[:, :3]), atol=1e-4, rtol=0)
    # Object and ego velocity are transformed like position vectors
    torch.testing.assert_close(targets_aug["velocity"], targets_aug["center"], atol=1e-5, rtol=0)
    torch.testing.assert_close(metadata_aug["velocity"], targets_aug["center"][0], atol=1e-5, rtol=0)
    if name == "flip":
        torch.testing.assert_close(targets_aug["center"], targets["center"] * torch.tensor([1.0, -1.0, 1.0]))
        # Applied twice, the flip is the identity
        lidar_twice, targets_twice, _ = apply(AUGMENTATIONS[name](), lidar_aug, targets_aug, metadata_aug)
        torch.testing.assert_close(lidar_twice, lidar)
        torch.testing.assert_close(targets_twice["orientation"], targets["orientation"], atol=1e-5, rtol=0)


# Create a sample point (x, y, z, intensity, timestamp, radial, polar, azimuthal) cloud with a few selected points.
PC = {
    "LIDAR_TOP": torch.tensor(
        [
            [50, 0, 0, 255, 0, 50, torch.pi / 2, 0],  # forward
            [0, 50, 0, 255, 0, 50, torch.pi / 2, torch.pi / 2],  # left
            [0, -50, 0, 255, 0, 50, torch.pi / 2, -torch.pi / 2],  # right
            [-50, 1e-8, 0, 255, 0, 50, torch.pi / 2, torch.pi],  # backward left
            [-50, -1e-8, 0, 255, 0, 50, torch.pi / 2, -torch.pi + 1e-6],  # backward right
        ],
        dtype=torch.float32,
    )
}
TARGETS = {
    "class": None,
    "attribute": None,
    "center": torch.tensor(
        [
            [15, 0, 0],
            [0, 10, 0],
            [20, 0, 0],
            [10, -1, 0],
        ],
        dtype=torch.float32,
    ),
    "wlh": None,
    "orientation": rotation_matrix_from_axis_angle(
        axis=torch.tensor([0, 0, 1], dtype=torch.float32)[None, :],
        angle=torch.tensor([0, 0, torch.pi / 2, torch.pi], dtype=torch.float32),
    ),
    "velocity": torch.tensor(
        [
            [3, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [-5, 0, 0],
        ],
        dtype=torch.float32,
    ),
}
METADATA = {"velocity": torch.tensor([5, 0, 0], dtype=torch.float32)}
AUGMENTATION_KWARGS = {
    "dimension_mapping_lidar": {
        "x": 0,
        "y": 1,
        "z": 2,
        "intensity": 3,
        "timestamp": 4,
        "radial": 5,
        "polar": 6,
        "azimuthal": 7,
    },
    "probability": 1.0,
    "apply_to": {"lidar", "targets"},
}


class TestRandomRotate:
    augmentation = RandomRotate(**AUGMENTATION_KWARGS)

    def test_no_rotation(self):
        """Ensure that a rotation by 0 changes nothing."""
        self.augmentation._angle = torch.tensor(0)
        self.augmentation._matrix = rotation_matrix_from_axis_angle(
            axis=self.augmentation._z_axis,
            angle=self.augmentation._angle,
        )[0, ...]
        lidar, _, _, targets, metadata = self.augmentation(deepcp(PC), None, None, deepcp(TARGETS), deepcp(METADATA))
        assert torch.allclose(lidar["LIDAR_TOP"], PC["LIDAR_TOP"])
        assert torch.allclose(targets["center"], TARGETS["center"])
        assert torch.allclose(targets["orientation"], TARGETS["orientation"])
        assert torch.allclose(targets["velocity"], TARGETS["velocity"])
        assert torch.allclose(metadata["velocity"], METADATA["velocity"])

    def test_rotation_by_pi_half(self):
        """Ensure that points, boxes and velocities turn to the left by 90 degrees."""
        self.augmentation._angle = torch.tensor(torch.pi / 2)
        self.augmentation._matrix = rotation_matrix_from_axis_angle(
            axis=self.augmentation._z_axis, angle=self.augmentation._angle
        )[0, ...]
        lidar, _, _, targets, metadata = self.augmentation(deepcp(PC), None, None, deepcp(TARGETS), deepcp(METADATA))

        pc_transformed = torch.tensor(
            [
                [0, 50, 0, 255, 0, 50, torch.pi / 2, torch.pi / 2],  # left
                [-50, 1e-8, 0, 255, 0, 50, torch.pi / 2, torch.pi],  # backward left
                [50, 0, 0, 255, 0, 50, torch.pi / 2, 0],  # forward
                [0, -50, 0, 255, 0, 50, torch.pi / 2, -torch.pi / 2],  # right
                [0, -50, 0, 255, 0, 50, torch.pi / 2, -torch.pi / 2],  # right
            ],
            dtype=torch.float32,
        )
        targets_transformed = {
            "class": None,
            "attribute": None,
            "center": torch.tensor(
                [
                    [0, 15, 0],
                    [-10, 0, 0],
                    [0, 20, 0],
                    [1, 10, 0],
                ],
                dtype=torch.float32,
            ),
            "wlh": None,
            "orientation": rotation_matrix_from_axis_angle(
                axis=torch.tensor([0, 0, 1], dtype=torch.float32)[None, :],
                angle=torch.tensor([0, 0, torch.pi / 2, torch.pi], dtype=torch.float32) + self.augmentation._angle,
            ),
            "velocity": torch.tensor(
                [
                    [0, 3, 0],
                    [0, 1, 0],
                    [-1, 0, 0],
                    [0, -5, 0],
                ],
                dtype=torch.float32,
            ),
        }

        assert torch.allclose(lidar["LIDAR_TOP"], pc_transformed, atol=1e-4)
        assert torch.allclose(targets["center"], targets_transformed["center"])
        assert torch.allclose(targets["orientation"], targets_transformed["orientation"], atol=1e-5)
        assert torch.allclose(targets["velocity"], targets_transformed["velocity"])
        assert torch.allclose(metadata["velocity"], torch.tensor([0, 5, 0], dtype=torch.float32))

    def test_rotation_by_minus_pi_half(self):
        """Ensure that points, boxes and velocities turn to the right by 90 degrees."""
        self.augmentation._angle = torch.tensor(-torch.pi / 2)
        self.augmentation._matrix = rotation_matrix_from_axis_angle(
            axis=self.augmentation._z_axis, angle=self.augmentation._angle
        )[0, ...]
        lidar, _, _, targets, metadata = self.augmentation(deepcp(PC), None, None, deepcp(TARGETS), deepcp(METADATA))
        # forward, left, right, backward left, backward right -> right, forward, backward, left, left
        pc_transformed = torch.tensor(
            [
                [0, -50, 0, 255, 0, 50, torch.pi / 2, -torch.pi / 2],  # right
                [50, 0, 0, 255, 0, 50, torch.pi / 2, 0],  # forward
                [-50, 1e-8, 0, 255, 0, 50, torch.pi / 2, torch.pi],  # backward left
                [0, 50, 0, 255, 0, 50, torch.pi / 2, torch.pi / 2],  # left
                [0, 50, 0, 255, 0, 50, torch.pi / 2, torch.pi / 2],  # left
            ],
            dtype=torch.float32,
        )
        targets_transformed = {
            "class": None,
            "attribute": None,
            "center": torch.tensor(
                [
                    [0, -15, 0],
                    [10, 0, 0],
                    [0, -20, 0],
                    [-1, -10, 0],
                ],
                dtype=torch.float32,
            ),
            "wlh": None,
            "orientation": rotation_matrix_from_axis_angle(
                axis=torch.tensor([0, 0, 1], dtype=torch.float32)[None, :],
                angle=torch.tensor([0, 0, torch.pi / 2, torch.pi], dtype=torch.float32) + self.augmentation._angle,
            ),
            "velocity": torch.tensor(
                [
                    [0, -3, 0],
                    [0, -1, 0],
                    [1, 0, 0],
                    [0, 5, 0],
                ],
                dtype=torch.float32,
            ),
        }

        assert torch.allclose(lidar["LIDAR_TOP"], pc_transformed, atol=1e-4)
        assert torch.allclose(targets["center"], targets_transformed["center"])
        assert torch.allclose(targets["orientation"], targets_transformed["orientation"], atol=1e-5)
        assert torch.allclose(targets["velocity"], targets_transformed["velocity"])
        assert torch.allclose(metadata["velocity"], torch.tensor([0, -5, 0], dtype=torch.float32))


class TestRandomFlipHorizontal:
    augmentation = RandomFlipHorizontal(**AUGMENTATION_KWARGS)

    def test_no_flip(self):
        """Ensure that nothing changes when the flip is not drawn."""
        self.augmentation.apply = False
        lidar, _, _, targets, metadata = self.augmentation(deepcp(PC), None, None, deepcp(TARGETS), deepcp(METADATA))
        assert torch.allclose(lidar["LIDAR_TOP"], PC["LIDAR_TOP"])
        assert torch.allclose(targets["center"], TARGETS["center"])
        assert torch.allclose(targets["orientation"], TARGETS["orientation"])
        assert torch.allclose(targets["velocity"], TARGETS["velocity"])
        assert torch.allclose(metadata["velocity"], METADATA["velocity"])

    def test_flip(self):
        """Ensure that points, boxes and velocities swap left and right."""
        self.augmentation.apply = True
        lidar, _, _, targets, metadata = self.augmentation(deepcp(PC), None, None, deepcp(TARGETS), deepcp(METADATA))

        # forward, left, right, backward left, backward right -> right, forward, backward, left, left
        pc_transformed = torch.tensor(
            [
                [50, 0, 0, 255, 0, 50, torch.pi / 2, 0],  # forward
                [0, -50, 0, 255, 0, 50, torch.pi / 2, -torch.pi / 2],  # right
                [0, 50, 0, 255, 0, 50, torch.pi / 2, torch.pi / 2],  # left
                [-50, -1e-8, 0, 255, 0, 50, torch.pi / 2, torch.pi - 1e-6],  # backward right
                [-50, 1e-8, 0, 255, 0, 50, torch.pi / 2, torch.pi],  # backward left
            ],
            dtype=torch.float32,
        )
        targets_transformed = {
            "class": None,
            "attribute": None,
            "center": torch.tensor(
                [
                    [15, 0, 0],
                    [0, -10, 0],
                    [20, 0, 0],
                    [10, 1, 0],
                ],
                dtype=torch.float32,
            ),
            "wlh": None,
            "orientation": rotation_matrix_from_axis_angle(
                axis=torch.tensor([0, 0, 1], dtype=torch.float32)[None, :],
                angle=torch.tensor([0, 0, -torch.pi / 2, -torch.pi], dtype=torch.float32),
            ),
            "velocity": torch.tensor(
                [
                    [3, 0, 0],
                    [1, 0, 0],
                    [0, -1, 0],
                    [-5, 0, 0],
                ],
                dtype=torch.float32,
            ),
        }
        assert torch.allclose(lidar["LIDAR_TOP"], pc_transformed, atol=1e-4)
        assert torch.allclose(targets["center"], targets_transformed["center"])
        assert torch.allclose(targets["orientation"], targets_transformed["orientation"], atol=1e-5)
        assert torch.allclose(targets["velocity"], targets_transformed["velocity"])
        assert torch.allclose(metadata["velocity"], torch.tensor([5, 0, 0], dtype=torch.float32))


FULL_MAPPING = {"x": 0, "y": 1, "z": 2, "radial": 5, "polar": 6, "azimuthal": 7}


def test_random_scale_preserves_boxes_and_angles():
    """Ensure that RandomScale scales xyz, radial, box centers, sizes and velocities while leaving angles unchanged."""
    lidar, targets, metadata = make_sample()
    mask = points_in_boxes(lidar[:, :3], targets)
    aug = RandomScale(
        apply_to=["lidar", "targets"],
        dimension_mapping_lidar=FULL_MAPPING,
        scale_range=(1.1, 1.1),
        probability=1.0,
    )
    lidar_aug, targets_aug, metadata_aug = apply(aug, lidar, targets, metadata)
    assert torch.equal(points_in_boxes(lidar_aug[:, :3], targets_aug), mask)
    torch.testing.assert_close(lidar_aug[:, :3], lidar[:, :3] * 1.1, atol=1e-5, rtol=0)
    torch.testing.assert_close(lidar_aug[:, 5], lidar[:, 5] * 1.1, atol=1e-5, rtol=0)
    # Polar and azimuthal angles are invariant under positive uniform scaling
    torch.testing.assert_close(lidar_aug[:, 6:8], lidar[:, 6:8], atol=1e-5, rtol=0)
    torch.testing.assert_close(lidar_aug[:, 5:], cart_to_sph_torch(lidar_aug[:, :3]), atol=1e-4, rtol=0)
    torch.testing.assert_close(targets_aug["center"], targets["center"] * 1.1, atol=1e-5, rtol=0)
    torch.testing.assert_close(targets_aug["wlh"], targets["wlh"] * 1.1, atol=1e-5, rtol=0)
    torch.testing.assert_close(targets_aug["velocity"], targets["velocity"] * 1.1, atol=1e-5, rtol=0)
    torch.testing.assert_close(metadata_aug["velocity"], metadata["velocity"] * 1.1, atol=1e-5, rtol=0)
    torch.testing.assert_close(targets_aug["orientation"], targets["orientation"], atol=1e-5, rtol=0)


def test_random_translate_preserves_boxes_and_recomputes_spherical():
    """Ensure that RandomTranslate shifts xyz and box centers, recomputes spherical channels, and keeps velocities."""
    lidar, targets, metadata = make_sample()
    mask = points_in_boxes(lidar[:, :3], targets)
    aug = RandomTranslate(
        apply_to=["lidar", "targets"],
        dimension_mapping_lidar=FULL_MAPPING,
        std=(0.5, 0.5, 0.2),
        probability=1.0,
    )
    for _ in range(5):
        lidar_aug, targets_aug, metadata_aug = apply(aug, lidar, targets, metadata)
        assert torch.equal(points_in_boxes(lidar_aug[:, :3], targets_aug), mask)
        torch.testing.assert_close(lidar_aug[:, 5:], cart_to_sph_torch(lidar_aug[:, :3]), atol=1e-4, rtol=0)
        torch.testing.assert_close(targets_aug["wlh"], targets["wlh"], atol=1e-5, rtol=0)
        torch.testing.assert_close(targets_aug["orientation"], targets["orientation"], atol=1e-5, rtol=0)
        torch.testing.assert_close(targets_aug["velocity"], targets["velocity"], atol=1e-5, rtol=0)
        torch.testing.assert_close(metadata_aug["velocity"], metadata["velocity"], atol=1e-5, rtol=0)


def test_random_scale_and_translate_handle_empty_and_invalid_inputs():
    """Ensure that RandomScale and RandomTranslate handle empty point clouds/targets and refuse invalid parameters."""
    empty_lidar = torch.zeros((0, 8), dtype=torch.float32)
    empty_targets = {
        "class": torch.zeros(0, dtype=torch.long),
        "center": torch.zeros((0, 3), dtype=torch.float32),
        "wlh": torch.zeros((0, 3), dtype=torch.float32),
        "orientation": torch.zeros((0, 3, 3), dtype=torch.float32),
        "attribute": torch.zeros(0, dtype=torch.long),
        "velocity": torch.zeros((0, 3), dtype=torch.float32),
    }
    for aug in (
        RandomScale(apply_to=["lidar", "targets"], dimension_mapping_lidar=FULL_MAPPING, probability=1.0),
        RandomTranslate(apply_to=["lidar", "targets"], dimension_mapping_lidar=FULL_MAPPING, probability=1.0),
    ):
        lidar_out, targets_out, _ = apply(aug, empty_lidar, empty_targets, {})
        assert lidar_out.shape == (0, 8)
        assert targets_out["center"].shape == (0, 3)

    with pytest.raises(ValueError, match="scale_range"):
        RandomScale(apply_to=["lidar"], dimension_mapping_lidar=FULL_MAPPING, scale_range=(0.0, 1.0), probability=1.0)
    with pytest.raises(ValueError, match="scale_range"):
        RandomScale(apply_to=["lidar"], dimension_mapping_lidar=FULL_MAPPING, scale_range=(1.2, 0.9), probability=1.0)
    for bad_scale in ((float("nan"), 1.0), (0.9, float("inf"))):
        with pytest.raises(ValueError, match="scale_range"):
            RandomScale(
                apply_to=["lidar"], dimension_mapping_lidar=FULL_MAPPING, scale_range=bad_scale, probability=1.0
            )
    with pytest.raises(ValueError, match="std"):
        RandomTranslate(apply_to=["lidar"], dimension_mapping_lidar=FULL_MAPPING, std=(-0.1, 0.2, 0.2), probability=1.0)
    with pytest.raises(ValueError, match="std"):
        RandomTranslate(apply_to=["lidar"], dimension_mapping_lidar=FULL_MAPPING, std=(0.1, 0.2), probability=1.0)
    for bad_std in ((float("nan"), 0.2, 0.2), (0.2, float("inf"), 0.2)):
        with pytest.raises(ValueError, match="std"):
            RandomTranslate(apply_to=["lidar"], dimension_mapping_lidar=FULL_MAPPING, std=bad_std, probability=1.0)
