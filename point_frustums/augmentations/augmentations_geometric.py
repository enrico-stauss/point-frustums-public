from collections.abc import MutableMapping, Sequence
from math import isfinite, pi
from random import gauss, random
from typing import Optional

import torch

from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.geometry.quaternion import quaternion_from_rotation_matrix, quaternion_to_rotation_matrix
from point_frustums.geometry.rotation_matrix import rotation_matrix_from_axis_angle
from point_frustums.geometry.utils import angle_to_neg_pi_to_pi
from point_frustums.utils.custom_types import Targets
from .augmentations import RandomAugmentation


class RandomFlipHorizontal(RandomAugmentation):
    """
    Randomly flip horizontally along the y-axis of the lidar COOS.
    """

    def __init__(self, dimension_mapping_lidar, **kwargs):
        super().__init__(**kwargs)
        self.dimension_mapping_lidar = dimension_mapping_lidar
        self.flip_along_cart = "y"
        self.flip_spherical = "azimuthal"
        # This corresponds to the channels in the pointcloud and needs not be xyz-first
        self.pc_flip_cart_channel_idx = self.dimension_mapping_lidar[self.flip_along_cart]
        self.pc_flip_sph_channel_idx = self.dimension_mapping_lidar[self.flip_spherical]
        # If data is flipped along one axis, the quaternion components of the other two axis need to be flipped
        self._dims = ("x", "y", "z")
        self.quaternion_flip_indices = [self._dims.index(dim) + 1 for dim in self._dims if dim != self.flip_along_cart]
        # Set the index of the cartesian coordinate quantities that is affected by the flip
        self.xyz_flip_channel_idx = self._dims.index(self.flip_along_cart)

    def _refresh(self):
        # No need to do anything, the data is either flipped or not
        pass

    def camera(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def radar(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def lidar(self, data: torch.Tensor, metadata: Optional[MutableMapping]) -> torch.Tensor:
        data[:, self.pc_flip_cart_channel_idx] *= -1
        # Constraining the angle might be required as the azimuth is in the range (-pi, pi]
        data[:, self.pc_flip_sph_channel_idx] = angle_to_neg_pi_to_pi(-data[:, self.pc_flip_sph_channel_idx])
        return data

    def targets(self, targets: Targets):
        # Flip the center along the specified axis
        targets["center"][:, self.xyz_flip_channel_idx] *= -1

        # Mirroring of the orientation along one axis is achieved by flipping the components of the other two axis.
        targets_quaternion = quaternion_from_rotation_matrix(targets["orientation"])
        targets_quaternion[..., self.quaternion_flip_indices] *= -1
        targets["orientation"][...] = quaternion_to_rotation_matrix(targets_quaternion)

        # Flip the velocity similarly
        if targets["velocity"] is not None:
            targets["velocity"][:, self._dims.index(self.flip_along_cart)] *= -1

        return targets

    def metadata(self, metadata: MutableMapping):
        if "velocity" in metadata:
            metadata["velocity"][self.xyz_flip_channel_idx] *= -1

        return metadata


class RandomRotate(RandomAugmentation):
    """
    Randomly rotate the PC about the z-axis.
    """

    def __init__(self, dimension_mapping_lidar, **kwargs):
        super().__init__(**kwargs)
        self.dimension_mapping_lidar = dimension_mapping_lidar
        # This corresponds to the channels in the pointcloud and needs not be xyz-first
        self._azi_idx = self.dimension_mapping_lidar["azimuthal"]
        # If data is flipped along one axis, the quaternion components of the other two axis need to be flipped
        self._dims = ("x", "y", "z")
        self._dims_cart = tuple(self.dimension_mapping_lidar[d] for d in self._dims)

        # We need to generate a random angle on each run
        self._z_axis = torch.tensor([0, 0, 1.0])[None, :]
        self._angle = None
        self._matrix = None

    def _refresh(self):
        # Generate a random rotation angle
        self._angle = torch.tensor(2 * pi * random())
        # Augmentations are generally done by the dataloader on the CPU which is why I don't specify a device here
        self._matrix = rotation_matrix_from_axis_angle(axis=self._z_axis, angle=self._angle)[0, ...]

    def camera(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def radar(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def lidar(self, data: torch.Tensor, metadata: Optional[MutableMapping]) -> torch.Tensor:
        data[..., self._dims_cart] = torch.einsum("ij,...j->...i", self._matrix, data[..., self._dims_cart])
        data[..., self._azi_idx] = angle_to_neg_pi_to_pi(data[..., self._azi_idx] + self._angle)
        return data

    def targets(self, targets: Targets):
        # Rotate the center vector
        targets["center"][...] = torch.einsum("ij,...j->...i", self._matrix, targets["center"])
        # Apply the rotation to the orientation matrix
        targets["orientation"][...] = torch.einsum("ij,...jk->...ik", self._matrix, targets["orientation"])
        # Flip the velocity similarly
        if targets["velocity"] is not None:
            targets["velocity"][...] = torch.einsum("ij,...j->...i", self._matrix, targets["velocity"])

        return targets

    def metadata(self, metadata: MutableMapping):
        if "velocity" in metadata:
            metadata["velocity"] = torch.einsum("ij,...j->...i", self._matrix, metadata["velocity"])
        metadata["augmentations"][str(self)] = {"angle": self._angle.item(), "axis": self._z_axis.tolist()}
        return metadata


class RandomScale(RandomAugmentation):
    """
    Uniformly scale the point cloud and targets around the sensor origin.

    Polar and azimuthal angles are invariant under positive uniform scaling, so only cartesian coordinates and radial
    distance are scaled (along with box centers, sizes and velocities).
    """

    def __init__(
        self,
        dimension_mapping_lidar,
        scale_range: Sequence[float] = (0.95, 1.05),
        **kwargs,
    ):
        super().__init__(**kwargs)
        if (
            len(scale_range) != 2
            or not all(isfinite(v) for v in scale_range)
            or scale_range[0] <= 0.0
            or scale_range[0] > scale_range[1]
        ):
            raise ValueError(f"scale_range must be finite (low, high) with 0 < low <= high, got {scale_range}.")
        self.dimension_mapping_lidar = dimension_mapping_lidar
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self._dims_cart = list(self.dimension_mapping_lidar[d] for d in ("x", "y", "z"))
        self._radial_idx = self.dimension_mapping_lidar.get("radial")
        self._scale: float = 1.0

    def _refresh(self):
        low, high = self.scale_range
        self._scale = low + (high - low) * random()

    def camera(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def radar(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def lidar(self, data: torch.Tensor, metadata: Optional[MutableMapping]) -> torch.Tensor:
        if data.shape[0] == 0:
            return data
        data[..., self._dims_cart] = data[..., self._dims_cart] * self._scale
        if self._radial_idx is not None:
            data[..., self._radial_idx] = data[..., self._radial_idx] * self._scale
        return data

    def targets(self, targets: Targets):
        targets["center"][...] *= self._scale
        targets["wlh"][...] *= self._scale
        if targets["velocity"] is not None:
            targets["velocity"][...] *= self._scale
        return targets

    def metadata(self, metadata: MutableMapping):
        if "velocity" in metadata and metadata["velocity"] is not None:
            metadata["velocity"] = metadata["velocity"] * self._scale
        metadata["augmentations"][str(self)] = {"scale": self._scale}
        return metadata


class RandomTranslate(RandomAugmentation):
    """
    Globally translate the point cloud and box centers by Gaussian noise along (x, y, z).

    Recomputes any mapped spherical coordinates (radial, polar, azimuthal) from the shifted cartesian points. Box
    sizes, orientations and velocities are invariant under rigid translation.
    """

    def __init__(
        self,
        dimension_mapping_lidar,
        std: Sequence[float] = (0.2, 0.2, 0.2),
        **kwargs,
    ):
        super().__init__(**kwargs)
        if len(std) != 3 or not all(isfinite(s) for s in std) or any(s < 0.0 for s in std):
            raise ValueError(f"std must be three finite non-negative numbers (sx, sy, sz), got {std}.")
        self.dimension_mapping_lidar = dimension_mapping_lidar
        self.std = (float(std[0]), float(std[1]), float(std[2]))
        self._dims_cart = list(self.dimension_mapping_lidar[d] for d in ("x", "y", "z"))
        self._sph_indices = [
            (sph_pos, self.dimension_mapping_lidar[name])
            for sph_pos, name in enumerate(("radial", "polar", "azimuthal"))
            if name in self.dimension_mapping_lidar
        ]
        self._shift = torch.zeros(3, dtype=torch.float32)

    def _refresh(self):
        self._shift = torch.tensor([gauss(0.0, s) if s > 0.0 else 0.0 for s in self.std], dtype=torch.float32)

    def camera(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def radar(self, data: torch.Tensor, metadata: Optional[MutableMapping]):
        raise NotImplementedError()

    def lidar(self, data: torch.Tensor, metadata: Optional[MutableMapping]) -> torch.Tensor:
        if data.shape[0] == 0:
            return data
        shift = self._shift.to(device=data.device, dtype=data.dtype)
        data[..., self._dims_cart] = data[..., self._dims_cart] + shift
        if self._sph_indices:
            sph = cart_to_sph_torch(data[..., self._dims_cart]).to(dtype=data.dtype)
            for sph_pos, col_idx in self._sph_indices:
                data[..., col_idx] = sph[..., sph_pos]
        return data

    def targets(self, targets: Targets):
        center = targets["center"]
        if center.shape[0] > 0:
            center[...] = center + self._shift.to(device=center.device, dtype=center.dtype)
        return targets

    def metadata(self, metadata: MutableMapping):
        # Ego velocity is invariant under a rigid spatial translation
        metadata["augmentations"][str(self)] = {"shift": self._shift.tolist()}
        return metadata
