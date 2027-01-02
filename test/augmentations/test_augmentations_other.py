import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from point_frustums.augmentations import AssignFrustumsToTargets, KeepSweeps, RandomIntensity, SubsampleData
from point_frustums.config_dataclasses.point_frustums import ConfigDiscretize
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch


def test_keep_sweeps():
    points = torch.zeros(5, 8)
    points[:, 4] = torch.tensor([0.0, 0.049, 0.05, 0.12, 0.3])
    kept = KeepSweeps(apply_to=["lidar"], n_sweeps=1).lidar(points, metadata={})
    assert kept.shape[0] == 2
    kept = KeepSweeps(apply_to=["lidar"], n_sweeps=3).lidar(points, metadata={})
    assert kept.shape[0] == 4


def test_assign_frustums_to_targets():
    discretize = ConfigDiscretize(n_splits_azi=360, n_splits_pol=40, fov_azi_deg=(-180, 180), fov_pol_deg=(70, 110))
    # Two boxes along the x-axis (the second behind the first) and one to the left; length 4, width 2, height 2
    targets = {
        "center": torch.tensor([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 10.0, 0.0]]),
        "wlh": torch.tensor([[2.0, 4.0, 2.0]] * 3),
        "orientation": torch.eye(3).repeat(3, 1, 1),
    }
    xyz = torch.tensor(
        [
            [9.0, 0.1, 0.1],  # box 0
            [19.0, 0.1, 0.1],  # box 1, same frustum as the point of box 0 but further away
            [0.1, 10.5, 0.2],  # box 2
            [15.0, 0.1, 0.1],  # between the boxes: no target
        ]
    )
    sph = cart_to_sph_torch(xyz)
    points = torch.cat([xyz, torch.zeros(4, 2), sph], dim=1)
    augmentation = AssignFrustumsToTargets(discretize=discretize)
    _, _, _, _, metadata = augmentation(
        lidar={"LIDAR_TOP": points}, camera=None, radar=None, targets=targets, metadata={}
    )
    result = metadata["frustum_assignment"]
    i_azi = ((sph[:, 2] + torch.pi) // discretize.delta_azi).long()
    i_pol = ((sph[:, 1] - discretize.fov_pol[0]) // discretize.delta_pol).long()
    frustum = i_azi + i_pol * 360
    assert frustum[0] == frustum[1]
    assignment = dict(zip(result["frustum"].tolist(), result["target"].tolist()))
    # The closest point (of box 0) decides in the shared frustum; the point between the boxes is not assigned
    assert assignment == {int(frustum[0]): 0, int(frustum[2]): 2}


def test_subsample_data_keeps_a_random_ordered_subset():
    points = torch.arange(1000, dtype=torch.float)[:, None].repeat(1, 8)
    augmentation = SubsampleData(apply_to=["lidar"], drop_ratio=0.4)
    sizes = set()
    for _ in range(20):
        metadata = {"augmentations": {"SubsampleData": {}}}
        kept = augmentation.lidar(points.clone(), metadata)
        # Between 60% and 100% of the points remain, unchanged and in their original order
        assert 600 <= kept.shape[0] <= 1000
        assert (kept[:, 0].diff() > 0).all()
        assert torch.equal(kept, points[kept[:, 0].long()])
        assert abs(metadata["augmentations"]["SubsampleData"]["keep_ratio"] * 1000 - kept.shape[0]) <= 1
        sizes.add(kept.shape[0])
    # The ratio is drawn for each sample
    assert len(sizes) > 10


class _SubsampledIndices(Dataset):
    def __init__(self):
        self.augmentation = SubsampleData(apply_to=["lidar"], drop_ratio=0.5)

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return tuple(self.augmentation.lidar(torch.arange(100)[:, None], None)[:, 0].tolist())


def test_subsample_data_differs_between_workers_and_epochs():
    # The augmentation is copied into each DataLoader worker; the subsets must still differ between the workers and
    #   between the epochs
    loader = DataLoader(_SubsampledIndices(), batch_size=None, num_workers=2)
    subsets = [subset for _ in range(2) for subset in loader]
    assert len(subsets) == 8
    assert len({tuple(subset) for subset in subsets}) == 8


def test_random_intensity_applies_gain_shift_noise_and_clip():
    """Ensure that RandomIntensity transforms only the intensity channel with gain, shift, noise and clipping."""
    points = torch.tensor(
        [
            [1.0, 2.0, -0.5, 0.0, 0.1, 2.3, 1.5, 0.2],
            [3.0, 4.0, 0.0, 20.0, 0.2, 5.0, 1.5, 0.9],
            [5.0, 6.0, 0.5, 250.0, 0.3, 7.8, 1.5, 0.8],
        ],
        dtype=torch.float32,
    )
    targets = {"center": torch.tensor([[1.0, 2.0, 0.0]])}

    # Deterministic gain with clipping keeps retroreflectors anchored at 255 and leaves non-intensity channels intact
    aug = RandomIntensity(
        scale_range=(1.2, 1.2), shift_std=0.0, noise_std=0.0, clip_range=(0.0, 255.0), probability=1.0
    )
    aug.refresh()
    lidar_out, _, _, targets_out, metadata = aug(
        lidar={"LIDAR_TOP": points.clone()},
        camera=None,
        radar=None,
        targets={"center": targets["center"].clone()},
        metadata={},
    )
    out = lidar_out["LIDAR_TOP"]
    torch.testing.assert_close(out[:, 3], torch.tensor([0.0, 24.0, 255.0]))
    torch.testing.assert_close(out[:, [0, 1, 2, 4, 5, 6, 7]], points[:, [0, 1, 2, 4, 5, 6, 7]])
    torch.testing.assert_close(targets_out["center"], targets["center"])
    assert metadata["augmentations"]["RandomIntensity"] == {"gain": pytest.approx(1.2), "shift": 0.0}

    # Unclipped mode allows values past 255 and negative shifts
    aug_unclipped = RandomIntensity(
        scale_range=(1.2, 1.2), shift_std=0.0, noise_std=0.0, clip_range=None, probability=1.0
    )
    aug_unclipped.refresh()
    lidar_unclipped, _, _, _, _ = aug_unclipped(
        lidar={"LIDAR_TOP": points.clone()}, camera=None, radar=None, targets=None, metadata={}
    )
    torch.testing.assert_close(lidar_unclipped["LIDAR_TOP"][:, 3], torch.tensor([0.0, 24.0, 300.0]))

    # Per-point Gaussian noise varies identical input intensities while staying within clip_range
    uniform_pts = torch.full((256, 8), 50.0, dtype=torch.float32)
    aug_noise = RandomIntensity(
        scale_range=(1.0, 1.0), shift_std=2.0, noise_std=1.5, clip_range=(0.0, 255.0), probability=1.0
    )
    aug_noise.refresh()
    noisy_out = aug_noise.lidar(uniform_pts.clone(), metadata={})
    assert noisy_out[:, 3].std().item() > 0.5
    assert (noisy_out[:, 3] >= 0.0).all() and (noisy_out[:, 3] <= 255.0).all()
    torch.testing.assert_close(noisy_out[:, [0, 1, 2, 4, 5, 6, 7]], uniform_pts[:, [0, 1, 2, 4, 5, 6, 7]])

    # Custom intensity_channel modifies only the requested column
    aug_custom_ch = RandomIntensity(
        scale_range=(2.0, 2.0), shift_std=0.0, noise_std=0.0, clip_range=None, intensity_channel=4, probability=1.0
    )
    aug_custom_ch.refresh()
    custom_out = aug_custom_ch.lidar(points.clone(), metadata={})
    torch.testing.assert_close(custom_out[:, 4], points[:, 4] * 2.0)
    torch.testing.assert_close(custom_out[:, 3], points[:, 3])


def test_random_intensity_respects_probability_and_draws_varied_gains():
    """Ensure that RandomIntensity skips when probability is zero and samples gains within scale_range otherwise."""
    points = torch.full((16, 8), 40.0, dtype=torch.float32)
    aug_off = RandomIntensity(probability=0.0)
    aug_off.refresh()
    lidar_out, _, _, _, metadata = aug_off(
        lidar={"LIDAR_TOP": points.clone()}, camera=None, radar=None, targets=None, metadata={}
    )
    torch.testing.assert_close(lidar_out["LIDAR_TOP"], points)
    assert "RandomIntensity" not in metadata.get("augmentations", {})

    aug_on = RandomIntensity(scale_range=(0.75, 1.30), shift_std=2.0, noise_std=0.0, probability=1.0)
    gains, shifts = set(), set()
    for _ in range(20):
        aug_on.refresh()
        assert 0.75 <= aug_on._gain <= 1.30
        gains.add(aug_on._gain)
        shifts.add(aug_on._shift)
    assert len(gains) > 10
    assert len(shifts) > 10


def test_random_intensity_handles_empty_dtypes_and_invalid_inputs():
    """Ensure that RandomIntensity handles empty clouds, preserves dtypes, and rejects invalid arguments."""
    aug = RandomIntensity(probability=1.0)
    aug.refresh()
    empty = torch.zeros((0, 8), dtype=torch.float32)
    assert aug.lidar(empty, metadata={}).shape == (0, 8)

    for dtype in (torch.float16, torch.float32, torch.float64):
        pts = torch.full((8, 8), 30.0, dtype=dtype)
        out = aug.lidar(pts.clone(), metadata={})
        assert out.dtype == dtype

    for bad_scale in ((0.0, 1.0), (-0.5, 1.0), (1.3, 0.8), (1.0,), (float("nan"), 1.0), (0.8, float("inf"))):
        with pytest.raises(ValueError, match="scale_range"):
            RandomIntensity(scale_range=bad_scale)
    for bad_shift in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="shift_std"):
            RandomIntensity(shift_std=bad_shift)
    for bad_noise in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise_std"):
            RandomIntensity(noise_std=bad_noise)
    for bad_clip in ((255.0, 0.0), (0.0,), (float("nan"), 255.0), (0.0, float("inf"))):
        with pytest.raises(ValueError, match="clip_range"):
            RandomIntensity(clip_range=bad_clip)
    for bad_ch in (-1, True):
        with pytest.raises(ValueError, match="intensity_channel"):
            RandomIntensity(intensity_channel=bad_ch)
    for bad_p in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            RandomIntensity(probability=bad_p)


class _IntensityDataset(Dataset):
    def __init__(self):
        self.augmentation = RandomIntensity(probability=1.0)

    def __len__(self):
        return 4

    def __getitem__(self, index):
        self.augmentation.refresh()
        pts = torch.full((16, 8), 50.0, dtype=torch.float32)
        out = self.augmentation.lidar(pts, None)
        return tuple(round(v, 4) for v in out[:, 3].tolist())


def test_random_intensity_differs_between_workers_and_epochs():
    """Ensure that RandomIntensity draws distinct perturbations across DataLoader workers and epochs."""
    loader = DataLoader(_IntensityDataset(), batch_size=None, num_workers=2)
    outputs = [sample for _ in range(2) for sample in loader]
    assert len(outputs) == 8
    assert len({tuple(sample) for sample in outputs}) == 8
