"""
The IoU and NMS kernels (C++ on the CPU, CUDA, Metal on MPS) against references in pure torch: the exact IoU of boxes
rotated about the vertical axis (intersection of the bird's-eye-view polygons times the vertical overlap), a Monte
Carlo estimate for arbitrary rotations and a direct implementation of the NMS rule.
"""

import pytest
import torch

import point_frustums  # noqa: F401  # pylint: disable=unused-import  # registers torch.ops.point_frustums
from point_frustums.geometry.rotation_matrix import rotation_matrix_from_axis_angle
from point_frustums.geometry.utils import get_corners_3d, iou_vol_3d
from point_frustums.ops.nms import nms_3d

DEVICES = (
    ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
)


def boxes(n: int, yaw_only: bool, seed: int) -> torch.Tensor:
    """Pairs of boxes [2, n, 8, 3]: the second box of a pair is a shifted, resized and rotated copy of the first, or
    for every fourth pair an independent box (mostly disjoint)."""
    g = torch.Generator().manual_seed(seed)

    def rotation(k):
        axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(k, 3)
        if not yaw_only:
            axis = torch.nn.functional.normalize(torch.randn(k, 3, generator=g), dim=-1)
        return rotation_matrix_from_axis_angle(axis=axis, angle=torch.rand(k, generator=g) * 2 * torch.pi)

    centers = torch.randn(n, 3, generator=g) * 2
    wlh = torch.rand(n, 3, generator=g) * 3 + 0.3
    first = get_corners_3d(centers, wlh, rotation(n))
    centers2 = centers + torch.randn(n, 3, generator=g) * 0.3 * wlh
    wlh2 = wlh * (0.7 + 0.6 * torch.rand(n, 3, generator=g))
    independent = torch.arange(n) % 4 == 3
    centers2[independent] = torch.randn(int(independent.sum()), 3, generator=g) * 6
    second = get_corners_3d(centers2, wlh2, rotation(n))
    return torch.stack([first, second]).float()


def _clip(polygon: list, a: torch.Tensor, b: torch.Tensor) -> list:
    """Sutherland-Hodgman: the part of the polygon on the left of the directed edge a -> b"""

    def side(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    out = []
    for i, p in enumerate(polygon):
        q = polygon[(i + 1) % len(polygon)]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            out.append(p + (q - p) * (sp / (sp - sq)))
    return out


def _area(polygon: list) -> torch.Tensor:
    if len(polygon) < 3:
        return torch.tensor(0.0, dtype=torch.float64)
    p = torch.stack(polygon)
    return 0.5 * (p[:, 0] * p[:, 1].roll(-1) - p[:, 0].roll(-1) * p[:, 1]).sum().abs()


def _ccw(polygon: torch.Tensor) -> torch.Tensor:
    signed = (polygon[:, 0] * polygon[:, 1].roll(-1) - polygon[:, 0].roll(-1) * polygon[:, 1]).sum()
    return polygon if signed > 0 else polygon.flip(0)


def _volume(box: torch.Tensor) -> torch.Tensor:
    edges = torch.stack([box[1] - box[0], box[3] - box[0], box[4] - box[0]])
    return torch.linalg.det(edges).abs()


def iou_yaw_reference(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """Exact IoU of two boxes rotated about the vertical axis only (corners [8, 3], 0-3 the bottom face)"""
    box1, box2 = box1.double(), box2.double()
    bev1, bev2 = _ccw(box1[:4, :2]), _ccw(box2[:4, :2])
    polygon = list(bev1)
    for i in range(4):
        polygon = _clip(polygon, bev2[i], bev2[(i + 1) % 4])
        if not polygon:
            break
    height = torch.minimum(box1[:, 2].max(), box2[:, 2].max()) - torch.maximum(box1[:, 2].min(), box2[:, 2].min())
    intersection = _area(polygon) * height.clamp(min=0)
    return intersection / (_volume(box1) + _volume(box2) - intersection)


def iou_monte_carlo_reference(box1: torch.Tensor, box2: torch.Tensor, n: int = 400_000, seed: int = 0) -> torch.Tensor:
    """IoU of two arbitrarily rotated boxes: the share of uniform samples of box 1 that lie in box 2"""
    box1, box2 = box1.double(), box2.double()
    g = torch.Generator().manual_seed(seed)
    uvw = torch.rand(n, 3, generator=g, dtype=torch.float64)
    edges1 = torch.stack([box1[1] - box1[0], box1[3] - box1[0], box1[4] - box1[0]])
    samples = box1[0] + uvw @ edges1
    edges2 = torch.stack([box2[1] - box2[0], box2[3] - box2[0], box2[4] - box2[0]])
    local = torch.linalg.solve(edges2.T, (samples - box2[0]).T).T
    inside = ((local >= 0) & (local <= 1)).all(dim=-1).double().mean()
    v1, v2 = _volume(box1), _volume(box2)
    intersection = inside * v1
    return intersection / (v1 + v2 - intersection)


@pytest.mark.parametrize("device", DEVICES)
def test_iou_matches_exact_reference_for_yaw_rotations(device: str):
    b1, b2 = boxes(64, yaw_only=True, seed=1)
    reference = torch.stack([iou_yaw_reference(x, y) for x, y in zip(b1, b2)]).float()
    assert (reference > 0.05).sum() > 20  # most pairs overlap

    iou_pairwise, _ = iou_vol_3d(b1.to(device), b2.to(device))
    torch.testing.assert_close(iou_pairwise.cpu(), reference, rtol=0, atol=1e-4)
    # All pairs [N, M]: the diagonal are the pairs above, identical boxes have the IoU 1
    iou_all, _ = iou_vol_3d(b1[:, None].to(device), b2[None].to(device))
    torch.testing.assert_close(iou_all.diagonal().cpu(), reference, rtol=0, atol=1e-4)
    iou_self, _ = iou_vol_3d(b1[:, None].to(device), b1[None].to(device))
    torch.testing.assert_close(iou_self.diagonal().cpu(), torch.ones(len(b1)), rtol=0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_iou_matches_monte_carlo_reference_for_arbitrary_rotations(device: str):
    b1, b2 = boxes(16, yaw_only=False, seed=2)
    reference = torch.stack([iou_monte_carlo_reference(x, y, seed=i) for i, (x, y) in enumerate(zip(b1, b2))]).float()
    assert (reference > 0.05).sum() > 5

    iou, _ = iou_vol_3d(b1.to(device), b2.to(device))
    # The standard error of the estimate is below 1e-3
    torch.testing.assert_close(iou.cpu(), reference, rtol=0, atol=5e-3)


def nms_reference(labels, scores, boxes_, iou_threshold, distance_threshold) -> torch.Tensor:
    """
    The rule of the NMS kernels: a box is removed if any box of the same label with a higher score (whether that one
    is kept or not) overlaps it with an IoU >= iou_threshold. Pairs whose center distance exceeds distance_threshold
    times the sum of their half diagonals are skipped.
    """
    centers = boxes_.double().mean(dim=1)
    radii = (boxes_.double() - centers[:, None]).norm(dim=-1).max(dim=1).values
    keep = torch.ones(len(scores), dtype=torch.bool)
    for i in range(len(scores)):
        for j in torch.nonzero((scores > scores[i]) & (labels == labels[i]))[:, 0].tolist():
            if (centers[i] - centers[j]).norm() > distance_threshold * (radii[i] + radii[j]):
                continue
            if iou_yaw_reference(boxes_[i], boxes_[j]) >= iou_threshold:
                keep[i] = False
                break
    return keep


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("distance_threshold", [1e9, 1.0, 0.3])
def test_nms_matches_reference(device: str, distance_threshold: float):
    g = torch.Generator().manual_seed(7)
    b1, b2 = boxes(60, yaw_only=True, seed=7)
    candidates = torch.cat([b1, b2])  # many overlapping pairs
    labels = torch.randint(0, 2, (60,), generator=g).repeat(2).int()
    scores = torch.randperm(120, generator=g).float() / 120  # distinct scores, no ties
    # No pair is within the numerical tolerance of the threshold (would make the comparison ambiguous)
    ious = torch.stack([iou_yaw_reference(x, y) for x, y in zip(b1, b2)])
    assert ((ious - 0.4).abs() > 1e-3).all()

    reference = nms_reference(labels, scores, candidates, 0.4, distance_threshold)
    assert 0 < (~reference).sum() < 60
    keep = nms_3d(labels.to(device), scores.to(device), candidates.to(device), 0.4, distance_threshold)
    assert torch.equal(keep.cpu(), reference)


@pytest.mark.parametrize("device", DEVICES)
def test_nms_pre_check_is_exact_for_small_and_large_boxes(device: str):
    """With the default distance_threshold (1) the pre-check only skips pairs that cannot overlap: duplicates of small
    boxes (pedestrian, traffic cone) are removed like those of large boxes (car, bus)."""
    g = torch.Generator().manual_seed(3)
    sizes = torch.tensor([[0.41, 0.41, 1.07], [0.67, 0.73, 1.77], [1.96, 4.63, 1.74], [2.94, 11.2, 3.47]])
    n = 40
    wlh = sizes[torch.arange(n) % 4]
    centers = torch.randn(n, 3, generator=g) * 8
    yaw = torch.rand(n, generator=g) * 2 * torch.pi
    axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(n, 3)
    first = get_corners_3d(centers, wlh, rotation_matrix_from_axis_angle(axis=axis, angle=yaw))
    # A duplicate of every box: shifted by 10% of its shortest edge along each axis, rotated by 3 degrees
    shift = 0.1 * wlh.min(dim=-1, keepdim=True).values * torch.randn(n, 3, generator=g).sign()
    second = get_corners_3d(centers + shift, wlh, rotation_matrix_from_axis_angle(axis=axis, angle=yaw + 0.05))
    candidates = torch.cat([first, second]).float()
    labels = (torch.arange(n) % 4).repeat(2).int()
    scores = torch.randperm(2 * n, generator=g).float() / (2 * n)
    exhaustive = nms_3d(labels.to(device), scores.to(device), candidates.to(device), 0.4, 1e9).cpu()
    default = nms_3d(labels.to(device), scores.to(device), candidates.to(device), 0.4).cpu()
    assert torch.equal(default, exhaustive)
    # Every pair loses one box, the small ones included
    assert (~exhaustive.view(2, n)).any(dim=0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_nms_compares_only_boxes_of_the_same_label(device: str):
    """Identical boxes are only removed within a label: with one label per box all are kept, with a single label all
    but the best scoring one are removed."""
    box = get_corners_3d(torch.zeros(1, 3), torch.tensor([[1.9, 4.6, 1.6]]), torch.eye(3)[None]).float()
    boxes_ = box.repeat(6, 1, 1)
    scores = torch.tensor([0.1, 0.6, 0.3, 0.9, 0.5, 0.2])
    keep = nms_3d(torch.arange(6).int().to(device), scores.to(device), boxes_.to(device), 0.4).cpu()
    assert keep.all()
    keep = nms_3d(torch.zeros(6).int().to(device), scores.to(device), boxes_.to(device), 0.4).cpu()
    assert torch.equal(keep, scores == scores.max())
    labels = torch.tensor([2, 0, 2, 0, 1, 2]).int()
    keep = nms_3d(labels.to(device), scores.to(device), boxes_.to(device), 0.4).cpu()
    assert torch.equal(keep, torch.tensor([False, False, True, True, True, False]))


def test_openmp_cpu_parallel_consistency():
    """Ensure that CPU kernels give identical results across single-thread and multi-thread execution."""
    b1, b2 = boxes(64, yaw_only=True, seed=19)
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        vol1, iou1 = torch.ops.point_frustums.iou_box3d(b1, b2)
        torch.set_num_threads(max(2, prev_threads))
        voln, ioun = torch.ops.point_frustums.iou_box3d(b1, b2)
    finally:
        torch.set_num_threads(prev_threads)
    torch.testing.assert_close(vol1, voln, rtol=0, atol=0)
    torch.testing.assert_close(iou1, ioun, rtol=0, atol=0)
    assert isinstance(point_frustums._C.has_openmp(), bool)
