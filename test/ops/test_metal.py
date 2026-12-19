import pytest
import torch

import point_frustums  # noqa: F401  (registers torch.ops.point_frustums)
from point_frustums.geometry.rotation_matrix import rotation_matrix_from_axis_angle
from point_frustums.geometry.utils import get_corners_3d, iou_vol_3d
from point_frustums.ops import metal
from point_frustums.ops.nms import nms_3d

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")


def random_boxes(n: int, spread: float = 3.0, yaw_only: bool = False, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    centers = torch.randn(n, 3, generator=generator) * spread
    wlh = torch.rand(n, 3, generator=generator) * 4 + 0.3
    if yaw_only:
        axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(n, 3)
    else:
        axis = torch.nn.functional.normalize(torch.randn(n, 3, generator=generator), dim=-1)
    angle = torch.rand(n, generator=generator) * 2 * torch.pi
    orientation = rotation_matrix_from_axis_angle(axis=axis, angle=angle)
    return get_corners_3d(centers, wlh, orientation).float().contiguous()


@pytest.mark.parametrize("yaw_only", [True, False])
def test_iou_box3d_matches_cpu(yaw_only: bool):
    boxes1, boxes2 = random_boxes(50, yaw_only=yaw_only, seed=1), random_boxes(70, yaw_only=yaw_only, seed=2)
    vol_cpu, iou_cpu = torch.ops.point_frustums.iou_box3d(boxes1, boxes2)
    vol_mps, iou_mps = metal.iou_box3d(boxes1.to("mps"), boxes2.to("mps"))
    # Same algorithm with explicit fma on both backends
    torch.testing.assert_close(vol_mps.cpu(), vol_cpu, rtol=0, atol=1e-6)
    torch.testing.assert_close(iou_mps.cpu(), iou_cpu, rtol=0, atol=1e-6)


def test_iou_box3d_pairwise_matches_cpu():
    boxes = random_boxes(100, seed=3)
    # Identical boxes, boxes sharing a face and random pairs
    shifted = boxes + (boxes[:, 1] - boxes[:, 0])[:, None, :]
    boxes1 = torch.cat([boxes, boxes, boxes]).contiguous()
    boxes2 = torch.cat([boxes, shifted, random_boxes(100, seed=4)]).contiguous()
    vol_cpu, iou_cpu = torch.ops.point_frustums.iou_box3d_pairwise(boxes1, boxes2)
    vol_mps, iou_mps = metal.iou_box3d_pairwise(boxes1.to("mps"), boxes2.to("mps"))
    torch.testing.assert_close(vol_mps.cpu(), vol_cpu, rtol=0, atol=1e-6)
    torch.testing.assert_close(iou_mps.cpu(), iou_cpu, rtol=0, atol=1e-6)
    torch.testing.assert_close(iou_mps[:100].cpu(), torch.ones(100), rtol=0, atol=1e-5)
    torch.testing.assert_close(iou_mps[100:200].cpu(), torch.zeros(100), rtol=0, atol=1e-5)


def test_iou_vol_3d_dispatches_to_metal():
    boxes1, boxes2 = random_boxes(20, seed=5), random_boxes(30, seed=6)
    iou_cpu, _ = iou_vol_3d(boxes1[:, None], boxes2[None, :])
    iou_mps, _ = iou_vol_3d(boxes1[:, None].to("mps"), boxes2[None, :].to("mps"))
    assert iou_mps.device.type == "mps"
    torch.testing.assert_close(iou_mps.cpu(), iou_cpu, rtol=0, atol=1e-6)


@pytest.mark.parametrize("distance_threshold", [1e9, 0.5])
def test_nms_matches_cpu(distance_threshold: float):
    generator = torch.Generator().manual_seed(7)
    boxes = random_boxes(400, spread=10.0, yaw_only=True, seed=7)
    # Add near-duplicates of the first half
    boxes[200:] = boxes[:200] + torch.randn(200, 1, 3, generator=generator) * 0.3
    labels = torch.randint(0, 3, (400,), dtype=torch.int32, generator=generator)
    labels[200:] = labels[:200]
    scores = torch.rand(400, generator=generator)
    keep_cpu = nms_3d(labels, scores, boxes, 0.4, distance_threshold)
    keep_mps = nms_3d(labels.to("mps"), scores.to("mps"), boxes.to("mps"), 0.4, distance_threshold)
    assert keep_mps.device.type == "mps"
    assert torch.equal(keep_mps.cpu(), keep_cpu)
    assert keep_cpu.sum() < 400


@pytest.mark.parametrize("n", [0, 1, 3, 7, 8, 9, 33])
def test_nms_small_and_non_multiple_of_eight(n: int):
    """Ensure that metal.nms with group_size=(32, 8) matches CPU for empty, tiny, and non-multiple-of-8 inputs."""
    generator = torch.Generator().manual_seed(17 + n)
    boxes = random_boxes(n, spread=2.0, yaw_only=True, seed=17 + n) if n > 0 else torch.empty((0, 8, 3))
    labels = (
        torch.randint(0, 2, (n,), dtype=torch.int32, generator=generator)
        if n > 0
        else torch.empty((0,), dtype=torch.int32)
    )
    scores = torch.rand(n, generator=generator) if n > 0 else torch.empty((0,))
    keep_cpu = nms_3d(labels, scores, boxes, 0.3, 1.0)
    keep_mps = metal.nms(labels.to("mps"), scores.to("mps"), boxes.to("mps"), 0.3, 1.0)
    assert torch.equal(keep_mps.cpu(), keep_cpu)


def test_metal_non_contiguous_inputs_and_async_scratch_safety():
    """Ensure that non-contiguous inputs and scratch buffers remain valid when queued asynchronously on MPS."""
    b1 = random_boxes(32, seed=21)
    b2 = random_boxes(32, seed=22)
    # Non-contiguous slices (step 2)
    b1_nc = b1.to("mps")[::2]
    b2_nc = b2.to("mps")[::2]
    assert not b1_nc.is_contiguous()
    vol_cpu, iou_cpu = torch.ops.point_frustums.iou_box3d_pairwise(b1[::2], b2[::2])
    vol_mps, iou_mps = metal.iou_box3d_pairwise(b1_nc, b2_nc)
    # Immediately allocate and copy from CPU to MPS to stress allocator reuse
    _clobber = torch.full((16, 8, 3), -999.0).to("mps")
    torch.testing.assert_close(vol_mps.cpu(), vol_cpu, rtol=0, atol=1e-6)
    torch.testing.assert_close(iou_mps.cpu(), iou_cpu, rtol=0, atol=1e-6)

    # Non-contiguous segment attention forward + backward
    cu = torch.tensor([0, 4, 11, 16], dtype=torch.int64)
    sids = torch.repeat_interleave(torch.arange(3), torch.tensor([4, 7, 5]))
    q_full = torch.randn(32, 2, 16)
    k_full = torch.randn(32, 2, 16)
    v_full = torch.randn(32, 2, 16)
    go_full = torch.randn(32, 2, 16)
    out_c, lse_c = torch.ops.point_frustums.segment_attention_forward(
        q_full[::2], k_full[::2], v_full[::2], sids, cu, 0.25, 0.0, 0
    )
    dq_c, dk_c, dv_c = torch.ops.point_frustums.segment_attention_backward(
        go_full[::2], q_full[::2], k_full[::2], v_full[::2], out_c, lse_c, sids, cu, 0.25, 0.0, 0
    )
    out_m, lse_m = metal.segment_attention_forward(
        q_full.to("mps")[::2], k_full.to("mps")[::2], v_full.to("mps")[::2], sids.to("mps"), cu.to("mps"), 0.25, 0.0, 0
    )
    dq_m, dk_m, dv_m = metal.segment_attention_backward(
        go_full.to("mps")[::2],
        q_full.to("mps")[::2],
        k_full.to("mps")[::2],
        v_full.to("mps")[::2],
        out_m,
        lse_m,
        sids.to("mps"),
        cu.to("mps"),
        0.25,
        0.0,
        0,
    )
    _clobber2 = torch.full((16, 2), -999.0).to("mps")
    torch.testing.assert_close(out_m.cpu(), out_c, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dq_m.cpu(), dq_c, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dk_m.cpu(), dk_c, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dv_m.cpu(), dv_c, rtol=1e-5, atol=1e-5)


def test_metal_input_validation_errors():
    """Ensure that metal.nms and metal.segment_attention_* reject invalid devices, shapes, dtypes, and dropout."""
    bx = torch.zeros((4, 8, 3), device="mps")
    lbl = torch.zeros(4, dtype=torch.int32, device="mps")
    sc = torch.zeros(4, device="mps")
    with pytest.raises(ValueError):
        metal.nms(lbl.cpu(), sc, bx, 0.5, 1.0)
    with pytest.raises(ValueError):
        metal.nms(lbl, sc.cpu(), bx, 0.5, 1.0)
    with pytest.raises(ValueError):
        metal.nms(lbl[:, None], sc, bx, 0.5, 1.0)
    with pytest.raises(ValueError):
        metal.nms(sc, sc, bx, 0.5, 1.0)

    q = torch.zeros((4, 2, 16), device="mps")
    sids = torch.zeros(4, dtype=torch.int64, device="mps")
    cu = torch.tensor([0, 4], dtype=torch.int64, device="mps")
    with pytest.raises(ValueError):
        metal.segment_attention_forward(q.cpu(), q, q, sids, cu, 0.25, 0.0, 0)
    with pytest.raises(ValueError):
        metal.segment_attention_forward(q, q, q, sids.int(), cu, 0.25, 0.0, 0)
    with pytest.raises(ValueError):
        metal.segment_attention_forward(q, q, q, sids, cu, 0.25, 1.0, 0)
    with pytest.raises(ValueError):
        metal.segment_attention_forward(
            torch.zeros((4, 2, 12), device="mps"),
            torch.zeros((4, 2, 12), device="mps"),
            torch.zeros((4, 2, 12), device="mps"),
            sids,
            cu,
            0.25,
            0.0,
            0,
        )


def test_metal_read_header_line_directives_and_include_validation():
    """Ensure that metal._read_header adds #line directives, strips bundled local includes, and rejects unknown ones."""
    src = metal._read_header("nms/nms_utils.h", metal._HEADERS)
    assert src.startswith('#line 1 "nms/nms_utils.h"\n')
    assert '#include "iou_box3d/iou_utils.h"' not in src
    with pytest.raises(RuntimeError):
        metal._read_header("nms/nms_utils.h", ("only_other.h",))
