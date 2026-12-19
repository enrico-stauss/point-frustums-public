import torch

from point_frustums.ops import metal


def nms_3d(
    labels: torch.Tensor,
    scores: torch.Tensor,
    boxes: torch.Tensor,
    iou_threshold: float = 0.5,
    distance_threshold: float = 1.0,
) -> torch.Tensor:
    """
    3D non-maximum suppression for oriented boxes defined by 8 corners.

    ``scores`` and ``boxes`` are cast to float32 before invoking the underlying kernels (including downcasting float64
    inputs and upcasting autocast float16/bfloat16 inputs).

    :param labels:
    :param scores:
    :param boxes:
    :param iou_threshold:
    :param distance_threshold: Skip the IoU of pairs whose center distance exceeds distance_threshold times the sum of
        their half diagonals. 1 (the default) is exact: such boxes cannot overlap. Smaller values skip more pairs and
        may keep duplicates.
    :return: A boolean tensor where True indicates that the prediction should be kept
    """
    scores = scores.float()
    boxes = boxes.float()

    if any(t.device.type == "mps" for t in (labels, scores, boxes)):
        # The C++ extension only provides CPU and CUDA kernels, MPS uses the equivalent Metal kernels
        return metal.nms(labels, scores, boxes, iou_threshold, distance_threshold)

    return torch.ops.point_frustums.nms(labels.int(), scores, boxes, iou_threshold, distance_threshold).bool()
