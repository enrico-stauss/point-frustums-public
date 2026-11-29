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

    :param labels:
    :param scores:
    :param boxes:
    :param iou_threshold:
    :param distance_threshold: Skip the IoU of pairs whose center distance exceeds distance_threshold times the sum of
        their half diagonals. 1 (the default) is exact: such boxes cannot overlap. Smaller values skip more pairs and
        may keep duplicates.
    :return: A boolean tensor where True indicates that the prediction should be kept
    """
    if labels.numel() == 0:
        return torch.empty_like(labels).bool()

    if labels.device.type == "mps":
        # The C++ extension only provides CPU and CUDA kernels, MPS uses the equivalent Metal kernels
        return metal.nms(labels, scores, boxes, iou_threshold, distance_threshold)

    return torch.ops.point_frustums.nms(labels.int(), scores, boxes, iou_threshold, distance_threshold).bool()
