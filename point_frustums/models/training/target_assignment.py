from typing import Literal

import torch


def match_target_projection_to_receptive_field(
    targets_projections: torch.Tensor,
    rf_centers: torch.Tensor,
    rf_sizes: torch.Tensor,
    layer_sizes_flat: list[int],
    base_featuremap_width: int,
    upper_bound_multiplier: float = 1.4,
    lower_bound_multiplier: float = 0.4,
) -> torch.Tensor:
    """
    Create a binary mapping between a set of N feature vectors with corresponding receptive fields (RFs) and M projected
    targets. Returns a boolean mask of shape [N, M].

    The nonzero 2D IoU could be alternative, but it would be tricky to resolve ambiguities, and it is nontrivial how to
    set the lower IoU threshold.

    :param targets_projections: The target boxes coordinates in [x1, y1, x2, y2] format (x1 < x2, y1 < y2) [M, 4]
    :param rf_centers: The centers of the receptive fields [N, 2]
    :param rf_sizes: The sizes of the receptive fields [N, 2]
    :param layer_sizes_flat: The number of feature vectors on each featuremap layer
    :param base_featuremap_width: The width of the lowest level featuremap in the azimuthal direction
    :param upper_bound_multiplier: Controls the upper bound of the RF size when matching (longer edge of projection)
        `upper_bound_multiplier=1`   -> Matched RFs are at most as large as targets.
        `upper_bound_multiplier=2`   -> Matched RFs are at most twice as large as targets.
    :param lower_bound_multiplier: Controls the lower bound of the RF size when matching (shorter edge of projection)
        `lower_bound_multiplier=0.5` -> Matched RFs are at least half as large as targets.
        `lower_bound_multiplier=1`   -> Matched RFs are at least as large as targets.
    :return: Boolean mask of shape [N, M] for N feature vectors and M targets.
    """
    # Calculate the target sizes and centers
    targets_sizes = targets_projections[:, [2, 3]] - targets_projections[:, [0, 1]]
    targets_centers = (targets_projections[:, [2, 3]] + targets_projections[:, [0, 1]]) / 2

    # Evaluate distances between rf centers and target projection centers
    distances_ctr_to_ctr = torch.abs(rf_centers[:, None, :] - targets_centers[None, :, :])

    # Resolve ambiguities in the azimuthal 360° FOV
    distances_ctr_to_ctr_ambiguous = distances_ctr_to_ctr.clone()
    # Case 1: feature vector on the left side (near 0°) and target on the right side (near 360°) of the featuremap
    #   -> Shift all calculated distances by +360° and keep only the closer direction distance
    distances_ctr_to_ctr_ambiguous[:, :, 0] += base_featuremap_width
    distances_ctr_to_ctr = torch.min(distances_ctr_to_ctr, torch.abs(distances_ctr_to_ctr_ambiguous))
    # Case 2: feature vector on the right side (near 360°) and target on the left side (near 0°) of the featuremap
    #   -> Shift all calculated distances by -360° (and undo previous shift) and keep only the closer direction distance
    distances_ctr_to_ctr_ambiguous[:, :, 0] -= 2 * base_featuremap_width
    distances_ctr_to_ctr = torch.min(distances_ctr_to_ctr, torch.abs(distances_ctr_to_ctr_ambiguous))

    # Evaluate the binary mapping by selecting RFs which are at most half the size of the targets apart; note the
    #   clamping the halved target size to a minimum of 1 so that the lowest level featuremap (stride 1) is
    #   guaranteed to match
    binary_match = torch.all(torch.le(distances_ctr_to_ctr, torch.clamp(targets_sizes[None, :, :] / 2, min=1)), dim=2)

    # Condition the binary_mapping further on the sizes of the RFs
    # Scale the RFs by alpha and beta to use as lower/upper bounds
    min_rf_size = rf_sizes.min(dim=1).values
    max_rf_size = rf_sizes.max(dim=1).values
    # Set the lower bounds smallest RF size to 0 to make sure that very small targets are not filtered out
    min_rf_size[: layer_sizes_flat[0]] = 0
    # Set the upper bounds largest RF size to inf to make sure that very large targets are not filtered out
    max_rf_size[-layer_sizes_flat[-1] :] = torch.inf  # NOQA: Whitespace before ":"
    # Evaluate longer edge of the target projection against the min_rf_size
    binary_match &= min_rf_size[:, None] <= (upper_bound_multiplier * targets_sizes.max(dim=1).values[None, :])
    # Evaluate shorter edge of the target projection against the max_rf_size
    binary_match &= max_rf_size[:, None] >= (lower_bound_multiplier * targets_sizes.min(dim=1).values[None, :])

    return binary_match


@torch.jit.script
def sinkhorn(
    col_marginals: torch.Tensor,
    row_marginals: torch.Tensor,
    cost: torch.Tensor,
    eps: float = 1e-3,
    iter_min: int = 20,
    iter_max: int = 100,
    evaluation_frequency: int = 25,
    threshold: float = 1e-2,
) -> torch.Tensor:
    """
    Calculate transport plan in log space to avoid numerical instabilities.
    See the paragraph on numerical stability: https://cs231n.github.io/linear-classify/#softmax-classifier
    Most likely, the original implementation is this one:
    https://github.com/gpeyre/SinkhornAutoDiff/blob/1e6c8c38974a325bb59cbc5b8cb6af5787b4f58d/sinkhorn_pointcloud.py
    which is provided by the authors of many papers in the field of OT problems.
    :param col_marginals: initial targets information [M + 1] (supply)
    :param row_marginals: initial information [N] (demand)
    :param cost: initial cost matrix [N, M+1]
    :param eps:
    :param iter_min:
    :param iter_max:
    :param evaluation_frequency:
    :param threshold:
    :return:
    """
    mu = col_marginals
    nu = row_marginals
    u = torch.ones_like(mu)
    v = torch.ones_like(nu)

    # Move mu and nu to log domain once
    nu.add_(1e-8).log_()
    mu.add_(1e-8).log_()

    for i in range(iter_max):
        _u = u
        v.add_(eps * (nu - torch.logsumexp(((v[:, None] + u[None, :] - cost) / eps), dim=1)))
        u = u.add(eps * (mu - torch.logsumexp(((v[:, None] + u[None, :] - cost) / eps), dim=0)))
        if i >= iter_min and i % evaluation_frequency == 0:
            if torch.norm(_u - u) < threshold:  # NOQA
                break

    # Transport plan pi = diag(a)*K*diag(b)
    pi = torch.exp((v[:, None] + u[None, :] - cost) / eps)
    return pi


def dynamic_k(
    iou: torch.Tensor,
    n_candidates: torch.Tensor,
    strategy: Literal["iou_sum", "quality_mass"] = "iou_sum",
    min_k: int = 5,
    max_k: int = 30,
    quality_mass: float = 3.0,
    probability: torch.Tensor | None = None,
    quality_exponents: tuple[float, float] = (0.5, 0.5),
) -> torch.Tensor:
    """
    The dynamic k (supply) of each target in the optimal transport assignment, from the quality of its predictions.
    :param iou: The IoUs between the predictions and the targets, zero outside the pre-mapping [N, M]
    :param n_candidates: The number of predictions pre-mapped to each target [M]
    :param strategy:
        `iou_sum`:      the sum of the max_k largest IoUs, at least min_k (OTA/SimOTA)
        `quality_mass`: the number of the largest qualities (in descending order) that accumulate to quality_mass;
                        max_k if they never do; at least min_k, but at most the number of candidates (at least 1).
    :param min_k: The lower bound of k
    :param max_k: The number of predictions considered per target, the upper bound of k
    :param quality_mass: The quality mass that the predictions assigned to a target should accumulate
    :param probability: The predicted probability of the target class [N, M] (quality_mass only); without, the quality
        is the IoU
    :param quality_exponents: The exponents (a, b) of the quality p^a * IoU^b (quality_mass only)
    :return: The dynamic k of each target [M]
    """
    if strategy == "iou_sum":
        top = torch.topk(iou, dim=0, k=min(max_k, iou.shape[0])).values
        return torch.clamp(top.sum(dim=0), min=min_k)
    if strategy != "quality_mass":
        raise ValueError(f"Unknown dynamic k strategy {strategy}.")
    quality = iou
    if probability is not None:
        quality = probability ** quality_exponents[0] * iou.clamp(min=0) ** quality_exponents[1]
    # The qualities of each target's best predictions, in descending order
    top = torch.topk(quality, dim=0, k=min(max_k, quality.shape[0])).values
    # Aggregate the quality of all better predictions; this allows counting how many predictions are required at least
    #   to reach the quality mass
    partial_sum = torch.cumsum(top, dim=0) - top
    k = (partial_sum < quality_mass).sum(dim=0)
    # At least min_k, but never more than the candidates (the predictions with the target in their receptive field),
    #   which wins over min_k; at least 1, because a zero supply stops the Sinkhorn iteration (a target whose
    #   projection lies outside the grid can have no candidates)
    return torch.clamp(k, min=torch.full_like(k, min_k), max=n_candidates.to(k).clamp(min=1)).float()


def limit_positives_to_k(match_index: torch.Tensor, pi: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    Keep at most ceil(k) of the predictions assigned to each target, those with the largest share of the transport plan
    in the column of the target; assign the others to the background.
    :param match_index: The target index of each prediction, -1 for the background [N]
    :param pi: The transport plan without the background column [N, M]
    :param k: The dynamic k of each target [M]
    :return: The limited target index of each prediction [N]
    """
    foreground = match_index >= 0
    if not foreground.any():
        return match_index
    rows = foreground.nonzero()[:, 0]
    targets = match_index[rows]
    share = pi[rows, targets]
    # Sort by the target (stable), within each target by the descending share: the rank within its target
    order = torch.argsort(share, descending=True, stable=True)
    order = order[torch.argsort(targets[order], stable=True)]
    counts = torch.bincount(targets, minlength=pi.shape[1])
    starts = torch.cumsum(counts, dim=0) - counts
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device) - starts[targets[order]]
    limited = match_index.clone()
    limited[rows[rank >= torch.ceil(k[targets]).long()]] = -1
    return limited
