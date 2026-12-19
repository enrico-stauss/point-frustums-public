"""
End-to-end test of the optimal transport target assignment (PointFrustums._assign_target_index_to_features): the
pre-mapping by receptive fields, the cost matrix, the unbalanced Sinkhorn solver and the decoding, applied to the
predictions of a poorly and of a well-trained model in a synthetic scene.
"""

import dataclasses
from functools import partial
from math import pi
from unittest.mock import Mock

import pytest
import torch
from torchvision.ops import sigmoid_focal_loss

from point_frustums.config_dataclasses.fpn import ConfigFPNLayer
from point_frustums.config_dataclasses.point_frustums import ConfigDiscretize, TargetAssignment
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch, sph_to_cart_torch
from point_frustums.geometry.rotation_matrix import rotation_matrix_from_axis_angle
from point_frustums.geometry.utils import get_corners_3d, get_featuremap_projection_boundaries, iou_vol_3d
from point_frustums.metrics.detection.featuremap_level_assignments import MissedTargets, PreassignmentOutflows
from point_frustums.models.point_frustums import PointFrustums
from point_frustums.models.training.target_assignment import dynamic_k, match_target_projection_to_receptive_field

# pylint: disable=protected-access

DEVICES = (
    ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
)
N_CLASSES = 3
# The target assignment of configs/models/point_frustums.yaml
ASSIGNMENT = TargetAssignment(
    alpha=1.5,
    beta=1.0,
    gamma=1.2,
    kappa=4.0,
    min_k=5,
    max_k=30,
    epsilon=0.1,
    threshold=1e-3,
    max_iter=1000,
    upper_bound_multiplier=2.0,
    lower_bound_multiplier=0.8,
)


# The dynamic k from the quality mass (class probability and IoU) instead of the IoU sum, at most ceil(k) positives
# per target
QUALITY_MASS = dataclasses.replace(ASSIGNMENT, dynamic_k="quality_mass", quality_mass=3.0, limit_positives_to_k=True)
ASSIGNMENTS = {"iou_sum": ASSIGNMENT, "quality_mass": QUALITY_MASS}


def module(device: torch.device, assignment: TargetAssignment = ASSIGNMENT) -> Mock:
    """
    A PointFrustums mock with the featuremaps of 3 layers on 16 x 128 input frustums (polar 80-120°, azimuthal
    360°): l0 with the stride 1, l1 with the stride 2 and l2 with the stride 4.
    """
    m = Mock()
    m.fpn_layers = {
        "l0": ConfigFPNLayer(n_blocks=1, n_channels=1, downsampling_horizontal=False, downsampling_vertical=False),
        "l1": ConfigFPNLayer(n_blocks=1, n_channels=1, downsampling_horizontal=True, downsampling_vertical=True),
        "l2": ConfigFPNLayer(n_blocks=1, n_channels=1, downsampling_horizontal=True, downsampling_vertical=True),
    }
    m.fpn_extra_layers = {}
    m.model.head.n_convolutions_classification = 2
    m.model.head.n_convolutions_regression = 2
    m.discretization = ConfigDiscretize(
        n_splits_pol=16, n_splits_azi=128, fov_azi_deg=(-180, 180), fov_pol_deg=(80, 120)
    )
    m.strides = {"l0": (1, 1), "l1": (2, 2), "l2": (4, 4)}
    m._evaluate_receptive_fields = partial(PointFrustums._evaluate_receptive_fields, self=m)
    m.register_buffer = partial(setattr, m)
    m.featuremap_parametrization = PointFrustums._register_featuremap_parametrization(m)
    m.receptive_fields_centers = m.feat_rfs_centers.to(device)
    m.receptive_fields_sizes = m.feat_rfs_sizes.to(device)
    m.device = device
    m.annotations.n_classes = N_CLASSES
    m.target_assignment = assignment
    m.trainer.training = False
    m.logging.render_target_assignment = False
    m._optimal_transport_problems = partial(PointFrustums._optimal_transport_problems, m)
    m._assignment_cost = partial(PointFrustums._assignment_cost, m)
    m._match_transport_plan = partial(PointFrustums._match_transport_plan, m)
    return m


def yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(angle.numel(), 3)
    return rotation_matrix_from_axis_angle(axis=axis, angle=angle.reshape(-1))


def scene(m: Mock, state: str, seed: int = 0) -> tuple[dict, ...]:
    """
    4 cars 8-25 m around the sensor and one prediction per feature vector.
    - poorly_trained: every feature vector predicts a random box somewhere along its ray, with uncertain class scores
      (as early in training); boxes overlap the targets at most by chance.
    - well_trained: confident background everywhere, except the feature vectors that observe a target: they predict
      that target, accurately at its center and increasingly poorly (position, confidence) towards its outline.
    """
    g = torch.Generator().manual_seed(seed)
    radius = torch.tensor([8.0, 12.0, 18.0, 25.0])
    azimuth = torch.tensor([0.3, 2.0, -1.2, -2.6])
    heading = torch.tensor([0.5, -1.0, 2.2, 0.0])
    centers = torch.stack([radius * torch.cos(azimuth), radius * torch.sin(azimuth), torch.full((4,), -1.0)], dim=-1)
    wlh = torch.tensor([[1.9, 4.6, 1.6]]).repeat(4, 1)
    targets = {"center": centers, "wlh": wlh, "orientation": yaw_matrix(heading), "class": torch.tensor([0, 1, 2, 0])}

    pol_azi = m.feat_center_pol_azi
    n = pol_azi.shape[0]
    ray = sph_to_cart_torch(torch.stack([torch.ones(n), pol_azi[:, 0], pol_azi[:, 1]], dim=-1))
    p_centers = ray * (torch.rand(n, generator=g) * 30 + 3)[:, None]
    p_wlh = torch.rand(n, 3, generator=g) * 2 + 0.5
    p_yaw = torch.rand(n, generator=g) * 2 * pi
    p_logits = torch.randn(n, N_CLASSES, generator=g) * 0.3 - 2.0
    if state == "well_trained":
        p_logits = torch.randn(n, N_CLASSES, generator=g) * 0.3 - 5.0
        # Angular distance of each feature vector to each target center, relative to the angular radius of the target
        target_sph = cart_to_sph_torch(centers)
        d_pol = pol_azi[:, None, 0] - target_sph[None, :, 1]
        d_azi = torch.remainder(pol_azi[:, None, 1] - target_sph[None, :, 2] + pi, 2 * pi) - pi
        relative = torch.sqrt(d_pol**2 + d_azi**2) / (wlh.norm(dim=-1) / 2 / radius)[None, :]
        relative, nearest = relative.min(dim=1)
        observes = relative < 1.0
        rel, t = relative[observes], nearest[observes]
        n_obs = int(observes.sum())
        noise = torch.randn(n_obs, 3, generator=g) * (0.1 + 1.5 * rel[:, None]) * torch.tensor([1.0, 1.0, 0.3])
        p_centers[observes] = centers[t] + noise
        p_wlh[observes] = wlh[t] * (1 + 0.05 * torch.randn(n_obs, 3, generator=g))
        p_yaw[observes] = heading[t] + 0.05 * torch.randn(n_obs, generator=g)
        p_logits[observes] = -5.0
        p_logits[observes, targets["class"][t]] = 3.0 - 4.0 * rel
    predictions = {
        "labels": p_logits,
        "centers": p_centers,
        "corners": get_corners_3d(p_centers, p_wlh, yaw_matrix(p_yaw)),
    }
    return targets, predictions


def assign_batch(m: Mock, samples: list[tuple[dict, dict]], device: torch.device) -> list[torch.Tensor]:
    """The assignment of a batch of (targets, predictions)"""
    targets = [{k: v.to(device) for k, v in t.items()} for t, _ in samples]
    indices = PointFrustums._assign_target_index_to_features(
        m,
        targets=targets,
        target_labels=[torch.nn.functional.one_hot(t["class"], N_CLASSES).float() for t in targets],
        target_corners=[get_corners_3d(t["center"], t["wlh"], t["orientation"]) for t in targets],
        feat_labels=torch.stack([p["labels"] for _, p in samples]).to(device),
        feat_centers=torch.stack([p["centers"] for _, p in samples]).to(device),
        feat_corners=torch.stack([p["corners"] for _, p in samples]).to(device),
    )
    return [index.cpu() for index in indices]


def assign(m: Mock, targets: dict, predictions: dict, device: torch.device) -> torch.Tensor:
    return assign_batch(m, [(targets, predictions)], device)[0]


def pre_mapping(m: Mock, targets: dict) -> torch.Tensor:
    """The feature vectors whose receptive field matches the projection of the target [N, T]"""
    d = m.discretization
    projection = get_featuremap_projection_boundaries(
        centers=targets["center"],
        wlh=targets["wlh"],
        orientation=targets["orientation"],
        fov_pol=d.fov_pol,
        fov_azi=d.fov_azi,
        delta_pol=d.delta_pol,
        delta_azi=d.delta_azi,
    )
    return match_target_projection_to_receptive_field(
        targets_projections=projection,
        rf_centers=m.feat_rfs_centers,
        rf_sizes=m.feat_rfs_sizes,
        layer_sizes_flat=m.featuremap_parametrization.layer_sizes_flat,
        base_featuremap_width=d.n_splits_azi,
        upper_bound_multiplier=ASSIGNMENT.upper_bound_multiplier,
        lower_bound_multiplier=ASSIGNMENT.lower_bound_multiplier,
    )


def evaluate(state: str, device: torch.device, assignment: TargetAssignment) -> dict[str, torch.Tensor]:
    m = module(device, assignment)
    targets, predictions = scene(m, state)
    index = assign(m, targets, predictions, device)
    target_corners = get_corners_3d(targets["center"], targets["wlh"], targets["orientation"])
    iou = iou_vol_3d(predictions["corners"][:, None], target_corners[None])[0]
    candidates = pre_mapping(m, targets)
    positive = index >= 0
    return {
        "index": index,
        "iou": iou,
        "candidates": candidates,
        "per_target": torch.bincount(index[positive], minlength=targets["class"].numel()),
        "iou_positives": iou[positive.nonzero()[:, 0], index[positive]],
        "k": dynamic_k(
            iou * candidates,
            candidates.sum(dim=0),
            assignment.dynamic_k,
            assignment.min_k,
            assignment.max_k,
            assignment.quality_mass,
            predictions["labels"].sigmoid()[:, targets["class"]],
            assignment.quality_exponents,
        ),
        "targets": targets,
        "predictions": predictions,
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", ["iou_sum", "quality_mass"])
@pytest.mark.parametrize("state", ["poorly_trained", "well_trained"])
def test_assignment_of_poorly_and_well_trained_predictions(state: str, dynamic: str, device: str):
    device = torch.device(device)
    assignment = ASSIGNMENTS[dynamic]
    r = evaluate(state, device, assignment)
    index, iou, candidates, per_target = r["index"], r["iou"], r["candidates"], r["per_target"]
    positive = index >= 0

    # Every target is assigned several predictions, all of them among its candidates (the receptive field prior)
    assert (per_target >= 2).all(), per_target
    assert candidates[positive.nonzero()[:, 0], index[positive]].all()

    if state == "poorly_trained":
        # Even though no prediction overlaps its target well
        assert r["iou_positives"].mean() < 0.1
    else:
        assert r["iou_positives"].mean() > 0.35
        for t in range(len(per_target)):
            own = index == t
            unassigned = candidates[:, t] & ~own
            if dynamic == "iou_sum":
                # The assigned predictions are the best candidates of the target: no unassigned candidate overlaps the
                # target better than the worst one assigned, and every good candidate (IoU > 0.5) is assigned
                if unassigned.any():
                    assert iou[unassigned, t].max() <= iou[own, t].min(), t
                assert own[candidates[:, t] & (iou[:, t] > 0.5)].all(), t
            else:
                # The best candidate of the target is assigned
                assert own[candidates[:, t]][iou[candidates[:, t], t].argmax()], t

    if dynamic == "quality_mass":
        # At most ceil(k) positives per target
        assert (per_target <= torch.ceil(r["k"])).all(), (per_target, r["k"])
        if state == "well_trained":
            # Fewer, but better positives than for the poorly trained predictions and than with the IoU sum
            poorly = evaluate("poorly_trained", device, assignment)
            assert per_target.sum() < poorly["per_target"].sum()
            iou_sum = evaluate(state, device, ASSIGNMENT)
            assert per_target.sum() < iou_sum["per_target"].sum()
            assert r["iou_positives"].mean() > iou_sum["iou_positives"].mean()

    if device.type != "cpu":
        # The GPU kernels (IoU, Sinkhorn) yield the same assignment as the CPU implementation
        assert torch.equal(index, evaluate(state, torch.device("cpu"), assignment)["index"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", ["iou_sum", "quality_mass"])
def test_batch_assigns_each_sample_as_alone(device: str, dynamic: str):
    """Ensure that the samples of a batch, whose transport problems are solved together, are assigned as if each
    were alone, with either dynamic k, and that a sample without targets is all background."""
    device = torch.device(device)
    m = module(device, ASSIGNMENTS[dynamic])
    poorly, well = scene(m, "poorly_trained", seed=1), scene(m, "well_trained", seed=2)
    empty_targets = {k: v[:0] for k, v in poorly[0].items()}
    batch = assign_batch(m, [poorly, (empty_targets, poorly[1]), well], device)
    assert torch.equal(batch[0], assign(m, *poorly, device))
    assert (batch[1] == -1).all()
    assert torch.equal(batch[2], assign(m, *well, device))


def test_render_target_assignment_without_a_3d_logger(monkeypatch):
    """render_target_assignment hands the boxes to the loggers with a 3D viewer (wandb) and skips the others"""
    # pylint: disable=import-outside-toplevel
    from point_frustums.logging import WRITERS, Writer

    rendered = []

    class SpyWriter(Writer):
        def write_target_assignment(self, payload, step):
            rendered.append(payload)

    monkeypatch.setitem(WRITERS, "Spy3DLogger", SpyWriter)
    m = module(torch.device("cpu"))
    m.logging.render_target_assignment = True
    m.global_step = 0
    targets, predictions = scene(m, "well_trained")
    m.loggers = []
    index = assign(m, targets, predictions, torch.device("cpu"))
    m.loggers = [object(), type("Spy3DLogger", (), {})()]
    assert torch.equal(assign(m, targets, predictions, torch.device("cpu")), index)
    assert len(rendered) == 1 and len(rendered[0].target_corners) == targets["class"].numel()


def test_assignment_with_no_premapped_candidates():
    """Ensure that a sample whose targets all fall outside the polar FOV assigns background and counts them as missed."""
    device = torch.device("cpu")
    m = module(device)
    well_targets, predictions = scene(m, "well_trained")
    # Place targets directly above the sensor (polar angle ~0 deg, far outside the 80-120 deg polar FOV)
    outside_targets = {
        **well_targets,
        "center": torch.tensor([[0.0, 0.0, 50.0], [1.0, 0.0, 50.0]]),
        "wlh": well_targets["wlh"][:2],
        "orientation": well_targets["orientation"][:2],
        "class": well_targets["class"][:2],
    }
    assert not pre_mapping(m, outside_targets).any()

    m.trainer.training = True
    m._assignment_stats = {"k": []}
    m.missed_targets = MissedTargets()
    m.preassignment_outflows = PreassignmentOutflows()

    alone = assign(m, outside_targets, predictions, device)
    assert (alone == -1).all()
    assert m.missed_targets.compute().item() == 2
    assert m.preassignment_outflows.outflow.item() == 0

    # Mixed with a normal sample in the same batch: the normal sample is unaffected
    m.trainer.training = False
    batch = assign_batch(m, [(outside_targets, predictions), (well_targets, predictions)], device)
    assert (batch[0] == -1).all()
    assert torch.equal(batch[1], assign(m, well_targets, predictions, device))


def dense_cost(m: Mock, targets: dict, predictions: dict) -> torch.Tensor:
    """The cost [N, T + 1] of one sample, with the focal loss broadcast to [N, T, n_classes] (the reference)"""
    a = m.target_assignment
    candidates = pre_mapping(m, targets)
    labels = torch.nn.functional.one_hot(targets["class"], N_CLASSES).float()
    target_corners = get_corners_3d(targets["center"], targets["wlh"], targets["orientation"])
    iou = iou_vol_3d(predictions["corners"][:, None], target_corners[None])[0] * candidates
    distance = (predictions["centers"][:, None] - targets["center"][None]).norm(dim=-1)
    distance = (distance / targets["wlh"].norm(dim=-1)[None] / a.kappa).tanh() * candidates
    shape = candidates.shape + (N_CLASSES,)
    logits = predictions["labels"]
    classification = sigmoid_focal_loss(logits[:, None].expand(shape), labels[None].expand(shape), reduction="none")
    classification = classification.sum(dim=-1).tanh()
    outside = classification.clamp(min=classification[candidates].max() + 1e-2)
    classification = torch.where(candidates, classification, outside)
    cost = (a.beta + a.gamma) * (~candidates).float() + 0.2 + a.alpha * classification + a.beta * (1 - iou)
    cost = cost + a.gamma * distance
    background = sigmoid_focal_loss(logits, torch.zeros_like(logits), reduction="none").sum(dim=-1).tanh()
    return torch.cat((cost, background[:, None] + a.beta + a.gamma + 0.1), dim=1)


def test_batched_cost_equals_the_dense_cost_of_each_sample():
    """Ensure that the cost matrices built for a whole batch, with the focal loss summed over the classes per feature
    vector instead of broadcast to every target, equal the dense cost of each sample alone."""
    m = module(torch.device("cpu"))
    samples = [scene(m, "poorly_trained", seed=1), scene(m, "well_trained", seed=2)]
    targets = [t for t, _ in samples]
    problems = PointFrustums._optimal_transport_problems(
        m,
        targets=targets,
        target_labels=[torch.nn.functional.one_hot(t["class"], N_CLASSES).float() for t in targets],
        target_corners=[get_corners_3d(t["center"], t["wlh"], t["orientation"]) for t in targets],
        feat_labels=torch.stack([p["labels"] for _, p in samples]),
        feat_centers=torch.stack([p["centers"] for _, p in samples]),
        feat_corners=torch.stack([p["corners"] for _, p in samples]),
    )
    for i, (t, p) in enumerate(samples):
        (_, _, cost), candidates, _ = problems[i]
        assert torch.equal(candidates, pre_mapping(m, t))
        torch.testing.assert_close(cost, dense_cost(m, t, p), rtol=0, atol=1e-5)
