from math import pi
from types import SimpleNamespace

import pytest
import torch

from point_frustums.config_dataclasses.point_frustums import Logging, Predictions
from point_frustums.geometry.rotation_matrix import rotation_matrix_to_yaw, rz_from_yaw
from point_frustums.geometry.utils import angle_to_neg_pi_to_pi
from point_frustums.metrics.detection.nds import NuScenesDetectionScore
from point_frustums.models.point_pillars import PillarFeatureNet, PointPillars, PointPillarsModel, limit_period

# pylint: disable=protected-access


def module(n_cells: int = 16, extent: float = 8.0, **kwargs) -> PointPillars:
    model = PointPillarsModel(n_cells=n_cells, extent=extent, channels=[8, 8], n_convs=[1, 1], strides=[1, 2], n_up=8)
    return PointPillars(model=model, predictions=Predictions(score_threshold=0.0), logging=Logging(), **kwargs)


def targets(n: int = 3, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    classes = torch.tensor([1, 0, 7])[:n]
    sizes = torch.tensor([[1.9, 4.6, 1.7], [0.6, 0.7, 1.7], [0.4, 0.4, 1.0]])[:n]
    center = torch.cat((torch.rand(n, 2, generator=g) * 10 - 5, torch.full((n, 1), -0.9)), dim=1)
    yaw = torch.rand(n, generator=g) * 2 * pi - pi
    return {
        "class": classes,
        "center": center,
        "wlh": sizes,
        "orientation": rz_from_yaw(yaw),
        "velocity": torch.rand(n, 3, generator=g),
        "attribute": torch.tensor([0, 3, -1])[:n],
    }


def test_limit_period():
    x = torch.linspace(-10, 10, 101)
    y = limit_period(x, 0.3, pi)
    assert torch.all((y >= 0.3) & (y < 0.3 + pi))
    assert torch.allclose(torch.sin(2 * (y - x)), torch.zeros_like(x), atol=1e-5)


def test_box_coder_roundtrip():
    m = module()
    t = targets()
    yaw = rotation_matrix_to_yaw(t["orientation"])
    anchors = m.anchors[[0, 1, 5, 17]][:3]
    encoded = m._encode_box(anchors, t["center"], t["wlh"], yaw)
    direction = torch.nn.functional.one_hot(m._direction_target(yaw), 2).float()
    center, wlh, yaw_decoded = m._decode_box(anchors, encoded, direction)
    assert torch.allclose(center, t["center"], atol=1e-5)
    assert torch.allclose(wlh, t["wlh"], atol=1e-5)
    assert torch.allclose(angle_to_neg_pi_to_pi(yaw_decoded - yaw), torch.zeros_like(yaw), atol=1e-5)


def test_anchor_layout_matches_head_output():
    m = module()
    out = m.model({"LIDAR_TOP": [torch.randn(50, 8) * 4]})
    n_anchors = m.model.n_classes * m.model.n_rotations
    assert out["class"].shape == (1, 16 * 16 * n_anchors)
    assert out["box"].shape == (1, 16 * 16 * n_anchors, 7)
    assert m.anchors.shape == (16 * 16 * n_anchors, 7)
    # (y, x, anchor) order: the second cell is one cell further along x
    assert torch.allclose(m.anchors[n_anchors, :2] - m.anchors[0, :2], torch.tensor([1.0, 0.0]))
    assert torch.allclose(m.anchors[16 * n_anchors, :2] - m.anchors[0, :2], torch.tensor([0.0, 1.0]))
    assert m.anchors_class[:n_anchors].tolist() == torch.arange(10).repeat_interleave(2).tolist()


def test_assignment():
    m = module()
    t = targets()
    index = m.assign(t)
    for j in range(3):
        assigned = torch.nonzero(index == j)[:, 0]
        assert len(assigned) >= 1, "each target gets at least its best anchor"
        assert torch.all(m.anchors_class[assigned] == t["class"][j])
        # The assigned anchors are close to the target
        assert (m.anchors[assigned, :2] - t["center"][j, :2]).norm(dim=-1).max() < 3
    assert (index == -1).sum() > 0.9 * len(index)


def test_pillar_features_max_per_pillar():
    net = PillarFeatureNet(n_cells=4, extent=2.0, n_channels=6).eval()
    points = torch.tensor([[0.2, 0.2, 0, 0, 0], [0.7, 0.3, 1, 1, 1], [-1.5, 1.5, 0, 0, 0], [9.0, 0, 0, 0, 0]])
    image = net([torch.cat((points, torch.zeros(4, 3)), dim=1)])
    assert image.shape == (1, 6, 4, 4)
    occupied = image.abs().sum(dim=1)[0] > 0
    # x 0.2 / 0.7 -> column 2, y 0.2 / 0.3 -> row 2; (-1.5, 1.5) -> row 3, column 0; x = 9 is outside
    assert occupied.nonzero().tolist() == [[2, 2], [3, 0]]


def test_parameter_count_matches_the_baseline():
    n = sum(p.numel() for p in PointPillarsModel().parameters())
    assert 2.2e6 < n < 2.6e6  # PointFrustums cmp-max: 2.44M


@pytest.mark.parametrize("seed", [0])
def test_training_reduces_the_loss_and_detects(seed):
    torch.manual_seed(seed)
    m = module()
    t = targets()
    # Points on the targets so that the pillars carry the information
    points = torch.cat([c + torch.randn(40, 3) * 0.2 for c in t["center"]] + [torch.randn(40, 3) * 6])
    lidar = {"LIDAR_TOP": [torch.cat((points, torch.zeros(len(points), 5)), dim=1)]}
    ego = [torch.zeros(3)]
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(150):
        losses = m.get_losses(m.model(lidar), [t], ego)
        loss = m.sum_losses(losses)
        first = first if first is not None else loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.2 * first
    m.eval()
    with torch.no_grad():
        detections = m.get_detections(m.model(lidar), ego)[0]
    top = detections["score"].argsort(descending=True)[:3]
    assert sorted(detections["class"][top].tolist()) == sorted(t["class"].tolist())
    for j in range(3):
        same = detections["class"][top] == t["class"][j]
        assert (detections["center"][top][same] - t["center"][j]).norm(dim=-1).min() < 0.3


def test_detections_name_the_level_that_adds_most_to_their_score():
    """Ensure that the parts of the levels add up to the class logits, that a detection's level is the largest part of
    its anchor, and that a training step does not evaluate levels."""
    torch.manual_seed(0)
    m = module().eval()
    lidar, ego = {"LIDAR_TOP": [torch.randn(200, 8) * 4]}, [torch.zeros(3)]
    n_up, head = 8, m.model.head
    with torch.no_grad():
        x = m.model.backbone(m.model.pillars(lidar["LIDAR_TOP"]))
        output = m.model(lidar)
        mean = x.mean(dim=(2, 3), keepdim=True).expand_as(x)
        # The logits with only one level's features, the others at their mean over the frame
        background = head(mean)["class"]
        alone = []
        for level in range(2):
            only = mean.clone()
            only[:, level * n_up : (level + 1) * n_up] = x[:, level * n_up : (level + 1) * n_up]
            alone.append(head(only)["class"] - background)
    parts = torch.stack(alone)
    assert torch.allclose(parts.sum(dim=0) + background, output["class"], atol=1e-4)
    assert set(output["level"].unique().tolist()) == {0, 1}
    clear = (parts[0] - parts[1]).abs() > 1e-4
    assert torch.equal(output["level"][clear], parts.argmax(dim=0)[clear])

    detections = m.get_detections(output, ego)[0]
    anchors = [
        int(torch.nonzero((output["class"][0].sigmoid() == s) & (m.anchors_class == c))[0, 0])
        for s, c in zip(detections["score"], detections["class"], strict=True)
    ]
    assert len(anchors) > 0 and detections["level"].tolist() == output["level"][0, anchors].tolist()
    assert m.detection_levels["names"] == ["l0", "l1"]

    sample, anchor = torch.zeros(300, dtype=torch.long), torch.randint(0, output["level"].shape[1], (300,))
    at = head.dominant_level_at(x, sample, anchor, n_levels=2)
    assert torch.equal(at[clear[0, anchor]], output["level"][0, anchor][clear[0, anchor]])

    output = m.train().model(lidar)
    assert "level" not in output and "level" not in m.get_detections(output, ego)[0]


def test_positives_are_counted_per_level():
    """Ensure that training steps add up their positive anchors per level, over frames with and without targets, and that
    nothing is counted outside of a training."""
    torch.manual_seed(0)
    m, logged = module().train(), {}
    m.log, m.log_dict = lambda *_, **__: None, lambda values, **_: logged.update(values)
    m._writes_logs = lambda: True
    lidar, ego = {"LIDAR_TOP": [torch.randn(200, 8) * 4 for _ in range(2)]}, [torch.zeros(3)] * 2
    empty = {k: v[:0] for k, v in targets().items()}

    def step(*batch) -> list[float]:
        m.get_losses(m.model(lidar), list(batch), ego)
        m._log_assignments()
        return [float(logged[f"TargetAssignments/Level {i}"]) for i in range(2)]

    m.get_losses(m.model(lidar), [targets(), targets()], ego)
    m._trainer = SimpleNamespace(training=True)
    assert step(empty, empty) == [0, 0]
    n = int((m.assign(targets()) >= 0).sum())
    first = step(empty, targets())
    assert sum(first) == n > 0
    assert sum(step(targets(), targets())) == 3 * n


def test_the_loggers_learn_which_direction_is_better():
    """Ensure that at the start of a training each logged detection metric has its direction, for the loggers that take
    it, and that another logger is left alone."""
    names = ["car", "bus"]
    classes = SimpleNamespace(from_index=lambda i: SimpleNamespace(name=names[i]), from_name={}.__getitem__)
    metrics = [NuScenesDetectionScore(SimpleNamespace(classes=classes), n_classes=2, tag=t) for t in ("Metric", "MetricRange")]  # fmt: skip
    m, defined = module(lr_schedule="one_cycle"), {}
    m.nds_val, m.nds_val_range = metrics
    m._trainer = SimpleNamespace(loggers=[object(), SimpleNamespace(define_metrics=defined.update)])
    m.on_train_start()
    values = dict.fromkeys(NuScenesDetectionScore.log_metrics, 0.0)
    values["per_class_value"] = {k: dict.fromkeys(names, 0.0) for k in NuScenesDetectionScore.log_per_class_metrics}
    assert all(set(metric.log_dict(values, mode="val")) <= set(defined) for metric in metrics)
    highest = {name for name, direction in defined.items() if direction == "max" and name.startswith("MetricRange/")}
    assert highest == {f"MetricRange/{k}/{mode}" for k in ("NDS", "mAP") for mode in ("train", "test", "val")} | {
        "MetricRange/AP/car",
        "MetricRange/AP/bus",
    }


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_configure_optimizers(optimizer):
    """The optimizer setup shared with PointFrustums works for PointPillars, with AdamW and with Muon; Muon gets the
    convolution weights of the backbone, not the input layer of the pillar net or the output layers of the head."""
    from point_frustums.models.training.optimizers import MuonAdamW  # pylint: disable=import-outside-toplevel

    m = module(optimizer=optimizer, lr_schedule="constant", lr=1e-3)
    config = m.configure_optimizers()
    opt = config["optimizer"]
    if optimizer == "adamw":
        assert isinstance(opt, torch.optim.AdamW)
        return
    assert isinstance(opt, MuonAdamW)
    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    assert id(m.model.pillars.linear.weight) not in muon_ids
    assert not any(id(p) in muon_ids for p in m.model.head.convs.parameters())
    backbone_convs = [mod.weight for mod in m.model.backbone.modules() if isinstance(mod, torch.nn.Conv2d)]
    assert backbone_convs and all(id(p) in muon_ids for p in backbone_convs)
    # Every parameter is in exactly one group
    all_ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(all_ids) == sorted(id(p) for p in m.parameters())
