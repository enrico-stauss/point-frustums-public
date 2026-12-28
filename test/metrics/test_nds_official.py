"""
The NDS on synthetic boxes, so that no test here needs the dataset: against the official evaluation code (nuscenes-devkit)
and against values worked out by hand.
"""

from math import nan, pi
from types import SimpleNamespace

import pytest
import torch
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.detection.data_classes import DetectionBox, DetectionMetrics
from nuscenes.eval.detection.evaluate import DetectionEval, config_factory
from pyquaternion import Quaternion

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.geometry.rotation_matrix import rz_from_yaw
from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES, NuScenesDetectionScore

CLASSES = list(NUSCENES_CLASS_RANGES)
# Every target has one of them: the official code leaves targets without an attribute out of the AAE, ours counts them
ATTRIBUTES = ["vehicle.moving", "vehicle.parked", "vehicle.stopped"]
TP_ERRORS = {"ATE": "trans_err", "ASE": "scale_err", "AOE": "orient_err", "AVE": "vel_err", "AAE": "attr_err"}

Sample = tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]  # detections, targets


@pytest.fixture(name="dtype", autouse=True, params=[torch.float64, torch.float32], ids=["float64", "float32"])
def default_dtype(request):
    """Trainings evaluate in FP32; only FP64 shows a difference that is smaller than its rounding."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield request.param
    torch.set_default_dtype(previous)


def new_metric() -> NuScenesDetectionScore:
    return NuScenesDetectionScore(Annotations("LIDAR_TOP", 0.0, CLASSES, {}, {}, {}))


def ours(samples: list[Sample], metric: NuScenesDetectionScore | None = None) -> dict:
    metric = metric or new_metric()
    for detections, targets in samples:
        metric.update([detections], [targets])
    return metric.compute()


def official(samples: list[Sample]) -> DetectionMetrics:
    def eval_boxes(which: int) -> EvalBoxes:
        result = EvalBoxes()
        for token, sample in enumerate(samples):
            boxes = {k: v.tolist() for k, v in sample[which].items()}
            result.add_boxes(
                str(token),
                [
                    DetectionBox(
                        sample_token=str(token),
                        translation=boxes["center"][i],
                        size=boxes["wlh"][i],
                        rotation=list(Quaternion(axis=[0, 0, 1], angle=boxes["yaw"][i])),
                        velocity=boxes["velocity"][i],
                        detection_name=CLASSES[boxes["class"][i]],
                        attribute_name=ATTRIBUTES[boxes["attribute"][i]],
                        detection_score=boxes["score"][i],
                    )
                    for i in range(len(boxes["class"]))
                ],
            )
        return result

    # Its evaluation of loaded boxes, without the constructor, which loads them from the dataset
    evaluation = SimpleNamespace(
        pred_boxes=eval_boxes(0), gt_boxes=eval_boxes(1), cfg=config_factory("detection_cvpr_2019"), verbose=False
    )
    return DetectionEval.evaluate(evaluation)[0]


def random_boxes(classes: torch.Tensor, g: torch.Generator) -> dict[str, torch.Tensor]:
    n = len(classes)
    return {
        "class": classes,
        "center": torch.rand(n, 3, generator=g) * 60 - 30,
        "wlh": torch.rand(n, 3, generator=g) * 3 + 0.5,
        "yaw": torch.rand(n, generator=g) * 2 * pi - pi,
        "velocity": torch.rand(n, 2, generator=g) * 4 - 2,
        "attribute": torch.randint(0, len(ATTRIBUTES), (n,), generator=g),
        "score": torch.rand(n, generator=g),
    }


def with_orientation(boxes: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**boxes, "orientation": rz_from_yaw(boxes["yaw"])}


def random_samples(seed: int) -> list[Sample]:
    """
    Seven samples with 21 targets per class, of which most are detected with errors, some twice and some turned around,
    among false positives. The number is coprime to 100, so that no recall below 1 falls on one of the 101 points of the
    recall curve: there the two differ in the rounding of the points.
    """
    g = torch.Generator().manual_seed(seed)
    classes = torch.arange(len(CLASSES)).repeat(21)
    samples = []
    for sample_classes in classes[torch.randperm(len(classes), generator=g)].chunk(7):
        targets = random_boxes(sample_classes, g)
        n = len(sample_classes)
        rows = torch.arange(n)[torch.rand(n, generator=g) < 0.9]
        rows = torch.cat([rows, rows[::4]])  # each fourth twice
        found = {k: v[rows].clone() for k, v in targets.items()}
        m = len(rows)
        found["center"] += torch.randn(m, 3, generator=g) * 0.6
        found["wlh"] *= torch.rand(m, 3, generator=g) * 0.6 + 0.7
        found["yaw"] += torch.randn(m, generator=g) * 0.4 + pi * (torch.rand(m, generator=g) < 0.2)
        found["velocity"] += torch.randn(m, 2, generator=g) * 0.5
        found["attribute"] = (found["attribute"] + (torch.rand(m, generator=g) < 0.3)) % len(ATTRIBUTES)
        found["score"] = torch.rand(m, generator=g)
        false_positives = random_boxes(torch.randint(0, len(CLASSES), (8,), generator=g), g)
        targets["velocity"][torch.rand(n, generator=g) < 0.2] = nan  # unknown, as for objects seen only once
        detections = {k: torch.cat([found[k], false_positives[k]]) for k in found}
        samples.append((with_orientation(detections), with_orientation(targets)))
    return samples


def select(boxes: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[mask] for k, v in boxes.items()}


def of_class(boxes: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return boxes["class"] == CLASSES.index(name)


@pytest.mark.parametrize("seed", range(3))
def test_all_values_are_those_of_the_official_evaluation(seed: int, dtype: torch.dtype):
    """Ensure that NDS, mAP, the AP of each class and threshold and all errors are those of the official code, also for a
    class without targets, one without detections, one whose velocities are all unknown, and samples without either."""
    samples = random_samples(seed)
    for detections, targets in samples:
        targets["velocity"][of_class(targets, "trailer")] = nan
    samples = [(select(d, ~of_class(d, "bus")), select(t, ~of_class(t, "bicycle"))) for d, t in samples]
    nothing = select(samples[0][0], torch.zeros(len(samples[0][0]["class"]), dtype=torch.bool))
    (detections, targets), *others = samples
    samples = [(nothing, targets), (detections, nothing), (nothing, nothing), *others]

    result, reference = ours(samples), official(samples)
    tolerance = 1e-12 if dtype == torch.float64 else 1e-5
    expected = {"NDS": reference.nd_score, "mAP": reference.mean_ap}
    expected |= {f"m{ours_}": reference.tp_errors[theirs] for ours_, theirs in TP_ERRORS.items()}
    assert {k: result[k] for k in expected} == pytest.approx(expected, abs=tolerance)
    for name in CLASSES:
        for threshold, per_class in result["per_threshold"]["average"].items():
            assert per_class[name]["AP"] == pytest.approx(reference.get_label_ap(name, threshold), abs=tolerance), name
        for error, theirs in TP_ERRORS.items():
            value = pytest.approx(reference.get_label_tp(name, theirs), abs=tolerance, nan_ok=True)
            assert result["per_class_value"][error][name] == value, (name, error)
    # None of it because there is nothing to compare
    assert 0.2 < reference.mean_ap < 0.8 and all(0 < e < 1 for e in reference.tp_errors.values())
    assert reference.get_label_tp("trailer", "vel_err") == 1 and reference.get_label_tp("car", "vel_err") < 1


def one_of_each_class(too_fast: float = 0.3) -> Sample:
    """A target of each class 10 m apart, and its detection: 0.7 m beside it, half as wide, turned by 0.2 (the barrier by
    half a turn more, which for a barrier is the same) and faster by `too_fast`. The attribute is wrong for car and truck. Of
    two pedestrians one is missed."""
    n = len(CLASSES)
    targets = {
        "class": torch.arange(n),
        "center": torch.arange(n)[:, None] * torch.tensor([10.0, 0.0, 0.0]),
        "wlh": torch.tensor([[2.0, 4.0, 1.5]]).repeat(n, 1),
        "yaw": torch.linspace(-3, 3, n),
        "velocity": torch.tensor([[1.0, 2.0]]).repeat(n, 1),
        "attribute": torch.zeros(n, dtype=torch.long),
        "score": torch.linspace(0.5, 0.9, n),
    }
    detections = {k: v.clone() for k, v in targets.items()}
    detections["center"][:, 1] += 0.7
    detections["wlh"][:, 0] /= 2
    detections["yaw"] += 0.2 + pi * of_class(targets, "barrier")
    detections["velocity"][:, 0] += too_fast
    detections["attribute"][of_class(targets, "car") | of_class(targets, "truck")] = 1
    missed = select(targets, of_class(targets, "pedestrian"))
    missed["center"] = missed["center"] + 100
    targets = {k: torch.cat([v, missed[k]]) for k, v in targets.items()}
    return with_orientation(detections), with_orientation(targets)


@pytest.mark.parametrize("too_fast", [0.3, 2.5])
def test_values_worked_out_by_hand(too_fast: float):
    """Ensure that a simple case has the values that follow from the definition of the NDS, in which an error of more than 1
    costs no more than one of 1."""
    result = ours([one_of_each_class(too_fast)])
    # 0.7 m is a match at three of the four thresholds. Half of the pedestrians are found: the precision is 1 up to a
    # recall of 50 %, 40 of the 90 points that count
    ap = {name: 0.75 for name in CLASSES} | {"pedestrian": 0.75 * 40 / 90}
    assert result["per_class_value"]["AP"] == pytest.approx(ap, abs=1e-6)
    # The attribute is wrong for 2 of the 8 classes that have one
    expected = {"mAP": (9 * 0.75 + 1 / 3) / 10, "mATE": 0.7, "mASE": 0.5, "mAOE": 0.2, "mAVE": too_fast, "mAAE": 0.25}
    expected["NDS"] = (5 * expected["mAP"] + 0.3 + 0.5 + 0.8 + max(0, 1 - too_fast) + 0.75) / 10
    assert {k: result[k] for k in expected} == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("empty", ["detections", "targets", "both"])
def test_nothing_to_match_scores_zero(empty: str):
    """Ensure that a model without detections, data without targets, and neither of both give NDS 0 and all errors 1."""
    detections, targets = one_of_each_class()
    if empty in ("detections", "both"):
        detections = select(detections, torch.zeros(len(detections["class"]), dtype=torch.bool))
    if empty in ("targets", "both"):
        targets = select(targets, torch.zeros(len(targets["class"]), dtype=torch.bool))
    result = ours([(detections, targets)])
    assert {k: result[k] for k in ("NDS", "mAP")} == {"NDS": 0, "mAP": 0}
    assert {k: result[f"m{k}"] for k in TP_ERRORS} == dict.fromkeys(TP_ERRORS, 1)


def test_reset_forgets_the_epoch_before():
    """Ensure that after a reset the metric counts neither the targets nor the detections of before."""
    before, after = random_samples(0), [one_of_each_class()]
    metric = new_metric()
    first = ours(before, metric)
    metric.reset()
    again, fresh = ours(after, metric), ours(after)
    assert again["NDS"] == fresh["NDS"] != first["NDS"]
    assert again["per_class_value"]["AP"] == fresh["per_class_value"]["AP"]
