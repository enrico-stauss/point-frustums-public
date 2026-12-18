import json
import os
from collections.abc import Sequence
from enum import Enum
from functools import cache, cached_property
from itertools import chain
from math import isclose, pi
from typing import Optional

import pytest
import torch
from nuscenes import NuScenes as NuScDB
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import load_gt, add_center_dist, filter_eval_boxes
from nuscenes.eval.common.utils import angle_diff, center_distance
from nuscenes.eval.detection.algo import accumulate, calc_tp
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import config_factory
from pyquaternion import Quaternion

from point_frustums import ROOT_DIR
from point_frustums.geometry.rotation_matrix import rz_from_yaw
from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES, NuScenesDetectionScore, filter_by_class_range
from point_frustums.metrics.functional.nds import _calc_tp_err_orientation
from point_frustums.utils.environment_helpers import stored_data_root

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
MINI_ROOT = stored_data_root("NuScenes", "v1.0-mini", ROOT_DIR)


@pytest.fixture(autouse=True, scope="module")
def float64_default_dtype():
    """Evaluate in FP64, but restore the default afterward so it does not leak into other test modules."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


class Labels:
    def __init__(self, labels: Sequence):
        self.labels = Enum("labels", labels, start=0)

    def from_index(self, index: int) -> Enum:
        """
        Based on the integer label of the class, return an Enum for the class.
        :param index:
        :return:
        """
        return self.labels(index)

    def from_name(self, name: str) -> Enum:
        """
        Based on the class alias, return the Enum for the class.
        :param name:
        :return:
        """
        return self.labels[name]


class Annotations:
    coos: str = "LIDAR_TOP"
    class_aliases: list[str] = [
        "pedestrian",
        "car",
        "bus",
        "bicycle",
        "truck",
        "trailer",
        "construction_vehicle",
        "traffic_cone",
        "barrier",
        "motorcycle",
    ]
    alias_to_class: dict[str, str] = {
        "pedestrian": "human.pedestrian",
        "car": "vehicle.car",
        "bus": "vehicle.bus",
        "bicycle": "vehicle.bicycle",
        "truck": "vehicle.truck",
        "trailer": "vehicle.trailer",
        "construction_vehicle": "vehicle.construction",
        "traffic_cone": "movable_object.trafficcone",
        "barrier": "movable_object.barrier",
        "motorcycle": "vehicle.motorcycle",
    }
    alias_to_category: dict[str, str] = {
        "pedestrian": "pedestrian",
        "car": "vehicle",
        "bus": "vehicle",
        "bicycle": "cycle",
        "truck": "vehicle",
        "trailer": "vehicle",
        "construction_vehicle": "vehicle",
        "traffic_cone": "other",
        "barrier": "other",
        "motorcycle": "cycle",
    }
    category_to_attributes: dict[str, list] = {
        "pedestrian": ["moving", "standing", "sitting_lying_down"],
        "vehicle": ["moving", "parked", "stopped"],
        "cycle": ["with_rider", "without_rider"],
        "other": ["void"],
    }

    @cached_property
    def classes(self) -> Labels:
        """
        Return an Enum name to integer mapping created from the class aliases.
        :return:
        """
        return Labels(self.class_aliases)

    @cached_property
    def n_classes(self) -> int:
        return len(self.classes.labels)

    @cached_property
    def attributes(self) -> Labels:
        _attributes = list(set(chain.from_iterable(self.category_to_attributes.values())))
        return Labels(_attributes)

    @cached_property
    def n_attributes(self) -> int:
        return len(self.attributes.labels)

    @cached_property
    def class_to_alias(self) -> dict[str, str]:
        return {value: key for key, value in self.alias_to_class.items()}

    @cached_property
    def category_to_alias(self) -> dict[str, str]:
        return {value: key for key, value in self.alias_to_category.items()}

    def retrieve_class(self, class_name_verbose: str) -> Optional[Enum]:
        for class_alias, class_name_abbreviated in self.alias_to_class.items():
            if class_name_verbose.startswith(class_name_abbreviated):
                return self.classes.from_name(class_alias)
        return None

    def resolve_attribute(self, attribute: str, class_alias: str) -> str:
        """
        Resolve the short-form attribute to the verbose form. Check first, if the predicted attribute is at all valid
        for the predicted class, if it is not, replace with the category default.
        :param attribute: The short-form attribute {moving, standing, sitting_lying_down, parked, stopped, void, ...}
        :param class_alias:
        :return: The resolved, verbose attribute name
        """
        category = self.alias_to_category[class_alias]
        attribute_choices = self.category_to_attributes[category]
        if attribute not in attribute_choices:
            attribute = attribute_choices[0]

        if attribute == "void":
            attribute = ""
        else:
            attribute = f"{category}.{attribute}"

        return attribute


def load_targets(nuscenes_db: NuScDB, eval_split: str):
    return load_gt(nuscenes_db, eval_split, DetectionBox)


def load_detections(results_path: str):
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return EvalBoxes.deserialize(data["results"], DetectionBox)


def build_transformation_matrix(rotation: list, translation: list, inverse: bool = False) -> torch.Tensor:
    float_type = torch.get_default_dtype()
    rotation = torch.tensor(Quaternion(rotation).rotation_matrix).to(float_type)
    translation = torch.tensor(translation).to(float_type)
    matrix = torch.eye(4).to(float_type)
    if inverse:
        rotation = rotation.T
        translation = -rotation @ translation
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def transform_boxes(transformation: torch.Tensor, boxes: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Apply the 4x4 transformation matrix to centers, orientations and velocities.
    :param transformation:
    :param boxes:
    :return:
    """
    n = boxes["class"].numel()
    center = torch.ones((n, 4))
    center[:, :3] = boxes["center"]
    orientation = torch.eye(4)[None, ...].repeat(n, 1, 1)
    orientation[:, :3, :3] = boxes["orientation"]
    velocity = boxes["velocity"]
    center = torch.einsum("ij,...j->...i", transformation, center)[..., :3]
    orientation = torch.einsum("ij,...jk->...ik", transformation, orientation)[..., :3, :3]
    velocity = torch.einsum("ij,...j->...i", transformation[:2, :2], velocity)
    boxes["center"] = center
    boxes["orientation"] = orientation
    boxes["velocity"] = velocity
    return boxes


def prepare_boxes(
    nusc: NuScDB, boxes: EvalBoxes, annotations_config: Annotations, transform: bool = False
) -> dict[str, dict[str, torch.Tensor]]:
    """
    Load boxes, transform if specified, retrieve integer labels and stack into tensors.
    :param nusc:
    :param boxes:
    :param annotations_config:
    :param transform:
    :return:
    """
    float_type = torch.get_default_dtype()
    return_boxes = {}
    for sample_token, sample_boxes in boxes.boxes.items():
        sample_boxes: list[DetectionBox]
        sample = nusc.get("sample", sample_token)
        data_token = sample["data"][annotations_config.coos]
        sample_data = nusc.get("sample_data", data_token)
        # Create the transformation from the global to the EGO frame
        ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
        global_to_ego = build_transformation_matrix(ego_pose["rotation"], ego_pose["translation"], inverse=True)
        # Create the transformation from the EGO to the global frame
        sensor_pose = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
        ego_to_sensor = build_transformation_matrix(sensor_pose["rotation"], sensor_pose["translation"], inverse=True)
        # Chain the transformations
        global_to_sensor = torch.einsum("ij,jk->ik", ego_to_sensor, global_to_ego)

        sample_boxes_dict = {
            "class": [],
            "center": [],
            "ego_translation": [],
            "wlh": [],
            "orientation": [],
            "velocity": [],
            "attribute": [],
            "score": [],
        }

        for b in sample_boxes:
            sample_boxes_dict["class"].append(annotations_config.classes.from_name(b.detection_name).value)
            attribute = b.attribute_name.split(".")[-1] or "void"
            sample_boxes_dict["attribute"].append(annotations_config.attributes.from_name(attribute).value)
            sample_boxes_dict["center"].append(b.translation)
            sample_boxes_dict["ego_translation"].append(b.ego_translation)
            sample_boxes_dict["wlh"].append(b.size)
            sample_boxes_dict["orientation"].append(Quaternion(b.rotation).rotation_matrix)
            sample_boxes_dict["velocity"].append(b.velocity)
            sample_boxes_dict["score"].append(b.detection_score)

        sample_boxes_dict["class"] = torch.tensor(sample_boxes_dict["class"]).int()
        sample_boxes_dict["attribute"] = torch.tensor(sample_boxes_dict["attribute"]).int()
        sample_boxes_dict["center"] = torch.tensor(sample_boxes_dict["center"]).to(float_type)
        sample_boxes_dict["ego_translation"] = torch.tensor(sample_boxes_dict["ego_translation"]).to(float_type)
        sample_boxes_dict["wlh"] = torch.tensor(sample_boxes_dict["wlh"]).to(float_type)
        sample_boxes_dict["orientation"] = torch.tensor(sample_boxes_dict["orientation"]).to(float_type)
        sample_boxes_dict["velocity"] = torch.tensor(sample_boxes_dict["velocity"]).to(float_type)
        sample_boxes_dict["score"] = torch.tensor(sample_boxes_dict["score"]).to(float_type)

        if transform:
            # Transform to the coordinate system of the specified sensor
            sample_boxes_dict = transform_boxes(global_to_sensor, sample_boxes_dict)

        return_boxes[sample_token] = sample_boxes_dict

    return return_boxes


@cache
def mini_db() -> NuScDB:
    """Loaded once for all cases, and only where the dataset is available (not at import)"""
    return NuScDB("v1.0-mini", MINI_ROOT, verbose=False)


@pytest.mark.skipif(MINI_ROOT is None, reason="NuScenes v1.0-mini is not available")
@pytest.mark.parametrize("case", ["case_01", "case_02"])
class TestNuScenesDetectionScore:
    eval_split = "mini_val"
    annotations_config = Annotations()
    nuscenes_evaluator_config = config_factory("detection_cvpr_2019")

    @property
    def nuscenes_db(self) -> NuScDB:
        return mini_db()

    def _preprocess_boxes(self, boxes):
        boxes = add_center_dist(self.nuscenes_db, boxes)
        boxes = filter_eval_boxes(
            self.nuscenes_db,
            boxes,
            self.nuscenes_evaluator_config.class_range,
            verbose=False,
        )
        return boxes

    def _prepare_targets(self, coos: str = "global"):
        targets = load_targets(self.nuscenes_db, self.eval_split)
        targets = self._preprocess_boxes(targets)
        transform = False
        if coos == "lidar":
            transform = True
        return prepare_boxes(self.nuscenes_db, targets, self.annotations_config, transform=transform)

    def _prepare_detections(self, detections_file, coos: str = "global"):
        detections = load_detections(detections_file)
        detections = self._preprocess_boxes(detections)
        transform = False
        if coos == "lidar":
            transform = True
        return prepare_boxes(self.nuscenes_db, detections, self.annotations_config, transform=transform)

    @pytest.mark.parametrize("coos", ["global", "lidar"])
    def test_cases(self, case: str, coos: str, tmp_path):
        assert coos in ("global", "lidar")
        detections_file = f"{TEST_DIR}/nds_test_data/{case}_detections.json"
        targets = self._prepare_targets(coos=coos)
        detections = self._prepare_detections(detections_file, coos=coos)

        metric = NuScenesDetectionScore(self.annotations_config)
        assert set(detections.keys()) == set(targets.keys())
        for sample_token, sample_detections in detections.items():
            metric.update([sample_detections], [targets[sample_token]])
        metric_results = metric.compute(str(tmp_path / f"metric_results_{case}_{coos}.json"))

        with open(f"{TEST_DIR}/nds_test_data/{case}_results.json", "r", encoding="utf-8") as f:
            reference_results = json.load(f)

        abs_tol = 1e-8
        if coos == "lidar":
            # Evaluating in a COOS other than the global one is not really possible with high accuracy.
            # The NDS uses the 2D distance to match detections to targets and also evaluate TP metrics.
            abs_tol = 2e-3

        assert isclose(reference_results["mean_ap"], metric_results["mAP"], abs_tol=abs_tol)
        assert isclose(reference_results["tp_errors"]["trans_err"], metric_results["mATE"], abs_tol=abs_tol)
        assert isclose(reference_results["tp_errors"]["scale_err"], metric_results["mASE"], abs_tol=abs_tol)
        assert isclose(reference_results["tp_errors"]["orient_err"], metric_results["mAOE"], abs_tol=abs_tol)
        assert isclose(reference_results["tp_errors"]["vel_err"], metric_results["mAVE"], abs_tol=abs_tol)
        assert isclose(reference_results["tp_errors"]["attr_err"], metric_results["mAAE"], abs_tol=abs_tol)
        assert isclose(reference_results["nd_score"], metric_results["NDS"], abs_tol=abs_tol)


def test_class_ranges_match_the_official_evaluation():
    assert NUSCENES_CLASS_RANGES == config_factory("detection_cvpr_2019").class_range


def test_range_filter_ignores_boxes_beyond_the_range_of_their_class():
    """Cars count to 50 m, cones to 30 m: of two cars (10 m, 60 m) and two cones (20 m, 35 m), the metric with class
    ranges counts one of each, as targets and as detections; the metric without counts all of them."""
    car, cone = Annotations().classes.from_name("car").value, Annotations().classes.from_name("traffic_cone").value
    center = torch.tensor([[10.0, 0.0, -1.0], [0.0, 60.0, -1.0], [20.0, 0.0, -1.0], [-25.0, -25.0, -1.0]])
    boxes = {
        "class": torch.tensor([car, car, cone, cone]),
        "center": center,
        "wlh": torch.ones(4, 3),
        "orientation": torch.eye(3).expand(4, 3, 3).clone(),
        "velocity": torch.zeros(4, 3),
        "attribute": torch.zeros(4, dtype=torch.long),
    }
    kept = filter_by_class_range(boxes, torch.tensor([NUSCENES_CLASS_RANGES[n] for n in Annotations.class_aliases]))
    torch.testing.assert_close(kept["center"], center[[0, 2]])
    assert all(len(v) == 2 for v in kept.values())

    detections = {**boxes, "score": torch.full((4,), 0.9)}
    full = NuScenesDetectionScore(Annotations())
    ranged = NuScenesDetectionScore(Annotations(), class_ranges=NUSCENES_CLASS_RANGES, tag="MetricRange")
    for metric in (full, ranged):
        metric.update([detections], [boxes])
    assert int(full.n_targets(car)) == 2 and int(full.n_targets(cone)) == 2
    assert int(ranged.n_targets(car)) == 1 and int(ranged.n_targets(cone)) == 1
    # Every detection within range matches its target: no false positives
    assert all(len(s) == 0 or s.numel() == 0 for s in ranged.fp_score_t2)
    assert ranged.tag == "MetricRange"


def test_barrier_orientation_error_is_modulo_pi():
    """Ensure that barrier orientation error is computed modulo pi while other classes stay modulo 2*pi."""
    # 180 deg offset -> 0 rad for barrier, pi rad for car; 170 deg offset -> ~0.2 rad for barrier, pi-0.2 for car
    det_yaws = torch.tensor([pi, pi - 0.2, 0.3])
    gt_yaws = torch.tensor([0.0, 0.0, 0.0])
    det_rot = rz_from_yaw(det_yaws)
    gt_rot = rz_from_yaw(gt_yaws)

    expected_barrier = torch.tensor([abs(angle_diff(float(g), float(d), pi)) for d, g in zip(det_yaws, gt_yaws)])
    expected_car = torch.tensor([abs(angle_diff(float(g), float(d), 2 * pi)) for d, g in zip(det_yaws, gt_yaws)])

    is_barrier = torch.tensor([True, True, True])
    torch.testing.assert_close(_calc_tp_err_orientation(det_rot, gt_rot, is_barrier=is_barrier), expected_barrier)
    torch.testing.assert_close(_calc_tp_err_orientation(det_rot, gt_rot, is_barrier=~is_barrier), expected_car)

    ann = Annotations()
    barrier_cls = ann.classes.from_name("barrier").value
    car_cls = ann.classes.from_name("car").value
    scores = torch.tensor([0.9, 0.8, 0.7])
    centers = torch.tensor([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    car_centers = centers + torch.tensor([[0.0, 5.0, 0.0]])
    n = len(scores)
    targets = {
        "class": torch.tensor([barrier_cls] * n + [car_cls] * n),
        "center": torch.cat([centers, car_centers], dim=0),
        "wlh": torch.ones(2 * n, 3),
        "orientation": torch.cat([gt_rot, gt_rot], dim=0),
        "velocity": torch.zeros(2 * n, 2),
        "attribute": torch.zeros(2 * n, dtype=torch.long),
    }
    detections = {
        **targets,
        "orientation": torch.cat([det_rot, det_rot], dim=0),
        "score": torch.cat([scores, scores], dim=0),
    }

    metric = NuScenesDetectionScore(ann)
    metric.update([detections], [targets])
    results = metric.compute()

    # Cross-check directly against official nuScenes devkit accumulate + calc_tp
    gt_boxes, pred_boxes = EvalBoxes(), EvalBoxes()
    for name, c_list in (("barrier", centers), ("car", car_centers)):
        for center, g_yaw, d_yaw, sc in zip(c_list.tolist(), gt_yaws.tolist(), det_yaws.tolist(), scores.tolist()):
            gt_boxes.add_boxes(
                "s0",
                [
                    DetectionBox(
                        sample_token="s0",
                        translation=center,
                        size=[1.0, 1.0, 1.0],
                        rotation=list(Quaternion(axis=[0, 0, 1], angle=g_yaw)),
                        detection_name=name,
                    )
                ],
            )
            pred_boxes.add_boxes(
                "s0",
                [
                    DetectionBox(
                        sample_token="s0",
                        translation=center,
                        size=[1.0, 1.0, 1.0],
                        rotation=list(Quaternion(axis=[0, 0, 1], angle=d_yaw)),
                        detection_name=name,
                        detection_score=sc,
                    )
                ],
            )
    ref_barrier = calc_tp(accumulate(gt_boxes, pred_boxes, "barrier", center_distance, 2.0), 0.1, "orient_err")
    ref_car = calc_tp(accumulate(gt_boxes, pred_boxes, "car", center_distance, 2.0), 0.1, "orient_err")

    assert isclose(results["per_class_value"]["AOE"]["barrier"], ref_barrier, abs_tol=1e-8)
    assert isclose(results["per_class_value"]["AOE"]["car"], ref_car, abs_tol=1e-8)
    assert results["per_class_value"]["AOE"]["barrier"] < 0.5 < results["per_class_value"]["AOE"]["car"]


def test_metric_groups_lists_all_classes_without_duplicates():
    """Ensure that metric_groups maps each per-class metric to all classes once and respects the metric tag."""
    ann = Annotations()
    class_names = [ann.classes.from_index(i).name for i in range(ann.n_classes)]

    metric = NuScenesDetectionScore(ann)
    groups = metric.metric_groups()["Metrics"]
    for m in metric.log_metrics:
        assert groups[f"Metric/{m}"] == [f"Metric/{m}/train", f"Metric/{m}/val", f"Metric/{m}/test"]
    for m in metric.log_per_class_metrics:
        assert groups[f"Metric/{m}"] == [f"Metric/{m}/{c}" for c in class_names]

    ranged = NuScenesDetectionScore(ann, tag="MetricRange")
    ranged_groups = ranged.metric_groups()["Metrics"]
    assert ranged_groups["MetricRange/NDS"] == [
        "MetricRange/NDS/train",
        "MetricRange/NDS/val",
        "MetricRange/NDS/test",
    ]
    assert ranged_groups["MetricRange/AP"] == [f"MetricRange/AP/{c}" for c in class_names]
