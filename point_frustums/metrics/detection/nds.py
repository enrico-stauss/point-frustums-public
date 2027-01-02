import json
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Literal

import torch
from torchmetrics import Metric
from torchmetrics.utilities import dim_zero_cat

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.utils.custom_types import Boxes, Targets
from ..functional.nds import (
    _nds_update_distance_function,
    _nds_update_class_match_function,
    _nds_update_target_count,
    _calc_tp_err_attribute,
    _calc_tp_err_velocity,
    _calc_tp_err_orientation,
    _calc_tp_err_scale,
    _calc_tp_err_translation,
    _nds_update_assign_target,
    _nds_compute_merge_tp_and_fp,
    _nds_compute_interpolate_recall_precision_score,
    _nds_compute_calculate_ap,
    _nds_compute_interpolate_tp_error,
    _nds_compute_calculate_tp_error,
    _nds_compute_select_tp_metric_from_thresholds,
    _nds_compute_average_ap_over_thresholds,
    _nds_compute_mean_metrics,
    _nds_compute_mean_ap,
    _nds_compute_nds,
)

# The class ranges of the official nuScenes detection evaluation (detection_cvpr_2019): targets and detections farther
#   from the sensor than the range of their class are ignored
NUSCENES_CLASS_RANGES = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "motorcycle": 40.0,
    "bicycle": 40.0,
    "traffic_cone": 30.0,
    "barrier": 30.0,
}


def filter_by_class_range(boxes: dict[str, torch.Tensor], max_range: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Keep the boxes whose center lies within the range of their class (distance in the ground plane from the origin of
    the frame of the boxes).
    :param boxes: Targets or detections, every tensor with the boxes along the first dimension
    :param max_range: The range per class index [n_classes]
    :return: The boxes within range
    """
    keep = boxes["center"][:, :2].norm(dim=-1) <= max_range.to(boxes["center"].device)[boxes["class"].long()]
    return {k: v[keep] if isinstance(v, torch.Tensor) and v.shape[:1] == keep.shape else v for k, v in boxes.items()}


class NuScenesDetectionScore(Metric):
    tp_metrics_specification = {
        "translation": {"err_fn": _calc_tp_err_translation, "attribute": "center", "id": "ATE"},
        "scale": {"err_fn": _calc_tp_err_scale, "attribute": "wlh", "id": "ASE"},
        "orientation": {"err_fn": _calc_tp_err_orientation, "attribute": "orientation", "id": "AOE"},
        "velocity": {"err_fn": _calc_tp_err_velocity, "attribute": "velocity", "id": "AVE"},
        "attribute": {"err_fn": _calc_tp_err_attribute, "attribute": "attribute", "id": "AAE"},
    }
    log_metrics = ("NDS", "mAP", "mATE", "mASE", "mAOE", "mAVE", "mAAE")
    log_per_class_metrics = ("AP", "ATE", "ASE", "AOE", "AVE", "AAE")

    def __init__(
        self,
        annotations: Annotations,
        distance_thresholds: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
        tp_threshold: float = 2.0,
        n_classes: int = 10,
        n_points_interpolation: int = 101,
        min_recall: float = 0.1,
        min_precision: float = 0.1,
        nds_map_weight: float = 5.0,
        class_ranges: Mapping[str, float] | None = None,
        tag: str = "Metric",
    ):
        """
        :param class_ranges: Per class alias the range [m] beyond which targets and detections are ignored (e.g.
            NUSCENES_CLASS_RANGES, as the official evaluation); None evaluates all boxes
        :param tag: The first component of the logged names (`<tag>/NDS/val`, `<tag>/AP/<class>`)
        """
        assert tp_threshold in distance_thresholds
        super().__init__()
        # TODO: Steps involved in calculating the NDS
        # TODO: Problem: How to track samples? -> Maybe store dataloader indices
        # TODO: Detection Config
        #   - Filter by {range, bike-rack, n_points(targets) == 0}
        #   - max_boxes per sample
        self.annotations = annotations
        self.distance_thresholds = distance_thresholds
        self.tp_threshold = tp_threshold
        self.n_classes = n_classes
        self.n_points_interpolation = n_points_interpolation
        self.min_recall = min_recall
        self.min_precision = min_precision
        self.nds_map_weight = nds_map_weight
        self.tag = tag
        try:
            self._barrier_class_idx: int | None = annotations.classes.from_name("barrier").value
        except KeyError:
            self._barrier_class_idx = None
        self.max_range = None
        if class_ranges is not None:
            names = [annotations.classes.from_index(i).name for i in range(n_classes)]
            self.max_range = torch.tensor([float(class_ranges.get(n, float("inf"))) for n in names])

        for i_cls in range(self.n_classes):
            # Register the target count state for each class
            self.add_state(f"n_targets_{i_cls}", default=torch.tensor(0), dist_reduce_fx="sum")

        # The list states reduce by "cat": torchmetrics then concatenates each one before a single all_gather. With None,
        #   it gathers element by element, which breaks (gloo aborts, NCCL hangs) when the ranks hold different numbers
        #   of elements, and costs one collective per sample and state
        for threshold, _ in enumerate(self.distance_thresholds):
            # Register states applied to all parsed detections
            self.add_state(f"tp_score_t{threshold}", default=[], dist_reduce_fx="cat")
            self.add_state(f"tp_class_t{threshold}", default=[], dist_reduce_fx="cat")
            self.add_state(f"fp_score_t{threshold}", default=[], dist_reduce_fx="cat")
            self.add_state(f"fp_class_t{threshold}", default=[], dist_reduce_fx="cat")
            # Register states applied to TP detections (error metrics)
            for metric in self.tp_metrics_specification:
                self.add_state(f"tp_err_{metric}_t{threshold}", default=[], dist_reduce_fx="cat")

    def n_targets(self, i: int) -> torch.Tensor:
        return getattr(self, f"n_targets_{i}")

    def _append_list_state(self, reference: str, threshold: int, data: torch.Tensor):
        getattr(self, f"{reference}_t{threshold}").append(data)

    def _increment_target_counts(self, cls_index: list[int], cls_count: list[int]):
        for i, c in zip(cls_index, cls_count):
            n_targets = getattr(self, f"n_targets_{i}")
            n_targets += c

    def update(  # pylint: disable=arguments-differ
        self,
        batch_detections: list[Boxes],
        batch_targets: list[Targets],
    ):
        """
        Evaluate TP and FP detections for each distance threshold and append to the respective state. Increment the
        target count per class.
        :param batch_detections:
        :param batch_targets:
        :return:
        """
        # Iterate over the samples
        for detections, targets in zip(batch_detections, batch_targets):
            if self.max_range is not None:
                detections = filter_by_class_range(detections, self.max_range)
                targets = filter_by_class_range(targets, self.max_range)
            # Store the number of targets per class
            self._increment_target_counts(*_nds_update_target_count(targets["class"]))

            # Evaluate the distance between all detections and all targets and the respective class matches
            distance = _nds_update_distance_function(detections=detections["center"], targets=targets["center"])
            class_match = _nds_update_class_match_function(detections=detections["class"], targets=targets["class"])

            # Iterate over the distance thresholds
            for i, threshold in enumerate(self.distance_thresholds):
                if targets["class"].numel() == 0:
                    match_distance = torch.full(detections["class"].shape, torch.inf).to(detections["class"].device)
                    match_idx = torch.full_like(detections["class"], 0)
                else:
                    # Assign each detection a target is possible, otherwise the returned distance is inf
                    match_distance, match_idx = _nds_update_assign_target(
                        threshold, distance, class_match, score=detections["score"]
                    )

                # Append the false positive state
                mask_fp = torch.isinf(match_distance)
                self._append_list_state(reference="fp_class", threshold=i, data=detections["class"][mask_fp])
                self._append_list_state(reference="fp_score", threshold=i, data=detections["score"][mask_fp])

                # Create the TP mask and an index that assigns targets the TP detections
                mask_tp = ~mask_fp
                target_idx = match_idx[mask_tp]
                # Append the true positive state
                tp_class = detections["class"][mask_tp]
                self._append_list_state(reference="tp_class", threshold=i, data=tp_class)
                self._append_list_state(reference="tp_score", threshold=i, data=detections["score"][mask_tp])
                # Append the true positive metrics
                for metric, specification in self.tp_metrics_specification.items():
                    err_fn = specification["err_fn"]
                    attribute_name = specification["attribute"]
                    self._append_list_state(
                        reference=f"tp_err_{metric}",
                        threshold=i,
                        data=err_fn(detections[attribute_name][mask_tp], targets[attribute_name][target_idx]),
                    )
                # Barrier orientation is symmetric under 180-degree rotation (period=pi in official nuScenes devkit)
                if self._barrier_class_idx is not None:
                    orient_state = getattr(self, f"tp_err_orientation_t{i}")
                    err = orient_state[-1]
                    is_barrier = tp_class == self._barrier_class_idx
                    orient_state[-1] = torch.where(is_barrier, torch.minimum(err, torch.pi - err), err)

    def _get_cat_state(self, state):
        return dim_zero_cat(getattr(self, state))

    def _postprocess_metric_per_class(self, class_metrics: dict[str, dict[int, float]]) -> dict[str, dict[str, float]]:
        """
        Replace the internal metric name by the abbreviation and the class index by the alias.
        :param class_metrics:
        :return:
        """
        out_dict = {}
        for metric, per_class in class_metrics.items():
            per_class_out = {}
            for i_cls, value in per_class.items():
                per_class_out[self.annotations.classes.from_index(i_cls).name] = value
            out_dict[self.tp_metrics_specification[metric]["id"]] = per_class_out
        return out_dict

    def _postprocess_interpolated_metrics(
        self, interpolated_metrics: dict[int, dict[int, dict[str, float | torch.Tensor]]]
    ) -> dict[float, dict[int, dict[str, float | list[float]]]]:
        """
        Replace the threshold index by the value, the class index by the alias and prepend the internal metric name
        (translation -> err_translation). Applies to the interpolated curve and the average of the curve.
        :param interpolated_metrics:
        :return:
        """
        out_dict = {}
        for i_thresh, per_class in interpolated_metrics.items():
            threshold = self.distance_thresholds[i_thresh]
            out_dict[threshold] = {}
            for i_cls, metrics in per_class.items():
                class_alias = self.annotations.classes.from_index(i_cls).name
                out_dict[threshold][class_alias] = {}
                for metric, val_or_curve in metrics.items():
                    if metric in self.tp_metrics_specification:
                        metric = f"err_{metric}"
                    if isinstance(val_or_curve, torch.Tensor):
                        val_or_curve = val_or_curve.tolist()
                    out_dict[threshold][class_alias][metric] = val_or_curve
        return out_dict

    def compute(self, output_file: Optional[str] = None) -> Any:
        interpolated_metrics = {}
        interpolated_metrics_mean = {}

        for i_thresh, d in enumerate(self.distance_thresholds):
            interpolated_metrics[i_thresh] = {}
            interpolated_metrics_mean[i_thresh] = {}

            tp_score = self._get_cat_state(f"tp_score_t{i_thresh}")
            tp_class = self._get_cat_state(f"tp_class_t{i_thresh}")
            fp_score = self._get_cat_state(f"fp_score_t{i_thresh}")
            fp_class = self._get_cat_state(f"fp_class_t{i_thresh}")

            for i_cls in range(self.n_classes):
                interpolated_metrics[i_thresh][i_cls] = {}
                interpolated_metrics_mean[i_thresh][i_cls] = {}
                tp, fp, score, tp_subset_sort_idx = _nds_compute_merge_tp_and_fp(
                    tp_class=tp_class, tp_score=tp_score, fp_class=fp_class, fp_score=fp_score, i_cls=i_cls
                )

                # Interpolate the precision and the score to the recall
                interpolated_metrics[i_thresh][i_cls] = _nds_compute_interpolate_recall_precision_score(
                    tp, fp, n_targets=self.n_targets(i_cls), score=score, n_points=self.n_points_interpolation
                )

                # Average the interpolated metrics
                interpolated_metrics_mean[i_thresh][i_cls]["AP"] = _nds_compute_calculate_ap(
                    precision=interpolated_metrics[i_thresh][i_cls]["precision"],
                    min_recall=self.min_recall,
                    min_precision=self.min_precision,
                    n_bins=self.n_points_interpolation,
                )

                # Interpolate the cumulative mean of TP metrics to the score and then average the interpolated metrics
                for metric in self.tp_metrics_specification:
                    interpolated_metrics[i_thresh][i_cls][metric] = _nds_compute_interpolate_tp_error(
                        score=tp_score[tp_subset_sort_idx],
                        error=self._get_cat_state(f"tp_err_{metric}_t{i_thresh}")[tp_subset_sort_idx],
                        score_support=interpolated_metrics[i_thresh][i_cls]["score"],
                    )
                    interpolated_metrics_mean[i_thresh][i_cls][metric] = _nds_compute_calculate_tp_error(
                        error=interpolated_metrics[i_thresh][i_cls][metric],
                        score=interpolated_metrics[i_thresh][i_cls]["score"],
                        metric_name=metric,
                        class_name=self.annotations.classes.from_index(i_cls).name,
                        min_recall=self.min_recall,
                        n_bins=self.n_points_interpolation,
                    )
        class_ap = _nds_compute_average_ap_over_thresholds(
            interpolated_metrics_mean, thresholds=self.distance_thresholds, n_classes=self.n_classes
        )
        class_metrics = _nds_compute_select_tp_metric_from_thresholds(
            interpolated_metrics_mean,
            threshold_idx=self.distance_thresholds.index(self.tp_threshold),
            n_classes=self.n_classes,
            tp_metrics=tuple(self.tp_metrics_specification.keys()),
        )
        averaged_metrics = _nds_compute_mean_metrics(class_metrics)
        averaged_ap = _nds_compute_mean_ap(class_ap)

        collection = {
            "NDS": _nds_compute_nds(averaged_ap, averaged_metrics, ap_weight=self.nds_map_weight),
            "mAP": averaged_ap,
            **{
                f"m{specification['id']}": averaged_metrics[metric]
                for metric, specification in self.tp_metrics_specification.items()
            },
            "per_class_value": {
                "AP": {self.annotations.classes.from_index(i_cls).name: ap for i_cls, ap in class_ap.items()},
                **self._postprocess_metric_per_class(class_metrics),
            },
            "per_threshold": {
                "average": self._postprocess_interpolated_metrics(interpolated_metrics_mean),
                "curve": self._postprocess_interpolated_metrics(interpolated_metrics),
            },
        }

        if output_file is not None:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(collection, f, indent=2)

        return collection

    def metric_groups(self) -> dict[str, dict[str, list[str]]]:
        """The logged metric tags grouped into charts, {category: {chart: [tag, ...]}} (point_frustums.logging.Layout)"""
        groups = {"Metrics": {}}

        for m in self.log_metrics:
            groups["Metrics"][f"{self.tag}/{m}"] = [
                f"{self.tag}/{m}/train",
                f"{self.tag}/{m}/val",
                f"{self.tag}/{m}/test",
            ]

        class_names = [self.annotations.classes.from_index(i).name for i in range(self.n_classes)]
        for m in self.log_per_class_metrics:
            groups["Metrics"][f"{self.tag}/{m}"] = [f"{self.tag}/{m}/{c}" for c in class_names]

        return groups

    def better(self) -> dict[str, Literal["max", "min"]]:
        """Per logged name whether a higher or a lower value is better: scores are maximized, errors minimized"""
        names = {f"{self.tag}/{m}/{mode}": m for m in self.log_metrics for mode in ("train", "test", "val")}
        classes = [self.annotations.classes.from_index(i).name for i in range(self.n_classes)]
        names.update({f"{self.tag}/{m}/{c}": m for m in self.log_per_class_metrics for c in classes})
        return {name: "max" if m in ("NDS", "mAP", "AP") else "min" for name, m in names.items()}

    def log_dict(self, results_dict, mode: Literal["train", "test", "val"]):
        """
        Extract the most relevant information from the complete results and format s.t. it can be logged by lightning.
        :param results_dict:
        :param mode:
        :return:
        """

        output_dict = {f"{self.tag}/{i}/{mode}": results_dict[i] for i in self.log_metrics}

        if mode in ("test", "val"):
            class_names = [self.annotations.classes.from_index(i).name for i in range(self.n_classes)]
            for m in self.log_per_class_metrics:
                for c in class_names:
                    output_dict[f"{self.tag}/{m}/{c}"] = results_dict["per_class_value"][m][c]

        return output_dict

    # TODO: I need to add a method that can collect all predictions and in the end build a results.json for the NuScenes
    #  Evaluator on the main worker.
    # TODO: I want to add a switch that enables a full 3D mode (for target assignment, distance computation, etc.)
    # TODO: I should add a strict mode that performs on-the-fly filtering (bike-rack, etc.)
