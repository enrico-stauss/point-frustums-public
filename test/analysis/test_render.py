from types import SimpleNamespace

import pytest
import torch

from expmgr.pointcloud import decode_points
from point_frustums.analysis.render import batch_frame, frame_record, resolve_samples
from point_frustums.logging.writers import box_groups


def test_render_resolves_sample_tokens():
    tokens = [f"{i:032x}" for i in range(5)]
    dataset = SimpleNamespace(dataset=SimpleNamespace(sample_tokens=tokens))  # wrapped like a Subset
    dm = SimpleNamespace(streaming_data_root=None)
    out = resolve_samples(["3", tokens[1]], dm, dataset, "val")
    assert list(out) == [3, 1] and out.tokens == {1: tokens[1]}
    with pytest.raises(RuntimeError, match="not in the val split"):
        resolve_samples(["f" * 32], dm, dataset, "val")
    with pytest.raises(RuntimeError, match="no sample token list"):
        resolve_samples([tokens[0]], dm, SimpleNamespace(), "val")


def test_render_random_samples():
    dataset = [None] * 3
    out = resolve_samples(["random", "random", "1"], SimpleNamespace(streaming_data_root=None), dataset, "val")
    assert len(out) == 3 and all(0 <= i < 3 for i in out) and len(set(out[:2])) == 2


def test_frame_record_is_the_logged_frame_encoded():
    """The render writes the frame of point_frustums.logging (de-normalized points, targets, top detections)"""
    points = torch.tensor([[0.5, -1.0, 0.0, 20.0], [0.0, 0.0, 1.0, 40.0]])
    normalization = {"channels": [0, 1], "mean": torch.tensor([10.0, 0.0]), "std": torch.tensor([2.0, 4.0])}
    metadata = {"augmentations": {"Normalize": {"lidar": normalization}}, "sample_token": "tok", "scene_name": "s-1"}
    box = {"center": torch.tensor([[1.0, 2.0, 0.0]]), "wlh": torch.tensor([[1.0, 4.0, 1.5]]),
           "orientation": torch.eye(3)[None], "class": torch.tensor([1]), "velocity": torch.tensor([[1.0, 0.5]])}  # fmt: skip
    detections = [{**box, "score": torch.tensor([0.8])}]
    batch = {"lidar": {"LIDAR_TOP": [points]}, "metadata": [metadata], "targets": [box]}
    model = SimpleNamespace(annotations=SimpleNamespace(classes=SimpleNamespace(
        labels=[SimpleNamespace(name="car"), SimpleNamespace(name="bus")])))  # fmt: skip
    frame = batch_frame(model, batch, detections, split="val", index=3, coos="EGO")
    record = frame_record(frame, box_groups(frame), max_points=10)
    assert decode_points(record["points"])[:, :2].tolist() == [[11.0, -4.0], [10.0, 0.0]]
    assert record["n_points"] == 2 and record["sample"] == "tok"
    assert record["meta"]["classes"] == ["car", "bus"] and record["meta"]["scene"] == "s-1"
    gt, det = record["boxes"]["gt"], record["boxes"]["det"]
    assert gt[0]["c"] == 1 and "s" not in gt[0] and gt[0]["v"] == [100, 50] and len(gt[0]["k"]) == 24
    assert det[0]["s"] == 0.8
    assert batch_frame(model, {"metadata": [metadata]}, None, split="val", index=0, coos="EGO") is None
