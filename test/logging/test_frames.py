import json
from types import SimpleNamespace

import pytest
import torch

from point_frustums.augmentations.augmentations_other import NormalizationParameters, Normalize, de_normalize
from point_frustums.logging.frames import build_frame, dataset_id, top_detections


def normalized_sample(n: int = 500, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Raw points [x, y, z, intensity, t] and the same points after the Normalize augmentation, with its metadata"""
    g = torch.Generator().manual_seed(seed)
    raw = torch.cat((torch.randn(n, 3, generator=g) * 20, torch.rand(n, 1, generator=g) * 255, torch.zeros(n, 1)), 1)
    parameters = NormalizationParameters(
        channels=[0, 1, 2, 3], mean=[0.5, -1.0, -1.2, 18.0], std=[12.0, 11.0, 1.5, 22.0]
    )
    metadata = {"augmentations": {}, "sample_token": "token", "LIDAR_TOP": {"translation": [0.9, 0.0, 1.84]}}
    normalized = Normalize(lidar=parameters, apply_to={"lidar"}).lidar(raw.clone(), metadata)
    return raw, normalized, metadata


def test_frame_points_equal_the_de_normalized_points():
    raw, normalized, metadata = normalized_sample()
    frame = build_frame(normalized, None, None, metadata, source="val", coos="LIDAR_TOP", index=3)
    # The de-normalization of the former utils.logging.log_pointcloud
    expected = de_normalize(data=normalized.clone(), **metadata["augmentations"]["Normalize"]["lidar"])
    assert torch.allclose(frame.points, expected)
    assert torch.allclose(frame.points, raw, atol=1e-4)
    assert frame.sample == "token" and frame.index == 3 and frame.tag == "Val Sample: token"
    assert abs(frame.lower_z_threshold - (0.1 - 1.84)) < 1e-6
    # The input stays untouched
    assert not torch.allclose(normalized, raw, atol=1e-2)


def test_frame_without_normalization_and_subsampled():
    raw, _, _ = normalized_sample()
    frame = build_frame(raw, None, None, {"sample_token": "t"}, source="train", coos="EGO", max_points=100)
    assert frame.points.shape == (100, raw.shape[1]) and frame.n_points_raw == len(raw)
    assert frame.lower_z_threshold == 0.1 and frame.tag == "Train Sample: t"
    # Every kept point is one of the input points, the same ones each time
    assert (frame.points[:, None] == raw[None]).all(dim=-1).any(dim=1).all()
    again = build_frame(raw, None, None, {"sample_token": "t"}, source="train", max_points=100)
    assert torch.equal(frame.points, again.points)


def test_top_detections():
    score = torch.tensor([0.01, 0.9, 0.3, 0.6])
    detections = {"score": score, "center": torch.arange(12.0).reshape(4, 3), "class": torch.tensor([0, 1, 2, 3])}
    top = top_detections(detections, max_detections=2, min_score=0.05)
    assert top["score"].tolist() == pytest.approx([0.9, 0.6]) and top["class"].tolist() == [1, 3]
    assert top_detections(None) is None


def test_dataset_id_from_the_stream_descriptor_else_the_config(tmp_path):
    config = SimpleNamespace(name="nuScenes", version="v1.0-trainval")
    assert dataset_id(SimpleNamespace(dataset=config, streaming_data_root=None)) == "nuscenes/v1.0-trainval"
    (tmp_path / "dataset.json").write_text(json.dumps({"id": "nuscenes-trainval-lidar"}))
    assert dataset_id(SimpleNamespace(dataset=config, streaming_data_root=str(tmp_path))) == "nuscenes-trainval-lidar"
    assert dataset_id(None) is None
