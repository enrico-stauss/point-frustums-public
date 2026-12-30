"""The artifact behind the frustum view: the statistics per frustum, the cells of the detections and the encoding"""

import json
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from expmgr.store import MetricsStore
from point_frustums.config_dataclasses.point_frustums import ConfigDiscretize
from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.logging.frames import build_frame, front_deg
from point_frustums.logging.frustums import MEDIA_TYPE, STATS, frustum_statistics, log_frustums
from point_frustums.logging.writers import box_groups, log_media
from point_frustums.models.point_frustums import PointFrustums
from test.logging.test_writers import FakeExpmgrLogger
from test.models.test_point_frustums import _runtime_mock
from test.models.test_point_frustums_end_to_end import detect, make_batch, make_module


@pytest.fixture(scope="module")
def module() -> PointFrustums:
    return make_module()


def cloud(xyz: torch.Tensor, intensity: torch.Tensor) -> torch.Tensor:
    """Points with the channels of the dataset, nothing normalized"""
    radial, polar, azimuthal = cart_to_sph_torch(xyz).unbind(-1)
    x, y, z = xyz.unbind(-1)
    return torch.stack((x, y, z, intensity, torch.zeros_like(x), radial, polar, azimuthal), dim=1)


def random_cloud(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    xyz = (torch.rand(n, 3, generator=g) - 0.5) * torch.tensor([30.0, 30.0, 4.0])
    return cloud(xyz, torch.rand(n, generator=g) * 255)


def stored(path) -> list[tuple]:
    """The artifacts of a store as (key, step, meta, statistics, number of points, boxes)"""
    store = MetricsStore(str(path))
    rows = store._db.execute("SELECT media_type, key, step, meta, data FROM artifacts ORDER BY id").fetchall()
    store.close()
    out = []
    for media_type, key, step, meta, data in rows:
        assert media_type == MEDIA_TYPE
        meta, data = json.loads(meta), zlib.decompress(data)
        w, h = meta["grid"]["splits"]
        n = len(meta["stats"]) * w * h
        stats = np.frombuffer(data, "<f2", n).reshape(-1, h, w)
        count = np.frombuffer(data, "<u2", w * h, offset=2 * n).reshape(h, w)
        out.append((key, step, meta, stats, count, json.loads(data[2 * n + 2 * w * h :])))
    return out


def test_statistics_are_those_of_the_points_in_each_frustum(module):
    """Ensure that each frustum gets the statistics of the points that the encoder bins into it, from min_range on."""
    encoder, points = module.model.backbone.lidar, random_cloud(3000)
    stats, count = frustum_statistics(points, encoder, min_range=4.0)
    inside = encoder.filter_fov(points)
    index, radial = encoder.get_frustum_index(inside), inside[:, :3].norm(dim=-1)
    d = encoder.discretize
    assert stats.shape == (len(STATS), d.n_splits_pol, d.n_splits_azi) and stats.dtype == torch.float16
    assert (radial < 4).any() and (count == 0).any() and (count > 1).any()
    for k in range(d.n_splits):
        mine = (index == k) & (radial >= 4)
        intensity, r = inside[mine, 3], radial[mine]
        assert count.flatten()[k] == mine.sum()
        expected = [0.0] * 5
        if mine.any():
            expected = [intensity.mean(), intensity.std(correction=0), r.mean(), r.std(correction=0), r.min()]
        assert torch.allclose(stats.flatten(1)[:, k].float(), torch.tensor(expected), rtol=2e-3, atol=2e-3)


def test_statistics_of_degenerate_clouds_are_finite(module):
    """Ensure that no point, a single point and values that are not finite or too large give finite statistics."""
    encoder = module.model.backbone.lidar
    stats, count = frustum_statistics(random_cloud(0), encoder)
    assert not stats.any() and not count.any()
    stats, count = frustum_statistics(cloud(torch.tensor([[10.0, 0, 0]]), torch.tensor([7.0])), encoder)
    row, col = (count == 1).nonzero()[0].tolist()
    assert count.sum() == 1 and stats[:, row, col].tolist() == [7.0, 0.0, 10.0, 0.0, 10.0]
    # A frustum each: NaN, infinite, beyond float16, and a coordinate that is not finite (in no frustum)
    xyz = torch.tensor([[10.0, 0, 0], [0, 10, 0], [-10, 1, 0], [float("nan"), 0, 0]])
    points = cloud(xyz, torch.tensor([float("nan"), float("inf"), 1e6, 1.0]))
    stats, count = frustum_statistics(points, encoder)
    assert count.sum() == 3 and stats.isfinite().all() and stats[0].max() == torch.finfo(torch.float16).max


def test_cells_are_centered_on_the_frustum_that_the_model_decodes_from():
    """Ensure that a cell spans the stride of its level in each direction around the angles of its feature vector, also
    if the strides are neither square nor powers of 2."""
    m = _runtime_mock()
    m.discretization = ConfigDiscretize(n_splits_pol=6, n_splits_azi=12, fov_azi_deg=(-180, 180), fov_pol_deg=(60, 90))
    m.strides = {"l0": (1, 2), "l1": (3, 6)}
    m.featuremap_parametrization = PointFrustums._register_featuremap_parametrization(m)
    m.model.backbone.lidar = make_module().model.backbone.lidar
    n = m.featuremap_parametrization.total_size
    assert n == 36 + 4
    detections = {"feature": torch.arange(n), "level": (torch.arange(n) >= 36).long()}
    cells = PointFrustums.frame_frustums(m, random_cloud(10), detections).cells
    assert torch.allclose(cells[:, :2], m.feat_center_pol_azi.rad2deg().flip(-1), atol=1e-3)
    # A frustum is 30 degrees wide and 5 high; the first cell of a level is centered on the first frustum
    assert torch.allclose(cells[[0, 36]], torch.tensor([[-165.0, 62.5, 60, 5], [-165.0, 62.5, 180, 15]]), atol=1e-3)


def test_a_logged_frame_has_the_cell_of_each_detection(module, tmp_path):
    """Ensure that the artifact of a frame holds its statistics and boxes, and each detection the cell that its class
    score comes from."""
    batch = make_batch()
    detections = detect(module, batch)[0]
    scores = module._flatten_output_channels_last(output=module(lidar=batch["lidar"]))
    assert len(detections["score"]) > 5
    metadata = {"sample_token": "t", "LIDAR_TOP": {"translation": [0.9, 0.0, 1.8]}}
    frame = build_frame(random_cloud(500), batch["targets"][0], detections, metadata,
                        source="val", class_names=["a", "b"], coos="LIDAR_TOP", index=3, max_points=10, max_detections=5,
                        frustums=module.frame_frustums)  # fmt: skip
    # The best ones, with their own features; all points count, not only those kept for the 3D viewer
    assert len(frame.frustums.cells) == 5 and len(frame.points) == 10
    feature, label = frame.detections["feature"], frame.detections["class"]
    logit = scores["class"][0, feature, label] + 0.3 * scores["vfl"][0, feature, label]
    assert torch.allclose(logit.sigmoid(), frame.detections["score"], atol=1e-5)

    store = MetricsStore(str(tmp_path / "metrics.db"))
    assert log_frustums(store, 7, "val/3", frame, box_groups(frame))
    store.close()
    ((key, step, meta, stats, count, boxes),) = stored(tmp_path / "metrics.db")
    assert (key, step) == ("val/3", 7) and meta["stats"] == list(STATS) and meta["min_range"] == 2.0
    d = module.discretization
    assert meta["grid"] == {"azimuth_deg": list(d.fov_azi_deg), "polar_deg": list(d.fov_pol_deg),
                            "splits": [d.n_splits_azi, d.n_splits_pol]}  # fmt: skip
    assert (meta["front_deg"], meta["classes"], meta["sample"]) == (90.0, ["a", "b"], "t")
    assert np.array_equal(stats, frame.frustums.stats.numpy()) and np.array_equal(count, frame.frustums.count.numpy())
    assert count.sum() > 10
    assert [b["s"] for b in boxes["det"]] == [round(s, 3) for s in frame.detections["score"].tolist()]
    assert np.allclose([b["cell"] for b in boxes["det"]], frame.frustums.cells, atol=1e-4)
    assert [b["l"] for b in boxes["det"]] == frame.detections["level"].tolist()
    (target,) = boxes["gt"]
    assert target["c"] == batch["targets"][0]["class"].item() and len(target["k"]) == 24 and "cell" not in target


def test_the_expmgr_writer_logs_frustums_only_where_there_are_any(module, tmp_path):
    """Ensure that the writer adds the artifact beside the point cloud, without boxes as well, and none for a model
    without frustums, an expmgr package from before the artifacts or a logger without a store."""
    logger, metadata = FakeExpmgrLogger(), {"sample_token": "t"}
    store = logger.experiment = MetricsStore(str(tmp_path / "metrics.db"))
    points = random_cloud(50)
    with_frustums = build_frame(points, None, None, metadata, source="train", frustums=module.frame_frustums)
    assert log_media([logger], with_frustums, step=2) == 1
    assert log_media([logger], build_frame(points, None, None, metadata, source="val", index=0), step=2) == 1
    store.close()
    logger.experiment = SimpleNamespace()
    assert log_media([logger], with_frustums, step=3) == 1
    del logger.experiment
    assert log_media([logger], with_frustums, step=4) == 1
    assert [p["tag"] for p in logger.pointclouds] == ["train", "val/0", "train", "train"]
    ((key, step, _, _, count, boxes),) = stored(tmp_path / "metrics.db")
    assert (key, step, boxes) == ("train", 2, {"gt": [], "det": []}) and count.any()


def test_front_of_the_car():
    """Ensure that the front is known for the frames of the car and the lidar, unless an augmentation turned the
    sample."""
    assert [front_deg(coos, {}) for coos in ("LIDAR_TOP", "EGO", "GLOBAL", None)] == [90.0, 0.0, None, None]
    assert front_deg("EGO", {"augmentations": {"Normalize": {}}}) == 0.0
    assert front_deg("EGO", {"augmentations": {"RandomRotate": {"angle": 0.1}}}) is None
