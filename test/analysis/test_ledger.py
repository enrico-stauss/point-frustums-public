from math import pi

import numpy as np

from point_frustums.analysis.ledger import in_boxes, match, yaw_of


def rz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_in_boxes_follows_the_box_frame():
    # A box of length 4 (x) and width 1 (y), rotated by 90 degrees: it extends along the world y axis
    center, wlh, orientation = np.array([[10.0, 0, 0]]), np.array([[1.0, 4.0, 2.0]]), rz(pi / 2)[None]
    points = np.array([[10, 1.9, 0], [10, -1.9, 0.9], [11.0, 0, 0], [10, 2.1, 0], [10, 0, 1.1], [10.4, 0, 0]])
    assert in_boxes(points, center, wlh, orientation)[:, 0].tolist() == [True, True, False, False, False, True]
    # The margin enlarges the box on every side
    assert in_boxes(points, center, wlh, orientation, margin=0.25)[:, 0].tolist() == [
        True,
        True,
        False,
        True,
        True,
        True,
    ]


def test_in_boxes_without_boxes():
    assert in_boxes(np.zeros((3, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3))).shape == (3, 0)


def test_yaw_of():
    assert np.allclose(yaw_of(np.stack([rz(0.3), rz(-2.0)])), [0.3, -2.0])


def test_match_is_greedy_by_score_per_class():
    obj_cls, obj_xy = np.array([0, 0, 1]), np.array([[0.0, 0], [3, 0], [0, 0]])
    det_cls = np.array([0, 0, 0, 1, 0])
    det_score = np.array([0.5, 0.9, 0.3, 0.8, 0.95])
    det_xy = np.array([[0.2, 0], [0.5, 0], [3.1, 0], [5, 0], [10, 10]])
    score, dist, det_of, obj_of = match(det_cls, det_score, det_xy, obj_cls, obj_xy)
    # 0.95: nothing within 2 m; 0.9 claims object 0; 0.5 finds object 0 taken -> object 1 is 2.5 m away: false positive
    assert score.tolist() == [0.9, 0.3, 0.0]
    assert det_of.tolist() == [1, 2, -1]
    assert obj_of.tolist() == [-1, 0, 1, -1, -1]
    assert np.isclose(dist[0], 0.5) and np.isnan(dist[2])


def test_failing_probe_warns_once_and_the_ledger_continues(capsys):
    from point_frustums.analysis.ledger import run_probe

    def fails():
        raise RuntimeError("cannot reshape tensor of 0 elements")

    failures: dict[str, int] = {}
    assert run_probe("void", fails, failures) is None
    assert run_probe("void", fails, failures) is None
    assert run_probe("solo", lambda: np.ones(2), failures).tolist() == [1.0, 1.0]
    assert failures == {"void": 2}
    err = capsys.readouterr().err
    assert err.count("WARNING: context probe 'void' failed") == 1 and "cannot reshape" in err


def test_the_ledger_names_its_data(tmp_path):
    import json as _json
    import types

    from point_frustums.analysis.ledger import dataset_identity

    stream = tmp_path / "stream"
    (stream / "val").mkdir(parents=True)
    (stream / "val" / "index.json").write_bytes(b'{"chunks": []}')
    (stream / "dataset.json").write_text(_json.dumps({"id": "nuscenes/v1.0-trainval"}))
    dm = types.SimpleNamespace(
        dataset=types.SimpleNamespace(name="NuScenes", version="v1.0-mini"), streaming_data_root=str(stream)
    )
    ident = dataset_identity(dm, "val")
    # The stream's descriptor names the data, not the config's metadata version
    assert ident["id"] == "nuscenes/v1.0-trainval" and ident["stream"] == str(stream)
    assert ident["fingerprint"] == "sha1:" + __import__("hashlib").sha1(b'{"chunks": []}').hexdigest()
    # Without a stream (devkit data): the config's name and version, no fingerprint
    plain = dataset_identity(types.SimpleNamespace(dataset=dm.dataset, streaming_data_root=None), "val")
    assert plain == {"id": "nuscenes/v1.0-mini", "stream": None, "fingerprint": None}

    # A cataloged split: the fingerprint of the chunks of the data module's selection
    cat = {"schema": 2, "config": {}, "dataset": None, "builds": {}, "chunks": {
        "a.bin": {"sha256": "1", "group": "6"}, "b.bin": {"sha256": "2", "group": "7"}}}  # fmt: skip
    (stream / "val" / "catalog.json").write_text(_json.dumps(cat))
    assert (
        dataset_identity(dm, "val")["fingerprint"]
        == "sha256:" + __import__("hashlib").sha256(b"a.bin 1\nb.bin 2").hexdigest()
    )
    dm.selection = {"val": {"groups": ["7"]}}
    assert (
        dataset_identity(dm, "val")["fingerprint"] == "sha256:" + __import__("hashlib").sha256(b"b.bin 2").hexdigest()
    )


def test_the_ledger_states_its_matching_rule():
    """Ensure that the ledger names its rule with the parameters and the words the Duel compares and shows."""
    from point_frustums.analysis.ledger import evaluation_rule

    assert evaluation_rule(["car", "bus"]) == {
        "rule": "center_distance",
        "params": {"max_distance_m": 2.0},
        "label": "centre distance < 2 m",
        "classes": ["car", "bus"],
        "class_map": {"car": "car", "bus": "bus"},
        "region": None,
    }


def test_void_cloud_is_dropped_by_frustum_encoder_and_point_pillars():
    """Ensure that the void probe drops all points in FrustumEncoder and PointPillars with normalized spherical coords."""
    import torch

    from point_frustums.analysis.ledger import void_cloud
    from point_frustums.config_dataclasses.point_frustums import (
        ConfigDecorate,
        ConfigDiscretize,
        ConfigReduce,
        ConfigVectorize,
    )
    from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
    from point_frustums.logging.frames import denormalized_points
    from point_frustums.models.backbones.frustum_encoder import FrustumEncoder

    channels_in = ["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"]
    xyz_in_fov = torch.tensor([[10.0, 5.0, -0.4], [-8.0, 12.0, 0.2]])
    raw = torch.cat((xyz_in_fov, torch.tensor([[25.0, 0.15], [40.0, 0.30]]), cart_to_sph_torch(xyz_in_fov)), dim=1)
    channels = [2, 3, 4, 5]
    mean = torch.tensor([-0.6121, 18.2659, 0.2472, 13.51])
    std = torch.tensor([2.1382, 20.4559, 0.1445, 12.9925])
    raw[:, channels] = (raw[:, channels] - mean) / std
    metadata = {"augmentations": {"Normalize": {"lidar": {"channels": channels, "mean": mean, "std": std}}}}

    void = void_cloud(raw, metadata)
    assert void.shape == (1, 8) and void.dtype == raw.dtype and void.device == raw.device

    # Spherical channels match (x, y, z) after de-normalization, intensity/timestamp are zero, and (x, y) is outside BEV
    denorm = denormalized_points(void, metadata)
    assert torch.allclose(denorm[:, 5:8], cart_to_sph_torch(denorm[:, :3]), atol=1e-4)
    assert torch.allclose(denorm[:, 3:5], torch.zeros(1, 2), atol=1e-5)
    assert denorm[0, 0].abs() > 51.2 and denorm[0, 1].abs() > 51.2

    # Without Normalize metadata, spherical channels still match (x, y, z)
    plain = void_cloud(raw, {})
    assert torch.allclose(plain[:, 5:8], cart_to_sph_torch(plain[:, :3]), atol=1e-4)

    # FrustumEncoder's polar/azimuthal FOV filter drops the point
    fe = FrustumEncoder(
        channels_in=channels_in,
        discretize=ConfigDiscretize(n_splits_azi=4, n_splits_pol=4, fov_azi_deg=(-180, 180), fov_pol_deg=(79.0, 121.0)),
        decorate=ConfigDecorate(functions=(), channels_out=("z",)),
        vectorize=ConfigVectorize(layers=(4,)),
        symmetrize=("max",),
        reduce=ConfigReduce(layers=(4,)),
    )
    assert fe.filter_fov(void).shape[0] == 0


def test_a_ledger_of_a_bucket_stream_names_its_data(bucket):
    """Ensure that the data of a bucket stream has the fingerprint that a local copy with the same chunks has."""
    import hashlib
    import json
    import types

    from point_frustums.analysis.ledger import dataset_identity
    from point_frustums.utils import storage

    dm = types.SimpleNamespace(
        dataset=types.SimpleNamespace(name="NuScenes", version="v1.0-mini"), streaming_data_root=bucket
    )
    assert dataset_identity(dm, "val")["fingerprint"] is None
    storage.write_bytes(b'{"chunks": []}', storage.join(bucket, "val", "index.json"))
    assert dataset_identity(dm, "val")["fingerprint"] == "sha1:" + hashlib.sha1(b'{"chunks": []}').hexdigest()
    cat = {"schema": 2, "config": {}, "dataset": {"id": "nuscenes/v1.0-trainval", "terms": None}, "builds": {},
           "chunks": {"a.bin": {"sha256": "1", "group": "6"}}}  # fmt: skip
    storage.write_bytes(json.dumps(cat).encode(), storage.join(bucket, "val", "catalog.json"))
    ident = dataset_identity(dm, "val")
    assert ident["id"] == "nuscenes/v1.0-trainval" and ident["stream"] == bucket
    assert ident["fingerprint"] == "sha256:" + hashlib.sha256(b"a.bin 1").hexdigest()


def test_the_ledger_stores_the_level_the_model_names():
    """Ensure that the level of a detection reaches the ledger, and stays empty for a model that names none."""
    import sqlite3

    from point_frustums.analysis.ledger import SCHEMA, det_rows

    d = {
        "class": np.array([1.0, 0.0]),
        "score": np.array([0.9, 0.4]),
        "center": np.zeros((2, 3)),
        "wlh": np.ones((2, 3)),
        "orientation": np.stack([rz(0.0), rz(1.0)]),
        "level": np.array([2.0, 0.0]),
    }
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    without = {k: v for k, v in d.items() if k != "level"}
    empty = {k: v[:0] for k, v in d.items()}
    for frame, detections in ((3, d), (4, without), (5, empty)):
        rows = det_rows(frame, detections, np.array([0, -1]))
        db.executemany("INSERT INTO dets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    assert db.execute("SELECT frame, k, cls, obj, level FROM dets ORDER BY frame, k").fetchall() == [
        (3, 0, 1, 0, 2),
        (3, 1, 0, -1, 0),
        (4, 0, 1, 0, None),
        (4, 1, 0, -1, None),
    ]
