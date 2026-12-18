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


def test_the_ledger_names_its_data_and_rule(tmp_path):
    import json as _json
    import types

    from point_frustums.analysis.ledger import dataset_identity, evaluation_rule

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

    rule = evaluation_rule(["car", "bus"])
    assert rule["rule"] == "center_distance" and rule["max_distance_m"] == 2.0
    assert rule["classes"] == ["car", "bus"] and rule["class_map"] == {"car": "car", "bus": "bus"}
    assert rule["region"] is None


def _nuscenes_normalized_sample():
    import torch

    from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch

    # Realistic nuScenes lidar points inside the FOV (polar ~92 deg) with nuScenes Normalize metadata
    xyz_in_fov = torch.tensor([[10.0, 5.0, -0.4], [-8.0, 12.0, 0.2]])
    misc = torch.tensor([[25.0, 0.15], [40.0, 0.30]])
    raw = torch.cat((xyz_in_fov, misc, cart_to_sph_torch(xyz_in_fov)), dim=1)
    channels = [2, 3, 4, 5]
    mean = torch.tensor([-0.6121, 18.2659, 0.2472, 13.51])
    std = torch.tensor([2.1382, 20.4559, 0.1445, 12.9925])
    raw[:, channels] = (raw[:, channels] - mean) / std
    metadata = {"augmentations": {"Normalize": {"lidar": {"channels": channels, "mean": mean, "std": std}}}}
    return raw, metadata


def test_void_cloud_has_consistent_out_of_fov_coordinates():
    """Ensure that the void probe has consistent spherical coordinates outside both xy grid and polar FOV."""
    import torch

    from point_frustums.analysis.ledger import void_cloud
    from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
    from point_frustums.logging.frames import denormalized_points

    raw, metadata = _nuscenes_normalized_sample()
    void = void_cloud(raw, metadata)
    assert void.shape == (1, 8) and void.dtype == raw.dtype and void.device == raw.device

    denorm = denormalized_points(void, metadata)
    assert torch.allclose(denorm[:, 5:8], cart_to_sph_torch(denorm[:, :3]), atol=1e-4)
    assert torch.allclose(denorm[:, 3:5], torch.zeros(1, 2), atol=1e-5)
    assert denorm[0, 0].abs() > 51.2 and denorm[0, 1].abs() > 51.2

    # Without normalization and with an empty input cloud, coordinates remain consistent
    empty_void = void_cloud(torch.zeros((0, 8)), {})
    assert empty_void.shape == (1, 8)
    assert torch.allclose(empty_void[:, 5:8], cart_to_sph_torch(empty_void[:, :3]), atol=1e-4)


def test_void_cloud_is_dropped_by_both_point_frustums_and_point_pillars():
    """Ensure that both FrustumEncoder and PointPillars drop the void probe and produce finite eval outputs."""
    import torch

    from point_frustums.analysis.ledger import void_cloud
    from point_frustums.config_dataclasses.point_frustums import (
        ConfigDecorate,
        ConfigDiscretize,
        ConfigReduce,
        ConfigTransformerFrustumEncoder,
        ConfigVectorize,
        DecoratorFunction,
    )
    from point_frustums.models.backbones.frustum_encoder import FrustumEncoder
    from point_frustums.models.point_pillars import PillarFeatureNet, PointPillarsModel

    raw, metadata = _nuscenes_normalized_sample()
    void = void_cloud(raw, metadata)

    # PointPillars drops the point outside [-51.2, 51.2] and runs cleanly in eval mode
    pillars = PillarFeatureNet(n_cells=16, extent=51.2, n_channels=8).eval()
    pp_model = PointPillarsModel(
        n_cells=16, extent=51.2, channels=[8, 8], n_convs=[1, 1], strides=[1, 2], n_up=8
    ).eval()
    with torch.no_grad():
        assert pillars([void]).abs().sum().item() == 0.0
        assert all(torch.isfinite(v).all() for v in pp_model(lidar={"LIDAR_TOP": [void]}).values())

    # PointFrustums drops the point outside polar FOV [79, 121] deg and runs cleanly with both max-pool and TFE
    channels_in = ["x", "y", "z", "intensity", "timestamp", "radial", "polar", "azimuthal"]
    discretize = ConfigDiscretize(n_splits_azi=32, n_splits_pol=16, fov_azi_deg=(-180, 180), fov_pol_deg=(79.0, 121.0))
    decorate = ConfigDecorate(
        functions=(
            DecoratorFunction(id="relative_angle", channel="azimuthal", std=0.29),
            DecoratorFunction(id="relative_angle", channel="polar", std=0.29),
            DecoratorFunction(id="distance_to_mean", channel="radial", std=0.55),
            DecoratorFunction(id="distance_to_mean_local", channel="x", std=3.5),
            DecoratorFunction(id="distance_to_mean_local", channel="y", std=0.09),
            DecoratorFunction(id="distance_to_mean", channel="z", std=0.3),
            DecoratorFunction(id="distance_to_min", channel="radial", std=0.4),
        ),
        channels_out=(
            "z",
            "intensity",
            "timestamp",
            "radial",
            "delta_azi",
            "delta_pol",
            "delta_r",
            "delta_longitudinal",
            "delta_lateral",
            "delta_z",
            "delta_r_min",
        ),
    )
    fe_sym = FrustumEncoder(
        channels_in=channels_in,
        discretize=discretize,
        decorate=decorate,
        vectorize=ConfigVectorize(layers=(16,)),
        symmetrize=("max",),
        reduce=ConfigReduce(layers=(16,)),
    ).eval()
    fe_tfe = FrustumEncoder(
        channels_in=channels_in,
        discretize=discretize,
        decorate=decorate,
        vectorize=ConfigVectorize(layers=(16,)),
        symmetrize=(),
        reduce=ConfigReduce(layers=(16,)),
        transformer_frustum_encoder=ConfigTransformerFrustumEncoder(
            n_channels_embedding=16, n_channels_projection=16, n_heads=2, n_encoders=1
        ),
    ).eval()
    assert fe_sym.filter_fov(void).shape[0] == 0
    with torch.no_grad():
        assert torch.isfinite(fe_sym([void])).all()
        assert torch.isfinite(fe_tfe([void])).all()
