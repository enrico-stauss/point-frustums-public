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
