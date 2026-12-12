import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from point_frustums.augmentations.insertion import meshes, returns
from point_frustums.augmentations.insertion.augmentation import InsertSyntheticObjects, _bev_corners, _overlap
from point_frustums.augmentations.insertion.build import load_annotations
from point_frustums.augmentations.insertion.engine import (
    PointStore,
    SweepGeometry,
    assign_sweeps,
    insert,
    rotation_time,
)
from point_frustums.augmentations.insertion.maps import MapRaster, build_location, uint8_to_heading
from point_frustums.augmentations.insertion.raycast import (
    BEAM_ELEVATIONS_DEG,
    BEAM_SPACING_DEG,
    COLUMN_SPACING_DEG,
    beam_directions,
    face_normals,
    intersect,
)
from point_frustums.augmentations.insertion.returns import Observed, ReturnModel, fit

ANNOTATIONS = load_annotations(Path(__file__).parents[3] / "configs/datasets/nuscenes.yaml")


# -- meshes ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls", sorted(meshes.BUILDERS))
@pytest.mark.parametrize("attribute", [None, "with_rider", "without_rider", "moving", "standing"])
def test_meshes_fill_their_box(cls, attribute):
    sizes = {"car": (1.9, 4.6, 1.7), "truck": (2.5, 9.0, 3.2), "bus": (2.9, 11.0, 3.5), "trailer": (2.9, 12.0, 3.9),
             "construction_vehicle": (2.8, 6.4, 3.2), "bicycle": (0.6, 1.7, 1.3), "motorcycle": (0.8, 2.1, 1.5),
             "pedestrian": (0.67, 0.73, 1.77), "traffic_cone": (0.4, 0.4, 1.0), "barrier": (2.5, 0.5, 1.0)}  # fmt: skip
    rng = np.random.default_rng(0)
    for _ in range(5):
        mesh, wlh = meshes.build(cls, sizes[cls], rng, attribute)
        half = wlh[[1, 0, 2]] / 2
        lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
        assert np.all(lo >= -half - 1e-9) and np.all(hi <= half + 1e-9)  # inside its box
        assert lo[2] == pytest.approx(-half[2]) and np.allclose((lo + hi)[:2], 0)  # on the floor, centred
        assert np.isclose(lo, -half).sum() + np.isclose(hi, half).sum() >= 2  # it touches the box beyond the floor
        # At least the requested size, larger only where the model cannot shrink further (by at most 0.8)
        assert np.all(wlh >= np.array(sizes[cls]) - 1e-9) and np.all(wlh / np.array(sizes[cls]) < 1.26)
        parts = mesh.part_ranges
        assert parts[0, 0] == 0 and parts[-1, 1] == len(mesh.faces) and (parts[1:, 0] == parts[:-1, 1]).all()
        assert mesh.faces.max() < len(mesh.vertices)


def test_rays_hit_a_box():
    box = meshes.block((9, 11), (-1, 1), (-1, 1))
    directions = np.array([[1.0, 0, 0], [1.0, 0.05, 0], [1.0, 0.2, 0], [-1.0, 0, 0]])
    t = intersect(np.zeros(3), directions, box)
    assert t[0] == pytest.approx(9.0) and t[1] == pytest.approx(9.0) and np.isinf(t[2:]).all()
    # Segments (t in units of the direction) that end before the box do not hit it
    assert np.isinf(intersect(np.zeros(3), np.array([[8.0, 0, 0]]), box, t_max=1.0)).all()
    assert np.isfinite(intersect(np.zeros(3), np.array([[20.0, 0, 0]]), box, t_max=1.0)).all()


def test_part_culling_does_not_change_hits():
    rng = np.random.default_rng(1)
    mesh, _ = meshes.build("car", (1.9, 4.6, 1.7), rng)
    mesh = mesh.transformed(np.eye(3), np.array([10.0, 2.0, -1.0]))
    directions = beam_directions(np.linspace(-5, 30, 200), np.arange(32))
    whole = meshes.Mesh(mesh.vertices, mesh.faces)  # one part
    assert np.array_equal(intersect(np.zeros(3), directions, mesh), intersect(np.zeros(3), directions, whole))


# -- the engine --------------------------------------------------------------------------------------------------------
def _grid_scene(origin, phase, radius=20.0, az_range=(-30, 30)):
    """Points on the exact beam grid of a sensor at origin, on a cylinder of the radius around it."""
    columns = np.arange(
        np.ceil((az_range[0] - phase) / COLUMN_SPACING_DEG), np.floor((az_range[1] - phase) / COLUMN_SPACING_DEG) + 1
    )
    d = beam_directions(phase + columns * COLUMN_SPACING_DEG, np.arange(32))
    return origin + d * (radius / np.linalg.norm(d[:, :2], axis=1))[:, None]


def _cells(points, origin, phase):
    p = points - origin
    el = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    beam = np.rint((el - BEAM_ELEVATIONS_DEG[0]) / BEAM_SPACING_DEG).astype(int)
    return beam * 100000 + np.rint((az - phase) / COLUMN_SPACING_DEG).astype(int)


def _single_sweep():
    return SweepGeometry(np.eye(3)[None], np.zeros((1, 3)), np.zeros(1))


def test_insertion_replaces_the_points_behind_the_object():
    phase = 0.1
    wall = _grid_scene(np.zeros(3), phase)
    store = PointStore(wall, np.zeros(len(wall), int), _single_sweep())
    box = meshes.block((10, 12), (-1, 1), (-1.5, 0.5))
    result = insert(store, [box], np.random.default_rng(0), range_noise=0.0, phases=np.array([phase]))
    # Exactly the wall points whose line of sight crosses the box are removed
    hidden = np.isfinite(intersect(np.zeros(3), wall, box, t_max=1.0))
    assert set(result.remove) == set(np.nonzero(hidden)[0])
    # Each removed wall point is replaced by a point on the near face of the box, in the same cell
    assert len(result.points) == hidden.sum()
    assert np.allclose(result.points[:, 0], 10.0, atol=1e-6)
    assert set(_cells(result.points, np.zeros(3), phase)) == set(_cells(wall[hidden], np.zeros(3), phase))


def test_a_scene_point_in_front_hides_the_object():
    phase = 0.1
    wall = _grid_scene(np.zeros(3), phase)
    pole = _grid_scene(np.zeros(3), phase, radius=5.0, az_range=(-0.5, 0.5))
    pole = pole[np.abs(pole[:, 2]) < 1.0]
    wall = wall[~np.isin(_cells(wall, np.zeros(3), phase), _cells(pole, np.zeros(3), phase))]  # the pole hides it
    scene = np.concatenate([wall, pole])
    store = PointStore(scene, np.zeros(len(scene), int), _single_sweep())
    box = meshes.block((10, 12), (-1, 1), (-1.5, 0.5))
    result = insert(store, [box], np.random.default_rng(0), range_noise=0.0, phases=np.array([phase]))
    pole_cells = set(_cells(pole, np.zeros(3), phase))
    assert not pole_cells & set(_cells(result.points, np.zeros(3), phase))  # no new point behind the pole
    assert not set(range(len(wall), len(scene))) & set(result.remove)  # the pole stays
    # One return per cell after the insertion
    store.remove(result.remove)
    store.add(result.points, result.sweeps)
    cells = _cells(store.xyz[store.alive], np.zeros(3), phase)
    assert len(np.unique(cells)) == len(cells)


def test_dropped_returns_still_cast_a_shadow():
    phase = 0.1
    wall = _grid_scene(np.zeros(3), phase)
    store = PointStore(wall, np.zeros(len(wall), int), _single_sweep())
    box = meshes.block((10, 12), (-1, 1), (-1.5, 0.5))
    result = insert(store, [box], np.random.default_rng(0), dropout=1.0, phases=np.array([phase]))
    assert len(result.points) == 0 and len(result.remove) > 0


def test_occlusion_is_decided_per_sweep():
    """The older sweep was recorded 3 m to the left: its shadow of the same box points elsewhere."""
    phase = 0.1
    origins = np.array([[0.0, 0, 0], [0.0, 3.0, 0]])
    geometry = SweepGeometry(np.stack([np.eye(3)] * 2), origins, np.array([0.0, 0.05]))
    scenes = [_grid_scene(o, phase, radius=25.0) for o in origins]
    store = PointStore(np.concatenate(scenes), np.repeat([0, 1], [len(s) for s in scenes]), geometry)
    box = meshes.block((10, 12), (-1, 1), (-1.5, 0.5))
    result = insert(store, [box, box], np.random.default_rng(0), range_noise=0.0, phases=np.array([phase, phase]))
    for k, scene in enumerate(scenes):
        offset = 0 if k == 0 else len(scenes[0])
        hidden = np.nonzero(np.isfinite(intersect(origins[k], scene - origins[k], box, t_max=1.0)))[0] + offset
        removed = result.remove[(result.remove >= offset) & (result.remove < offset + len(scene))]
        assert set(removed) == set(hidden)
        new = result.points[result.sweeps == k]
        assert len(new) == len(hidden)
        # Seen from the second origin, part of the box's side face is visible
        if k == 1:
            assert (new[:, 1] > 0.99).any()


def test_points_are_assigned_to_their_sweep():
    rng = np.random.default_rng(0)
    ages = np.array([0.0, 0.0502, 0.0998, 0.151])
    xyz = rng.normal(size=(1000, 3)) * 20
    sweep = rng.integers(0, 4, 1000)
    t = (ages[sweep] + rotation_time(xyz, 0.05)).astype(np.float16).astype(np.float64)
    assert (assign_sweeps(xyz, t, ages) == sweep).all()


# -- the map -----------------------------------------------------------------------------------------------------------
def _rect(nodes, polygons, token, x0, y0, x1, y1):
    ids = []
    for i, (x, y) in enumerate([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]):
        nodes.append({"token": f"{token}-n{i}", "x": x, "y": y})
        ids.append(f"{token}-n{i}")
    polygons.append({"token": token, "exterior_node_tokens": ids, "holes": []})
    return token


def _straight(x0, y, x1, yaw):
    start, end = ([x0, y, yaw], [x1, y, yaw]) if yaw == 0 else ([x1, y, yaw], [x0, y, yaw])
    return [
        {"start_pose": start, "end_pose": end, "shape": "LSL", "radius": 100.0, "segment_length": [0, abs(x1 - x0), 0]}
    ]


def write_map(path):
    """A 200 m x 200 m map: an east-west road (eastbound lane south of the westbound one, right-hand traffic), walkways
    on both sides and a crossing."""
    nodes, polygons = [], []
    data = {
        "drivable_area": [{"token": "da", "polygon_tokens": [_rect(nodes, polygons, "p-da", 0, 93, 200, 100)]}],
        "lane": [
            {"token": "east", "polygon_token": _rect(nodes, polygons, "p-east", 0, 93, 200, 96.5)},
            {"token": "west", "polygon_token": _rect(nodes, polygons, "p-west", 0, 96.5, 200, 100)},
        ],
        "lane_connector": [],
        "ped_crossing": [{"token": "pc", "polygon_token": _rect(nodes, polygons, "p-pc", 120, 93, 124, 100)}],
        "walkway": [
            {"token": "w1", "polygon_token": _rect(nodes, polygons, "p-w1", 0, 100, 200, 104)},
            {"token": "w2", "polygon_token": _rect(nodes, polygons, "p-w2", 0, 89, 200, 93)},
        ],
        "carpark_area": [],
        "arcline_path_3": {"east": _straight(0, 94.75, 200, 0.0), "west": _straight(0, 98.25, 200, np.pi)},
        "canvas_edge": [200.0, 200.0],
    }
    data["node"], data["polygon"] = nodes, polygons
    path.write_text(json.dumps(data))


def test_map_rasters(tmp_path):
    write_map(tmp_path / "boston-seaport.json")
    build_location(tmp_path / "boston-seaport.json", tmp_path / "maps" / "boston-seaport")
    raster = MapRaster(tmp_path / "maps" / "boston-seaport", "boston-seaport")
    v = raster.lookup(np.array([[50.0, 94.7], [50.0, 98.3], [50.0, 102.0], [122.0, 95.0], [50.0, 150.0]]))
    heading = uint8_to_heading(v["heading"])
    assert heading[0] == pytest.approx(0.0, abs=0.03)  # eastbound
    assert heading[1] == pytest.approx(np.pi, abs=0.03)  # westbound
    assert heading[2] == pytest.approx(np.pi, abs=0.03)  # the walkway takes the direction of the nearest lane
    assert v["layers"][3] & 4 and v["layers"][2] & 8 and v["layers"][4] == 0
    assert v["edge"][0] / 10 == pytest.approx(1.7, abs=0.3)  # 1.7 m to the kerb
    assert v["centre"][0] / 10 == pytest.approx(0.0, abs=0.3)  # on the centreline
    assert not raster.left_hand_traffic
    w = raster.window(50.0, 95.0, 10.0)
    assert w["layers"].shape == w["x"].shape and w["x"].min() < 41 and w["y"].max() > 104


# -- the augmentation --------------------------------------------------------------------------------------------------
def _ground_scene(origins, ages, phase=0.0):
    """Ground points (z = -1.84 in the sensor frame) and a ring of buildings at 45 m, seen from each sweep's origin."""
    points, times = [], []
    columns = np.arange(int(360 / COLUMN_SPACING_DEG)) * COLUMN_SPACING_DEG + phase
    for origin, age in zip(origins, ages):
        d = beam_directions(columns, np.arange(32))
        t_ground = np.where(d[:, 2] < -0.02, -1.84 / np.minimum(d[:, 2], -1e-9), np.inf)
        t = np.minimum(t_ground, 45.0 / np.linalg.norm(d[:, :2], axis=1))
        p = origin + d[np.isfinite(t)] * t[np.isfinite(t), None]
        p = p[np.hypot(p[:, 0], p[:, 1]) > 1.0]
        points.append(p)
        times.append(age + rotation_time(p, 0.05))
    return np.concatenate(points), np.concatenate(times)


@pytest.fixture(name="root")
def fixture_root(tmp_path):
    write_map(tmp_path / "boston-seaport.json")
    build_location(tmp_path / "boston-seaport.json", tmp_path / "maps" / "boston-seaport")
    ages = np.array([0.0, 0.05, 0.1])
    poses = np.tile(np.eye(4)[:3], (1, 10, 1, 1)).astype(np.float32)
    poses[0, 1, 0, 3], poses[0, 2, 0, 3] = -0.5, -1.0  # the ego drives east at 10 m/s
    sensor_to_global = np.eye(4)
    sensor_to_global[:3, 3] = [60.0, 94.75, 1.84]
    np.savez(
        tmp_path / "sweeps-test.npz",
        tokens=np.array(["tok"]),
        sensor_to_global=sensor_to_global[None],
        sensor_to_ego=np.eye(4)[None],
        sweep_poses=poses,
        ages=np.pad(ages, (0, 7))[None].astype(np.float32),
        n_sweeps=np.array([3], np.int16),
    )
    classes = {}
    rng = np.random.default_rng(0)
    for name, wlh in (("car", (1.9, 4.6, 1.7)), ("pedestrian", (0.67, 0.73, 1.77)), ("bicycle", (0.6, 1.7, 1.3))):
        classes[name] = {
            "wlh": (np.array(wlh) * rng.normal(1, 0.03, (50, 3))).tolist(),
            "attribute": ["with_rider"] * 50 if name == "bicycle" else ["moving"] * 50,
            "states": {"moving": 10, "stopped": 5, "parked": 5}
            if name != "pedestrian"
            else {"moving": 10, "standing": 5},
            "speeds": rng.uniform(5, 6, 30).tolist() if name != "pedestrian" else rng.uniform(1, 1.5, 30).tolist(),
            "intensity": [0] * 10 + [1] * 30 + [0] * 216,
        }
    (tmp_path / "stats-test.json").write_text(json.dumps({"classes": classes}))
    return tmp_path


def _sample(origins=((0, 0, 0), (-0.5, 0, 0), (-1.0, 0, 0)), ages=(0.0, 0.05, 0.1)):
    xyz, t = _ground_scene(np.array(origins, float), np.array(ages))
    intensity = np.full(len(xyz), 5.0)
    pc = np.concatenate([xyz, intensity[:, None], t[:, None], np.zeros((len(xyz), 3))], 1)
    targets = {
        "class": torch.zeros(0, dtype=torch.int64),
        "attribute": torch.zeros(0, dtype=torch.int64),
        "center": torch.zeros(0, 3),
        "wlh": torch.zeros(0, 3),
        "orientation": torch.zeros(0, 3, 3),
        "velocity": torch.zeros(0, 3),
    }
    metadata = {"sample_token": "tok", "location": "boston-seaport"}
    return {"LIDAR_TOP": torch.from_numpy(pc).float()}, targets, metadata


def test_inserted_cars_drive_in_their_lane(root):
    augmentation = InsertSyntheticObjects(
        root=str(root), version="test", distance_bins=[0, 5, 15, 30], probability=1.0, dropout=0.0,
        classes={"car": {"rate": 4, "weights": [3, 1, 1], "moving": 1.0, "speed": [8, 8]}},
    )  # fmt: skip
    augmentation.set_annotations(ANNOTATIONS)
    torch.manual_seed(0)
    n_cars = 0
    for _ in range(4):
        lidar, targets, metadata = _sample()
        augmentation.refresh()
        lidar, _, _, targets, metadata = augmentation(lidar, None, None, targets, metadata)
        info = metadata["augmentations"]["InsertSyntheticObjects"]
        pc = lidar["LIDAR_TOP"].numpy()
        assert np.isfinite(pc).all() and pc.shape[1] == 8
        n_cars += len(targets["class"])
        for center, velocity, wlh in zip(
            targets["center"].numpy(), targets["velocity"].numpy(), targets["wlh"].numpy()
        ):
            y_global = center[1] + 94.75
            assert 93 <= y_global <= 100  # on the road
            assert center[2] - wlh[2] / 2 == pytest.approx(-1.84, abs=0.15)  # on the ground
            assert np.linalg.norm(velocity) == pytest.approx(8.0, rel=0.1)
            yaw = np.arctan2(velocity[1], velocity[0])
            ego = np.array([[-1.3, -1.2], [3.8, -1.2], [3.8, 1.2], [-1.3, 1.2]])
            assert not _overlap(_bev_corners(center, wlh[1], wlh[0], yaw), ego)  # not on the ego vehicle
            # The eastbound lane drives east, the westbound one west (heading noise of a few degrees)
            expected = 1.0 if y_global < 96.5 else -1.0
            assert velocity[0] / np.linalg.norm(velocity) == pytest.approx(expected, abs=0.1)
        assert info["new_points"] > 0 and info["inserted_targets"] == list(range(len(targets["class"])))
        # The new points keep the timestamp convention: the age of their sweep plus the rotation time
        new = pc[-info["new_points"] :]
        residual = new[:, 4] - rotation_time(new[:, :3].astype(np.float64), 0.05)
        assert np.abs(residual[:, None] - np.array([0.0, 0.05, 0.1])[None]).min(1).max() < 1e-3
        # The spherical coordinates are recomputed for the new points
        assert np.allclose(new[:, 5], np.linalg.norm(new[:, :3], axis=1), atol=1e-3)
    assert n_cars >= 4


def test_pedestrians_walk_on_walkways_and_crossings(root):
    augmentation = InsertSyntheticObjects(
        root=str(root), version="test", distance_bins=[0, 30, 60], probability=1.0, dropout=0.0,
        classes={"pedestrian": {"rate": 5, "weights": [1, 1]}, "bicycle": {"rate": 3, "weights": [1, 1]}},
    )  # fmt: skip
    augmentation.set_annotations(ANNOTATIONS)
    torch.manual_seed(1)
    for _ in range(3):
        lidar, targets, metadata = _sample()
        augmentation.refresh()
        _, _, _, targets, _ = augmentation(lidar, None, None, targets, metadata)
        for cls, center in zip(targets["class"].numpy(), targets["center"].numpy()):
            x, y = center[0] + 60.0, center[1] + 94.75
            if cls == 0:  # pedestrian: walkway or crossing
                assert y >= 99.5 or y <= 93.5 or 119.5 <= x <= 124.5
            else:  # bicycle: near the kerb of its lane (or parked on a walkway)
                assert y <= 95.5 or y >= 99.0


def test_probability_zero_changes_nothing(root):
    augmentation = InsertSyntheticObjects(root=str(root), version="test", probability=0.0, classes={"car": {"rate": 5}})
    augmentation.set_annotations(ANNOTATIONS)
    lidar, targets, metadata = _sample()
    before = lidar["LIDAR_TOP"].clone()
    augmentation.refresh()
    lidar, _, _, targets, _ = augmentation(lidar, None, None, targets, metadata)
    assert torch.equal(lidar["LIDAR_TOP"], before) and len(targets["class"]) == 0


# -- lidar returns -----------------------------------------------------------------------------------------------------
def test_meshes_carry_their_materials():
    rng = np.random.default_rng(0)
    car, _ = meshes.build("car", (1.9, 4.6, 1.7), rng)
    assert len(car.face_materials) == len(car.faces)
    assert {meshes.PAINT, meshes.DARK, meshes.GLASS, meshes.RETRO} <= set(car.face_materials.tolist())
    cone, _ = meshes.build("traffic_cone", (0.4, 0.4, 1.0), rng)
    assert meshes.RETRO in cone.face_materials
    pedestrian, _ = meshes.build("pedestrian", (0.67, 0.73, 1.77), rng)
    assert (pedestrian.face_materials == meshes.PAINT).all()
    # merge and transform keep them face by face
    moved = car.transformed(np.eye(3), np.ones(3))
    assert np.array_equal(moved.face_materials, car.face_materials)


def test_rays_report_the_face_they_hit():
    box = meshes.block((10, 12), (-1, 1), (-1, 1)).with_material(meshes.RETRO, meshes.HEXA_REAR)
    directions = np.array([[1.0, 0.0, 0.0], [1.0, 0.05, 0.0], [0.0, 1.0, 0.0]])
    t, face = intersect(np.zeros(3), directions, box, faces=True)
    assert np.isfinite(t[:2]).all() and face[2] == -1
    normals = face_normals(box, face[:2])
    assert np.allclose(np.abs(normals[:, 0]), 1.0)  # the near face, at x = 10
    assert (box.face_materials[face[:2]] == meshes.RETRO).all()
    # Culling by parts does not change the face found
    merged = meshes.merge([meshes.block((20, 21), (-1, 1), (-1, 1)), box])
    _, face_merged = intersect(np.zeros(3), directions, merged, faces=True)
    assert np.allclose(merged.vertices[merged.faces[face_merged[:2]]], box.vertices[box.faces[face[:2]]])


def test_the_return_threshold_rises_with_range_and_the_intensity_does_not():
    model = ReturnModel(mu=np.log(10.0), sigma_object=0.0, sigma_point=0.0, incidence=1.0, r0=15.0, gamma=2.0)
    rng = np.random.default_rng(0)
    materials = np.full(4, meshes.PAINT)
    cos = np.ones(4)
    returned, intensity = model.respond(10.0, materials, cos, np.array([5.0, 30.0, 45.0, 60.0]), rng)
    assert np.allclose(intensity, 10.0)  # the same intensity at every range
    assert returned.tolist() == [True, True, True, False]  # 10 >= (r / 15)^2 up to 47 m
    # Oblique incidence and dark materials are dimmer and drop out first
    returned, intensity = model.respond(10.0, materials, np.array([1.0, 0.5, 0.2, 0.1]), np.full(4, 40.0), rng)
    assert np.all(np.diff(intensity) < 0) and returned.tolist() == [True, False, False, False]
    _, dark = model.respond(10.0, np.array([meshes.PAINT, meshes.DARK, meshes.GLASS]), np.ones(3), np.ones(3), rng)
    assert dark[0] > dark[1] > dark[2]
    # A retroreflector is bright and returns at any range and angle
    returned, intensity = model.respond(0.1, np.full(100, meshes.RETRO), np.full(100, 0.1), np.full(100, 60.0), rng)
    assert returned.all() and (intensity >= 100).all()


def test_insertion_applies_the_return_model():
    phase = 0.1
    wall = _grid_scene(np.zeros(3), phase, radius=70.0, az_range=(-10, 10))
    box = meshes.block((0, 2), (-1, 1), (-1.5, 0.5))
    model = ReturnModel(mu=np.log(10.0), sigma_object=0.0, sigma_point=0.3, incidence=1.0, r0=15.0, gamma=2.0)
    counts = []
    for distance in (10.0, 45.0, 60.0):  # the threshold (r / 15)^2: 0.4, 9, 16
        store = PointStore(wall, np.zeros(len(wall), int), _single_sweep())
        mesh = box.transformed(np.eye(3), np.array([distance, 0, 0]))
        result = insert(
            store, [mesh], np.random.default_rng(0), range_noise=0.0, phases=np.array([phase]), returns=(model, 10.0)
        )
        hits = np.isfinite(intersect(np.zeros(3), wall, mesh, t_max=1.0)).sum()
        assert len(result.intensity) == len(result.points) and np.isfinite(result.intensity).all()
        assert len(result.remove) == hits  # the beams are blocked whether or not they return
        counts.append(len(result.points) / hits)
    assert counts[0] > 0.95 and counts[0] > counts[1] > counts[2]


def test_fit_finds_the_optimum_of_the_return_model():
    rng = np.random.default_rng(0)
    truth = ReturnModel(mu=np.log(8.0), sigma_object=0.8, sigma_point=0.5, incidence=0.7, r0=12.0, gamma=1.8)
    ranges, n_points, intensities, hits = [], [], [], []
    for _ in range(600):
        distance = rng.uniform(3, 60)
        n = rng.integers(40, 300)
        h = np.stack([rng.uniform(0.1, 1, n), np.zeros(n), distance + rng.normal(0, 0.5, n)], 1)
        returned, intensity = truth.respond(truth.reflectivity(rng), np.zeros(n, int), h[:, 0], h[:, 2], rng)
        ranges.append(distance)
        n_points.append(returned.sum())
        intensities.append(intensity[returned])
        hits.append(h.astype(np.float32))
    observed = Observed(np.array(ranges), np.array(n_points), intensities, hits)
    # The loss of the true model on the same bins (fit draws them first from its generator)
    state = rng.bit_generator.state
    truth_loss = returns._loss(truth, 1.0, returns._bins(observed, 15, 400, rng))
    rng.bit_generator.state = state
    model, report = fit(observed, rng)
    # As good as the truth (better: it also fits the sampling noise of the quantiles), with the observables close
    assert report["loss"] <= truth_loss
    assert 0.8 < report["ratio_scale"] < 1.25  # the data are not occluded
    for b in report["bins"]:
        assert np.allclose(b["ratio_model"], b["ratio_data"], atol=0.15)
        assert np.allclose(np.log1p(b["intensity_model"]), np.log1p(b["intensity_data"]), atol=0.3)
    assert isinstance(model, ReturnModel)


def test_the_labels_come_from_the_dataset_config(root):
    augmentation = InsertSyntheticObjects(root=str(root), version="test", classes={"car": {"rate": 1}})
    augmentation.refresh()
    lidar, targets, metadata = _sample()
    with pytest.raises(RuntimeError, match="annotation config"):
        augmentation(lidar, None, None, targets, metadata)
    without_cars = dataclasses.replace(ANNOTATIONS, class_aliases=[c for c in ANNOTATIONS.class_aliases if c != "car"])
    with pytest.raises(AssertionError, match="not in the dataset's classes"):
        augmentation.set_annotations(without_cars)
    # The labels follow the config's order
    augmentation.set_annotations(ANNOTATIONS)
    augmentation.refresh()
    torch.manual_seed(0)
    for _ in range(5):
        lidar, targets, metadata = _sample()
        _, _, _, targets, _ = augmentation(lidar, None, None, targets, metadata)
        if len(targets["class"]):
            break
    assert len(targets["class"]) and (targets["class"] == ANNOTATIONS.class_aliases.index("car")).all()
    assert set(targets["attribute"].tolist()) <= {
        ANNOTATIONS.attributes.from_name(a).value for a in ANNOTATIONS.category_to_attributes["vehicle"]
    }


def test_the_datamodule_passes_the_annotations_to_the_augmentations(root, monkeypatch):
    from point_frustums.config_dataclasses.dataset import DatasetConfig
    from point_frustums.dataloaders import nuscenes
    from point_frustums.dataloaders.nuscenes import NuScenesDataModule

    monkeypatch.setattr(nuscenes, "data_root_getter", lambda *args, **kwargs: str(root))  # no data root cache

    augmentation = InsertSyntheticObjects(root=str(root), version="test", classes={"car": {"rate": 1}})
    dataset = DatasetConfig(name="nuscenes", version="v1.0-mini", sensors={}, annotations=ANNOTATIONS)
    NuScenesDataModule(dataset=dataset, augmentations={"train": [augmentation]})
    assert augmentation.annotations is ANNOTATIONS
