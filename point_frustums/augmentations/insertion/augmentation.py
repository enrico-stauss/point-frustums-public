"""
InsertSyntheticObjects: a training augmentation that inserts simple 3D models of chosen classes at chosen distances,
placed on the map where such objects belong, moving at real speeds in the direction of their lane, and ray-cast into
every sweep from that sweep's sensor position (see engine.py).
"""

import json
from collections.abc import Mapping, MutableMapping
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.utils.custom_types import Targets

from ..augmentations import RandomAugmentation
from . import meshes
from .engine import PointStore, SweepGeometry, assign_sweeps, insert, rotation_time
from .maps import CARPARK, CROSSING, DRIVABLE, LANE, WALKWAY, MapRaster, uint8_to_heading
from .returns import ReturnModel

# Classes without moving examples in the data borrow the speeds of a similar class
SPEED_DONORS = {"trailer": "truck", "construction_vehicle": "truck", "bicycle": "motorcycle", "motorcycle": "bicycle"}
MIN_SPEED_SAMPLES = 20


def _rotation_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _bev_corners(center: np.ndarray, length: float, width: float, yaw: float) -> np.ndarray:
    d = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2]
    return d @ _rotation_z(yaw)[:2, :2].T + center[:2]


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating axis test of two convex quadrilaterals [4, 2]."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


class GroundGrid:
    """
    The lowest point per 1 m cell (from a subset of the points) and, for a position, a robust ground height: the 25th
    percentile of the cell minima around it that lie near the ego's ground plane (a wall or a tree has no low points,
    the minima of cells next to it are on the ground; outliers below the road are rare).
    """

    def __init__(self, xyz: np.ndarray, plane: float, extent: float = 80.0, cell: float = 1.0, stride: int = 3):
        p = xyz[::stride]
        n = int(2 * extent / cell)
        ij = np.floor((p[:, :2] + extent) / cell).astype(np.int64)
        ok = (ij >= 0).all(1) & (ij < n).all(1)
        self.minimum = np.full(n * n, np.inf)
        np.minimum.at(self.minimum, ij[ok, 0] * n + ij[ok, 1], p[ok, 2])
        self.minimum = self.minimum.reshape(n, n)
        self.extent, self.cell, self.plane = extent, cell, plane

    def height(self, x: float, y: float) -> float:
        distance = np.hypot(x, y)
        tolerance = 0.5 + 0.04 * distance  # slopes and kerbs further away
        for radius in (2, 4, 8):
            i0 = int(np.floor((x - radius + self.extent) / self.cell))
            j0 = int(np.floor((y - radius + self.extent) / self.cell))
            k = int(np.ceil(2 * radius / self.cell)) + 1
            window = self.minimum[max(i0, 0) : max(i0 + k, 0), max(j0, 0) : max(j0 + k, 0)].ravel()
            plausible = window[np.abs(window - self.plane) < tolerance]
            if len(plausible) >= 5:
                return float(np.percentile(plausible, 25))
        return self.plane


def _points_in_box(xyz: np.ndarray, center, wlh, rotation, shrink_bottom: float = 0.0) -> np.ndarray:
    """Mask of the points inside the box (x: length, y: width); the bottom is raised by shrink_bottom."""
    local = (xyz - center) @ rotation
    half = np.asarray(wlh, np.float64)[[1, 0, 2]] / 2
    inside = (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 1]) <= half[1])
    return inside & (local[:, 2] <= half[2]) & (local[:, 2] >= -half[2] + shrink_bottom)


class InsertSyntheticObjects(RandomAugmentation):
    """
    Insert synthetic objects (training only; place it before the other augmentations).

    :param root: The directory written by `python -m point_frustums.augmentations.insertion.build`
    :param version: The dataset version of the sweep and statistics files
    :param classes: Per class to insert: {rate: expected objects per sample, weights: per distance bin, optional
        moving: the share of moving objects (default: the train share), optional speed: "data" or [min, max] m/s}
    :param distance_bins: The edges of the distance bins (m, horizontal distance to the sensor)
    :param probability: The share of samples that get insertions
    :param max_objects: The maximum number of objects per sample
    :param min_points: An object with fewer points (all sweeps) is placed elsewhere or skipped
    :param range_noise: Std of the range noise of new points (m)
    :param dropout: The probability that a ray hitting a model returns nothing, for the classes without a fitted return
        model (with one, the model decides from the material, incidence and range, see returns.py)
    :param heading_noise_deg: Std of the deviation from the lane direction (moving objects)
    :param drop_hidden_targets: Drop existing targets that lose all their points to an inserted object
    :param tries: Placement attempts per object
    :param period: The sweep period (s), as in the timestamp channel
    :param coos: The frame of the point clouds and targets (dataset.annotations.coos): LIDAR_TOP or EGO

    The class and attribute labels of the targets come from the dataset's annotation config, which the datamodule
    passes in (set_annotations).
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        root: str,
        classes: dict[str, dict],
        version: str = "v1.0-trainval",
        distance_bins: list[float] | None = None,
        probability: float = 1.0,
        max_objects: int = 10,
        min_points: int = 5,
        range_noise: float = 0.02,
        dropout: float = 0.05,
        heading_noise_deg: float = 4.0,
        drop_hidden_targets: bool = True,
        tries: int = 4,
        period: float = 0.05,
        sensor: str = "LIDAR_TOP",
        coos: str = "LIDAR_TOP",
        **kwargs,
    ):
        kwargs.setdefault("apply_to", ["lidar", "targets"])
        super().__init__(probability=probability, **kwargs)
        self.root = Path(root)
        self.version = version
        self.distance_bins = np.asarray(distance_bins or [0, 10, 20, 30, 40, 50, 60], np.float64)
        self.classes = {}
        for name, cfg in classes.items():
            weights = np.asarray(cfg.get("weights", np.ones(len(self.distance_bins) - 1)), np.float64)
            assert len(weights) == len(self.distance_bins) - 1, f"{name}: one weight per distance bin"
            assert name in meshes.BUILDERS, f"No model for class {name}"
            self.classes[name] = {
                "rate": float(cfg.get("rate", 1.0)),
                "weights": weights / weights.sum(),
                "moving": cfg.get("moving"),
                "speed": cfg.get("speed", "data"),
            }
        self.max_objects = max_objects
        self.min_points = min_points
        self.range_noise = range_noise
        self.dropout = dropout
        self.heading_noise = np.radians(heading_noise_deg)
        self.drop_hidden_targets = drop_hidden_targets
        self.tries = tries
        self.period = period
        self.sensor = sensor
        assert coos in ("LIDAR_TOP", "EGO"), f"Unsupported frame {coos}"
        self.coos = coos
        self.annotations = None
        # Loaded lazily in each data worker
        self._sweeps = None
        self._index = None
        self._stats = None
        self._maps: dict[str, MapRaster] = {}
        self._warned = False

    def set_annotations(self, annotations) -> None:
        unknown = set(self.classes) - set(annotations.class_aliases)
        assert not unknown, f"Classes {sorted(unknown)} are not in the dataset's classes {annotations.class_aliases}"
        self.annotations = annotations

    def _is_cycle(self, name: str) -> bool:
        return self.annotations.alias_to_category[name] == "cycle"

    def _refresh(self):
        pass

    # -- the files ---------------------------------------------------------------------------------------------------
    def _load(self):
        if self._sweeps is not None:
            return
        sweeps = np.load(self.root / f"sweeps-{self.version}.npz")
        self._sweeps = {k: sweeps[k] for k in sweeps.files}
        self._index = {str(t): i for i, t in enumerate(self._sweeps["tokens"])}
        stats = json.loads((self.root / f"stats-{self.version}.json").read_text())["classes"]
        self._stats = {}
        for name, s in stats.items():
            states = {k: v for k, v in s["states"].items() if v > 0}
            speeds = np.asarray(s["speeds"], np.float64)
            hist = np.asarray(s.get("intensity", []), np.float64)
            self._stats[name] = {
                "wlh": np.asarray(s["wlh"], np.float64),
                "attribute": np.asarray(s["attribute"]),
                "states": states,
                "speeds": speeds,
                "intensity": hist / hist.sum() if hist.sum() > 0 else None,
                "returns": ReturnModel(**s["returns"]) if s.get("returns") else None,
            }

    def _map(self, location: str) -> MapRaster:
        if location not in self._maps:
            self._maps[location] = MapRaster(self.root / "maps" / location, location)
        return self._maps[location]

    # -- sampling ----------------------------------------------------------------------------------------------------
    def _state(self, name: str, rng) -> str:
        if name in ("traffic_cone", "barrier"):
            return "static"
        states = dict(self._stats[name]["states"]) or {"parked": 1}
        moving = self.classes[name]["moving"]
        if moving is not None:
            rest = {k: v for k, v in states.items() if k != "moving"}
            total = sum(rest.values())
            states = (
                {"moving": moving, **{k: (1 - moving) * v / total for k, v in rest.items()}} if total else {"moving": 1}
            )
        keys = list(states)
        p = np.asarray([states[k] for k in keys], np.float64)
        return keys[rng.choice(len(keys), p=p / p.sum())]

    def _attribute(self, name: str, state: str) -> str:
        if self._is_cycle(name):
            return "without_rider" if state == "parked" else "with_rider"
        if state == "static":
            return "void"
        return state

    def _speed(self, name: str, rng) -> float:
        speed = self.classes[name]["speed"]
        if speed != "data":
            return float(rng.uniform(*speed))
        speeds = self._stats[name]["speeds"]
        if len(speeds) < MIN_SPEED_SAMPLES and name in SPEED_DONORS:
            speeds = self._stats[SPEED_DONORS[name]]["speeds"]
        if len(speeds) == 0:
            return float(rng.uniform(1, 5))
        return float(rng.choice(speeds) * rng.normal(1, 0.05))

    def _size(self, name: str, attribute: str, rng) -> np.ndarray:
        s = self._stats[name]
        rows = np.nonzero(s["attribute"] == attribute)[0] if self._is_cycle(name) else np.arange(len(s["wlh"]))
        if len(rows) == 0:
            rows = np.arange(len(s["wlh"]))
        return s["wlh"][rng.choice(rows)] * rng.normal(1, 0.03, 3)

    def _rule(self, name: str, state: str, rng) -> str:
        if name in ("traffic_cone", "barrier"):
            return "roadside"
        if name == "pedestrian":
            if state == "moving":
                return "walk_along" if rng.random() < 0.7 else "crossing"
            return "walk_static" if (state == "sitting_lying_down" or rng.random() < 0.8) else "crossing_static"
        if state == "parked":
            return "walk_static" if name == "bicycle" else "parking"
        return "curb" if name == "bicycle" else "lane"

    def _place(self, raster: MapRaster, ego_xy: np.ndarray, lo: float, hi: float, rule: str, rng):
        """A random position (global xy) and heading (global yaw) allowed by the rule in the ring [lo, hi) around the
        ego, or None."""
        w = raster.window(ego_xy[0], ego_xy[1], hi)
        dist = np.hypot(w["x"] - ego_xy[0], w["y"] - ego_xy[1])
        layers = w["layers"]
        lane, drivable = (layers & LANE) > 0, (layers & DRIVABLE) > 0
        edge = w["edge"] / 10.0
        heading = uint8_to_heading(w["heading"])
        ok = (dist >= max(lo, 2.5)) & (dist < hi)
        if rule == "lane":
            ok &= lane & (w["centre"] <= 6)  # near the centreline of a lane, not across two
        elif rule in ("curb", "parking", "roadside"):
            near_edge = lane & (edge <= (1.2 if rule == "curb" else 1.5))
            if rule == "parking":
                near_edge |= (layers & CARPARK) > 0
            if rule == "roadside":
                near_edge |= ((layers & WALKWAY) > 0) & ~drivable
            ok &= near_edge
        elif rule in ("walk_along", "walk_static"):
            ok &= ((layers & WALKWAY) > 0) & ~drivable
        elif rule in ("crossing", "crossing_static"):
            ok &= (layers & CROSSING) > 0
        rows, cols = np.nonzero(ok)
        if len(rows) == 0:
            return None
        if rule in ("curb", "parking"):
            # The edge must be on the kerb side of the driving direction (right in Boston, left in Singapore): the
            #   pixel 1.6 m further out is not a lane (car parks are exempt)
            yaw = heading[rows, cols]
            side = yaw + (np.pi / 2 if raster.left_hand_traffic else -np.pi / 2)
            probe = np.stack([w["x"][rows, cols] + 1.6 * np.cos(side), w["y"][rows, cols] + 1.6 * np.sin(side)], -1)
            outer = (raster.lookup(probe)["layers"] & LANE) == 0
            if rule == "parking":
                outer |= (layers[rows, cols] & CARPARK) > 0
            rows, cols = rows[outer], cols[outer]
            if len(rows) == 0:
                return None
        i = rng.integers(len(rows))
        r, c = rows[i], cols[i]
        xy = np.array([w["x"][r, c], w["y"][r, c]]) + rng.uniform(-0.5, 0.5, 2) * raster.resolution
        yaw = heading[r, c]
        if rule == "walk_along":
            yaw += np.pi * rng.integers(2)
        elif rule == "crossing":
            yaw += np.pi / 2 + np.pi * rng.integers(2)
        elif rule in ("walk_static", "crossing_static"):
            yaw = rng.uniform(0, 2 * np.pi)
        elif rule == "parking" and (layers[r, c] & CARPARK):
            yaw += np.pi / 2 * rng.integers(4)
        elif rule == "roadside" and rng.random() < 0.5:
            yaw += np.pi
        return xy, yaw

    def _track(self, raster: MapRaster, xy, yaw, offset, speed, ages, follow_lane: bool):
        """The global position and heading at each sweep (going back in time along the lane direction field)."""
        positions, yaws = [xy.copy()], [yaw]
        p, current, t = xy.copy(), yaw, 0.0
        for age in ages[1:]:
            dist = speed * (age - t)
            t = age
            n = max(1, int(np.ceil(dist / 0.5)))
            for _ in range(n):
                if follow_lane:
                    lane_yaw = uint8_to_heading(raster.lookup(p)["heading"]) + offset
                    turn = (lane_yaw - current + np.pi) % (2 * np.pi) - np.pi
                    if abs(turn) < np.radians(30):
                        current = current + turn
                p = p - dist / n * np.array([np.cos(current), np.sin(current)])
            positions.append(p.copy())
            yaws.append(current)
        return np.array(positions), np.array(yaws)

    # -- the augmentation --------------------------------------------------------------------------------------------
    def forward(self, lidar, camera, radar, targets, metadata):  # pylint: disable=too-many-arguments
        if not self.apply or lidar is None or targets is None or metadata is None:
            return lidar, camera, radar, targets, metadata
        if self.annotations is None:
            raise RuntimeError("InsertSyntheticObjects needs the dataset's annotation config: set_annotations()")
        self._load()
        i = self._index.get(metadata.get("sample_token"))
        location = metadata.get("location")
        if i is None or location is None:
            if not self._warned:
                logger.warning(f"InsertSyntheticObjects: no sweep geometry for {metadata.get('sample_token')}, skipped")
                self._warned = True
            return lidar, camera, radar, targets, metadata
        rng = np.random.default_rng(int(torch.randint(0, 2**62, ()).item()))
        lidar[self.sensor], targets, info = self.apply_to_sample(lidar[self.sensor], targets, i, location, rng)
        metadata.setdefault("augmentations", {})[str(self)] = info
        return lidar, camera, radar, targets, metadata

    def apply_to_sample(self, pc: torch.Tensor, targets: Targets, i: int, location: str, rng):  # pylint: disable=too-many-locals,too-many-statements
        n_sweeps = int(self._sweeps["n_sweeps"][i])
        poses = np.tile(np.eye(4), (n_sweeps, 1, 1))
        poses[:, :3] = self._sweeps["sweep_poses"][i, :n_sweeps]
        # The frame of the data: the reference sensor frame, or the reference ego frame
        frame = self._sweeps["sensor_to_ego"][i] if self.coos == "EGO" else np.eye(4)
        frame_inv = np.linalg.inv(frame)
        poses = frame @ poses  # sweep sensor -> data frame
        geometry = SweepGeometry(
            poses[:, :3, :3], poses[:, :3, 3], self._sweeps["ages"][i, :n_sweeps].astype(np.float64)
        )
        to_global = self._sweeps["sensor_to_global"][i] @ frame_inv
        r_sg, t_sg = to_global[:3, :3], to_global[:3, 3]

        def to_sensor(p):  # the loader computes the rotation time in the sensor frame
            return p @ frame_inv[:3, :3].T + frame_inv[:3, 3]

        raster = self._map(location)

        data = pc.double().numpy()
        intensity, timestamps = data[:, 3].copy(), data[:, 4].copy()
        sweep = assign_sweeps(to_sensor(data[:, :3]), timestamps, geometry.ages, self.period)
        store = PointStore(data[:, :3], sweep, geometry)
        tgt = {k: (v.double().numpy() if v.is_floating_point() else v.numpy()).copy() for k, v in targets.items()}
        n_targets = len(tgt["class"])
        boxes = [
            _bev_corners(c, w[1], w[0], np.arctan2(o[1, 0], o[0, 0]))
            for c, w, o in zip(tgt["center"], tgt["wlh"], tgt["orientation"])
        ]
        # The ego vehicle (a Renault Zoe, 4.1 m x 1.7 m, origin at the rear axle) with a margin: nothing goes there
        ego_to_data = frame @ np.linalg.inv(self._sweeps["sensor_to_ego"][i])
        ego = np.array([[-1.3, -1.2, 0, 1], [3.8, -1.2, 0, 1], [3.8, 1.2, 0, 1], [-1.3, 1.2, 0, 1]]) @ ego_to_data.T
        boxes.append(ego[:, :2])
        ground = GroundGrid(data[:, :3], plane=frame[2, 3] - 1.84)  # the sensor is ~1.84 m above the ground

        # How many objects of which class
        plan = []
        for name, cfg in self.classes.items():
            plan += [name] * rng.poisson(cfg["rate"])
        rng.shuffle(plan)
        plan = plan[: self.max_objects]

        inserted, new_targets, removed = [], [], []
        new_intensity, new_time = [], []
        for name in plan:
            cfg = self.classes[name]
            for _ in range(self.tries):
                state = self._state(name, rng)
                attribute = self._attribute(name, state)
                b = rng.choice(len(cfg["weights"]), p=cfg["weights"])
                rule = self._rule(name, state, rng)
                placed = self._place(raster, t_sg[:2], self.distance_bins[b], self.distance_bins[b + 1], rule, rng)
                if placed is None:
                    continue
                xy, yaw = placed
                mesh, wlh = meshes.build(name, self._size(name, attribute, rng), rng, attribute)
                moving = state == "moving"
                speed = self._speed(name, rng) if moving else 0.0
                offset = rng.normal(0, self.heading_noise) if moving else rng.normal(0, np.radians(3))
                track_xy, track_yaw = self._track(
                    raster, xy, yaw + offset, offset, speed, geometry.ages, follow_lane=moving and name != "pedestrian"
                )
                # Global -> reference sensor frame (horizontal position and heading)
                g = np.concatenate([track_xy, np.full((len(track_xy), 1), t_sg[2])], 1)
                centers = (g - t_sg) @ r_sg
                dirs = np.stack([np.cos(track_yaw), np.sin(track_yaw), np.zeros_like(track_yaw)], 1) @ r_sg
                yaws = np.arctan2(dirs[:, 1], dirs[:, 0])
                centers[:, 2] = ground.height(centers[0, 0], centers[0, 1]) + wlh[2] / 2
                rotation = _rotation_z(yaws[0])
                corners = _bev_corners(centers[0], wlh[1] + 0.4, wlh[0] + 0.4, yaws[0])
                if any(_overlap(corners, other) for other in boxes):
                    continue
                near = store.near(centers[0, 0], centers[0, 1], np.hypot(wlh[0], wlh[1]) / 2)
                if _points_in_box(store.xyz[near], centers[0], wlh, rotation, shrink_bottom=0.3).sum() > 3:
                    continue  # something is already there (a wall, vegetation, an unannotated object)
                poses = [(_rotation_z(y), c) for y, c in zip(yaws, centers)]
                model = self._stats[name]["returns"]
                result = insert(
                    store,
                    [mesh.transformed(*p) for p in poses],
                    rng,
                    self.range_noise,
                    0.0 if model is not None else self.dropout,
                    returns=(model, model.reflectivity(rng)) if model is not None else None,
                )
                if len(result.points) < self.min_points:
                    continue
                store.remove(result.remove)
                store.add(result.points, result.sweeps)
                removed.append(result.remove)
                hist = self._stats[name]["intensity"]
                n_new = len(result.points)
                if model is not None:
                    new_intensity.append(result.intensity)
                elif hist is not None:
                    new_intensity.append(rng.choice(256, size=n_new, p=hist).astype(np.float64))
                else:
                    new_intensity.append(rng.uniform(0, 40, n_new))
                new_time.append(geometry.ages[result.sweeps] + rotation_time(to_sensor(result.points), self.period))
                new_targets.append(
                    {
                        "class": self.annotations.classes.from_name(name).value,
                        "attribute": self.annotations.attributes.from_name(attribute).value,
                        "center": centers[0],
                        "wlh": wlh,
                        "orientation": rotation,
                        "velocity": speed * np.array([np.cos(yaws[0]), np.sin(yaws[0]), 0.0]),
                    }
                )
                boxes.append(_bev_corners(centers[0], wlh[1], wlh[0], yaws[0]))
                inserted.append(name)
                break

        # Targets: drop the ones that lost all their points (existing targets only if they lost points)
        removed = np.concatenate(removed) if removed else np.zeros(0, np.int64)
        removed_xyz = store.xyz[removed]
        keep_targets = np.ones(n_targets + len(new_targets), bool)
        all_boxes = [(tgt["center"][j], tgt["wlh"][j], tgt["orientation"][j]) for j in range(n_targets)]
        all_boxes += [(t["center"], t["wlh"], t["orientation"]) for t in new_targets]
        for j, (center, wlh, rotation) in enumerate(all_boxes):
            if j < n_targets and (
                not self.drop_hidden_targets or not _points_in_box(removed_xyz, center, wlh, rotation).any()
            ):
                continue
            near = store.near(center[0], center[1], np.hypot(wlh[0], wlh[1]) / 2 + 0.1)
            keep_targets[j] = _points_in_box(store.xyz[near], center, wlh, rotation).any()

        if new_targets:
            for key in ("class", "attribute"):
                tgt[key] = np.concatenate([tgt[key], [t[key] for t in new_targets]]).astype(np.int64)
            for key in ("center", "wlh", "velocity"):
                tgt[key] = np.concatenate([tgt[key].reshape(-1, 3), np.stack([t[key] for t in new_targets])])
            tgt["orientation"] = np.concatenate(
                [tgt["orientation"].reshape(-1, 3, 3), np.stack([t["orientation"] for t in new_targets])]
            )
        out_targets = {key: torch.as_tensor(tgt[key][keep_targets]).to(value.dtype) for key, value in targets.items()}
        inserted_mask = np.arange(len(keep_targets)) >= n_targets
        alive = store.alive
        info = {
            "inserted": [n for n, k in zip(inserted, keep_targets[n_targets:]) if k],
            "inserted_targets": np.nonzero(inserted_mask[keep_targets])[0].tolist(),
            "removed_points": int((~alive[: store.n_original]).sum()),
            "new_points": int(alive[store.n_original :].sum()),
            "dropped_targets": int((~keep_targets[:n_targets]).sum()),
        }
        xyz = store.xyz[alive]
        intensity = np.concatenate([intensity] + new_intensity)[alive]
        timestamps = np.concatenate([timestamps] + new_time)[alive]

        xyz_t = torch.from_numpy(xyz).float()
        out = torch.cat(
            [xyz_t, torch.from_numpy(np.stack([intensity, timestamps], 1)).float(), cart_to_sph_torch(xyz_t)], dim=1
        )
        return out.to(pc.dtype), out_targets, info

    # The abstract interface (forward is overridden)
    def lidar(self, data: torch.Tensor, metadata: MutableMapping | None):
        return data

    def camera(self, data: torch.Tensor, metadata: MutableMapping | None):
        return data

    def radar(self, data: torch.Tensor, metadata: MutableMapping | None):
        return data

    def targets(self, targets: Targets):
        return targets

    def metadata(self, metadata: Mapping):
        return metadata
