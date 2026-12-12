"""
Physically consistent insertion of meshes into a merged multi-sweep lidar point cloud.

The point cloud is in the frame of the reference (newest) sweep; every older sweep was recorded from another sensor
pose (the ego moved), so occlusion is decided per sweep, from that sweep's sensor origin:
  - new points: the rays of the real beam grid (32 fixed elevations x firing columns) that hit the mesh;
  - one return per beam/column cell: a scene point behind the mesh in its cell is removed, a new point behind a scene
    point in its cell is dropped.
The firing phase of the columns is not recoverable from the merged data (per-beam azimuth offsets), so each sweep gets
a random phase; the cell of a scene point is that of the nearest synthetic ray.
Whether a hit returns and its intensity follow the return model (returns.py) from the material and incidence angle of
the face hit and the range; a hit that does not return still blocks the beam.

PointStore keeps the points indexed (per sweep sorted by azimuth in that sweep's sensor frame, and by x) so an
insertion only touches the points in its angular window; removed points are masked, new points appended.
"""

from typing import NamedTuple

import numpy as np

from .meshes import Mesh
from .raycast import BEAM_ELEVATIONS_DEG, BEAM_SPACING_DEG, COLUMN_SPACING_DEG, beam_directions, face_normals, intersect
from .returns import ReturnModel

CELL_MARGIN = 0.1  # m: a return counts as in front of another in its cell if it is closer by this much


class SweepGeometry(NamedTuple):
    rotations: np.ndarray  # [S, 3, 3]: sweep sensor frame -> reference sensor frame
    origins: np.ndarray  # [S, 3]: the sweep's sensor origin in the reference sensor frame
    ages: np.ndarray  # [S]: seconds before the reference sweep


def rotation_time(xyz: np.ndarray, period: float) -> np.ndarray:
    """The rotation part of the timestamp channel, as the loader computes it (NuScenes.add_timestamps)."""
    return period * (np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) / (2 * np.pi)


def assign_sweeps(xyz: np.ndarray, timestamps: np.ndarray, ages: np.ndarray, period: float = 0.05) -> np.ndarray:
    """
    The sweep of each point: its timestamp is the age of its sweep plus the rotation time of its azimuth, so the
    nearest age to the difference identifies the sweep.
    """
    residual = timestamps - rotation_time(xyz, period)
    return np.abs(residual[:, None] - ages[None, :]).argmin(1)


def _spherical(local: np.ndarray):
    """Azimuth (deg, (-180, 180]), elevation (deg) and range of points in a sensor frame."""
    horizontal = np.hypot(local[:, 0], local[:, 1])
    return (
        np.degrees(np.arctan2(local[:, 1], local[:, 0])),
        np.degrees(np.arctan2(local[:, 2], horizontal)),
        np.hypot(horizontal, local[:, 2]),
    )


class PointStore:
    """The scene points with their sweep, indexed for angular windows per sweep and for horizontal neighbourhoods."""

    def __init__(self, xyz: np.ndarray, sweep: np.ndarray, geometry: SweepGeometry):
        self.geometry = geometry
        self.xyz = np.asarray(xyz, np.float64)
        self.sweep = np.asarray(sweep, np.int64)
        self.alive = np.ones(len(xyz), bool)
        self.n_original = len(xyz)
        self._per_sweep = []
        for k in range(len(geometry.ages)):
            ids = np.nonzero(self.sweep == k)[0]
            az, el, rng = _spherical((self.xyz[ids] - geometry.origins[k]) @ geometry.rotations[k])
            order = np.argsort(az)
            self._per_sweep.append({"ids": ids[order], "az": az[order], "el": el[order], "range": rng[order]})
        self._extra = [[] for _ in geometry.ages]  # per sweep: (ids, az, el, range) of added points
        self._x_order = np.argsort(self.xyz[:, 0])
        self._x_sorted = self.xyz[self._x_order, 0]

    def add(self, xyz: np.ndarray, sweep: np.ndarray) -> np.ndarray:
        """Append points; returns their ids."""
        ids = np.arange(len(self.xyz), len(self.xyz) + len(xyz))
        self.xyz = np.concatenate([self.xyz, xyz])
        self.sweep = np.concatenate([self.sweep, sweep])
        self.alive = np.concatenate([self.alive, np.ones(len(xyz), bool)])
        for k in np.unique(sweep):
            sel = sweep == k
            az, el, rng = _spherical((xyz[sel] - self.geometry.origins[k]) @ self.geometry.rotations[k])
            self._extra[k].append((ids[sel], az, el, rng))
        return ids

    def remove(self, ids: np.ndarray):
        self.alive[ids] = False

    def window(self, k: int, az0: float, az1: float, el0: float, el1: float):
        """The alive points of sweep k with azimuth in [az0, az1] (deg, continuous, may cross +-180) and elevation in
        [el0, el1]: ids, azimuth (shifted into [az0, az1]), elevation, range."""
        shift = 360.0 * np.floor((az0 + 180.0) / 360.0)
        lo, hi = az0 - shift, az1 - shift  # lo in [-180, 180)
        ranges = [(lo, min(hi, 180.0), shift)] + ([(-180.0, hi - 360.0, shift + 360.0)] if hi > 180.0 else [])
        s = self._per_sweep[k]
        out = []
        for a, b, offset in ranges:
            i0, i1 = np.searchsorted(s["az"], a, "left"), np.searchsorted(s["az"], b, "right")
            sl = slice(i0, i1)
            out.append((s["ids"][sl], s["az"][sl] + offset, s["el"][sl], s["range"][sl]))
        for ids, az, el, rng in self._extra[k]:
            a = az0 + (az - az0) % 360.0
            sel = a <= az1
            out.append((ids[sel], a[sel], el[sel], rng[sel]))
        ids, az, el, rng = (np.concatenate(x) for x in zip(*out))
        keep = self.alive[ids] & (el >= el0) & (el <= el1)
        return ids[keep], az[keep], el[keep], rng[keep]

    def near(self, x: float, y: float, radius: float) -> np.ndarray:
        """The ids of the alive points within the horizontal square of half size radius around (x, y)."""
        i0, i1 = np.searchsorted(self._x_sorted, x - radius), np.searchsorted(self._x_sorted, x + radius)
        ids = np.concatenate([self._x_order[i0:i1], np.arange(self.n_original, len(self.xyz))])
        p = self.xyz[ids]
        keep = self.alive[ids] & (np.abs(p[:, 0] - x) <= radius) & (np.abs(p[:, 1] - y) <= radius)
        return ids[keep]


def _key(beam: np.ndarray, column: np.ndarray) -> np.ndarray:
    return beam.astype(np.int64) * (1 << 20) + column.astype(np.int64)


def _min_by_key(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(keys) == 0:
        return keys, values
    order = np.lexsort((values, keys))
    keys, values = keys[order], values[order]
    first = np.r_[True, keys[1:] != keys[:-1]]
    return keys[first], values[first]


def _lookup(keys: np.ndarray, table_keys: np.ndarray, table_values: np.ndarray, default=np.inf) -> np.ndarray:
    if len(table_keys) == 0:
        return np.full(len(keys), default)
    i = np.clip(np.searchsorted(table_keys, keys), 0, len(table_keys) - 1)
    return np.where(table_keys[i] == keys, table_values[i], default)


class Insertion(NamedTuple):
    remove: np.ndarray  # ids of the scene points to remove
    points: np.ndarray  # [M, 3] new points (reference frame)
    sweeps: np.ndarray  # [M] their sweep
    intensity: np.ndarray  # [M] from the return model, NaN without one


def insert(  # pylint: disable=too-many-arguments,too-many-locals
    store: PointStore,
    meshes: list[Mesh],
    rng: np.random.Generator,
    range_noise: float = 0.02,
    dropout: float = 0.0,
    phases: np.ndarray | None = None,
    returns: tuple[ReturnModel, float] | None = None,
) -> Insertion:
    """
    The effect of inserting an object (the store is not modified).
    :param store:
    :param meshes: per sweep, the mesh at its pose at that sweep's time (reference frame)
    :param rng:
    :param range_noise: std of the range noise of new points (m)
    :param dropout: the probability that a ray hitting the mesh returns nothing (on top of the return model)
    :param phases: the firing column phase per sweep (deg); random by default
    :param returns: the return model and the object's reflectivity; without it every hit returns (but for dropout)
    """
    geometry = store.geometry
    n_sweeps = len(meshes)
    if phases is None:
        phases = rng.uniform(0, COLUMN_SPACING_DEG, n_sweeps)
    removed, new_points, new_sweeps, new_intensity = [], [], [], []
    half_beam = BEAM_SPACING_DEG / 2
    for k in range(n_sweeps):
        mesh, rotation, origin = meshes[k], geometry.rotations[k], geometry.origins[k]
        local = (mesh.vertices - origin) @ rotation  # the mesh in the sweep's sensor frame
        az_ref = np.degrees(np.arctan2(local[:, 1].mean(), local[:, 0].mean()))
        az_v, el_v, _ = _spherical(local)
        az_v = az_ref + (az_v - az_ref + 180) % 360 - 180
        az0, az1, el0, el1 = az_v.min(), az_v.max(), el_v.min(), el_v.max()

        # The rays of the beam grid inside the angular extent
        c0 = int(np.ceil((az0 - phases[k]) / COLUMN_SPACING_DEG))
        c1 = int(np.floor((az1 - phases[k]) / COLUMN_SPACING_DEG))
        beams = np.nonzero((BEAM_ELEVATIONS_DEG >= el0 - half_beam) & (BEAM_ELEVATIONS_DEG <= el1 + half_beam))[0]
        columns = np.arange(c0, c1 + 1)
        if not (len(beams) and len(columns)):
            continue
        directions = beam_directions(phases[k] + columns * COLUMN_SPACING_DEG, beams) @ rotation.T
        t_hit, face = intersect(origin, directions, mesh, faces=True)
        hit = np.isfinite(t_hit)
        ray_beam, ray_column = np.repeat(beams, len(columns))[hit], np.tile(columns, len(beams))[hit]
        directions, t_hit, face = directions[hit], t_hit[hit], face[hit]
        hit_keys = _key(ray_beam, ray_column - c0 + 1)

        # The scene points of this sweep in the cells of the rays (half a cell of margin)
        ids, az_p, el_p, range_p = store.window(
            k, az0 - COLUMN_SPACING_DEG, az1 + COLUMN_SPACING_DEG, el0 - BEAM_SPACING_DEG, el1 + BEAM_SPACING_DEG
        )
        beam_p = np.rint((el_p - BEAM_ELEVATIONS_DEG[0]) / BEAM_SPACING_DEG).astype(np.int64)
        in_beam = (beam_p >= 0) & (beam_p < len(BEAM_ELEVATIONS_DEG))
        in_beam &= np.abs(el_p - BEAM_ELEVATIONS_DEG[np.clip(beam_p, 0, 31)]) <= half_beam
        column_p = np.rint((az_p - phases[k]) / COLUMN_SPACING_DEG).astype(np.int64)
        keys_p = np.where(in_beam, _key(np.clip(beam_p, 0, 31), column_p - c0 + 1), -1)

        # One return per cell: the object hides the scene points behind it in its cells (also where its own return is
        #   dropped: the beam is blocked either way), a scene point in front hides the object in that cell
        table_keys, table_ranges = _min_by_key(hit_keys, t_hit)
        remove = in_beam & (_lookup(keys_p, table_keys, table_ranges) < range_p - CELL_MARGIN)
        kept = in_beam & ~remove
        scene_keys, scene_ranges = _min_by_key(keys_p[kept], range_p[kept])
        visible = _lookup(hit_keys, scene_keys, scene_ranges) >= t_hit - CELL_MARGIN
        if dropout > 0:
            visible &= rng.random(len(visible)) >= dropout
        intensity = np.full(len(visible), np.nan)
        if returns is not None:
            model, reflectivity = returns
            cos = np.abs((face_normals(mesh, face) * directions).sum(1))
            returned, intensity = model.respond(reflectivity, mesh.face_materials[face], cos, t_hit, rng)
            visible &= returned
        t_out = t_hit[visible] + rng.normal(0, range_noise, visible.sum())

        removed.append(ids[remove])
        new_points.append(origin + directions[visible] * t_out[:, None])
        new_sweeps.append(np.full(visible.sum(), k))
        new_intensity.append(intensity[visible])
    if not removed:
        return Insertion(np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0))
    return Insertion(
        np.concatenate(removed), np.concatenate(new_points), np.concatenate(new_sweeps), np.concatenate(new_intensity)
    )
