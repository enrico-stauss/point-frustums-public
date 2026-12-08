"""
Ray casting against triangle meshes (Möller–Trumbore, vectorized over rays x triangles, two-sided) and the beam grid
of the nuScenes lidar (Velodyne HDL-32E): 32 beams at fixed elevations, ~1085 firing columns per revolution.
"""

import numpy as np

from .meshes import Mesh

# Measured on the raw LIDAR_TOP files: the median elevation of each ring (deg), 1.333 deg apart
BEAM_ELEVATIONS_DEG = np.linspace(-30.67, 10.67, 32)
BEAM_SPACING_DEG = (BEAM_ELEVATIONS_DEG[-1] - BEAM_ELEVATIONS_DEG[0]) / 31
COLUMNS_PER_SWEEP = 1085
COLUMN_SPACING_DEG = 360.0 / COLUMNS_PER_SWEEP

_EPS = 1e-9


def _cross(a, b):
    return np.stack(
        [a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
         a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1,
    )  # fmt: skip


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _slab(origins, directions, lo, hi, t_max) -> np.ndarray:
    """Which rays hit the axis-aligned box [lo, hi] for t in (0, t_max)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / directions
        t0, t1 = (lo - origins) * inv, (hi - origins) * inv
    near = np.nanmax(np.minimum(t0, t1), axis=1)
    far = np.nanmin(np.maximum(t0, t1), axis=1)
    return (near <= far) & (far > 0) & (near < t_max)


def _moller_trumbore(origins, directions, triangles, t_max, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """The nearest hit t of each ray and the index of the triangle hit (-1 for a miss)."""
    v0, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    out = np.full(len(directions), np.inf)
    face = np.full(len(directions), -1, np.int64)
    step = max(1, chunk // max(1, len(triangles)))
    for s in range(0, len(directions), step):
        o, d = origins[s : s + step, None], directions[s : s + step, None]
        p = _cross(d, e2)  # [r, F, 3]
        det = _dot(e1, p)
        valid = np.abs(det) > _EPS
        inv = 1.0 / np.where(valid, det, 1.0)
        tvec = o - v0
        u = _dot(tvec, p) * inv
        q = _cross(tvec, e1)
        v = _dot(d, q) * inv
        t = _dot(e2, q) * inv
        hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < t_max[s : s + step, None])
        t = np.where(hit, t, np.inf)
        nearest = t.argmin(axis=1) if t.shape[1] else np.zeros(len(t), np.int64)
        t_min = t[np.arange(len(t)), nearest] if t.shape[1] else np.full(len(t), np.inf)
        out[s : s + step] = t_min
        face[s : s + step] = np.where(np.isfinite(t_min), nearest, -1)
    return out, face


def intersect(
    origins: np.ndarray, directions: np.ndarray, mesh: Mesh, t_max=np.inf, chunk: int = 1 << 18, faces: bool = False
):
    """
    The ray parameter t of the first intersection of each ray o + t * d (t > 0) with the mesh, inf if it misses or
    the hit is beyond t_max. Each part of the mesh is only tested with the rays that hit its bounding box.
    :param origins: [R, 3] or [3]
    :param directions: [R, 3] (not necessarily normalized: t is in units of the direction)
    :param mesh:
    :param t_max: scalar or [R]
    :param chunk: The maximum number of ray-triangle pairs evaluated at once
    :param faces: Also return the index of the face hit by each ray (-1 for a miss)
    :return: [R] or ([R], [R])
    """
    directions = np.asarray(directions, np.float64)
    n_rays = len(directions)
    origins = np.broadcast_to(np.asarray(origins, np.float64), (n_rays, 3))
    t_max = np.broadcast_to(np.asarray(t_max, np.float64), (n_rays,))
    out = np.full(n_rays, np.inf)
    face = np.full(n_rays, -1, np.int64)
    if n_rays == 0:
        return (out, face) if faces else out
    triangles = mesh.triangles
    for f0, f1, v0, v1 in mesh.part_ranges:
        part = mesh.vertices[v0:v1]
        rays = np.nonzero(_slab(origins, directions, part.min(0) - 1e-6, part.max(0) + 1e-6, t_max))[0]
        if len(rays) == 0:
            continue
        t, f = _moller_trumbore(origins[rays], directions[rays], triangles[f0:f1], t_max[rays], chunk)
        closer = t < out[rays]
        out[rays[closer]] = t[closer]
        face[rays[closer]] = f[closer] + f0
    return (out, face) if faces else out


def face_normals(mesh: Mesh, faces: np.ndarray) -> np.ndarray:
    """[N, 3] unit normals of the given faces."""
    tri = mesh.vertices[mesh.faces[faces]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def beam_directions(azimuth_deg: np.ndarray, beams: np.ndarray) -> np.ndarray:
    """Unit directions [len(beams) * len(azimuth), 3] in the sensor frame, beam-major."""
    el = np.radians(BEAM_ELEVATIONS_DEG[beams])[:, None]
    az = np.radians(azimuth_deg)[None, :]
    d = np.stack(np.broadcast_arrays(np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) + 0 * az), -1)
    return d.reshape(-1, 3)
