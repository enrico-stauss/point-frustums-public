"""
Compact point cloud frames for the web viewer.

Points: at most `max_points` (uniformly subsampled with a fixed seed), records of 8 bytes [x, y, z: int16 in cm,
intensity: uint8, flags: uint8 (bit 0: an inserted, synthetic point; otherwise 0)], zlib compressed (served as HTTP
`Content-Encoding: deflate`, so the browser inflates natively). A frame of 60k points is ~480 kB raw and typically
250-350 kB compressed. Boxes: the 8 corners (pytorch3d order) per
box in cm (integers), the class index and for detections the score.
"""

import zlib
from collections.abc import Sequence

import numpy as np

QUANT = 100.0  # cm
LIMIT = 32767 / QUANT  # +- 327 m


def encode_points(xyz: np.ndarray, intensity: np.ndarray | None, max_points: int, seed: int = 0,
                  flags: np.ndarray | None = None) -> tuple[bytes, int]:  # fmt: skip
    """
    :param xyz: [N, 3] in m
    :param intensity: [N] (nuScenes: 0..255) or None
    :param flags: [N] uint8 per point, stored in the last byte of the record (bit 0: an inserted, synthetic point,
        drawn in its own color by the viewer); flagged points are always kept when the frame is subsampled
    :return: the compressed records and the number of points
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    keep = np.all(np.isfinite(xyz), axis=1) & np.all(np.abs(xyz) < LIMIT, axis=1)
    idx = np.nonzero(keep)[0]
    if len(idx) > max_points:
        flagged = idx[np.asarray(flags)[idx] > 0] if flags is not None else idx[:0]
        rest = np.setdiff1d(idx, flagged)
        n_rest = max(max_points - len(flagged), 0)
        idx = np.sort(np.concatenate([flagged, np.random.default_rng(seed).choice(rest, size=n_rest, replace=False)]))
    records = np.zeros(len(idx), dtype=[("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("i", "u1"), ("pad", "u1")])
    q = np.round(xyz[idx] * QUANT).astype(np.int16)
    records["x"], records["y"], records["z"] = q[:, 0], q[:, 1], q[:, 2]
    if intensity is not None:
        records["i"] = np.clip(np.asarray(intensity, dtype=np.float32)[idx], 0, 255).astype(np.uint8)
    if flags is not None:
        records["pad"] = np.asarray(flags, dtype=np.uint8)[idx]
    return zlib.compress(records.tobytes(), level=6), len(idx)


def decode_points(blob: bytes) -> np.ndarray:
    """Inverse of encode_points: [N, 4] float32 (x, y, z in m, intensity)"""
    records = np.frombuffer(
        zlib.decompress(blob), dtype=[("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("i", "u1"), ("pad", "u1")]
    )
    return np.stack([records["x"] / QUANT, records["y"] / QUANT, records["z"] / QUANT, records["i"]], 1).astype(
        np.float32
    )


def encode_boxes(corners: np.ndarray, classes: Sequence[int], scores: Sequence[float] | None = None,
                 velocities: np.ndarray | None = None) -> list[dict]:  # fmt: skip
    """
    :param corners: [M, 8, 3] in m
    :param velocities: [M, 2+] in m/s (x, y in the frame of the corners), optional
    :return: [{"c": class, "s": score (detections), "k": 24 corner coordinates in cm, "v": [vx, vy] in cm/s (if the
        velocity is given and finite)}]
    """
    corners = np.round(np.asarray(corners, dtype=np.float64).reshape(-1, 24) * QUANT).astype(np.int64)
    if velocities is not None:
        velocities = np.asarray(velocities, dtype=np.float64).reshape(len(corners), -1)[:, :2]
    boxes = []
    for i, k in enumerate(corners):
        box = {"c": int(classes[i]), "k": k.tolist()}
        if scores is not None:
            box["s"] = round(float(scores[i]), 3)
        if velocities is not None and np.isfinite(velocities[i]).all():
            box["v"] = np.round(velocities[i] * QUANT).astype(np.int64).tolist()
        boxes.append(box)
    return boxes
