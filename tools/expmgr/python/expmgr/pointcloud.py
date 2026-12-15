"""
Compact point cloud frames for the web viewer.

Points: at most `max_points` (uniformly subsampled with a fixed seed), records of [x, y, z: int16 in cm, one uint8 per
channel (default: the intensity), a pad byte if the record would be odd], zlib compressed (served as HTTP
`Content-Encoding: deflate`, so the browser inflates natively). With one channel a record has 8 bytes: a frame of 60k
points is ~480 kB raw and typically 250-350 kB compressed. The frame's meta names the channels (`channels`, absent in
old frames: ["intensity"]). Boxes: the 8 corners (pytorch3d order) per box in cm (integers), the class index and for
detections the score.
"""

import zlib
from collections.abc import Sequence

import numpy as np

QUANT = 100.0  # cm
LIMIT = 32767 / QUANT  # +- 327 m


def _record(n_channels: int) -> np.dtype:
    """x, y, z, the channels (at least one byte) and a pad byte to an even record size (8 bytes for one channel)"""
    n_bytes = max(1, n_channels)
    fields = [("x", "<i2"), ("y", "<i2"), ("z", "<i2")] + [(f"c{k}", "u1") for k in range(n_bytes)]
    if n_bytes % 2:
        fields.append(("pad", "u1"))
    return np.dtype(fields)


def encode_points(xyz: np.ndarray, intensity: np.ndarray | None, max_points: int, seed: int = 0) -> tuple[bytes, int]:
    """
    :param xyz: [N, 3] in m
    :param intensity: [N] (nuScenes: 0..255), [N, C] for C channels (each stored as uint8, clipped to 0..255: scale
        a channel into that range first) or None
    :return: the compressed records and the number of points
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    keep = np.all(np.isfinite(xyz), axis=1) & np.all(np.abs(xyz) < LIMIT, axis=1)
    idx = np.nonzero(keep)[0]
    if len(idx) > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(idx, size=max_points, replace=False))
    values = None if intensity is None else np.asarray(intensity, dtype=np.float32).reshape(len(xyz), -1)
    records = np.zeros(len(idx), dtype=_record(0 if values is None else values.shape[1]))
    q = np.round(xyz[idx] * QUANT).astype(np.int16)
    records["x"], records["y"], records["z"] = q[:, 0], q[:, 1], q[:, 2]
    for k in range(0 if values is None else values.shape[1]):
        records[f"c{k}"] = np.clip(values[idx, k], 0, 255).astype(np.uint8)
    return zlib.compress(records.tobytes(), level=6), len(idx)


def decode_points(blob: bytes, n_channels: int = 1) -> np.ndarray:
    """Inverse of encode_points: [N, 3 + n_channels] float32 (x, y, z in m, the channels, e.g. the intensity)"""
    records = np.frombuffer(zlib.decompress(blob), dtype=_record(n_channels))
    columns = [records[a] / QUANT for a in "xyz"] + [records[f"c{k}"] for k in range(n_channels)]
    return np.stack(columns, 1).astype(np.float32)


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
