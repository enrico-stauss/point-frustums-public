"""
How the lidar sees a surface: whether a ray that hits a mesh returns, and the intensity it reports.

Measured on nuScenes (the keyframe returns inside the train boxes against the hits of our meshes ray-cast at the same
pose): the intensity is range compensated (the bright tail is about the same near and far), but returns get lost
with range: at 50 m a car returns a fraction of its hits, a pedestrian about half. What survives at range is the
bright part of the reflectivity distribution, which is why far objects look brighter in the data.

The model: every object draws a reflectivity rho ~ logN(mu, sigma_object) (dark or bright paint, clothes); a hit
reports the intensity
    I = rho * MATERIAL_FACTOR[material] * cos(incidence)^incidence * eps,   eps ~ logN(0, sigma_point)
a retroreflector (number plate, lamp, the collar of a cone) reports I ~ U(retro, 2.5 retro) whatever the angle; a
beam passes through glass with probability GLASS_PASS (no return from it, the interior absorbs it). The hit returns if
I >= (range / r0)^gamma (the detection threshold rises with the range) and reports round(clip(I, 0, 255)).
A hit that does not return still blocks the beam.

fit() chooses the parameters per class so that, per range bin, the share of hits that return (upper quantiles over
the objects) and the intensity quantiles of the returns match the data; collect() gathers that data from the streamed
train split. The share in the data is also lowered by occlusion (which the insertion handles itself) and differs by
how well our mesh fills a real object's box, so the fit compares it up to a constant factor per class: the model
follows how the share changes with range, not its level.
"""

import itertools
from typing import NamedTuple

import numpy as np

from .meshes import DARK, GLASS, PAINT, RETRO, build
from .raycast import COLUMN_SPACING_DEG, beam_directions, face_normals, intersect

MATERIAL_FACTOR = np.zeros(4)
MATERIAL_FACTOR[[PAINT, DARK, GLASS]] = 1.0, 0.4, 0.2
GLASS_PASS = 0.5
RANGE_BINS = (2.0, 10.0, 20.0, 30.0, 40.0, 60.0)
RATIO_QUANTILES = (0.75, 0.9)
INTENSITY_QUANTILES = (0.25, 0.5, 0.75, 0.9, 0.97)
# The bounds of the fit: log mu, sigma_object, sigma_point, incidence, r0, gamma, retro and (fit only) the ratio scale
BOUNDS = (
    (np.log(0.5), np.log(255.0)), (0.05, 2.0), (0.05, 1.5), (0.05, 3.0), (3.0, 300.0), (0.5, 4.0), (20.0, 160.0),
    (0.3, 2.0),
)  # fmt: skip


class ReturnModel(NamedTuple):
    mu: float  # log reflectivity of an object: mean
    sigma_object: float  # and std over the objects
    sigma_point: float  # std of the log intensity over the hits of an object
    incidence: float  # exponent of the cosine of the incidence angle
    r0: float  # m: the range at which an intensity of 1 is just detected
    gamma: float  # exponent of the range in the detection threshold
    retro: float = 100.0  # the intensity of a retroreflector is uniform in [retro, 2.5 retro]

    def reflectivity(self, rng: np.random.Generator) -> float:
        return float(np.exp(self.mu + self.sigma_object * rng.standard_normal()))

    def respond(self, reflectivity: float, materials, cos, ranges, rng: np.random.Generator):
        """Per hit: whether it returns, and its intensity."""
        n = len(ranges)
        return respond(self, reflectivity, materials, cos, ranges, rng.standard_normal(n), rng.random((2, n)))


def respond(model: ReturnModel, reflectivity, materials, cos, ranges, z, u, rounded: bool = True):
    """The model with given standard normal (z [H]) and uniform (u [2, H]) draws per hit; reflectivity: scalar or per
    hit."""
    intensity = reflectivity * MATERIAL_FACTOR[materials] * np.clip(cos, 1e-3, 1.0) ** model.incidence
    intensity = intensity * np.exp(model.sigma_point * z)
    intensity = np.where(materials == RETRO, model.retro * (1.0 + 1.5 * u[0]), intensity)
    returned = intensity >= (np.asarray(ranges) / model.r0) ** model.gamma
    returned &= (materials != GLASS) | (u[1] >= GLASS_PASS)
    intensity = np.clip(intensity, 0, 255)
    return returned, np.rint(intensity) if rounded else intensity


class Observed(NamedTuple):
    """The calibration data of one class: per object its range, the keyframe points inside its box and the hits of
    our mesh ray-cast at its pose (with their incidence cosine, material and range)."""

    range: np.ndarray  # [O]
    n_points: np.ndarray  # [O]
    intensity: list  # O arrays
    hits: list  # O arrays [H, 3]: cos, material, range


def hits_at_pose(cls: str, wlh, rotation, center, rng: np.random.Generator) -> np.ndarray:
    """[H, 3] (cos, material, range) of the beam grid (sensor at the origin, random phase) on a mesh at a box pose."""
    mesh, _ = build(cls, wlh, rng)
    mesh = mesh.transformed(rotation, center)
    v = mesh.vertices
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    az_c = np.degrees(np.arctan2(center[1], center[0]))
    da = (az - az_c + 180) % 360 - 180
    columns = np.arange(az_c + da.min(), az_c + da.max(), COLUMN_SPACING_DEG) + rng.uniform(0, COLUMN_SPACING_DEG)
    directions = beam_directions(columns, np.arange(32))
    t, face = intersect(np.zeros(3), directions, mesh, faces=True)
    hit = np.isfinite(t)
    cos = np.abs((face_normals(mesh, face[hit]) * directions[hit]).sum(1))
    return np.stack([cos, mesh.face_materials[face[hit]], t[hit]], 1).astype(np.float32)


def collect(stream: str, class_names: list[str], n_samples: int, rng: np.random.Generator) -> dict[str, Observed]:
    """The calibration data per class from samples of the streamed train split (LIDAR_TOP frame)."""
    from litdata import StreamingDataset  # pylint: disable=import-outside-toplevel

    from .engine import rotation_time  # pylint: disable=import-outside-toplevel

    data = {c: ([], [], [], []) for c in class_names}
    ds = StreamingDataset(stream)
    for i in rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False):
        d = ds[int(i)]
        xyz = d["lidar"]["LIDAR_TOP"]["xyz"].double().numpy()
        channels = d["lidar"]["LIDAR_TOP"]["intensity_timestamp"].double().numpy()
        keyframe = channels[:, 1] - rotation_time(xyz, 0.05) < 0.025
        xyz, intensity = xyz[keyframe], channels[keyframe, 0]
        t = d["targets"]
        for c, center, wlh, rotation in zip(t["class"], t["center"], t["wlh"], t["orientation"]):
            center, wlh, rotation = center.double().numpy(), wlh.double().numpy(), rotation.double().numpy()
            distance = float(np.hypot(center[0], center[1]))
            if not RANGE_BINS[0] <= distance < RANGE_BINS[-1]:
                continue
            local = (xyz - center) @ rotation
            inside = (np.abs(local) <= wlh[[1, 0, 2]] / 2).all(1)
            hits = hits_at_pose(class_names[int(c)], wlh, rotation, center, rng)
            if len(hits) == 0:
                continue
            for store, value in zip(data[class_names[int(c)]], (distance, inside.sum(), intensity[inside], hits)):
                store.append(value)
    return {c: Observed(np.array(r), np.array(n), i, h) for c, (r, n, i, h) in data.items()}


def _bins(observed: Observed, min_objects: int, max_objects: int, rng: np.random.Generator):
    """Per range bin with enough objects: the targets (ratio and intensity quantiles) and the (subsampled) hits."""
    out = []
    for lo, hi in itertools.pairwise(RANGE_BINS):
        objects = np.nonzero((observed.range >= lo) & (observed.range < hi))[0]
        if len(objects) < min_objects:
            continue
        objects = rng.permutation(objects)[:max_objects]
        hits = [observed.hits[o] for o in objects]
        n_hits = np.array([len(h) for h in hits])
        # Dequantized: the model's intensities are compared before rounding, which keeps the loss smooth
        intensity = np.concatenate([observed.intensity[o] for o in objects]).astype(np.float64)
        intensity = np.clip(intensity + rng.uniform(-0.5, 0.5, len(intensity)), 0, 255)
        if len(intensity) < 50:
            continue
        hits = np.concatenate(hits)
        out.append(
            {
                "bin": (lo, hi),
                "ratio": np.quantile(observed.n_points[objects] / n_hits, RATIO_QUANTILES),
                "intensity": np.quantile(intensity, INTENSITY_QUANTILES),
                "object": np.repeat(np.arange(len(objects)), n_hits),
                "n_hits": n_hits,
                "cos": hits[:, 0].astype(np.float64),
                "material": hits[:, 1].astype(np.int64),
                "range": hits[:, 2].astype(np.float64),
                "z_object": rng.standard_normal(len(objects)),
                "z": rng.standard_normal(len(hits)),
                "u": rng.random((2, len(hits))),
            }
        )
    return out


def _simulate(model: ReturnModel, b: dict):
    rho = np.exp(model.mu + model.sigma_object * b["z_object"])[b["object"]]
    returned, intensity = respond(model, rho, b["material"], b["cos"], b["range"], b["z"], b["u"], rounded=False)
    ratio = np.bincount(b["object"], returned, minlength=len(b["n_hits"])) / b["n_hits"]
    return ratio, intensity[returned]


def _loss(model: ReturnModel, scale: float, bins: list[dict]) -> float:
    loss = 0.0
    for b in bins:
        ratio, intensity = _simulate(model, b)
        ratio = scale * np.quantile(ratio, RATIO_QUANTILES)
        loss += np.sum((np.log(ratio + 0.02) - np.log(b["ratio"] + 0.02)) ** 2)
        if len(intensity) < 20:
            loss += 4.0
            continue
        loss += np.sum((np.log1p(np.quantile(intensity, INTENSITY_QUANTILES)) - np.log1p(b["intensity"])) ** 2)
    return float(loss)


def _model(x: np.ndarray) -> tuple[ReturnModel, float]:
    """The model and the ratio scale from the parameters of the fit (clipped to the bounds)."""
    x = np.clip(x, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
    return ReturnModel(*(float(v) for v in x[:7])), float(x[7])


def fit(
    observed: Observed, rng: np.random.Generator, min_objects: int = 15, max_objects: int = 400
) -> tuple[ReturnModel, dict] | None:
    """The parameters for a class and a report per range bin (data vs model), None without enough data."""
    from scipy.optimize import differential_evolution, minimize  # pylint: disable=import-outside-toplevel

    bins = _bins(observed, min_objects, max_objects, rng)
    if len(bins) < 2:
        return None

    def loss(x):
        return _loss(*_model(x), bins)

    # The global search (the loss has local minima), then a local polish
    seed = int(rng.integers(1 << 31))
    result = differential_evolution(loss, BOUNDS, seed=seed, popsize=10, maxiter=60, tol=1e-4, polish=False)
    result = minimize(loss, result.x, method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-3, "fatol": 1e-5})
    model, scale = _model(result.x)
    report = {"loss": float(result.fun), "ratio_scale": scale, "bins": []}
    for b in bins:
        ratio, intensity = _simulate(model, b)
        report["bins"].append(
            {
                "range": list(b["bin"]),
                "objects": len(b["n_hits"]),
                "ratio_data": np.round(b["ratio"], 3).tolist(),
                "ratio_model": np.round(scale * np.quantile(ratio, RATIO_QUANTILES), 3).tolist(),
                "intensity_data": np.round(b["intensity"], 1).tolist(),
                "intensity_model": np.round(np.quantile(intensity, INTENSITY_QUANTILES), 1).tolist()
                if len(intensity)
                else None,
            }
        )
    return model, report
