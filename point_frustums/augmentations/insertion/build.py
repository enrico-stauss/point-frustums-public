"""
Build the files the synthetic object insertion reads, once per dataset version:

    <output>/sweeps-<version>.npz   per sample token: the reference lidar pose (sensor -> global, sensor -> ego) and,
                                    per sweep, the sensor pose in the reference sensor frame and the age of the sweep
    <output>/stats-<version>.json   train split statistics per class: box sizes, attribute/state mix, moving speeds,
                                    lidar intensity histogram (with --stream)
    <output>/maps/<location>/       map rasters (see maps.py)

python -m point_frustums.augmentations.insertion.build --data-root data/nuscenes --version v1.0-trainval \
    --output data/insertion [--stream litdata/nuscenes-trainval-lidar/train] [--skip-maps]

The classes, their nuScenes categories and their kind (vehicle, cycle, ...) come from the dataset config
(--dataset-config: its init_args.dataset.annotations).
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import yaml
from loguru import logger

from point_frustums.config_dataclasses.dataset import Annotations

from .maps import LOCATIONS, build_location

MOVING_SPEED = 0.5  # m/s: a cycle with a rider above it is moving, else stopped
MAX_SAMPLES = 4000  # per class and kind of statistic


def load_annotations(path: str | Path) -> Annotations:
    """The annotation config (classes, categories, attributes) of a dataset config file."""
    config = yaml.safe_load(Path(path).read_text())
    return Annotations(**config["init_args"]["dataset"]["annotations"])


def _matrix(translation, rotation) -> np.ndarray:
    from pyquaternion import Quaternion  # pylint: disable=import-outside-toplevel

    m = np.eye(4)
    m[:3, :3] = Quaternion(rotation).rotation_matrix
    m[:3, 3] = translation
    return m


def sensor_to_global(db, sample_data: dict) -> np.ndarray:
    ego = db.get("ego_pose", sample_data["ego_pose_token"])
    sensor = db.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    return _matrix(ego["translation"], ego["rotation"]) @ _matrix(sensor["translation"], sensor["rotation"])


def build_sweeps(db, n_sweeps: int = 10, sensor: str = "LIDAR_TOP") -> dict[str, np.ndarray]:
    """
    For every sample: the reference sensor pose and the poses and ages of the sweeps the loader merges (the same
    chain as NuScenes.load_sweeps: the reference sweep, then its predecessors while there are any).
    """
    tokens, ref_poses, to_ego, poses, ages, counts = [], [], [], [], [], []
    for sample in db.sample:
        sd = db.get("sample_data", sample["data"][sensor])
        ref = sensor_to_global(db, sd)
        calibration = db.get("calibrated_sensor", sd["calibrated_sensor_token"])
        to_ego.append(_matrix(calibration["translation"], calibration["rotation"]))
        ref_inv = np.linalg.inv(ref)
        t_ref = sd["timestamp"]
        p = np.tile(np.eye(4)[:3], (n_sweeps, 1, 1))
        a = np.zeros(n_sweeps)
        k = 0
        while True:
            p[k] = (ref_inv @ sensor_to_global(db, sd))[:3]
            a[k] = (t_ref - sd["timestamp"]) * 1e-6
            k += 1
            if k == n_sweeps or sd["prev"] == "":
                break
            sd = db.get("sample_data", sd["prev"])
        tokens.append(sample["token"])
        ref_poses.append(ref)
        poses.append(p)
        ages.append(a)
        counts.append(k)
    return {
        "tokens": np.array(tokens),
        "sensor_to_global": np.stack(ref_poses).astype(np.float64),
        "sensor_to_ego": np.stack(to_ego).astype(np.float64),
        "sweep_poses": np.stack(poses).astype(np.float32),
        "ages": np.stack(ages).astype(np.float32),
        "n_sweeps": np.array(counts, np.int16),
    }


def build_stats(db, scenes: set[str], annotations: Annotations, rng: np.random.Generator) -> dict:
    """Box sizes, the state mix and the moving speeds per class in the given scenes."""
    per_class: dict[str, dict] = {
        c: {"wlh": [], "attribute": [], "states": {}, "speeds": []} for c in annotations.class_aliases
    }
    scene_tokens = {s["token"] for s in db.scene if s["name"] in scenes}
    sample_tokens = {s["token"] for s in db.sample if s["scene_token"] in scene_tokens}
    annotations = [a for a in db.sample_annotation if a["sample_token"] in sample_tokens]
    rng.shuffle(annotations)
    for ann in annotations:
        label = annotations.retrieve_class(ann["category_name"])
        if label is None:
            continue
        cls = label.name
        category = annotations.alias_to_category[cls]
        stats = per_class[cls]
        attribute = (
            db.get("attribute", ann["attribute_tokens"][0])["name"].split(".")[-1]
            if ann["attribute_tokens"]
            else "void"
        )
        moving_candidate = attribute in ("moving", "with_rider")
        speed = None
        if moving_candidate and len(stats["speeds"]) < MAX_SAMPLES:
            v = db.box_velocity(ann["token"])
            if np.isfinite(v[:2]).all():
                speed = float(np.linalg.norm(v[:2]))
        if category == "cycle":
            if attribute == "with_rider":
                if speed is None:
                    state = None  # unknown speed: count it as neither
                else:
                    state = "moving" if speed > MOVING_SPEED else "stopped"
            else:
                state = "parked"
        elif category == "vehicle":
            state = attribute if attribute in ("moving", "stopped", "parked") else None
        elif category == "pedestrian":
            state = attribute if attribute in ("moving", "standing", "sitting_lying_down") else None
        else:
            state = "static"
        if state is not None:
            stats["states"][state] = stats["states"].get(state, 0) + 1
        if speed is not None and state == "moving":
            stats["speeds"].append(round(speed, 3))
        if len(stats["wlh"]) < MAX_SAMPLES:
            stats["wlh"].append([round(x, 3) for x in ann["size"]])
            stats["attribute"].append(attribute)
    return per_class


def intensity_histograms(
    stream: str, class_names: list[str], n_samples: int, rng: np.random.Generator
) -> dict[str, list[int]]:
    """The lidar intensity (0-255) of the points inside the boxes of each class, from samples of the streamed data."""
    import torch  # pylint: disable=import-outside-toplevel
    from litdata import StreamingDataset  # pylint: disable=import-outside-toplevel

    hist = np.zeros((len(class_names), 256), np.int64)
    ds = StreamingDataset(stream)
    for i in rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False):
        d = ds[int(i)]
        xyz = d["lidar"]["LIDAR_TOP"]["xyz"].double().numpy()
        intensity = d["lidar"]["LIDAR_TOP"]["intensity_timestamp"][:, 0].float().numpy().astype(np.int64).clip(0, 255)
        t = d["targets"]
        for c, center, wlh, rot in zip(t["class"], t["center"], t["wlh"], t["orientation"]):
            half = wlh.double().numpy()[[1, 0, 2]] / 2
            local = (xyz - center.double().numpy()) @ rot.double().numpy()
            inside = (np.abs(local) <= half).all(1)
            hist[int(c)] += np.bincount(intensity[inside], minlength=256)
    del torch
    return {c: hist[i].tolist() for i, c in enumerate(class_names)}


def fit_returns(
    stats: dict,
    annotations: Annotations,
    stream: str,
    n_samples: int,
    rng: np.random.Generator,
    cache: Path | None = None,
):
    """Fit the lidar return model per class (returns.py) into the stats; a class without enough objects gets the model
    of the car (a vehicle) or of the pedestrian (any other class)."""
    from .returns import collect, fit  # pylint: disable=import-outside-toplevel

    if cache is not None and cache.exists():
        with open(cache, "rb") as fp:
            observed = pickle.load(fp)
        logger.info(f"The return model data from {cache} (delete it to collect it again)")
    elif not stream:
        raise ValueError("the return model needs the streamed train split (--stream)")
    else:
        observed = collect(stream, list(annotations.class_aliases), n_samples, rng)
        if cache is not None:
            with open(cache, "wb") as fp:
                pickle.dump(observed, fp)
    for cls, obs in observed.items():
        result = fit(obs, rng)
        if result is None:
            logger.info(f"{cls}: {len(obs.range)} objects, too few to fit the return model")
            continue
        model, report = result
        stats["classes"][cls]["returns"] = model._asdict()
        stats["classes"][cls]["returns_report"] = report
        logger.info(f"{cls}: return model {model} ({len(obs.range)} objects, loss {report['loss']:.3f})")
        for b in report["bins"]:
            logger.info(f"    {b}")
    for cls, s in stats["classes"].items():
        if "returns" not in s:
            fallback = "car" if annotations.alias_to_category.get(cls) == "vehicle" else "pedestrian"
            s["returns"] = stats["classes"].get(fallback, {}).get("returns")
            s["returns_fallback"] = fallback


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument(
        "--dataset-config", default="configs/datasets/nuscenes.yaml", help="For the classes and their categories"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--stream", help="The streamed train split, for the intensity histograms")
    parser.add_argument("--intensity-samples", type=int, default=400)
    parser.add_argument("--return-samples", type=int, default=1000, help="Samples to fit the lidar return model on")
    parser.add_argument(
        "--only-returns", action="store_true", help="Only (re)fit the return model into the existing stats file"
    )
    parser.add_argument("--n-sweeps", type=int, default=10)
    parser.add_argument("--skip-maps", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    stats_path = output / f"stats-{args.version}.json"
    annotations = load_annotations(args.dataset_config)

    if args.only_returns:
        stats = json.loads(stats_path.read_text())
        fit_returns(
            stats, annotations, args.stream, args.return_samples, rng, output / f"returns-data-{args.version}.pkl"
        )
        stats_path.write_text(json.dumps(stats))
        return

    if not args.skip_maps:
        for location in LOCATIONS:
            path = Path(args.data_root) / "maps" / "expansion" / f"{location}.json"
            meta = build_location(path, output / "maps" / location)
            logger.info(f"Map {location}: {meta}")

    from nuscenes import NuScenes  # pylint: disable=import-outside-toplevel
    from nuscenes.utils.splits import create_splits_scenes  # pylint: disable=import-outside-toplevel

    db = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    sweeps = build_sweeps(db, n_sweeps=args.n_sweeps)
    np.savez(output / f"sweeps-{args.version}.npz", **sweeps)
    logger.info(f"Sweeps of {len(sweeps['tokens'])} samples")

    split = "mini_train" if args.version == "v1.0-mini" else "train"
    stats = {"classes": build_stats(db, set(create_splits_scenes()[split]), annotations, rng), "split": split}
    if args.stream:
        hists = intensity_histograms(args.stream, list(annotations.class_aliases), args.intensity_samples, rng)
        for cls, hist in hists.items():
            stats["classes"][cls]["intensity"] = hist
        fit_returns(
            stats, annotations, args.stream, args.return_samples, rng, output / f"returns-data-{args.version}.pkl"
        )
    stats_path.write_text(json.dumps(stats))
    for cls, s in stats["classes"].items():
        speeds = np.array(s["speeds"]) if s["speeds"] else np.zeros(1)
        logger.info(
            f"{cls}: states {s['states']}, moving speed median {np.median(speeds):.2f} m/s (n={len(s['speeds'])})"
        )


if __name__ == "__main__":
    main()
