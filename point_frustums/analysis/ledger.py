"""
Object ledger of a checkpoint: run the model on a fixed set of frames and record every annotated object (with the
number of lidar points in its box and the score at which the model finds it) and every detection. Two ledgers of the
same frames make an object-level duel of two runs (web UI: Duel).

    python -m point_frustums.analysis.ledger --config experiment.yaml --ckpt CKPT --out LEDGER.db [--split val]
        [--frames 600] [--probes true|false]

Frames: evenly spaced over the split (indices 0, s, 2s, ... with s = len // frames), so ledgers of different runs with
the same split and frame count cover the same samples (the duel joins them on the sample token).

Matching as in nuScenes: per class, detections in descending score claim the nearest unclaimed object within 2 m
(centre distance in the ground plane). An object's `score` is the score of the detection that claimed it (0: missed);
it is found at an operating threshold t if score >= t. Detections that claim nothing are false positives.

Context probes (--probes true, the default): two more forward passes per frame
- ghost: all points inside the (slightly enlarged) annotated boxes removed. An object that is still "found" is
  detected from its context alone (surroundings, shadow / free space along the rays).
- solo: only the points inside the enlarged boxes kept. Measures whether the object's own points suffice.
- void: no points at all (a single point far outside both the xy grid and the polar FOV, so that the model runs). What
  the model "expects" at a location without any evidence: the learned prior. A context-only detection counts if it beats
  this baseline.
Their matched scores are `score_ghost`, `score_solo` and `score_void`. A probe that fails (e.g. a model that cannot run
without points) logs a warning and leaves its scores empty (NULL); the ledger continues, meta `probe_failures` counts
the frames per probe.

The ledger is a SQLite file:
- meta(key, value): JSON (schema, model, checkpoint, epoch, step, split, frames, classes, probes, dataset, evaluation,
  created). `classes` are the names of the class indices in `objects.cls` and `dets.cls` (comparisons go by name: two
  ledgers may order them differently). `dataset` = {id, stream, fingerprint} names the data the frames come from;
  `evaluation` = {rule, max_distance_m, classes, class_map, region} the rule the scores were matched by. Two ledgers are
  comparable if their dataset, split, frame count and evaluation agree (schema expmgr.ledger/2; ledgers without these
  keys are expmgr.ledger/1, matched by the same rule on nuScenes).
- frames(idx, sample, scene, n_points, points): points as in pointcloud.encode_points (subsampled for the viewer)
- objects(frame, k, cls, x, y, z, w, l, h, yaw, npts, score, dist, det, score_ghost, score_solo, score_void)
- dets(frame, k, cls, score, x, y, z, w, l, h, yaw, obj): obj = the claimed object's k, -1 for a false positive
- cameras(frame, views): JSON, the camera images on disk and their projections (cameras.camera_views)
"""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import tempfile
import time
import types

import numpy as np
import torch
import yaml

from expmgr import job
from expmgr.pointcloud import encode_points

from point_frustums.geometry.coordinate_system_conversion import cart_to_sph_torch
from point_frustums.logging.frames import dataset_id, denormalized_points
from point_frustums.utils import catalog

from .cameras import camera_views, coos_of
from .render import class_names

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS frames (idx INTEGER PRIMARY KEY, sample TEXT, scene TEXT, n_points INTEGER, points BLOB);
CREATE TABLE IF NOT EXISTS objects (frame INTEGER NOT NULL, k INTEGER NOT NULL, cls INTEGER NOT NULL,
    x REAL, y REAL, z REAL, w REAL, l REAL, h REAL, yaw REAL, npts INTEGER, score REAL, dist REAL, det INTEGER,
    score_ghost REAL, score_solo REAL, score_void REAL, PRIMARY KEY (frame, k));
CREATE TABLE IF NOT EXISTS cameras (frame INTEGER PRIMARY KEY, views TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS dets (frame INTEGER NOT NULL, k INTEGER NOT NULL, cls INTEGER NOT NULL, score REAL,
    x REAL, y REAL, z REAL, w REAL, l REAL, h REAL, yaw REAL, obj INTEGER, PRIMARY KEY (frame, k));
"""

MATCH_DISTANCE = 2.0
MARGIN = 0.25  # m, the enlargement of the boxes for the probes (points on the surface, small annotation errors)
MIN_SCORE = 0.05
MAX_DETS = 150
VOID_XYZ = (500.0, 500.0, 5000.0)  # outside PointPillars' xy grid and FrustumEncoder's polar FOV (~8 deg)


def yaw_of(orientation: np.ndarray) -> np.ndarray:
    """[N, 3, 3] rotation matrices -> yaw (rotation about z)"""
    return np.arctan2(orientation[:, 1, 0], orientation[:, 0, 0])


def in_boxes(xyz: np.ndarray, center: np.ndarray, wlh: np.ndarray, orientation: np.ndarray, margin: float = 0.0):
    """
    :return: [N, M] bool, point n inside box m. The box frame: x along the length l, y along the width w (as in
        point_frustums.geometry.utils.get_corners_3d)
    """
    if len(center) == 0:
        return np.zeros((len(xyz), 0), dtype=bool)
    local = np.einsum("nmk,mkj->nmj", xyz[:, None, :] - center[None], orientation)  # R^T (p - c) per box
    half = np.stack([wlh[:, 1], wlh[:, 0], wlh[:, 2]], axis=1) / 2 + margin
    return np.all(np.abs(local) <= half[None], axis=-1)


def dataset_identity(dm, split: str) -> dict:
    """
    The data the ledger's frames come from: its id (as the logged frames name it), the stream, and the fingerprint of
    the chunks read (the selection of the split, point_frustums.utils.catalog), or the sha1 of the split's index.json
    without catalog (the frames of two ledgers with the same fingerprint, split and frame count are the same samples)
    """
    ident = {"id": dataset_id(dm), "stream": None, "fingerprint": None}
    stream = getattr(dm, "streaming_data_root", None)
    if stream and os.path.isdir(stream):
        ident["stream"] = stream
        entries = catalog.read_selection(stream, split, (getattr(dm, "selection", None) or {}).get(split))
        if entries is not None:
            ident["fingerprint"] = catalog.fingerprint((name, e["sha256"]) for name, e in entries.items())
            return ident
        try:
            with open(os.path.join(stream, split, "index.json"), "rb") as fp:
                ident["fingerprint"] = "sha1:" + hashlib.sha1(fp.read()).hexdigest()
        except OSError:
            pass
    return ident


def evaluation_rule(classes: list[str]) -> dict:
    """
    How the scores were matched (see `match`): nuScenes centre distance over all classes of the model, each model class
    evaluated as itself, everywhere around the vehicle (region None). Another dataset's evaluation (e.g. KITTI: 3D IoU,
    only in the front camera's view) states its own rule.
    """
    return {
        "rule": "center_distance",
        "max_distance_m": MATCH_DISTANCE,
        "classes": list(classes),
        "class_map": {c: c for c in classes},
        "region": None,
    }


def match(det_cls, det_score, det_xy, obj_cls, obj_xy):
    """nuScenes-style greedy matching. :return: per object (score, dist, det index), per detection the object (-1)"""
    n_obj = len(obj_cls)
    score = np.zeros(n_obj)
    dist = np.full(n_obj, np.nan)
    det_of = np.full(n_obj, -1)
    obj_of = np.full(len(det_cls), -1)
    for i in np.argsort(-det_score, kind="stable"):
        same = np.nonzero((obj_cls == det_cls[i]) & (det_of < 0))[0]
        if not len(same):
            continue
        d = np.linalg.norm(obj_xy[same] - det_xy[i], axis=1)
        j = int(np.argmin(d))
        if d[j] < MATCH_DISTANCE:
            o = same[j]
            det_of[o], obj_of[i], score[o], dist[o] = i, o, det_score[i], d[j]
    return score, dist, det_of, obj_of


def run_probe(name: str, probe, failures: dict[str, int]):
    """The matched scores of a context probe, None if it fails: the ledger continues without them (a warning at the
    first failure of each probe, the number of failures per probe in `failures`)."""
    try:
        return probe()
    except Exception as e:  # pylint: disable=broad-exception-caught
        failures[name] = failures.get(name, 0) + 1
        if failures[name] == 1:
            message = str(e).strip().splitlines()[-1] if str(e).strip() else ""
            print(f"WARNING: context probe '{name}' failed ({type(e).__name__}: {message}); the ledger continues "
                  "without its scores", file=sys.stderr, flush=True)  # fmt: skip
        return None


def detect(model, batch, lidar=None):
    lidar = batch.get("lidar") if lidar is None else lidar
    output = model.model(lidar=lidar, camera=batch.get("camera"), radar=batch.get("radar"))
    ego = [sample["velocity"] for sample in batch["metadata"]]
    d = model.get_detections(output=output, ego_velocities=ego)[0]
    d = {k: v.detach().float().cpu().numpy() for k, v in d.items() if isinstance(v, torch.Tensor)}
    keep = np.argsort(-d["score"], kind="stable")
    keep = keep[d["score"][keep] >= MIN_SCORE][:MAX_DETS]
    return {k: v[keep] for k, v in d.items()}


def load(config_file: str, ckpt: str, threads: int):
    from pytorch_lightning.cli import LightningCLI  # pylint: disable=import-outside-toplevel

    torch.set_num_threads(threads)
    with open(config_file, encoding="utf-8") as fp:
        config = yaml.safe_load(fp)
    config = {k: v for k, v in config.items() if k in ("seed_everything", "trainer", "model", "data")}
    aug = config["data"]["init_args"].get("augmentations")
    if isinstance(aug, dict) and "val" in aug:
        aug["train"] = aug["val"]  # training frames without augmentation
    config["data"]["init_args"]["num_workers"] = 1
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fp:
        yaml.safe_dump(config, fp)
        path = fp.name
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        cli = LightningCLI(
            parser_kwargs={"parser_mode": "omegaconf"},
            run=False,
            args=["--config", path, "--trainer.logger=false", "--trainer.accelerator=cpu", "--trainer.callbacks=[]"],
        )
    finally:
        os.remove(path)
        sys.argv = argv
    model, dm = cli.model, cli.datamodule
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    if hasattr(model, "on_load_checkpoint"):
        model.on_load_checkpoint(checkpoint)
    model.eval()
    model._trainer = types.SimpleNamespace(  # pylint: disable=protected-access
        training=False, current_epoch=int(checkpoint.get("epoch", 0)), sanity_checking=False, loggers=[],
        global_step=int(checkpoint.get("global_step", 0)),
    )  # fmt: skip
    dm.prepare_data()
    dm.setup("fit")
    if getattr(model, "_annotations", None) is None and hasattr(dm, "dataset"):
        model._annotations = dm.dataset.annotations  # pylint: disable=protected-access
    return model, dm, checkpoint


def void_cloud(raw: torch.Tensor, metadata: dict) -> torch.Tensor:
    """One lidar point outside both PointPillars' xy grid and FrustumEncoder's polar FOV, with physically consistent
    spherical channels and the sample's Normalize transform applied."""
    n_channels = raw.shape[1]
    point = raw.new_zeros((1, n_channels))
    xyz = torch.tensor([VOID_XYZ], dtype=raw.dtype, device=raw.device)
    point[:, :3] = xyz
    if n_channels >= 8:
        point[:, 5:8] = cart_to_sph_torch(xyz).to(dtype=raw.dtype)
    normalization = metadata.get("augmentations", {}).get("Normalize", {}).get("lidar")
    if normalization is not None:
        channels = list(normalization["channels"])
        mean = torch.as_tensor(normalization["mean"], dtype=raw.dtype, device=raw.device)
        std = torch.as_tensor(normalization["std"], dtype=raw.dtype, device=raw.device)
        keep = [i for i, c in enumerate(channels) if c < n_channels]
        if keep:
            cols = [channels[i] for i in keep]
            point[:, cols] = (point[:, cols] - mean[keep]) / std[keep]
    return point


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--probes", default="true", choices=["true", "false"], help="the context probes")
    parser.add_argument("--max-points", type=int, default=25000, help="points per frame stored for the viewer")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("EXPMGR_THREADS", "4")))
    parser.add_argument("--experiment", default="")
    args = parser.parse_args(argv)
    args.probes = args.probes == "true"
    # The frame count is known before the model loads (minutes on the CPU)
    job.progress(0, args.frames, unit="frames")

    model, dm, checkpoint = load(args.config, args.ckpt, args.threads)
    loader = dm.val_dataloader() if args.split == "val" else dm.train_dataloader()
    dataset = loader.dataset
    step = max(1, len(dataset) // args.frames)
    indices = list(range(0, len(dataset), step))[: args.frames]

    tmp = args.out + ".partial"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)
    classes = class_names(model)
    meta = {
        "schema": "expmgr.ledger/2",
        "experiment": args.experiment,
        "model": type(model).__name__,
        "checkpoint": os.path.abspath(args.ckpt),
        "ckpt": os.path.basename(args.ckpt),
        "epoch": int(checkpoint.get("epoch", 0)),
        "step": int(checkpoint.get("global_step", 0)),
        "split": args.split,
        "frames": len(indices),
        "frame_stride": step,
        "classes": classes,
        "probes": args.probes,
        "dataset": dataset_identity(dm, args.split),
        "evaluation": evaluation_rule(classes),
        "margin": MARGIN,
        "created": time.time(),
    }
    repo = os.environ.get("EXPMGR_REPO", os.getcwd())
    probe_failures: dict[str, int] = {}
    job.progress(0, len(indices), unit="frames")
    t0 = time.time()
    with torch.no_grad():
        for n, index in enumerate(indices):
            batch = loader.collate_fn([dataset[index]])
            metadata = batch["metadata"][0]
            raw = batch["lidar"]["LIDAR_TOP"][0]
            points = denormalized_points(raw, metadata)
            t = {
                k: v.detach().float().cpu().numpy()
                for k, v in batch["targets"][0].items()
                if isinstance(v, torch.Tensor)
            }
            o_cls = t["class"].astype(int)
            o_xy = t["center"][:, :2]
            inside = in_boxes(points[:, :3].numpy(), t["center"], t["wlh"], t["orientation"])
            npts = inside.sum(axis=0)

            d = detect(model, batch)
            score, dist, det_of, obj_of = match(d["class"].astype(int), d["score"], d["center"][:, :2], o_cls, o_xy)
            probes = {}
            if args.probes and len(o_cls):
                near = in_boxes(points[:, :3].numpy(), t["center"], t["wlh"], t["orientation"], MARGIN).any(axis=1)
                near = torch.from_numpy(near)
                far = void_cloud(raw, metadata)
                for name, keep in (("ghost", ~near), ("solo", near), ("void", None)):
                    if keep is None:
                        lidar = {**batch["lidar"], "LIDAR_TOP": [far]}
                    elif keep.sum() < 1:
                        probes[name] = np.zeros(len(o_cls))
                        continue
                    else:
                        lidar = {**batch["lidar"], "LIDAR_TOP": [raw[keep]]}

                    def probe(lidar=lidar):
                        p = detect(model, batch, lidar)
                        return match(p["class"].astype(int), p["score"], p["center"][:, :2], o_cls, o_xy)[0]

                    scores = run_probe(name, probe, probe_failures)
                    if scores is not None:
                        probes[name] = scores

            blob, n_points = encode_points(points[:, :3].numpy(), points[:, 3].numpy() if points.shape[1] > 3 else None,
                                           args.max_points)  # fmt: skip
            db.execute(
                "INSERT INTO frames VALUES (?, ?, ?, ?, ?)",
                (index, metadata.get("sample_token"), metadata.get("scene_name"), n_points, blob),
            )
            try:
                views = camera_views(metadata.get("sample_token"), repo, coos_of(dm))
            except Exception:  # pylint: disable=broad-except
                views = []
            if views:
                db.execute("INSERT INTO cameras VALUES (?, ?)", (index, json.dumps(views)))
            o_yaw = yaw_of(t["orientation"]) if len(o_cls) else []
            db.executemany(
                "INSERT INTO objects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        index,
                        k,
                        int(o_cls[k]),
                        *map(float, t["center"][k]),
                        *map(float, t["wlh"][k]),
                        float(o_yaw[k]),
                        int(npts[k]),
                        float(score[k]),
                        None if math.isnan(dist[k]) else float(dist[k]),
                        int(det_of[k]),
                        float(probes["ghost"][k]) if "ghost" in probes else None,
                        float(probes["solo"][k]) if "solo" in probes else None,
                        float(probes["void"][k]) if "void" in probes else None,
                    )  # fmt: skip
                    for k in range(len(o_cls))
                ],
            )
            d_yaw = yaw_of(d["orientation"]) if len(d["score"]) else []
            db.executemany(
                "INSERT INTO dets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        index,
                        k,
                        int(d["class"][k]),
                        float(d["score"][k]),
                        *map(float, d["center"][k]),
                        *map(float, d["wlh"][k]),
                        float(d_yaw[k]),
                        int(obj_of[k]),
                    )  # fmt: skip
                    for k in range(len(d["score"]))
                ],
            )
            if n % 5 == 0:
                db.commit()
            job.progress(n + 1, len(indices), unit="frames")
            if n % 25 == 0:
                rate = (time.time() - t0) / (n + 1)
                print(f"{n + 1}/{len(indices)} frames, {rate:.2f} s/frame", flush=True)
    meta["seconds"] = round(time.time() - t0, 1)
    if probe_failures:
        meta["probe_failures"] = probe_failures
        counts = ", ".join(f"{name} {count}/{len(indices)} frames" for name, count in probe_failures.items())
        print(f"WARNING: context probes failed ({counts}); their scores are empty there", file=sys.stderr, flush=True)
    db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
    db.commit()
    db.close()
    os.replace(tmp, args.out)
    summary = {"ledger": args.out, "frames": len(indices), "seconds": meta["seconds"]}
    job.result(summary)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
