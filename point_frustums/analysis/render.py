"""
Render point cloud frames from a checkpoint on demand (CPU by default, so that it does not compete with a training on
the GPU): load the experiment's config and checkpoint, run the model on the given samples of a split and write the
frames (points, targets, detections) into a metrics store.

    python -m expmgr.render --config experiment.yaml --ckpt CKPT --db metrics.db --indices 0,1000 [--split val]

`--indices` takes dataset indices, nuScenes sample tokens or `random` (separated by commas or spaces; empty: one random
sample). A token is looked up in the token list of the optimized
dataset (stored with its target counts, in index order) or of the nuScenes dataset; no sample is read for the lookup.
"""

import argparse
import json
import os
import random
import re
import sys
import tempfile
import types

import torch
import yaml
from pytorch_lightning.cli import LightningCLI

from . import job
from .cameras import camera_views, coos_of
from .pointcloud import encode_boxes, encode_points
from .store import MetricsStore


# --- point-frustums specific frame extraction (also used by the ledger; moves to point-frustums with these jobs) ------
def class_names(pl_module) -> list[str]:
    try:
        return [label.name for label in pl_module.annotations.classes.labels]
    except Exception:  # pylint: disable=broad-except
        return []


def denormalized_points(batch: dict, i: int) -> torch.Tensor:
    """The lidar points of sample i on the CPU, de-normalized (the sensor frame)"""
    points = batch["lidar"]["LIDAR_TOP"][i].detach().float().cpu().clone()
    normalization = batch["metadata"][i].get("augmentations", {}).get("Normalize", {}).get("lidar")
    if normalization is not None:
        channels = list(normalization["channels"])
        mean = torch.as_tensor(normalization["mean"]).to("cpu", points.dtype)
        std = torch.as_tensor(normalization["std"]).to("cpu", points.dtype)  # metadata tensors follow the batch device
        points[:, channels] = points[:, channels] * std + mean
    return points


def frame_from_batch(pl_module, batch: dict, i: int, detections: list | None, max_points: int,
                     max_detections: int = 300, min_score: float = 0.05) -> dict | None:  # fmt: skip
    """
    Extract a frame (sample i of a point-frustums batch): the de-normalized points (sensor frame), the targets and the
    detections (as boxes with corners). Returns the keyword arguments of MetricsStore.add_pointcloud without tag/step.
    """
    from point_frustums.geometry.utils import get_corners_3d  # pylint: disable=import-outside-toplevel

    lidar = batch.get("lidar")
    if not lidar or "LIDAR_TOP" not in lidar:
        return None
    points = denormalized_points(batch, i)
    metadata = batch["metadata"][i]
    blob, n_points = encode_points(points[:, :3].numpy(), points[:, 3].numpy() if points.shape[1] > 3 else None,
                                   max_points)  # fmt: skip

    boxes = {"gt": [], "det": []}
    targets = batch.get("targets")
    if targets is not None and targets[i] is not None and targets[i]["center"].numel():
        t = {k: v.detach().float().cpu() for k, v in targets[i].items() if isinstance(v, torch.Tensor)}
        boxes["gt"] = encode_boxes(get_corners_3d(t["center"], t["wlh"], t["orientation"]).numpy(),
                                   t["class"].long().tolist(), velocities=_velocities(t))  # fmt: skip
    d = top_detections(detections, i, max_detections, min_score)
    if d is not None and d["center"].numel():
        boxes["det"] = encode_boxes(
            get_corners_3d(d["center"], d["wlh"], d["orientation"]).numpy(),
            d["class"].long().tolist(),
            d["score"].tolist(),
            velocities=_velocities(d),
        )
    meta = {"classes": class_names(pl_module), "corner_order": "pytorch3d", "quant": 100,
            "n_points_raw": int(points.shape[0]), "sample_token": metadata.get("sample_token"),
            "scene": metadata.get("scene_name")}  # fmt: skip
    return {"sample": metadata.get("sample_token"), "n_points": n_points, "meta": meta, "points": blob,
            "boxes": boxes}  # fmt: skip


def _velocities(boxes: dict):
    velocity = boxes.get("velocity")
    return None if velocity is None else velocity.numpy()


def top_detections(detections: list | None, i: int, max_detections: int = 300, min_score: float = 0.05) -> dict | None:
    """The detections of sample i on the CPU, the max_detections highest scores of at least min_score"""
    if detections is None or detections[i] is None:
        return None
    d = {k: v.detach().float().cpu() for k, v in detections[i].items() if isinstance(v, torch.Tensor)}
    if not d.get("score", torch.empty(0)).numel():
        return d
    order = torch.argsort(d["score"], descending=True)
    order = order[d["score"][order] >= min_score][:max_detections]
    return {k: v[order] if v.shape[:1] == d["score"].shape else v for k, v in d.items()}


class Indices(list):
    """Dataset indices; `tokens` maps the indices that were given as sample tokens to their token"""

    tokens: dict[int, str]


def split_tokens(dm, dataset, split: str) -> list[str] | None:
    """The sample tokens of a split in the order of the dataset indices, or None if unknown"""
    root = getattr(dm, "streaming_data_root", None)
    if root is not None:
        from point_frustums.dataloaders.sampling import read_target_counts  # pylint: disable=import-outside-toplevel
        from point_frustums.utils import storage  # pylint: disable=import-outside-toplevel

        stored = read_target_counts(storage.join(root, split))
        return list(stored["sample_tokens"]) if stored and stored.get("sample_tokens") else None
    while dataset is not None:  # unwrap e.g. Subset / IndexedStreamingDataset
        tokens = getattr(dataset, "sample_tokens", None)
        if tokens is not None:
            return list(tokens)
        dataset = getattr(dataset, "dataset", None)
    return None


# `random` picks from OS entropy: the experiment's `seed_everything` reseeds the global generator, which would pick
# the same sample on every render
_RANDOM = random.SystemRandom()


def resolve_samples(samples: list[str], dm, dataset, split: str) -> Indices:
    out = Indices()
    out.tokens = {}
    tokens = None
    for sample in samples:
        if sample == "random":
            choices = [i for i in range(len(dataset)) if i not in out]
            out.append(_RANDOM.choice(choices))
            continue
        if sample.isdigit() and len(sample) != 32:  # a token is 32 hex digits
            out.append(int(sample))
            continue
        if tokens is None:
            tokens = split_tokens(dm, dataset, split)
            if tokens is None:
                raise RuntimeError(f"the {split} split has no sample token list: use dataset indices")
            lookup = {t: i for i, t in enumerate(tokens)}
        if sample not in lookup:
            other = "train" if split == "val" else "val"
            hint = ""
            try:
                if sample in (split_tokens(dm, None, other) or []):
                    hint = f" (it is in the {other} split)"
            except Exception:  # pylint: disable=broad-except
                pass
            raise RuntimeError(f"sample token {sample} is not in the {split} split{hint}")
        out.append(lookup[sample])
        out.tokens[lookup[sample]] = sample
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-points", type=int, default=60000)
    args = parser.parse_args(argv)
    samples = [i for i in re.split(r"[\s,;]+", args.indices) if i] or ["random"]

    # The experiment's config is a `fit` config: without a subcommand, the subcommand's own keys (ckpt_path,
    # weights_only, ...) are rejected; keep the sections of the LightningCLI itself
    with open(args.config, encoding="utf-8") as fp:
        config = yaml.safe_load(fp)
    config = {
        k: v
        for k, v in config.items()
        if k in ("seed_everything", "trainer", "model", "data", "optimizer", "lr_scheduler")
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fp:
        yaml.safe_dump(config, fp)
        config_path = fp.name
    sys.argv = sys.argv[:1]
    try:
        cli = LightningCLI(
            parser_kwargs={"parser_mode": "omegaconf"},
            run=False,
            args=["--config", config_path, "--trainer.logger=false"],
        )
    finally:
        os.remove(config_path)
    model, dm = cli.model, cli.datamodule
    if hasattr(dm, "dataset") and hasattr(model, "_annotations"):
        model._annotations = dm.dataset.annotations  # pylint: disable=protected-access
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(args.device)
    # The model's inference reads a few trainer attributes (e.g. the epoch a loss term starts at): a minimal stand-in
    model._trainer = types.SimpleNamespace(  # pylint: disable=protected-access
        training=False, current_epoch=int(checkpoint.get("epoch", 0)), sanity_checking=False, loggers=[],
        global_step=int(checkpoint.get("global_step", 0)),
    )  # fmt: skip
    dm.prepare_data()
    dm.setup("fit")
    # Only the dataset and the collate function are used: the DataLoader's workers are never started
    loader = dm.val_dataloader() if args.split == "val" else dm.train_dataloader()
    dataset = loader.dataset
    store = MetricsStore(args.db)
    step, epoch = int(checkpoint.get("global_step", 0)), checkpoint.get("epoch")
    source = f"checkpoint:{os.path.basename(args.ckpt)}"
    indices = resolve_samples(samples, dm, dataset, args.split)
    done = []
    job.progress(0, len(indices), unit="frames")
    with torch.no_grad():
        for n, index in enumerate(indices):
            batch = loader.collate_fn([dataset[index]])
            token = batch["metadata"][0].get("sample_token")
            if index in indices.tokens and token is not None and token != indices.tokens[index]:
                raise RuntimeError(f"sample {index} of the {args.split} split is {token}, not {indices.tokens[index]}")
            batch = model.transfer_batch_to_device(batch, torch.device(args.device), 0)
            output = model.model(lidar=batch.get("lidar"), camera=batch.get("camera"), radar=batch.get("radar"))
            ego = [sample["velocity"] for sample in batch["metadata"]]
            detections = model.get_detections(output=output, ego_velocities=ego)
            frame = frame_from_batch(model, batch, 0, detections, args.max_points)
            if frame is None:
                continue
            frame["meta"]["checkpoint"] = os.path.abspath(args.ckpt)
            frame["meta"]["cameras"] = camera_views(token, os.environ.get("EXPMGR_REPO", os.getcwd()), coos_of(dm))
            store.add_pointcloud(tag=f"{args.split}/{index}", step=step, epoch=epoch, source=source, **frame)
            done.append(index)
            job.progress(n + 1, len(indices), unit="frames")
    store.close()
    summary = {"rendered": done, "step": step, "source": source}
    job.result(summary)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
