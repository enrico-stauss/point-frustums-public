"""
Render point cloud frames from a checkpoint on demand (CPU by default, so that it does not compete with a training on
the GPU): load the experiment's config and checkpoint, run the model on the given samples of a split and write the
frames (points, targets, detections) into a metrics store.

    python -m expmgr.render --config experiment.yaml --ckpt CKPT --db metrics.db --indices 0,1000 [--split val]
    python -m expmgr.render --config experiment.yaml --db metrics.db --indices random,random --mark-inserted

`--mark-inserted` renders training samples as the training sees them after InsertSyntheticObjects (and the flips and
rotations after it; SubsampleData is switched off so that the points keep their order): the inserted points are flagged
(the viewer draws them in magenta) and the inserted targets get a magenta box. A sample into which nothing was inserted
is drawn again (up to `--attempts` times). Without `--ckpt` the frames have no detections.
`--newest-sweep` keeps only the points of the newest sweep (one revolution, one viewpoint); it switches the flips and
rotations of the train augmentations off (the newest sweep is found from the azimuth, and the camera views line up).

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

import numpy as np
import torch
import yaml
from pytorch_lightning.cli import LightningCLI

from .cameras import camera_views, coos_of
from .lightning import frame_from_batch
from .store import MetricsStore

INSERTED_COLOR = "#ff3fd2"  # magenta: in neither the point ramp (blue, cyan, yellow, white) nor the box colors


def insertion_info(metadata: dict) -> dict | None:
    """The record InsertSyntheticObjects leaves in a sample's metadata, None if the augmentation did not run"""
    for value in (metadata.get("augmentations") or {}).values():
        if isinstance(value, dict) and "inserted_targets" in value:
            return value
    return None


def disable_augmentations(config: dict, suffixes: tuple[str, ...], key: str, value) -> int:
    """Set init_args[key] = value for the train augmentations whose class path ends with one of the suffixes"""
    n = 0
    augmentations = (config.get("data", {}).get("init_args", {}).get("augmentations") or {}).get("train") or []
    for augmentation in augmentations:
        if str(augmentation.get("class_path", "")).endswith(suffixes):
            augmentation.setdefault("init_args", {})[key] = value
            n += 1
    return n


def newest_sweep_mask(points: torch.Tensor, period: float = 0.05) -> torch.Tensor:
    """[N] bool: the points of the newest sweep, from their timestamp (channel 4: sweep age + rotation time)"""
    rotation_time = period * (torch.atan2(points[:, 1], points[:, 0]) + torch.pi) / (2 * torch.pi)
    return (points[:, 4] - rotation_time) < period / 2


def disable_subsampling(config: dict) -> int:
    """Set drop_ratio 0 for the SubsampleData of the train augmentations (it keeps the order then); returns the count"""
    n = 0
    augmentations = (config.get("data", {}).get("init_args", {}).get("augmentations") or {}).get("train") or []
    for augmentation in augmentations:
        if str(augmentation.get("class_path", "")).endswith("SubsampleData"):
            augmentation.setdefault("init_args", {})["drop_ratio"] = 0.0
            n += 1
    return n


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
    parser.add_argument("--ckpt", default=None, help="without: no detections (and no model weights)")
    parser.add_argument("--db", required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-points", type=int, default=60000)
    parser.add_argument("--mark-inserted", action="store_true", help="train samples with the inserted objects marked")
    parser.add_argument("--attempts", type=int, default=20, help="--mark-inserted: draws per sample until it has one")
    parser.add_argument("--newest-sweep", action="store_true", help="only the newest sweep (train: no flip/rotation)")
    args = parser.parse_args(argv)
    if args.mark_inserted:
        args.split = "train"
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
    if args.mark_inserted and not disable_subsampling(config):
        print("note: no SubsampleData in the train augmentations", file=sys.stderr)
    if args.newest_sweep:
        disable_augmentations(config, ("RandomFlipHorizontal", "RandomRotate"), "probability", 0.0)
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
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt else {}
    if args.ckpt:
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
    source = f"checkpoint:{os.path.basename(args.ckpt)}" if args.ckpt else "augmented sample (no checkpoint)"
    indices = resolve_samples(samples, dm, dataset, args.split)
    done = []
    with torch.no_grad():
        for index in indices:
            sample, info = dataset[index], None
            if args.mark_inserted:
                for _ in range(max(args.attempts, 1)):
                    info = insertion_info(sample.get("metadata") or {})
                    if info and info["inserted"]:
                        break
                    sample = dataset[index]
                if not info or not info["inserted"]:
                    print(f"sample {index}: nothing inserted in {args.attempts} draws, skipped", file=sys.stderr)
                    continue
            batch = loader.collate_fn([sample])
            token = batch["metadata"][0].get("sample_token")
            if index in indices.tokens and token is not None and token != indices.tokens[index]:
                raise RuntimeError(f"sample {index} of the {args.split} split is {token}, not {indices.tokens[index]}")
            batch = model.transfer_batch_to_device(batch, torch.device(args.device), 0)
            detections = None
            if args.ckpt:
                output = model.model(lidar=batch.get("lidar"), camera=batch.get("camera"), radar=batch.get("radar"))
                ego = [m["velocity"] for m in batch["metadata"]]
                detections = model.get_detections(output=output, ego_velocities=ego)
            flags = None
            if info is not None:
                # The inserted points are appended after the original ones, and the later augmentations keep the order
                n_points = batch["lidar"]["LIDAR_TOP"][0].shape[0]
                flags = np.zeros(n_points, np.uint8)
                flags[n_points - int(info["new_points"]) :] = 1
            if args.newest_sweep:
                from .lightning import denormalized_points  # pylint: disable=import-outside-toplevel

                keep = newest_sweep_mask(denormalized_points(batch, 0))
                batch["lidar"]["LIDAR_TOP"][0] = batch["lidar"]["LIDAR_TOP"][0][
                    keep.to(batch["lidar"]["LIDAR_TOP"][0].device)
                ]
                if flags is not None:
                    flags = flags[keep.numpy()]
            frame = frame_from_batch(model, batch, 0, detections, args.max_points, flags=flags)
            if frame is None:
                continue
            if info is not None:
                for j in info["inserted_targets"]:
                    frame["boxes"]["gt"][j]["col"] = INSERTED_COLOR
                frame["meta"]["inserted"] = {
                    "classes": info["inserted"],
                    "points": int(info["new_points"]),
                    "removed_points": int(info["removed_points"]),
                    "dropped_targets": int(info["dropped_targets"]),
                    "color": INSERTED_COLOR,
                }
            frame["meta"]["checkpoint"] = os.path.abspath(args.ckpt) if args.ckpt else None
            # Flipped and rotated points would not line up with the camera images
            rotated = args.split == "train" and not args.newest_sweep
            frame["meta"]["cameras"] = (
                None if rotated else camera_views(token, os.environ.get("EXPMGR_REPO", os.getcwd()), coos_of(dm))
            )
            if args.newest_sweep:
                frame["meta"]["newest_sweep_only"] = True
                if "inserted" in frame["meta"] and flags is not None:
                    frame["meta"]["inserted"]["points"] = int(flags.sum())
            tag = f"{args.split}-inserted/{index}" if args.mark_inserted else f"{args.split}/{index}"
            if args.newest_sweep:
                tag = tag.replace("/", "-1sweep/", 1)
            store.add_pointcloud(tag=tag, step=step, epoch=epoch, source=source, **frame)
            done.append(index)
    store.close()
    print(json.dumps({"rendered": done, "step": step, "source": source}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
