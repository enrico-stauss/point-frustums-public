"""
Render point cloud frames from a checkpoint on demand (CPU by default, so that it does not compete with a training on
the GPU): load the experiment's config and checkpoint, run the model on the given samples of a split and write the
frames (points, targets, detections) into a metrics store.

    python -m expmgr.render --config experiment.yaml --ckpt CKPT --db metrics.db --indices 0,1000 [--split val]
"""

import argparse
import json
import os
import sys
import tempfile
import types

import torch
import yaml
from pytorch_lightning.cli import LightningCLI

from .lightning import frame_from_batch
from .store import MetricsStore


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
    indices = [int(i) for i in args.indices.split(",") if i.strip()]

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
    done = []
    with torch.no_grad():
        for index in indices:
            batch = loader.collate_fn([dataset[index]])
            batch = model.transfer_batch_to_device(batch, torch.device(args.device), 0)
            output = model.model(lidar=batch.get("lidar"), camera=batch.get("camera"), radar=batch.get("radar"))
            ego = [sample["velocity"] for sample in batch["metadata"]]
            detections = model.get_detections(output=output, ego_velocities=ego)
            frame = frame_from_batch(model, batch, 0, detections, args.max_points)
            if frame is None:
                continue
            frame["meta"]["checkpoint"] = os.path.abspath(args.ckpt)
            store.add_pointcloud(tag=f"{args.split}/{index}", step=step, epoch=epoch, source=source, **frame)
            done.append(index)
    store.close()
    print(json.dumps({"rendered": done, "step": step, "source": source}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
