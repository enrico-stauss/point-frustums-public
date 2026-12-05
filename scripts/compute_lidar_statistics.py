# !/usr/bin/env python3
"""
Compute the statistics for the lidar input normalization of a configuration over a whole split of the optimized
(litdata) dataset: the parameters of the `Normalize` augmentation and the `std` of the frustum encoder's decorators.

    python scripts/compute_lidar_statistics.py --config configs/point_frustums.yaml [--config OVERRIDES.yaml] \
        --out lidar_statistics.json [--split train] [--n-samples N]

Two streaming passes with constant memory (`RunningMoments`, the statistics are pooled over all points):
1. The raw point channels: all points and the points within the field of view of the frustum encoder (those that it
   encodes, the basis of the proposed `Normalize` parameters).
2. The decorated encoder inputs, with the proposed normalization (`--normalization computed`, the default) or with the
   one of the configuration (`--normalization configured`, to check the current inputs; skips the first pass for the
   normalization). A decorator output divided by its configured `std` should have unit variance; the proposed `std` is
   the configured one times the measured standard deviation.

No augmentations other than the normalization are applied: flips, rotations about z and the uniform subsampling do not
change the distribution of the normalized channels [z, intensity, timestamp, radial]. The samples are weighted equally,
not as drawn by the sampling strategy of the training.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator

import torch
from loguru import logger
from prettytable import PrettyTable
from pytorch_lightning.cli import LightningCLI

from point_frustums.augmentations.augmentations_other import NormalizationParameters, normalize
from point_frustums.dataloaders.nuscenes import NuScenesStreamingDataset
from point_frustums.models.backbones.frustum_encoder import FrustumEncoder
from point_frustums.utils import storage
from point_frustums.utils.statistics import RunningMoments

SENSOR = "LIDAR_TOP"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", required=True, help="LightningCLI config file(s), in order.")
    parser.add_argument("--out", required=True, help="The JSON file to write the statistics to.")
    parser.add_argument("--split", default="train", help="The split of the optimized dataset.")
    parser.add_argument("--n-samples", type=int, default=None, help="Use the first N samples only (for testing).")
    parser.add_argument("--normalization", choices=["computed", "configured"], default="computed")
    parser.add_argument("--num-workers", type=int, default=3)
    return parser.parse_args()


def lidar_of(item: dict) -> torch.Tensor:
    return item["lidar"][SENSOR]


def point_clouds(input_dir: str, n_samples: int | None, num_workers: int) -> Iterator[torch.Tensor]:
    dataset = NuScenesStreamingDataset(input_dir=input_dir)
    n_items = len(dataset) if n_samples is None else min(n_samples, len(dataset))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, range(n_items)), batch_size=None, num_workers=num_workers, collate_fn=lidar_of
    )
    start = time.time()
    for i, pc in enumerate(loader):
        if i % 500 == 0:
            logger.info(f"{i}/{n_items} samples after {time.time() - start:.0f} s")
        yield pc


def decorated_names(encoder: FrustumEncoder) -> list[str]:
    """The decorated channels: the kept input channels (in input order), then one channel per decorator function"""
    kept = [encoder.channels_in[i] for i in encoder.decorator_keep_channels]
    names = list(encoder.decorate.channels_out)
    assert len(names) == len(kept) + len(encoder.decorate.functions), "Inconsistent decorator configuration."
    return kept + names[len(kept) :]


def decorate(encoder: FrustumEncoder, pc: torch.Tensor) -> torch.Tensor:
    """The decorator part of FrustumEncoder.forward for a point cloud within the FOV"""
    i_frustum = encoder.get_frustum_index(pc)
    pc, i_frustum = encoder.sort_by_frustum_index(pc, i_frustum)
    i_unique, i_inv, _, counts_padded = encoder.get_frustum_stats(i_frustum)
    return encoder.apply_decorators(
        pc, counts_padded=counts_padded, i_frustum=i_frustum, i_unique=i_unique, i_inv=i_inv
    )


def stream(pcs: Iterator[torch.Tensor], fns: dict[str, Callable[[torch.Tensor], torch.Tensor]], n_channels: dict):
    moments = {key: RunningMoments(n_channels[key]) for key in fns}
    with torch.no_grad():
        for pc in pcs:
            for key, fn in fns.items():
                moments[key].update(fn(pc))
    return moments


def table(stats: dict[str, dict[str, float]], title: str) -> str:
    out = PrettyTable(field_names=["channel", "mean", "std", "min", "max"], float_format=".4", title=title)
    for name, s in stats.items():
        out.add_row([name, s["mean"], s["std"], s["min"], s["max"]])
    return out.get_string()


def main():
    args = parse_args()
    # LightningCLI parses sys.argv unless given args, and warns if both are present
    sys.argv = sys.argv[:1]
    cli = LightningCLI(
        parser_kwargs={"parser_mode": "omegaconf"},
        run=False,
        args=[arg for config in args.config for arg in ("--config", config)] + ["--trainer.logger=false"],
    )
    encoder: FrustumEncoder = cli.model.model.backbone.lidar.eval()
    configured = next(a for a in cli.datamodule.augmentations["val"] if type(a).__name__ == "Normalize")._lidar
    input_dir = storage.join(cli.datamodule.streaming_data_root, args.split)
    channels_in, channels_decorated = list(encoder.channels_in), decorated_names(encoder)
    n_channels = {"raw_all": len(channels_in), "raw_fov": len(channels_in), "decorated": len(channels_decorated)}

    def pcs():
        return point_clouds(input_dir, args.n_samples, args.num_workers)

    def decorate_normalized(normalization: NormalizationParameters):
        return lambda pc: decorate(
            encoder,
            normalize(
                encoder.filter_fov(pc), normalization.channels, normalization.tensor_mean, normalization.tensor_std
            ),
        )

    raw = {"raw_all": lambda pc: pc, "raw_fov": encoder.filter_fov}
    if args.normalization == "configured":
        logger.info(f"One pass over {input_dir}: raw and decorated (with the configured normalization) statistics.")
        moments = stream(pcs(), raw | {"decorated": decorate_normalized(configured)}, n_channels)
        normalization = configured
    else:
        logger.info(f"Pass 1/2 over {input_dir}: raw statistics.")
        moments = stream(pcs(), raw, n_channels)
        channels = configured.channels
        normalization = NormalizationParameters(
            channels=channels,
            mean=moments["raw_fov"].mean[channels].float().tolist(),
            std=moments["raw_fov"].std[channels].float().tolist(),
        )
        logger.info("Pass 2/2: decorated statistics with the computed normalization.")
        moments |= stream(pcs(), {"decorated": decorate_normalized(normalization)}, n_channels)

    decorated = moments["decorated"].as_dict(channels_decorated)
    n_kept = len(encoder.decorator_keep_channels)
    decorators = [
        {
            "id": fn.id,
            "channel": fn.channel,
            "output": name,
            "std": fn.std,
            "std_proposed": fn.std * decorated[name]["std"],
        }
        for fn, name in zip(encoder.decorate.functions, channels_decorated[n_kept:])
    ]
    result = {
        "config": args.config,
        "input_dir": input_dir,
        "n_points": moments["raw_all"].n,
        "n_points_fov": moments["raw_fov"].n,
        "raw_all": moments["raw_all"].as_dict(channels_in),
        "raw_fov": moments["raw_fov"].as_dict(channels_in),
        "decorated": decorated,
        "decorated_normalization": args.normalization,
        "normalization_configured": {"channels": configured.channels, "mean": configured.mean, "std": configured.std},
        "normalization_proposed": {
            "channels": configured.channels,
            "mean": moments["raw_fov"].mean[configured.channels].tolist(),
            "std": moments["raw_fov"].std[configured.channels].tolist(),
        },
        "decorators": decorators,
    }
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2)

    print(f"\n{input_dir}: {result['n_points']} points, {result['n_points_fov']} within the FOV of the encoder")
    print(table(result["raw_all"], "Raw, all points"))
    print(table(result["raw_fov"], "Raw, within the FOV"))
    print(table(decorated, f"Decorated ({args.normalization} normalization)"))
    proposed = result["normalization_proposed"]
    print(f"\nNormalize ({[channels_in[i] for i in proposed['channels']]}):")
    print(f"  mean: [{', '.join(f'{m:.4f}' for m in proposed['mean'])}]")
    print(f"  std: [{', '.join(f'{s:.4f}' for s in proposed['std'])}]")
    print("Decorators:")
    for d in decorators:
        print(
            f"  - {{ id: {d['id']}, channel: {d['channel']}, std: {d['std_proposed']:.3g} }}  # configured {d['std']}"
        )
    logger.info(f"Saved the statistics to {args.out}.")


if __name__ == "__main__":
    sys.exit(main())
