import json
import os
import socket
from datetime import timedelta
from math import pi

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from point_frustums.config_dataclasses.dataset import Annotations
from point_frustums.geometry.rotation_matrix import rz_from_yaw
from point_frustums.metrics.detection.nds import NUSCENES_CLASS_RANGES, NuScenesDetectionScore

WORLD_SIZE = 2
N_SAMPLES = 9
# Unequal shards and numbers of updates per rank (as a streaming loader may deliver): rank 0 updates 3 times, rank 1 twice
SHARDS = [[[0, 1], [2, 3], [4]], [[5, 6], [7, 8]]]


def annotations() -> Annotations:
    """The NDS reads only the class aliases (by index)"""
    aliases = list(NUSCENES_CLASS_RANGES)
    return Annotations("LIDAR_TOP", 0.0, aliases, {}, {}, {})


def samples(n: int = N_SAMPLES, seed: int = 0) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    """Detections (noisy targets plus false positives) and targets of n samples; one sample has no targets."""
    g = torch.Generator().manual_seed(seed)

    def boxes(m: int) -> dict[str, torch.Tensor]:
        return {
            "class": torch.randint(0, 10, (m,), generator=g),
            "center": torch.rand(m, 3, generator=g) * 60 - 30,
            "wlh": torch.rand(m, 3, generator=g) * 3 + 0.5,
            "orientation": rz_from_yaw(torch.rand(m, generator=g) * 2 * pi - pi),
            "velocity": torch.rand(m, 2, generator=g) * 4 - 2,
            "attribute": torch.randint(0, 8, (m,), generator=g),
        }

    out = []
    for i in range(n):
        targets = boxes(0 if i == 3 else int(torch.randint(3, 12, (1,), generator=g)))
        n_t = targets["class"].numel()
        matched = {k: v.clone() for k, v in targets.items()}
        matched["center"] = matched["center"] + torch.randn(n_t, 3, generator=g) * 0.8
        matched["wlh"] = matched["wlh"] * (1 + torch.rand(n_t, 3, generator=g) * 0.2)
        false_positives = boxes(int(torch.randint(0, 6, (1,), generator=g)))
        detections = {k: torch.cat((matched[k], false_positives[k])) for k in targets}
        detections["score"] = torch.rand(detections["class"].numel(), generator=g)
        out.append((detections, targets))
    return out


def scalars(nds: dict) -> dict[str, float]:
    values = {k: float(v) for k, v in nds.items() if k not in ("per_class_value", "per_threshold")}
    values.update({f"AP/{c}": float(v) for c, v in nds["per_class_value"]["AP"].items()})
    return values


def _worker(rank: int, port: int, out_dir: str):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD_SIZE, timeout=timedelta(seconds=60))
    try:
        data = samples()
        metric = NuScenesDetectionScore(annotations())
        for batch in SHARDS[rank]:
            metric.update([data[i][0] for i in batch], [data[i][1] for i in batch])
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w", encoding="utf-8") as f:
            json.dump(scalars(metric.compute()), f)
    finally:
        dist.destroy_process_group()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_nds_of_two_ranks_equals_single_process(tmp_path):
    """The NDS of a DDP validation gathers the states of all ranks: every rank computes the NDS of all samples. This is
    what keeps the checkpoint monitor Metric/NDS/val identical across ranks."""
    data = samples()
    metric = NuScenesDetectionScore(annotations())
    metric.update([d for d, _ in data], [t for _, t in data])
    expected = scalars(metric.compute())
    assert 0 < expected["NDS"] < 1

    mp.spawn(_worker, args=(free_port(), str(tmp_path)), nprocs=WORLD_SIZE)
    for rank in range(WORLD_SIZE):
        with open(tmp_path / f"rank{rank}.json", encoding="utf-8") as f:
            result = json.load(f)
        assert result.keys() == expected.keys()
        for key, value in expected.items():
            assert result[key] == pytest.approx(value, abs=1e-6), key
