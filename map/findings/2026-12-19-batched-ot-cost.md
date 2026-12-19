---
type: finding
status: current
basis: measured
date: 2026-12-19
description: "Building the OT problems of a batch in one pass, with the focal loss summed per feature vector, is ~5x faster on CPU (B=8: 980 -> 180 ms) and gives the same pre-mapping, k and cost to 5e-7"
related: [../objects/model/target-assignment.md, 2026-12-18-sinkhorn-kernels-on-t4.md]
superseded_by:
---

# Building the assignment cost for the whole batch is ~5x faster on CPU

## Result

Problems at the size of `configs/models/point_frustums.yaml`: N = 35700 feature vectors (56x480 to 7x60), 10 classes, 5-75 random targets per sample. CPU, 4 threads, best of 5, while a training ran on the same machine.

| Batch (targets) | Per sample, dense focal loss (before) | Batched (after) |
|---|---|---|
| 2 (87) | 305-322 ms | 61-70 ms |
| 8 (242) | 866-983 ms | 178-195 ms |
| 16 (549) | 1984-2187 ms | 375-411 ms |

- **Same problems:** pre-mapping, dynamic k and supply are equal; the cost differs by at most 4.8e-7 (the order of the float sums). The rewritten receptive-field pre-mapping equals main's on 80 samples.
- **Where the time went before:** the classification cost broadcast the focal loss to [N, T, n_classes] (87 M elements at B=8). It is now the loss against all-zero labels plus a [N, n_classes] x [n_classes, T] product of the per-class difference (loss against 1 minus loss against 0), exact for one-hot labels.
- **Left after:** mostly elementwise passes over [N, T] (pre-mapping, cost assembly) and the IoU of the pre-mapped pairs.

## How it was measured

- Code: branch `ot-cost-batched`, against main's per-sample code copied into the script.
- Script and output: `training_logs/ot-cost-batched-bench/bench_cost.py`, `rf_eq.py`, `results-2026-12-19.txt`.

## Caveats

- CPU only, with a training running on the same machine; no CUDA or MPS timing. On a GPU the batch also replaces B x ~40 small launches with ~40, so the gain should be at least as large, but it is not measured.
- Random targets and predictions, not nuScenes samples.

## Implies

- Together with the batched Sinkhorn kernels ([T4 finding](2026-12-18-sinkhorn-kernels-on-t4.md)), no part of the OT assignment runs per sample except the decoding of the plans.
