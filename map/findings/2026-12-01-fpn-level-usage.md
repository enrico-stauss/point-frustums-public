---
type: finding
status: current
basis: measured
date: 2026-12-01
description: Positives per FPN level are fixed by the receptive-field pre-mapping (~86/12/2/0.3%), not learned; coarse heads idle
related: [2026-12-25-detections-per-level.md, ../decisions/2026-11-29-fpn-levels-l0-l3.md, ../objects/model/fpn-neck-head.md, ../uncertainties/2026-12-01-head-sharing-and-coarse-levels.md]
superseded_by:
---

# FPN level usage is set by the pre-mapping

## Result

- l0-l4 (before 2026-11-29), epoch 28: candidates 64/16/17/3/0%, positives 77/21/0.3/1/0%, detections 90/8/0/1/0%.
- cmp-max (l0-l3): positives 85/12/2.6/0.5% at step 0 and 86/11.7/2.1/0.2% at the end. ~75% of targets have l0 candidates only; where levels compete, l1 wins.
- With `share_weights: False`, 8 separate heads are 1.2M of 2.4M parameters; l2/l3 heads train on 2%/0.2% of positives. l3 heads have zero effect, but l3/l2 bottom-up blocks matter (context via the top-down path). No width is saturated (head inputs use 7-19 of 64 dims for 95% variance).

## How it was measured

`training_logs/fpn-eval/fpn_eval.py` (150 val batches), `training_logs/layer-usage/layer_usage.py` (`cmp-max-final.{json,log}`, 25 val batches, mAP noise ~0.02).

## Caveats

TensorBoard level counters are cumulative.

## Implies

Sharing the head or widening the upper RF bound (ub4) are the levers; see the uncertainty.
