---
type: finding
status: current
basis: measured
date: 2026-12-25
description: "gallium: Point Frustums finds 53/31/12/3 % of its objects on l0-l3, split by range; the l3 head is worth 4 % of the mAP but the l3 features 44 % (context). PointPillars takes 32/49/16/3 % of the class score from strides 1/2/4/8, split by class; its stride-8 stage (47 % of the parameters) is worth 3 %"
related: [2026-12-01-fpn-level-usage.md, 2026-12-24-gallium-radial-depth.md, ../objects/model/fpn-neck-head.md]
superseded_by:
---

# Which level the detections come from

## Result

True positives at 20 false positives per frame. Point Frustums (PF): the level whose head predicted the box. PointPillars (PP) has one linear head on the four concatenated stages: the share of each stage in the class logit, above the stage's mean over the frame.

| True positives [%] | PP stride 1/2/4/8 | PF l0/l1/l2/l3 (multi-query) |
|---|---|---|
| all | 32/49/16/3 | 53/31/12/3 |
| 0-20 m | 39/42/16/4 | 25/43/25/7 |
| 20-40 m | 29/53/15/3 | 71/26/2/0 |
| 40-90 m | 20/61/17/3 | 93/7/1/0 |
| pedestrian | 74/13/10/3 | 71/25/4/0 |
| car | 6/79/12/3 | 43/36/16/5 |
| truck | 3/77/18/2 | 13/33/38/17 |

| mAP without a level, no retraining [%] | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| PP, stage hidden from the head | -47 | -57 | -33 | -3 |
| PF multi-query, detections of the level off | -46 | -29 | -15 | -4 |
| PF multi-query, lateral features hidden | -43 | -46 | -30 | -44 |

- **PF splits by range, PP by class.** The size of an object in frustum cells shrinks with the distance; in the bird's-eye view it is fixed.
- **PP's shift from stride 1 to 2 with the range is the class mix, not the range.** Within a class the shares stay the
  same (car, stride 2: 79/78/78 % at 0-20/20-40/40-60 m; pedestrian, stride 1: 71/74/76 %), but small classes fall from
  71 to 29 % of the matched predictions between 0-10 and 50-60 m. The class mix alone reproduces the shift to within
  1 point; for PF it explains almost none (l0 within 0-10/50-60 m: 6/95 %, from the mix alone 57/47 %).
- **The PF l3 head finds little, the l3 features carry context.** They reach the finer heads through the top-down path. PP has no such path.
- **PP's stride-8 stage is nearly idle**: 1.12M of 2.35M parameters (blocks and upsampling).
- PF precision rises with the level: 47/52/57/65 %. l0 has 57 % of the detections.
- `gallium/max-radial-depth-frames` gives the same split (53/30/14/3), `gallium/max-b2` 41/38/17/4.
- Positives in training (last 10 %): 59/30/10/2 in the multi-query run, against 86/12/2/0.2 in cmp-max.

## How it was measured

- Runs: `last.ckpt` of `gallium/pointpillars`, `gallium/tfe-multiquery-colab-b4`, `gallium/max-radial-depth-frames`, `gallium/max-b2`; every 8th frame of the val split (294 frames, 10,618 visible objects)
- Code: each run's snapshot commit
- Script and output: `training_logs/gallium-analysis/` (`levels_dump.py`, `levels_eval.py` -> `levels.txt`, `levels_chart.py`)

## Caveats

- Hidden features are replaced by their spatial mean, an input the model never saw, so the loss is an upper bound of what a retrained model would lose. Lateral hiding was run on the multi-query model only.
- One seed per run; 41-83 true positives for bus and trailer.
- The PP shares are parts of a sum, not a choice of level; they do not compare one to one with the PF shares.

## Implies

Keep l3 in the pyramid but do not judge it by its own detections. A wider head input costs most where few objects are found (every level has its own head). A PP reference matched by parameter count spends about half of them on a stage it hardly uses.
