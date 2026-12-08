---
type: finding
status: current
basis: measured
date: 2026-12-08
description: "Per change vs cmp-max: which error each change moves (Muon: all, esp. mAOE/mAVE; sharing and lr x5: worse fit; ub4: mATE down, mAOE up)"
related: [../decisions/2026-12-02-cmp-series-isolates-changes.md, 2026-12-05-cmp-max-muon-beats-adamw.md, 2026-12-05-ub4-lb2-localization.md, 2026-12-01-encoder-capacity-max-vs-meanstd.md, ../uncertainties/2026-12-01-head-sharing-and-coarse-levels.md, ../uncertainties/2026-12-03-max-fourier-confounded.md]
superseded_by:
---

# What each cmp change does, by error component

The series asks which change moves which part of the error, not which run has the best 12-epoch NDS. Read the component columns and the val loss; NDS differences of ~0.01 are within run-to-run noise: cmp-max-final1e2 already differed from cmp-max at epoch 4, while the learning rates were still identical (NMS code and MPS non-determinism).

## Result

Final val (epoch 11, 6 validations) unless noted; lower is better except NDS/mAP. Δ against cmp-max.

| Run (one change) | Finished | NDS | mAP | mATE | mASE | mAOE | mAVE | val loss |
|---|---|---|---|---|---|---|---|---|
| cmp-max (baseline) | 2026-11-30 | 0.105 | 0.052 | 0.973 | 0.574 | 1.101 | 1.521 | 7.670 |
| cmp-max-muon: optimizer Muon | 2026-12-05 | +0.042 | +0.023 | −0.026 | −0.040 | −0.178 | −0.448 | −0.907 |
| cmp-max-shared: head weights shared over levels | 2026-12-03 | −0.013 | −0.011 | +0.024 | +0.065 | +0.005 | −0.184 | +0.249 |
| cmp-max-lr5: peak lr x5 (0.025) | 2026-12-04 | −0.007 | −0.008 | −0.032 | +0.066 | +0.074 | −0.027 | +0.274 |
| cmp-max-ub4: FPN upper bound 4 | 2026-12-04 | +0.012 | −0.001 | −0.057 | +0.018 | +0.068 | −0.077 | 0.000 |
| cmp-max-ub4-lb2: + lower bound 2 | 2026-12-05 | −0.007 | −0.005 | −0.022 | +0.062 | +0.030 | +0.025 | +0.144 |
| cmp-max-final1e2: OneCycle final_div 1e2 | 2026-12-07 | 0.000 | +0.003 | −0.025 | +0.055 | −0.025 | −0.081 | −0.112 |
| cmp-meanstd: mean+std pooling | 2026-12-01 | +0.012 | −0.002 | +0.026 | −0.028 | +0.002 | +0.033 | +0.039 |
| cmp-tfe: transformer frustum encoder | 2026-12-02 | −0.004 | −0.008 | +0.024 | +0.012 | −0.035 | −0.029 | +0.101 |
| cmp-tfe-fourier: TFE + Fourier features | 2026-12-08 | −0.011 | −0.008 | −0.024 | +0.062 | +0.060 | −0.018 | +0.321 |

Reference, not a one-change run: cmp/pointpillars (2026-12-06) NDS 0.150, mAP 0.058, mATE 0.779, mASE 0.463, mAOE 1.119, mAVE 1.972; its loss is not comparable.

Not final:
- cmp-max-fourier was stopped after epoch 4 (2 validations, 2026-12-08). At epoch 4 it was level with cmp-max on NDS (0.0451 vs 0.0454), with a lower val loss (9.62 vs 10.47). That is too early to attribute anything, and the run is confounded with the max-pooling fix.
- cmp-mean finished at NDS 0.112, mAP 0.046, val loss 7.92 (Δ +0.007 / −0.007 / +0.249 vs cmp-max); see [cmp-mean tracks cmp-tfe](2026-12-08-cmp-mean-tracks-cmp-tfe.md).
- cmp-meanstdskew is queued, so there is no data yet.

## Patterns

- **Muon:** the only change that lowers every component and the val loss clearly. The biggest effect is on orientation and velocity, the quantities that need fine relative geometry.
- **Worse fit (val loss up by about 0.25):** head sharing and lr x5. Both raise the size error (mASE +0.065). Sharing still lowers mAVE.
- **ub4:** lowers the translation error the most of all AdamW changes (−0.057) but raises the orientation error. The val loss is unchanged. lb2 on top hurts; see the ub4/lb2 finding.
- **Encoder variants:** max, mean+std and TFE end within noise of each other. Fourier features on the TFE worsen the fit.
- **mASE:** many changes move the scale error by about +0.06 against cmp-max. mASE looks noisy at 12 epochs; don't read it per run.

## How it was measured

- Final scalars `Metric/{NDS,mAP,mATE,mASE,mAOE,mAVE}/val` and `Loss/sum/val` from the expmgr metrics databases: `training_logs/expmgr/imported/<run>/metrics.db` for legacy runs and `training_logs/experiments/cmp/<run>/run/metrics.db` for managed ones.
- "Finished" is the last progress timestamp of the run.
- The configs were diffed against cmp-max for lr5 (lr 0.005 → 0.025) and shared (`share_weights: true`). Apart from that, each differs only in `log_every_n_steps`.

## Caveats

- Single seed and 12 epochs, so the NDS deltas below about 0.01 are noise.
- The runs before 45fb0d9 log the training values every step rather than averaged; the val metrics are unaffected.
- cmp-max-final1e2 also contains the NMS changes, and cmp-tfe-fourier and cmp-max-fourier contain the max-pooling fix.

## Implies

- Muon is the candidate baseline for the next group.
- Sharing is not combined, per the series rule "sharing only if it helps".
- ub4 helps localization but costs orientation. Revisit it once Muon is the baseline.
