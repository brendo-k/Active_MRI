# Proposal: sense_mask__outline_support_r8

Approved 2026-12-18 (three outline runs; the optional tight-outline dose arm was not taken). Frozen in this commit; the
success criteria are not edited after it.

- **Topic / branch:** `sense_mask__outline_support_r8`, branch `exp/sense_mask__outline_support_r8`, report
  `reports/sense_mask__outline_support_r8/`.
- **Question:** The `pre_network` support (RSS of the IFFT of the 10 x 10 k-space centre > 0.1 x its max) cuts tissue:
  that cut is 62% / 86% / 54% of the `pre_region − null_region` gap (brain / knee PD / knee PDFS;
  `reports/sense_mask__zeroed_maps_mechanism_r8/report.md`). Does an outline support built from the same 10 x 10 centre,
  which cuts almost no tissue, remove that cost in training, and does it also shrink the brightness offset the zeroed
  arm shows inside the support?
- **Why it matters:** the support is the one place the object outline (a patient-specific constraint from the
  calibration data) enters the reconstruction. A support that cuts no tissue is the precondition for any later test of
  whether the support pays (CG-DC, `exp/sense_mask__cg_dc_support_r8`, on hold; it would otherwise inherit the -1.1 dB
  knee PD cut).

## The outline rule (frozen)

From r = RSS of the IFFT of the 10 x 10 k-space centre (scan-time data only, no anatomy label):
threshold r > 0.05 x max(r), binary closing with a disk of radius 8 px (zero-padded edges, as `metric_mask._close`),
fill holes (4-connected background not reaching the border), keep the largest 4-connected component, dilate with a disk
of radius 4 px. Sensitivity maps are zeroed outside it, as `pre_network` does outside its threshold.

Chosen from a training-free screen on val (scripts to be committed on this branch and rerun for the report). Screen
readout: the `null_region` runs' saved val outputs zeroed outside a candidate support; trainer-region PSNR change (dB).
For the current rule it predicts -0.21 / -1.10 / -0.75 dB against the measured cut parts -0.19 / -1.08 / -0.72.

| Rule | Brain: cut cost / background zeroed | Knee PD | Knee PDFS |
|---|---|---|---|
| current `pre_network` (0.1 threshold) | -0.21 dB / 91% | -1.10 / 76% | -0.75 / 82% |
| outline (this proposal) | 0.000 / 69% | -0.003 / 32% | -0.028 / 38% |

Background zeroed = share of the FOV outside the metric mask that the support zeroes. On the train split the outline cuts
0.000 / 0.012 / 0.009% of the metric-mask area (current: 0.17 / 1.8 / 1.0%); per scanner its cut cost is <= 0.04 dB.
Plain CG-SENSE (no network, seed 42 maps and mask, lambda 0, K = 3) gains from the support: current +0.37 / -0.64 / -0.26
dB, outline +0.44 / +0.19 / +0.01 dB.

## Arms (3 seeds each, 42-44)

| Arm | Plain words | Runs |
|---|---|---|
| `null_region` | maps over the whole FOV, L1 inside the metric mask | reused from `exp/sense_mask__loss_region_r8` (trained at `0270e32`) |
| `pre_region` | maps zeroed outside the 0.1-threshold support, L1 inside the metric mask | reused, same |
| `outline_region` | maps zeroed outside the outline support, L1 inside the metric mask | new |

- **Recipe (all arms):** joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm, R = 8 over the
  acquired region, 10 x 10 preselected centre, blue-noise draw, flat-mask warm-up (0.25 decaying to 0 by epoch 12),
  20% of local v1 train volumes, 40 epochs, `loss.loss_region=metric`, all 3 protocols. Metric mask: apodized.
- **The single change:** `sampler.sense_mask_method=pre_outline` (new), with the rule's parameters as config keys whose
  defaults are the frozen rule. `pre_network` and `null` are untouched.
- **Reuse condition:** the first training steps of `pre_region_s42` and `null_region_s42` at the new run state are
  bit-identical to `0270e32` (old code run twice to show the step is reproducible). If not, the controls are retrained.

## Readouts

- Trainer-region PSNR per protocol and seed (the merged scorer), SSIM (healthy 0.88-0.93; < 0.80 = bug).
- Kept / cut split on the fixed 0.1 support (comparable across all arms), and the cut by the outline's own support.
- Per-slice kept-region offset against the background noise floor, by scanner stratum (the mechanism study's readout).
- Learned mask: smooth-band correlation with `pre_region` / `null_region`.
- Training curves, reconstructions with error maps, masks.

## Expected outcomes

- Cut part (fixed 0.1 regions, outline vs `null_region`): about 0 (screen: 0.000 / -0.003 / -0.028 dB).
- `outline_region − pre_region`: about +0.2 (brain) / +1.1 (knee PD) / +0.7 (knee PDFS) dB from the cut alone.
- Kept region: if the offset is a property of zeroed maps as such, it stays at the `pre_region` level (-0.11 / -0.18 /
  -0.60 dB vs null), and `outline_region − null_region` is about -0.1 / -0.2 / -0.6 dB ("improved, not viable"). If it
  depends on how much signal and background the support drops (the offset correlated -0.61 with the true energy outside
  the support on PDFS), it shrinks, most on knee PDFS (toward -0.2 dB), and the outcome can reach "cost removed".
- Pass is unlikely: the support has shown no gain inside the gradient-DC VarNet so far.

## Success criteria (frozen before any run)

PSNR in the trainer region, `outline_region` minus a control, paired by seed.

- **M (mechanism):** knee PD `outline_region − pre_region` >= +0.5 dB in 3 of 3 seeds.
- **Pass (support helps):** M, brain `outline_region − null_region` >= +0.10 dB in 3 of 3 seeds, and knee PD and knee
  PDFS `outline_region − null_region` >= -0.05 dB (mean of 3 seeds).
- **Cost removed:** M, not Pass, and `outline_region − null_region` >= -0.05 dB (mean of 3 seeds) on all three protocols.
- **Improved, not viable:** M, neither of the above.
- **Fail:** M not met.
- **Invalid run:** a run that does not finish 40 epochs after one full rerun, or trainer SSIM < 0.80 on any protocol.
- Also reported against the earlier "support viable" line: brain `outline_region − null_region` >= -0.30 dB (mean).
- Noise floor: `null` seed spread 0.09 / 0.14 / 0.18 dB (brain / PD / PDFS) in the parked runs.

## Compute

3 runs back to back on GPU 0 (about 35 min each, about 34 GiB peak), about 1.8 h; scoring about 1 h. GPU 1 is busy
with another session's jobs; GPUs 2-3 are not used. Crashed runs are rerun in full. Before launch: unit tests and the
identity check (two short chains on GPU 0, about 10 min).
