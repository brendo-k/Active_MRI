# Brain static vs LOUPE: interim report with figures (2026-11-12)

Companion to `report.md`, which holds the frozen criteria, per-volume CIs and provenance. This file shows the
experiment in figures, as of 2026-11-12 13:00, while the long-schedule extension (`longschedule_proposal.md`) is still
running.

- **Status**: awaiting the user's verdict. Long schedule: seed 42 finished; seeds 43 and 44 running.
- **Branch**: `exp/brain_static_vs_loupe`. Figures from `scripts/plots/brain_static_vs_loupe_report_figures.py`;
  their data is in `figures/interim/page_data.json`.
- **Rebuild**:
  `python scripts/plots/brain_static_vs_loupe_report_figures.py --queue ~/data/seqmri_checkpoints/brain_static_vs_loupe --report reports/brain_static_vs_loupe --out <dir> --device cpu`,
  then `--sections md_figures`. The merged results fields of `page_data.json` (contrasts, swap tables, decomposition)
  came from `summary.json`, `swap/swap_summary.json`, `followup/followup_summary.json` and `diagnostics/*.json`.
- Interactive version of this page: https://claude.ai/artifact/VHtbhmB37d59acudPbvt8Y (private).

## Pre-registered outcomes so far
Full brain val (40 volumes, 605 slices), paired PSNR, mean of 3 seeds.

| Contrast | Mean | Verdict |
|---|---|---|
| LOUPE from S − static (primary) | −0.120 dB | inconclusive, leaning static |
| LOUPE from uniform − static (secondary) | −0.164 dB | static wins, driven by s44 |
| Fresh VarNet on frozen learned mask M − static (follow-up) | −0.037 dB | no effect |
| Long schedule (130 epochs): LOUPE from uniform − static | pending | seed 42 of 3 done |

## 1. What the experiment was
On local v1, one mask per condition beat a single shared mask by only +0.07 / +0.12 dB on brain. There were two
possible explanations: brain mask shape barely matters, or one VarNet serving several masks holds the brain mask back.
This experiment removes the joint training. Each VarNet trains on brain only, so the only change between arms is the
mask.

| Arm | Brain mask | What trains | When |
|---|---|---|---|
| static (control) | shared mask **S**, frozen (Bernoulli-sampled each step) | VarNet | main, 3 seeds |
| loupe_shared | starts at S, keeps learning → **M** | mask + VarNet | main, 3 seeds |
| loupe_uniform | starts from uniform noise, learns → **U** | mask + VarNet | main, 3 seeds |
| frozen_learned | the same seed's **M**, frozen | fresh VarNet | follow-up, 3 seeds |
| long_static / long_uniform | as static / loupe_uniform | 130 epochs instead of 65 | running |

- R = 8 of each slice's acquired k-space. E2E VarNet with 12 cascades, Muon + LayerNorm, L1 loss on the RSS image.
  Batch 16, lr 1e-3, dropped 10× at epoch 58 of 65 (or 116 of 130).
- Training data: 20 brain FLAIR volumes, 301 slices (a quarter of local v1). That's about 1,235 optimiser steps per
  65-epoch run.
- Scoring: `last_model.pt` on the full brain val set (40 volumes, 605 slices). Masks use common per-slice Bernoulli draws
  (seeds 1234 and 4321), comparisons are paired per slice, and CIs bootstrap over volumes.
- S is the shared mask from the joint FLAIR + knee run `loss_domain_rss_r8_flair_knee_100ep_seed42`.

## 2. Headline numbers
![Paired PSNR vs static per seed with 95% CIs](figures/interim/contrasts.png)

Each dot is one seed's paired PSNR difference against static, with its 95% CI over volumes. The shaded band is the
"no effect" zone (±0.05 dB), and the dashed lines are the ±0.10 dB win thresholds. Rerunning static_s42 unchanged moved
its score by −0.03 dB.

Full-val PSNR (dB), each VarNet with its own mask, and the own-mask train − val gap:

| Arm | s42 | s43 | s44 | Mean | Train − val gap (s42 / s43 / s44) |
|---|---|---|---|---|---|
| static | 36.43 | 35.99 | 36.20 | 36.21 | 1.19 / 1.45 / 1.44 |
| loupe_shared | 36.44 | 35.76 | 36.06 | 36.09 | 1.20 / 1.90 / 1.91 |
| loupe_uniform | 36.39 | 35.96 | 35.79 | 36.05 | 1.21 / 1.73 / 1.75 |
| frozen_learned | 36.42 | 35.93 | 36.16 | 36.17 | 1.25 / 1.62 / 1.70 |

The full-data joint VarNet that S came from scores 37.31 dB on the same slices and draws. These 20-volume runs end
0.87–1.55 dB below it.

## 3. Training curves (65-epoch runs)
![Train loss, val PSNR, val SSIM and val NMSE by epoch, per seed](figures/interim/curves_65ep.png)

- Train loss is logged every epoch. Val metrics come from the trainer's own val pass every 5 epochs, on a 150-slice
  brain subset with a per-batch data range.
  - These numbers are higher than full val (about 41 vs 36 dB) and noisy (±0.1–0.3 dB between evals), so read them for
    trend, not ranking.
  - Example: on this subset loupe_uniform ends highest in s42 and s43. On full val it ties static in those seeds
    (−0.05 and −0.03 dB, CIs cover 0).
- The dotted line marks the lr drop at epoch 58.
- All four arms reach almost the same train loss and val level. loupe_uniform starts lowest because its mask is random
  at epoch 0, and it catches up by about epoch 40.
- Over the last 15 epochs, val gained about 0.03 dB per 5 epochs.

## 4. Long-schedule extension (running)
![Val PSNR and train loss for the 130-epoch seed-42 runs against the 65-epoch runs](figures/interim/long_schedule_s42.png)

- **Why.** At epoch 64 the loupe_uniform masks were still soft (69% of pixels with p in 0.1–0.9) and still
  0.60-correlated with their random start. So LOUPE might need more steps to flip its sigmoids.
- **Run.** The pre-registered extension trains static and loupe_uniform for 130 epochs (lr drop at 116), 3 seeds.
- **Seed 42, trainer val (interim, not the pre-registered score):**
  - Both arms peak around epoch 60–65 (static 41.34, uniform 41.46 dB), then fall while train loss keeps dropping.
  - At epoch 130, static is at 40.46 dB (−0.88 from its peak) and uniform at 40.72 dB (−0.74).
- **Reading.** On 20 training volumes, more epochs overfit. That's the follow-up's train-vs-val gap, now visible over
  time. Uniform overfits a little more slowly, which fits its noisier mask (entropy 0.30 vs 0.22 bits) acting as extra
  augmentation.
- The full-val score of all 3 seeds will decide the pre-registered contrast.

## 5. Probability masks
![Mean brain sampling probability maps: S, M for three seeds, U for three seeds](figures/interim/mean_maps.png)

These are mean budget-rescaled brain sampling probabilities over the 605 val slices (black = 0, white = 1). The
horizontal axis is phase encode. The black square is the always-acquired calibration region.

- **S** has an odd support because it was learned jointly with knee. About two thirds of the brain's acquired extent
  (67%) has p < 0.001 in S.
- **M** (LOUPE from S) only re-weights inside S's support. Gradients in S's dead region are about 130× below Adam's
  eps, so it never opens it.
- **U** (LOUPE from uniform) spreads over the whole extent with a smooth radial falloff. It's still noisy at 65
  epochs: the seeds agree on the density but not on individual pixels.

![Mean sampling probability by k-space radius, seed 42](figures/interim/radial_density_s42.png)

## 6. Reference reconstructions
<img src="figures/interim/slice_target.png" alt="Fully sampled reference" width="280">

![Probability map, undersampling mask, zero-filled input, reconstruction and error for the four seed-42 models](figures/interim/slice_recons.png)

- **Slice**: `AXFLAIR_201_6003025`, val slice 306, from the middle of its volume. Its static_s42 PSNR (36.34 dB) is the
  median over the val set.
- **Columns**: one trained model each, with its own mask; the masks use draw seed 1234, as in the eval.
- **Error rows**: |error| is shown at 0–15% of the image's 99.5th percentile.
- All four reconstructions look alike to the eye; their differences show only in the error maps and the numbers.
- loupe_shared and frozen_learned share mask M, so only their VarNets differ.

| Model, this slice | PSNR | SSIM | Sampled (of acquired extent) |
|---|---|---|---|
| static_s42 · S | 36.35 | 0.9617 | 12.4% |
| loupe_shared_s42 · M | 36.48 | 0.9635 | 12.5% |
| loupe_uniform_s42 · U | 36.05 | 0.9610 | 12.5% |
| frozen_learned_s42 · M | 36.46 | 0.9631 | 12.5% |

## 7. Mask swap
Each VarNet of a seed was scored with each of that seed's three masks: full val, same draws, PSNR in dB. Bold is
the VarNet's own mask.

| s42 VarNet / mask | S | M | U |
|---|---|---|---|
| static | **36.43** | 36.53 | 35.31 |
| loupe_shared | 36.10 | **36.44** | 35.00 |
| loupe_uniform | 36.25 | 36.39 | **36.39** |
| frozen_learned | 36.10 | **36.42** | 35.01 |

The s43 and s44 tables are in `report.md`; they show the same pattern.

- **M is a better mask for any VarNet not trained on it**: static and loupe_uniform VarNets score +0.05 to +0.13 dB
  higher with M than with S.
- **The VarNet trained on M doesn't keep that gain.** It beats static on the training slices (+0.05 to +0.22 dB) but
  loses on val. Its train − val gap is 0.07–0.46 dB larger than static's.
- **Patterns are not interchangeable.** A VarNet trained on S's support loses 0.7–2.4 dB on a uniform-start mask, and
  VarNets trained on M lose 0.3–0.5 dB on S.

Follow-up decomposition, frozen_learned vs static (dB):

| | s42 | s43 | s44 | Mean (t, 2 df) |
|---|---|---|---|---|
| Paired gap | −0.011 | −0.058 | −0.041 | −0.037 (−2.7) |
| Mask effect (M vs S) | +0.209 | +0.259 | +0.229 | +0.232 (+15.8) |
| VarNet effect | −0.220 | −0.318 | −0.270 | −0.269 (−9.5) |
| Co-adaptation | +0.110 | +0.212 | +0.122 | +0.148 (+4.6) |

## 8. Checks added after review (2026-11-12)
- **Seed 44 drives the loupe_uniform verdict; both its VarNet and its mask are weaker.**
  - Own-mask gaps against static: −0.05, −0.03, −0.41 dB.
  - VarNet: the loupe_uniform_s44 VarNet scores 35.81 dB on S, 0.39 below static's VarNet on S. In s42 and s43 that
    deficit is 0.18 and 0.08 dB.
  - Mask: U_s44 costs the static VarNet 1.56 dB against S, against 1.12 and 0.98 dB in s42 and s43.
  - Mask effect, U vs S averaged over both VarNets: −0.49, −0.47, −0.79 dB. VarNet effect: +0.45, +0.43, +0.38 dB.
    s42 and s43 nearly cancel; s44 doesn't.
- **S's empty region isn't inherited from knee's acquired extent.** Knee acquires the whole 320 × 320 grid. Brain FLAIR
  acquires columns 48–271, symmetric about the centre. So S's dead region lies inside k-space that both anatomies
  acquire.
- **All three masks are asymmetric in phase encode** (partial-Fourier-like), S most of all. Share of the budget left of
  the centre column: S 79.5%, M 78.7%, U 66%; the acquired extent is 50/50. U learns the asymmetry too, more weakly, at
  this budget.
- **No mask samples outside a slice's acquired region.** Each slice's mask is restricted to its valid region by
  construction. U's mean map reaches further than S's only because U covers the whole acquired extent, including S's
  dead region.

## Interim reading
- **Answer so far: no.** With joint training removed, a learned brain mask doesn't beat the frozen shared mask. LOUPE
  from S: −0.12 dB. LOUPE from uniform: −0.16 dB, from one seed. A fresh VarNet on the frozen learned mask: −0.04 dB,
  pre-registered "no effect".
- **The pattern is not irrelevant.** Patterns matter a lot to a fixed VarNet: 0.3–2.4 dB between families, and about
  0.1–0.2 dB for M over S. What ties is each mask paired with a VarNet trained on it.
- **The limit at this data size is generalisation.** A VarNet trained on a learned mask fits the 20 training volumes
  better and val worse. The long-schedule seed 42 shows the same thing over time: past about epoch 65, extra training
  lowers val for both arms.
- **LOUPE from S can't explore.** S's dead region is closed to gradients, so it can only re-weight S's support.
- **For the anatomy-routing roadmap:** the small per-condition brain gain isn't being held back by joint training, at
  least at 20 volumes.

## Next
- Finish the long schedule (seeds 43 and 44), score all 6 runs on full val, and fill the frozen criteria in
  `report.md`.
- Overfitting limits the comparison. Candidates:
  - a model-size × data-size scaling grid (VarNet cascades × training volumes) to find where brain-only VarNets stop
    overfitting, then rerun static vs learned there;
  - full data (80 volumes): static vs frozen M and static vs uniform.
- Optional: open S's dead region (clip its logits, or a gradient floor) so LOUPE from S can reach the full extent.
