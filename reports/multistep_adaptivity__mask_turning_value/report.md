# Is turning the k-space mask with the slice's tilt worth anything to a model trained for it? (2026-12-27)

| | |
|---|---|
| Code | results produced at `2019cda` (run state 4: turning-cost summary and report figures (analysis only)); branch `exp/multistep_adaptivity__mask_turning_value` |
| Metric mask | **full_image**: no mask: the whole image, as the SeqMRI paper scores single-coil knee (skimage SSIM / PSNR, data range = target max); not comparable to apodized- or legacy-mask numbers |
| Runs | 15 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 85 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-28): park.
Branch: `exp/multistep_adaptivity__mask_turning_value` @ `6226221`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__mask_turning_value exp/multistep_adaptivity__mask_turning_value`

Why: criterion B is not met (a LOUPE trained with its map turned by the known tilt loses 0.25 dB to one fixed map), and criterion A
is met only through a scoring flaw (+0.15 dB as scored, +0.04 to +0.08 dB corrected). Following the tilt is not worth pursuing in this setup.

- **Branch:** `exp/multistep_adaptivity__mask_turning_value`. Proposal `10b377e` (frozen). Run states: 1 `48cfc3c` (code;
  validation failed on an open-file limit), 2 `f904a3c` (all trainings and scores), 3 `f6f757e` (exploratory turning costs),
  4 `2019cda` (summaries and figures only). Job list: `jobs.txt`.
- **Proposal vs outcome** (PSNR in dB, mean of seeds 42-44, [95% volume-cluster bootstrap]):

  | # | Frozen criterion | Mean | Seeds 42 / 43 / 44 | Verdict |
  |---|---|---|---|---|
  | A | Fb's masks turned the right way minus the wrong way: mean ≥ +0.10 and every seed's interval above 0 | +0.15 [+0.12, +0.18] | +0.12 / +0.16 / +0.18 | **met**, but mostly a scoring flaw (below) |
  | B | T − L: mean ≥ +0.10 and every seed's interval above 0 | −0.25 [−0.27, −0.22] | −0.19 / −0.24 / −0.31 | **not met** |
  | Health | L rescored within 0.05 SSIM ×100 of 94.77-94.79 | 94.78, 94.77, 94.79 | | met |

  The frozen outcome table reads "B not met" as: following the tilt is not worth pursuing in this setup.
- **Flaw in A, found after scoring:** the scorer emptied the always-sampled centre square before turning the map, so an
  unsampled gap turned with it. With the centre filled, A's effect is +0.04 dB (blurred turn) or +0.08 dB (no blur), both
  below the bar. The frozen verdict stands as scored; the corrected numbers are exploratory.
- **Recommendation:** park.

## Question

On ±15° tilted knee slices, SeqMRI's 4-step sampler does not turn its masks with the tilt
(`reports/multistep_adaptivity__seqmri_paper_replication/report.md`). Is there anything to gain by turning them? Part A turns
the masks of existing models without retraining. Part B trains LOUPE with its map turned by the known tilt.

Conventions: PSNR (dB) and SSIM ×100 are per slice on the whole 128 × 128 magnitude image. θ is a slice's tilt. "Right way"
turns the map by +θ, as the slice's k-space is turned; "wrong way" turns it by −θ, the same size of turn and the same blur.

## Runs compared

All: emulated single-coil knee, R = 8, 16 × 16 centre always sampled, U-Net, SSIM loss, training slices tilted, 50 epochs,
batch 16, best-on-val checkpoint, seeds 42-44. Test scores are on tilted slices.

| Run | Model | lr | Origin | Best epoch | Test SSIM ×100 | Test PSNR (dB) |
|---|---|---|---|---|---|---|
| L_s4x_rot | LOUPE: one learned map, never turned | 1e-3 | existing | 48, 44, 48 | 94.78, 94.77, 94.79 | 36.51, 36.59, 36.58 |
| T_s4x_rot | LOUPE, map turned the right way in training and testing | 1e-3 | new | 48, 49, 46 | 94.75, 94.79, 94.78 | 36.32, 36.35, 36.28 |
| An_s4x_rot | LOUPE, map turned the wrong way in training and testing | 1e-3 | new | 48, 49, 47 | 94.75, 94.73, 94.72 | 36.31, 36.25, 36.27 |
| F_s4x_rot | SeqMRI, 4 steps, sampler reads the data | 5e-5 | existing | 22, 31, 30 | 95.03-95.05 | 36.34-36.43 |
| Fb_s4x_rot | F's data-blind twin | 5e-5 | existing | 21, 21, 25 | 94.90-94.94 | 36.02-36.16 |

F and Fb scores are from the parked report. Existing checkpoints: `~/data/seqmri_checkpoints/seqmri_paper_replication/`; new
ones: `/export/scratch/bkadota/mask_turning_value_sync/runs/` and wandb project `mask_turning_value`.
Test split: 49 volumes, 1,851 slices, all 3T; PD 24, PDFS 25; Skyra 39, Biograph mMR 9, Prisma 1.

## Methods

1. **Part A** (`scripts/seqmri_paper/turning.py`): each sampling step's density is turned by +θ or −θ before the draw. Later
   steps and reconstructions follow from the turned draws. Both directions use the same draw thresholds.
2. **Part B** (`scripts/seqmri_paper/train.py`, `scripts/seqmri_paper/evaluate.py score`): T and An differ only in the sign of the turn. The centre
   is cleared after the turn, so they have no gap. The turn is bilinear, so both maps are blurred; L's is not.
3. **Contrasts** (`scripts/seqmri_paper/summarize_turning.py`): paired per-slice differences within a seed, then averaged over seeds; 95% interval
   from resampling the 49 volumes 10,000 times.
4. **Turning costs, exploratory** (`scripts/seqmri_paper/turning_costs.py`, `scripts/seqmri_paper/summarize_turning_costs.py`), added after A and T were scored. The
   centre is filled with the mean of the ring around it before the turn. The turn is bilinear (blurs) or nearest-neighbour
   (copies values, no blur).
5. **Figures** (`scripts/seqmri_paper/figures_turning.py`).

## Results

**A. Turning existing masks: right way minus wrong way, PSNR (dB).** Filling the centre removes most of the effect.

| Model | Centre emptied, blurred (frozen) | Centre filled, blurred | Centre filled, no blur |
|---|---|---|---|
| Fb | +0.15 [+0.12, +0.18] | +0.04 [+0.03, +0.06] | +0.08 [+0.06, +0.09] |
| F | +0.13 [+0.10, +0.15] | +0.01 [+0.00, +0.02] | +0.01 [+0.00, +0.02] |
| L | +0.23 [+0.20, +0.27] | +0.10 [+0.09, +0.12] | +0.11 [+0.09, +0.13] |

The gap costs more when turned the wrong way (Fb −0.27 dB) than the right way (−0.16 dB), so it does not cancel. Without gap or
blur, F's seeds disagree in sign (−0.07 / +0.04 / +0.05).

**B. Models trained with turned masks.** Both turned arms lose PSNR to the unturned map. Direction is worth +0.04 dB, nearly
all from seed 43.

| Contrast | PSNR (dB) | Seeds 42 / 43 / 44 | SSIM ×100 |
|---|---|---|---|
| T − L (right way − unturned) | −0.25 [−0.27, −0.22] | −0.19 / −0.24 / −0.31 | −0.00 [−0.02, +0.01] |
| An − L (wrong way − unturned) | −0.28 [−0.31, −0.26] | −0.20 / −0.34 / −0.31 | −0.04 [−0.07, −0.02] |
| T − An (right way − wrong way) | +0.04 [+0.02, +0.06] | +0.01 / +0.11 / +0.00 | +0.04 [+0.03, +0.05] |

**Strata, PSNR (dB).** The loss of T against L is similar everywhere. The value of direction grows with the tilt.

| Group | A: Fb, frozen | A: Fb, filled, no blur | B: T − L | B: T − An |
|---|---|---|---|---|
| PD | +0.24 [+0.21, +0.27] | +0.11 [+0.09, +0.13] | −0.19 [−0.21, −0.16] | +0.06 [+0.03, +0.09] |
| PDFS | +0.07 [+0.05, +0.08] | +0.04 [+0.03, +0.05] | −0.31 [−0.33, −0.28] | +0.02 [−0.00, +0.03] |
| tilt 0-5° | +0.01 [+0.00, +0.02] | +0.01 [+0.00, +0.01] | −0.27 [−0.30, −0.24] | +0.00 [−0.03, +0.03] |
| tilt 5-10° | +0.10 [+0.07, +0.14] | +0.06 [+0.05, +0.08] | −0.25 [−0.28, −0.23] | +0.04 [−0.00, +0.06] |
| tilt 10-15° | +0.33 [+0.27, +0.39] | +0.16 [+0.13, +0.20] | −0.22 [−0.25, −0.19] | +0.08 [+0.05, +0.10] |

Scanner strata are in `summary/`; Prisma is one volume.

**What a turn costs, PSNR (dB), exploratory.** Blur is the largest cost for the maps with a pixel-scale pattern (Fb, L).

| Model | Blur (right way, blurred − no blur) | Gap (right way, emptied − filled) | Right way without gap or blur − unturned |
|---|---|---|---|
| Fb | −0.72 [−0.79, −0.66] | −0.16 [−0.18, −0.14] | −0.21 [−0.23, −0.19] |
| F | −0.04 [−0.04, −0.03] | −0.18 [−0.21, −0.16] | −0.44 [−0.48, −0.41] |
| L | −0.43 [−0.45, −0.41] | −0.38 [−0.45, −0.32] | −0.25 [−0.26, −0.23] |
| T | −0.14 [−0.16, −0.13] | −0.40 [−0.47, −0.33] | −0.02 [−0.03, −0.01] |

T scored with an unblurred right-way turn still trails L by 0.11 dB [0.09, 0.14]. T with its map left unturned trails by
0.10 dB [0.07, 0.12]: T, trained on right-way turns, does no better with them than with no turn.

## Conclusions

- Following the tilt gives no gain here. Training with the right-way turn loses 0.25 dB PSNR to one fixed map and ties on SSIM.
- Direction matters little once the U-Net is trained for it: +0.04 dB, below the 0.08 dB span of the L seeds.
- A's +0.15 dB mostly came from the gap beside the centre. Corrected, Fb gains +0.04 to +0.08 dB and F about +0.01 dB.
- The parked report's cost of turning (−0.93 dB) and its value of turning (+0.28 dB) used the same emptied centre, so both
  are likely inflated. That checkpoint was not rescored.
- Hypothesis, untested: F does not learn to turn its masks because there is almost nothing to gain by it.

## Caveats

- Blur works against T in T − L. T − An shares the blur, but blur could also hide part of the value of direction. T was not
  retrained with an unblurred turn.
- The filled-centre analysis was chosen after seeing A's result.
- Three seeds; T − An depends on seed 43.
- L was trained on the lab server and T and An on CoreHPC, on different GPU types; no same-platform L control was run.
- About 16 near-empty edge slices fail in every arm (NMSE > 0.2) and dominate mean NMSE. Without them T − L is −0.25 dB and
  T − An +0.06 dB.
- The two scorers' unturned PSNR differs by up to 0.048 dB on single slices, though thresholds are the same. The cause was not traced.
- ±15° in-plane tilt, one resolution, one acceleration, single coil. Nothing here speaks to other kinds of adaptation.

## Figures

- `figures/training_curves.png`: validation and training SSIM per epoch, T, An and L, three seeds.
- `figures/contrasts.png`: A by scoring method, and B, against the success bar.
- `figures/densities.png`: Fb's density at each step and L's map on a +15° slice, showing the gap and the blur.
- `figures/recon_1.png`, `recon_2.png`, `recon_3.png`: target, reconstructions, error maps (×5) and masks for L, T and An.

![Training curves](figures/training_curves.png)
![Contrasts](figures/contrasts.png)
![Densities](figures/densities.png)
![Reconstruction 1](figures/recon_1.png)
![Reconstruction 2](figures/recon_2.png)
![Reconstruction 3](figures/recon_3.png)

## Next steps

1. Park, and stop using tilt-following as the target for multi-step sampling in this setup.
2. Optional: retrain T with an unblurred turn (3 runs, about 40 minutes each on CoreHPC). It would settle the blur caveat;
   T − An suggests a small gain at most.
3. Before asking a sampler to learn an adaptation, measure its value first with a right-way versus wrong-way control and no
   scoring gap.

## Reproduce

`bash reports/multistep_adaptivity__mask_turning_value/run.sh` (needs the 15 checkpoints, the emulated single-coil set and one
GPU), then `python scripts/report_manifest.py check reports/multistep_adaptivity__mask_turning_value`.
