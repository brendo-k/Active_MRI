# What does D4 augmentation do to SeqMRI on upright and rotated scans, and have the runs converged? (interim, readouts a and b, 2026-12-02)

| | |
|---|---|
| Code | results produced at `d7f5d8d` (multistep_adaptivity__d4_augmentation: readout-b analysis script and the 48 transformed-data score files); branch `exp/multistep_adaptivity__d4_augmentation` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 6 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 143 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-30): park. The owner had stashed it on 2026-12-03, because D4's 90° turns and flips do not occur in the data;
the follow-up was `exp/multistep_adaptivity__seqmri_rotation15` (fixed ±15° tilts).
Branch: `exp/multistep_adaptivity__d4_augmentation` @ `8561801`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__d4_augmentation exp/multistep_adaptivity__d4_augmentation`

Why: on the 100-epoch runs D4 augmentation hurts upright scans (F −0.75, L −0.35, Fb −0.24 dB) and criterion 2 fails (F_aug − Fb_aug on the
transformed dev half −0.399 dB, bar +0.10), but F_aug and Fb_aug had not converged. The 200-epoch reruns that were to settle it (CoreHPC jobs 3344895,
3344896; checkpoints in `~/scratch/multistep_adaptivity__d4_augmentation/runs/`) finished and were never scored, so this stays an interim result.
`addendum_2026-12-01_long.md` gained its outcome note after the manifest was written, so `scripts/report_manifest.py check` reports that one hash.

- **State when stashed (2026-12-03):** interim. This covers readout a (the upright dev half), readout b (the dev half under all 8 D4
  elements) and the training curves. Still pending:
  - readout c, the rotation probe;
  - the 200-epoch, lr 5e-4 reruns of F_aug and Fb_aug (`addendum_2026-12-01_long.md`; CoreHPC jobs 3344895, 3344896).
- **Branch:** `exp/multistep_adaptivity__d4_augmentation`; proposal `47c87d4`; run states `d66681b`, 1b `39b555c`
  (only the validation checks changed) and 2 `6744469` (the 200-epoch arms, not reported here).
- **Proposal vs outcome so far:**
  - criterion 3 (upright cost or benefit) reads "hurts" for F and L;
  - criterion 2 (F_aug − Fb_aug on the transformed dev half ≥ +0.10 dB) fails: −0.399 dB [−0.494, −0.308];
  - criterion 1 is not read yet.
- **Recommendation:** none yet. F_aug and Fb_aug have not converged (below), so criterion 2 is re-read on the
  200-epoch reruns before any verdict.

## Question

Training-time D4 augmentation draws one of the 8 symmetries of the square (90° rotations and flips about DC) per slice
per iteration. What does it cost on ordinary upright scans? Does the data-aware sampler beat its data-blind twin
once the scan's orientation varies? And did the 100-epoch schedule converge under it?

Conventions:
- PSNR, SSIM and NMSE are the scorer's (`eval_multistep_adaptivity.py score`), inside the apodized metric mask,
  pooled over the 307 slices of the FLAIR dev half (20 volumes).
- D4 elements (`activemri/utils/d4.py`): g0 upright; g1, g2, g3 rotated 90°, 180°, 270° about DC; g4 a row flip
  (mirror across the readout direction, phase-encode columns stay on their side); g5, g6, g7 the rotations followed
  by that row flip (g6 is a column flip). g1, g3, g5 and g7 swap the readout and phase-encode axes.
- The training curves use the trainer's validation PSNR on the same slices. That PSNR takes its data range from the
  batch, so it reads 1.1–1.5 dB higher than the scorer. Compare it within a curve, not with the tables.

## Runs compared

All runs: seed 42, R = 8, FLAIR tier F (339 training volumes), 6 × 18 E2E VarNet, 100 epochs, lr 1e-3 ×0.1 at epoch
90, batch 16, Muon + LayerNorm, all on an RTX PRO 6000.

| Label | Run | What it is | wandb |
|---|---|---|---|
| F | F_4_s42_lrs_tF | 4-step SeqMRI sampler, sampler lr 1e-4 (control) | `6a9ji8s0` |
| Fb | Fb_4_s42_lrs_tF | F's data-blind twin (control) | `urzf6vmo` |
| L | L_1_s42_fscr1_tF | one-step LOUPE (control) | `wrmr5kvu` |
| F_aug | F_4_s42_d4_tF | F + D4 augmentation | `ts914i4a` |
| Fb_aug | Fb_4_s42_d4_tF | Fb + D4 augmentation | `0ilhk3z5` |
| L_aug | L_1_s42_d4_tF | L + D4 augmentation | `eqzuejv4` |

Every run lands on its sampling target (realised fraction 0.125), puts no samples outside the acquired region, and
has no slice below 20 dB.

## Methods

1. **Upright scores.** For the augmented runs, `train.sbatch` scored each run right after training. For the
   controls, these are their committed score files; the rescore check (`control_rescore/`) agreed within 0.002 dB.
2. **Paired differences.** Computed by `reports/multistep_adaptivity__d4_augmentation/analysis/upright.py tables`. Each slice's PSNR is taken as the mean over the
   scorer's 2 draw seeds; slices are paired by index. The 95% CI comes from 2,000 resamples of whole volumes
   (`cluster_bootstrap`).
3. **Training curves.** Computed by `analysis/upright.py curves` from each run's `train_sequential.log`
   (`logs/`), giving per-epoch validation PSNR, validation L1 and training L1. Convergence is read from:
   - the least-squares slope of validation PSNR over epochs 61–90, in dB per 10 epochs;
   - the gain at the learning-rate step: mean of epochs 96–100 minus mean of epochs 86–90;
   - the slope over epochs 91–100.
   A run whose validation PSNR still rises before the step, or keeps rising after it, has not converged.
4. **Transformed dev half (readout b).** `scripts/launch/hpc/multistep_adaptivity__d4_augmentation/eval_d4.sbatch`
   (CoreHPC job 3330810, same card type) scored all 6 runs on every dev slice under each of the 8 elements, inference
   only, each in its own transformed metric mask (`scores_d4/`). `reports/multistep_adaptivity__d4_augmentation/analysis/transformed.py` pools over the 8 × 307 slices and
   resamples whole volumes (a volume's 8 × n slices together) for the CIs; it also gives each element's paired
   differences. Each g0 score matches the upright score file per slice (max difference 0.0000 dB).
   - **Header-aware baseline:** the proposal's baseline reads the orientation from the header, un-rotates, runs the
     upright control and re-rotates. Since D4 commutes with the FFT, it is approximated by the control's g0 score on
     every element. This ignores the calibration block's one-line shift.
5. **Masks and images.** `figures/scorer/` holds the scorer's median-PSNR slice figure for each run, all of the
   same slice (AXFLAIR_202_6000450, slice 8). Each row is one step: what was seen, the step's density, the new
   samples, the cumulative mask, the zero-filled image, the reconstruction and the error map.

## Results

**Upright scores** (`upright.txt`): every augmented run is below its control.

| Run | PSNR (dB) | SSIM | NMSE |
|---|---|---|---|
| F | 33.518 | 0.8969 | 0.0043 |
| Fb | 33.380 | 0.8952 | 0.0045 |
| L | 33.367 | 0.8908 | 0.0046 |
| F_aug | 32.771 | 0.8842 | 0.0050 |
| Fb_aug | 33.140 | 0.8890 | 0.0046 |
| L_aug | 33.018 | 0.8842 | 0.0048 |

**Paired differences.** Augmentation costs every recipe more than the +0.10 dB bar, with CIs below 0. It costs F
three times what it costs Fb.

| Difference | PSNR (dB) [95% CI] | SSIM [95% CI] |
|---|---|---|
| F_aug − F | −0.747 [−0.933, −0.562] | −0.0127 [−0.0155, −0.0101] |
| Fb_aug − Fb | −0.241 [−0.396, −0.099] | −0.0062 [−0.0087, −0.0038] |
| L_aug − L | −0.349 [−0.565, −0.081] | −0.0066 [−0.0117, −0.0006] |
| F − Fb (control gap) | +0.138 [+0.100, +0.174] | +0.0017 [+0.0009, +0.0025] |
| F_aug − Fb_aug | −0.369 [−0.471, −0.275] | −0.0048 [−0.0066, −0.0030] |
| (F_aug − Fb_aug) − (F − Fb) | −0.506 [−0.614, −0.402] | −0.0065 [−0.0084, −0.0044] |
| F_aug − L_aug | −0.247 [−0.334, −0.168] | +0.0000 [−0.0014, +0.0014] |

**Convergence** (`convergence.txt`, trainer validation PSNR). The three controls and L_aug are flat before the step.
Fb_aug is still climbing. F_aug is unstable before the step and still rising after it.

| Run | Slope 61–90 (dB/10 ep) | Gain at lr step (dB) | Slope 91–100 (dB/10 ep) | Train L1, epochs 96–100 | Val L1, epochs 96–100 |
|---|---|---|---|---|---|
| F | +0.012 | +0.142 | +0.032 | 0.02325 | 0.02452 |
| Fb | +0.010 | −0.004 | −0.033 | 0.02275 | 0.02447 |
| L | −0.002 | +0.024 | −0.015 | 0.02311 | 0.02466 |
| F_aug | −0.031 | +0.328 | +0.153 | 0.02456 | 0.02543 |
| Fb_aug | +0.388 | +0.138 | +0.019 | 0.02389 | 0.02481 |
| L_aug | +0.040 | +0.076 | +0.017 | 0.02405 | 0.02491 |

- **F_aug:** its training loss stalls near 0.026 from about epoch 25 to 85, with spikes (epochs 56, 72, 80). Its
  validation PSNR swings by up to 1 dB between epochs. Its 61–90 slope is near 0 because of that noise, not because
  it is flat.
- **Fb_aug:** its validation PSNR climbs fastest between epochs 60 and 90.

**Transformed dev half** (`transformed.txt`, pooled PSNR in dB, 307 slices per element). The augmented runs are
flat across elements; the controls collapse on the axis-swapping elements.

| Run | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | All 8 | SSIM, all 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| F | 33.52 | 28.28 | 30.12 | 27.23 | 33.36 | 28.11 | 30.17 | 27.34 | 29.766 | 0.8009 |
| Fb | 33.38 | 27.21 | 29.78 | 27.31 | 33.11 | 27.18 | 29.86 | 27.25 | 29.385 | 0.7884 |
| L | 33.37 | 24.86 | 31.23 | 24.99 | 33.10 | 24.81 | 31.35 | 24.99 | 28.589 | 0.7369 |
| F_aug | 32.77 | 32.83 | 32.82 | 32.67 | 32.77 | 32.63 | 32.82 | 32.83 | 32.768 | 0.8839 |
| Fb_aug | 33.14 | 33.18 | 33.21 | 33.14 | 33.16 | 33.16 | 33.19 | 33.16 | 33.168 | 0.8892 |
| L_aug | 33.02 | 33.03 | 33.02 | 33.00 | 33.01 | 33.00 | 33.02 | 33.03 | 33.016 | 0.8843 |

- The controls' SSIM is 0.60–0.76 on g1, g3, g5 and g7, and L has 4–6 slices below 20 dB on each of them. This is the
  out-of-distribution failure the proposal expected (A's probe: 2.7–10 dB), not a scorer bug: the augmented runs score
  SSIM 0.880–0.890 on the same transformed slices, and every run keeps its sampling target with no draws outside the
  acquired region.

**Paired differences on the transformed dev half** (8 × 307 slices). Criterion 2 fails: F_aug trails Fb_aug.

| Difference | PSNR (dB) [95% CI] | SSIM [95% CI] |
|---|---|---|
| F_aug − Fb_aug (criterion 2) | −0.399 [−0.494, −0.308] | −0.0053 [−0.0068, −0.0037] |
| F_aug − L_aug (secondary) | −0.248 [−0.329, −0.172] | −0.0004 [−0.0016, +0.0009] |
| F_aug − F | +3.002 [+2.488, +3.519] | +0.0830 [+0.0658, +0.0991] |
| Fb_aug − Fb | +3.783 [+3.245, +4.321] | +0.1008 [+0.0840, +0.1177] |
| L_aug − L | +4.427 [+3.666, +5.154] | +0.1474 [+0.1151, +0.1760] |
| F − Fb (controls) | +0.381 [+0.253, +0.508] | +0.0125 [+0.0084, +0.0170] |
| F_aug − header-aware F | −0.750 [−0.936, −0.563] | −0.0130 [−0.0159, −0.0104] |
| Fb_aug − header-aware Fb | −0.213 [−0.354, −0.084] | −0.0060 [−0.0085, −0.0037] |
| L_aug − header-aware L | −0.351 [−0.568, −0.081] | −0.0066 [−0.0116, −0.0006] |

**Per element** (PSNR, dB [95% CI]):

| Difference | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 |
|---|---|---|---|---|---|---|---|---|
| F_aug − Fb_aug | −0.37 | −0.36 | −0.39 | −0.47 | −0.39 | −0.53 | −0.37 | −0.32 |
| F − Fb | +0.14 | +1.07 [+0.79, +1.36] | +0.34 | −0.07 [−0.31, +0.15] | +0.25 | +0.93 [+0.63, +1.26] | +0.31 | +0.09 [−0.18, +0.35] |

Every F_aug − Fb_aug element CI is below 0 (widest: g5, [−0.64, −0.41]). Full CIs are in `transformed.txt`.

**Masks** (`figures/scorer/`):
- L's control density is one-sided: one half of k-space plus the partial-Fourier wedge. L_aug's density is close to
  symmetric under the 8 symmetries: a square-ish blob about DC.
- F_aug's step-0 density is a wide horizontal ellipse. Its later steps fill one side of k-space on this slice.

## Conclusions

- **Upright cost.** On seed 42, augmentation costs upright quality in all three recipes: F −0.75 dB, L −0.35 dB,
  Fb −0.24 dB, all with CIs below 0. Criterion 3 reads "hurts" for F and L.
- **F_aug and Fb_aug have not converged.**
  - Fb_aug's validation PSNR rises +0.39 dB per 10 epochs right up to the step.
  - F_aug's training is unstable at lr 1e-3, and it still gains +0.15 dB per 10 epochs after the step.
  - So F_aug − Fb_aug (−0.37 dB) compares two unfinished runs. It is not evidence about adaptivity.
- **Transformed data.** Augmentation makes every recipe orientation-invariant: each augmented run's 8 element scores
  lie within 0.2 dB. It gains 3.0–4.4 dB over the controls pooled over the 8 elements, which favours the augmented
  runs by design.
- **Criterion 2 fails on these runs:** F_aug − Fb_aug = −0.40 dB [−0.49, −0.31], below 0 at every element. Both runs
  are unconverged, so this is not yet evidence against adaptivity; the 200-epoch reruns re-read it.
- **The header-aware baseline beats every augmented run** (F −0.75, L −0.35, Fb −0.21 dB). This is the proposal's
  caveat: a pass on criterion 2 would show learnable equivariance, not a gain over a system that reads the header.
- **The upright-trained F already beats its twin on rotated scans** (+0.38 dB pooled; +1.07 at g1, +0.93 at g5).
  Hypothesis, untested: its in-loop reconstructions show the rotated outline, which Fb lacks. Readout c measures how
  much F's sampling turns with the scan.
- **The controls' failures follow the mask geometry.** The row flip g4 costs them only 0.16–0.27 dB because columns
  stay on their side; the column flips g2 and g6 cost L about 2 dB, consistent with its one-sided partial-Fourier
  density landing on the wrong side.
- **L_aug is close to converged** (+0.04 dB per 10 epochs before the step). Its −0.35 dB is the best-measured
  upright cost here.
- **Hypothesis, untested: L's cost is the partial-Fourier density it had to give up.**
  - A fixed one-sided density cannot match a k-space region that rotates and flips, so LOUPE falls back to a
    symmetric density.
  - `reports/loss_domain__loupe_loss_partial_fourier/report.md` measured partial Fourier as worth +0.32–0.36 dB
    under the RSS loss. That matches L's −0.35 dB.
- **Hypothesis, untested: F's larger cost is optimisation, not the task.**
  - Its training loss stalls and spikes, which looks like an lr problem.
  - Network capacity is not the first suspect: every augmented run's training loss is still falling or unstable, so
    the schedule has not been exhausted.

## Caveats

- One seed. Seed spread for joint sampler + VarNet training is 0.3–0.5 dB. Only L_aug's and F_aug's upright gaps
  exceed that.
- The convergence windows (61–90, 86–90 vs 96–100) were chosen after looking at the curves.
- The trainer's validation PSNR uses the batch's data range. Its levels differ from the scorer; only its shape is
  used.
- The training loss of the augmented runs is computed on rotated and flipped slices, so it is not on the same data as
  the controls' training loss. The validation loss is upright for every run.
- The mask figures show one slice and one draw.
- Upright data favours the controls by design; transformed data favours the augmented runs by design. Criterion 2
  compares two augmented runs, so neither bias enters it.
- The header-aware baseline is approximated by the controls' upright scores.
- The readout-b scores were computed at `6744469`; the scorer is unchanged since `9b975cd` (run state 2 changed only
  the launcher arms and added an addendum).
- The 200-epoch reruns keep the 100-epoch lr 1e-3 controls, so any change in their F − Fb gap mixes augmentation with
  the schedule.

## Figures

- `figures/curves.png`: validation PSNR, validation L1 and training L1 per epoch for each recipe, with the control
  dotted and the augmented run solid.
- `figures/per_element.png`: left, pooled PSNR per D4 element for the six runs; right, the paired differences
  F_aug − Fb_aug, F − Fb and F_aug − L_aug per element with 95% CIs and the +0.10 dB bar.
- `figures/scorer/<run>_q50.png`: the median-PSNR slice of each run (per-step density, samples, cumulative mask,
  zero-filled image, reconstruction, error map).

## Next steps

1. Readout c, the rotation probe (criterion 1).
2. Score L's upright mask and L_aug's mask on the rotated dev half, with no training. This tests the partial-Fourier
   explanation of L's cost.
3. Score the 200-epoch, lr 5e-4 reruns (F_4_s42_d4long_tF, Fb_4_s42_d4long_tF; jobs 3344895, 3344896) on the upright
   and transformed dev halves, check their convergence, and re-read criterion 2.
4. Seed 43 waits on the owner's decision after readout c and the reruns.

## Reproduce

Run `bash reports/multistep_adaptivity__d4_augmentation/run.sh` from the repo root. It needs no GPU: it reads
`scores/`, `scores_d4/` and `logs/` in this folder. Set `SCORER_FIGURES` to the scorer's `figures/` folders to redraw
`figures/scorer/`. Check the folder with
`python scripts/report_manifest.py check reports/multistep_adaptivity__d4_augmentation`.
