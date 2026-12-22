# Does SeqMRI's sampler adapt to a ±15° tilt in the paper's own setting? (2026-12-22)

| | |
|---|---|
| Code | results produced at `ff5e116` (analysis: strata by stem and scanner, numeric bin order, mask sidedness, figure titles); branch `exp/multistep_adaptivity__seqmri_paper_replication` |
| Metric mask | **full_image**: no mask: the whole image, as the SeqMRI paper scores single-coil knee (skimage SSIM / PSNR, data range = target max); not comparable to apodized- or legacy-mask numbers |
| Runs | 11 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 72 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-22): park.
Branch: `exp/multistep_adaptivity__seqmri_paper_replication` @ `32523e2`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__seqmri_paper_replication exp/multistep_adaptivity__seqmri_paper_replication`

Why: the frozen tilt criterion (1) is not met, and the unturned-threshold probe shows F follows the tilt only +0.02 beyond the wrong-way control at the final step; F's +0.12 SSIM / +0.32 dB over its twin is real but not tilt-following, and the upright anchor sits 3.9 SSIM points above the paper with the V1 guard not run.

- **Branch:** `exp/multistep_adaptivity__seqmri_paper_replication`. Proposal `1cc2b84` (frozen). Run states:
  - run state 1 `bf71b09`: port, emulated single-coil build (CoreHPC job 3751408);
  - run state 2 `c5e13ef`: FFT-axis fix in the port, scorer, tests (before any training);
  - run state 3 `7093348`: FLAIR turning ceiling;
  - run state 4 `5245ab3`: local launcher; all 11 runs trained from this commit on the lab server (GPUs 1-3, 12-18 to 12-19; the CoreHPC jobs never started and were cancelled);
  - run state 5 `bd18bda`: probe with unturned thresholds and a −θ control, strata script.

  Analysis `0c91801`, `ff5e116`. Job list: `jobs.txt`.
- **Proposal vs outcome** (test split, 49 volumes, 1,851 slices, every slice tilted by its paper angle; SSIM ×100 and PSNR are the paper's per-slice full-image metrics; [95% volume-cluster bootstrap]):

  | # | Frozen criterion | Number | Verdict |
  |---|---|---|---|
  | 1 | Final-step w gap F − Fb ≥ 0.3 (mean of 3 seeds) and ≥ 0.2 in every seed | −0.03, −0.04, −0.04 (F 0.76 / 0.71 / 0.77, Fb 0.79 / 0.75 / 0.82) | **not met**; the frozen probe cannot pass here (below) |
  | 2a | F − Fb SSIM > 0, interval above 0, in all 3 seeds | +0.10 [+0.09, +0.12], +0.11 [+0.09, +0.13], +0.13 [+0.12, +0.15] | **met** |
  | 2b | F − L SSIM (mean of seeds) > 0, interval above 0 | +0.26 [+0.23, +0.29] | **met** |
  | V1 | Validity: L_up within 2 SSIM points of the paper's 90.60 | 94.53 (+3.93) | **not met** |
  | V2 | Validity: F_up − L_up same sign as the paper's +0.47 | +0.31 [+0.26, +0.36] | met |

  Under the proposal's own rule, criterion 1 not met means "the teaser does not replicate here; park". The validity
  failure (V1) also triggers the proposal's guard: compare against the original code in an old-torch environment before
  reading the tilt arms. That comparison has **not** been run.
- **Recommendation:** park. Criterion 2 shows a real F − Fb gain (+0.12 SSIM, +0.32 dB, every seed), but the probe with
  unturned thresholds (a stated addition) shows F's mask follows the tilt only slightly (aligned − wrong-way +0.02 at
  the final step), so the gain is not tilt-following. The anchor sits 3.9 SSIM points above the paper.

## Question

Does the SeqMRI paper's 4-step sampler (F) turn its k-space mask with a per-slice tilt of ±15° in the paper's own setting
(single-coil knee, 128 × 128, U-Net, SSIM loss), and does that pay against a data-blind twin (Fb) and LOUPE (L)? How
much could turning a mask with the tilt be worth at all, here and on our multicoil FLAIR? This follows
`reports/multistep_adaptivity__seqmri_rotation15/report.md` (parked), where on FLAIR F's mask turned only +0.13 more than its twin's.

Conventions: SSIM ×100 and PSNR (dB) are per slice on the whole 128 × 128 magnitude image (skimage, data range = target
max), as the paper scores; they are not comparable to our apodized-mask numbers. "Tilted" means each slice's k-space is
turned by its fixed paper angle (uniform ±15°, `np.random.seed(42)` over the dataset order). Masks are shown with DC in
the middle.

## Runs compared

All 11 runs: R = 8, 16 × 16 centre preselected, SSIM loss, Adam, lr × 0.5 every 10 epochs, 50 epochs, batch 16,
best-on-val checkpoint (as the paper). Checkpoints in `~/data/seqmri_checkpoints/seqmri_paper_replication/<run>/`.

| Run | Model | lr | Training slices | Seeds | Best epoch | Test SSIM ×100 | Test PSNR (dB) |
|---|---|---|---|---|---|---|---|
| F_s4x_rot | SeqMRI, T = 4 steps, sampler reads the data (paper method) | 5e-5 | tilted | 42, 43, 44 | 22, 31, 30 | 95.03-95.05 | 36.34-36.43 |
| Fb_s4x_rot | F's data-blind twin: sampler input is a fixed tensor | 5e-5 | tilted | 42, 43, 44 | 21, 21, 25 | 94.90-94.94 | 36.02-36.16 |
| L_s4x_rot | LOUPE: one learned mask for every slice, + U-Net | 1e-3 | tilted | 42, 43, 44 | 48, 44, 48 | 94.77-94.79 | 36.51-36.59 |
| F_s42_up | F, upright anchor | 5e-5 | upright | 42 | 30 | 94.83 (upright test) | 36.59 |
| L_s42_up | L, upright anchor | 1e-3 | upright | 42 | 47 | 94.53 (upright test) | 36.80 |
| L_fscr1 | FLAIR LOUPE + VarNet from `seqmri_rotation15` (upright) | | upright | 42 | last | 33.39 dB (FLAIR dev half, apodized mask) | |

Paper (upright, 8×): LOUPE 90.60, SeqMRI 91.07 SSIM ×100. The mask budget holds at 0.125 in every run.

Data: emulated single-coil knee (`scripts/seqmri_paper/build_esc_knee.py`; per slice, complex coil weights fitted by
least squares to the RSS image, Tygert & Zbontar arXiv 1811.08026). 973 train volumes (34,742 slices), the paper's 48 val
and 49 test volumes. Median imaginary energy share 3.9% (train), median fit residual 18%; normalisation by our own train
mean |k| = 8.65e-6 (the paper's constant is 7.07e-7). Turning the stored 192 × 192 block matches turning the full
k-space to 4.5e-11. The test split is all 3T: Skyra 39 volumes, Biograph mMR 9, Prisma 1; PD 24, PDFS 25.

## Methods

1. **Scores** (`scripts/seqmri_paper/evaluate.py score`): every test slice at its paper angle (or upright for the
   anchors), one mask draw per slice, paper metrics per slice.
2. **Paired contrasts** (`scripts/seqmri_paper/summarize.py`): per-slice differences between arms of the same seed,
   averaged; 95% interval from a volume-cluster bootstrap (resample the 49 test volumes with replacement, 10,000 draws).
   "Mean of seeds" averages the three per-seed differences per slice first. Strata: PD / PDFS, scanner, |tilt| bin
   (labels from the raw headers, `scripts/seqmri_paper/knee_strata.py`).
3. **Rotation probe w** (`evaluate.py probe`): each test slice is run upright and turned by −15°, −7.5°, +7.5°, +15°.
   For each step, p is the upright sampling density, q the turned one, R p the upright density turned by the same angle,
   z a standardisation over the annulus 12-60 pixels from the centre. d = z(R p) − z(p); w = ⟨z(q) − z(p), d⟩ / ⟨d, d⟩
   (0: the density stays put; 1: it turns fully with the slice). Pooled as sum over sum.
   - *Frozen version*: the random draw thresholds are turned with the slice.
   - *Added version (stated addition, 2026-12-22)*: the thresholds stay unturned, and w_anti uses R_{−θ} p (the same
     size of turn, the wrong way). A data-blind sampler then scores w = w_anti = 0 exactly; aligned − anti separates
     following the tilt from reacting to any change of input.
4. **Turning ceiling** (`evaluate.py ceiling`), training-free: L_s42_up on tilted test slices with its probability map
   kept (fixed), turned by the slice's angle (aligned), or turned by −angle (anti), all drawn with the same unturned
   thresholds. aligned − anti is what following the tilt is worth; aligned − fixed is the net of any turn. The same
   contrast on FLAIR (`scripts/seqmri_paper/flair_ceiling.py`): L_fscr1 on the tilted dev half (307 slices, 20 volumes,
   2 draw seeds). The anti control is a stated addition: the frozen readout was turned − fixed.
5. **Mask sidedness** (`summarize.py`): share of a final mask's samples outside the centre square that fall in the top
   half of centred k-space, on the 3 example slices per run (0.5 = balanced).
6. **Figures** (`scripts/seqmri_paper/figures.py`).

## Results

**Arms on tilted test slices.** F beats its data-blind twin in every seed on both metrics; against LOUPE it wins SSIM
(the training loss) and loses PSNR.

| Contrast | s42 | s43 | s44 | Mean of seeds |
|---|---|---|---|---|
| F − Fb, SSIM ×100 | +0.10 [+0.09, +0.12] | +0.11 [+0.09, +0.13] | +0.13 [+0.12, +0.15] | +0.12 [+0.10, +0.13] |
| F − Fb, PSNR (dB) | +0.38 [+0.34, +0.42] | +0.26 [+0.24, +0.29] | +0.32 [+0.28, +0.35] | +0.32 [+0.30, +0.35] |
| F − L, SSIM ×100 | +0.26 [+0.23, +0.28] | +0.28 [+0.25, +0.31] | +0.24 [+0.21, +0.28] | +0.26 [+0.23, +0.29] |
| F − L, PSNR (dB) | −0.09 [−0.14, −0.04] | −0.16 [−0.23, −0.10] | −0.25 [−0.30, −0.20] | −0.17 [−0.22, −0.12] |
| Fb − L, SSIM ×100 | +0.15 [+0.12, +0.18] | +0.17 [+0.14, +0.20] | +0.11 [+0.08, +0.14] | +0.14 [+0.12, +0.17] |
| Fb − L, PSNR (dB) | −0.47 [−0.52, −0.43] | −0.43 [−0.49, −0.37] | −0.57 [−0.60, −0.53] | −0.49 [−0.53, −0.45] |

Seed spread is small: L 0.02 SSIM points and 0.08 dB, F 0.02 points and 0.09 dB.

**By stratum (mean of seeds).** F − Fb holds in every stratum and does not grow with the tilt, which a tilt-following
gain would.

| Stratum | Volumes / slices | F − Fb SSIM ×100 | F − Fb PSNR (dB) | F − L SSIM ×100 | F − L PSNR (dB) |
|---|---|---|---|---|---|
| PD | 24 / 929 | +0.12 [+0.10, +0.14] | +0.36 [+0.32, +0.40] | +0.30 [+0.27, +0.34] | −0.10 [−0.17, −0.03] |
| PDFS | 25 / 922 | +0.11 [+0.09, +0.13] | +0.28 [+0.26, +0.31] | +0.22 [+0.18, +0.25] | −0.24 [−0.30, −0.18] |
| Skyra | 39 / 1,464 | +0.12 [+0.11, +0.13] | +0.33 [+0.30, +0.35] | +0.27 [+0.24, +0.29] | −0.15 [−0.20, −0.11] |
| Biograph mMR | 9 / 349 | +0.10 [+0.07, +0.14] | +0.32 [+0.25, +0.39] | +0.23 [+0.15, +0.34] | −0.21 [−0.38, −0.03] |
| Prisma | 1 / 38 | +0.09 | +0.19 | +0.22 | −0.37 |
| \|tilt\| 0-5° | 49 / 614 | +0.11 [+0.09, +0.12] | +0.31 [+0.28, +0.34] | +0.22 [+0.19, +0.24] | −0.23 [−0.29, −0.17] |
| \|tilt\| 5-10° | 49 / 593 | +0.12 [+0.10, +0.13] | +0.33 [+0.29, +0.38] | +0.26 [+0.22, +0.29] | −0.17 [−0.24, −0.10] |
| \|tilt\| 10-15° | 49 / 644 | +0.13 [+0.11, +0.14] | +0.32 [+0.29, +0.35] | +0.30 [+0.27, +0.34] | −0.11 [−0.16, −0.06] |

**Upright anchors (seed 42).** The sign of the paper's SeqMRI-over-LOUPE gain reproduces at two thirds of its size; the
absolute level does not.

| | SSIM ×100 | PSNR (dB) |
|---|---|---|
| L_s42_up, upright test | 94.53 (paper 90.60) | 36.80 |
| F_s42_up, upright test | 94.83 (paper 91.07) | 36.59 |
| F_up − L_up, upright test | +0.31 [+0.26, +0.36] (paper +0.47) | −0.20 [−0.25, −0.16] |
| F_up − L_up, tilted test | +0.28 [+0.19, +0.37] | −0.20 [−0.26, −0.14] |

**Rotation probe.** With turned thresholds (frozen) the blind twin scores w ≈ 0.8 at the final step, so criterion 1
(F − Fb ≥ 0.3) would need w ≈ 1.1. With unturned thresholds the twin is 0 by construction, and F follows the tilt only a
little beyond the wrong-way control.

| Step | F w, frozen (turned thresholds) | Fb w, frozen | F w, unturned | F w_anti, unturned | F aligned − anti, unturned |
|---|---|---|---|---|---|
| 1 | 0.21 / 0.29 / 0.26 | 0.00 / 0.00 / 0.00 | 0.21 / 0.29 / 0.26 | 0.13 / 0.20 / 0.17 | +0.08 / +0.10 / +0.09 |
| 2 | 0.75 / 0.77 / 0.82 | 0.59 / 0.53 / 0.63 | 0.15 / 0.12 / 0.14 | 0.10 / 0.08 / 0.08 | +0.05 / +0.05 / +0.05 |
| 3 | 0.82 / 0.84 / 0.86 | 0.75 / 0.70 / 0.78 | 0.15 / 0.13 / 0.14 | 0.11 / 0.10 / 0.10 | +0.03 / +0.03 / +0.04 |
| 4 (final) | 0.76 / 0.71 / 0.77 | 0.79 / 0.75 / 0.82 | 0.20 / 0.22 / 0.21 | 0.18 / 0.20 / 0.18 | +0.02 / +0.02 / +0.02 |

Values are seeds 42 / 43 / 44; Fb scores exactly 0 on every unturned-threshold readout. Bootstrap intervals (in
`summary/summary.md`) are ±0.01 or narrower.

**Turning ceiling.** Following the tilt is worth about 6× more here than on FLAIR, and grows with the tilt, but any turn
of a mask the U-Net was trained with costs more than following gains.

| Contrast | Single-coil knee, L_s42_up (1,851 slices) | FLAIR, L_fscr1 (307 slices) |
|---|---|---|
| aligned − anti, PSNR (dB) | +0.28 [+0.24, +0.32] | +0.049 [+0.033, +0.062] |
| aligned − anti, SSIM ×100 | +0.59 [+0.50, +0.67] | +0.10 [+0.06, +0.14] |
| aligned − fixed, PSNR (dB) | −0.93 [−0.99, −0.88] | −0.17 [−0.20, −0.14] |
| aligned − anti at \|tilt\| 0-5 / 5-10 / 10-15°, PSNR (dB) | +0.04 / +0.22 / +0.56 | +0.01 / +0.05 / +0.08 |

On the knee, aligned − anti is +0.39 dB on PD and +0.17 dB on PDFS (intervals in `summary/summary.md`).

**Mask sidedness.** Both sequential arms learned one-sided (partial-Fourier) masks; LOUPE did not.

| Runs | Share of non-centre samples in the top half of k-space |
|---|---|
| F, tilted, s42 / s43 / s44 | 0.87 / 0.75 / 0.67 |
| Fb, tilted, s42 / s43 / s44 | 0.86 / 0.73 / 0.77 |
| L, tilted, 3 seeds | 0.50-0.53 |
| F_s42_up / L_s42_up | 0.86 / 0.52 |

## Conclusions

- **F reads the data and that pays, but not by following the tilt.** F beats its blind twin by +0.12 SSIM points
  and +0.32 dB in every seed and stratum (criterion 2a met). The gain is flat across |tilt| bins, and with unturned
  thresholds F's final-step mask turns only +0.02 more with the tilt than the wrong way.
- **Criterion 1 fails, but the frozen probe could not have passed.** It turns the draw thresholds, and the blind twin
  inherits that turn through its earlier draws (w ≈ 0.8). The unturned probe gives the readable answer: small
  directional following at step 1 (+0.08-0.10), fading to +0.02 by step 4.
- **F's SSIM lead over LOUPE is not a pixel-error lead.** F − L is +0.26 SSIM points but −0.17 dB. Most of it is the
  4-step architecture: the blind twin already gets +0.14 SSIM over L, at −0.49 dB.
- **Turning a mask with the tilt is worth more in this setting than on FLAIR** (+0.28 vs +0.05 dB, +0.56 dB at
  10-15°), but no arm captures it, and a reconstructor trained on one mask loses more (−0.93 dB) when the mask turns.
  Hypothesis, untested: a reconstructor trained with turned masks would keep most of the +0.28 dB.
- **The replication is not validated in absolute terms.** The anchor sits 3.9 SSIM points above the paper; the metric,
  slice set and (absent) noise match the original code. Hypothesis, untested: the emulated data is easier than fastMRI's
  released single-coil files, for example because our least-squares fit to RSS leaves near-real images that the
  sequential arms exploit with one-sided masks.

## Caveats

- **V1 guard not run.** The proposal says to compare against the original code in an old-torch environment if the anchor
  fails, before reading the tilt arms. It was not done; the tilt-arm comparisons above are internal (same data, same
  port) and do not depend on the paper's absolute level, but the port is not independently validated.
- **Stated additions after the freeze:** the unturned-threshold probe with a −θ control; the anti control in both
  ceilings (the frozen readout was turned − fixed, which mixes blur and mismatch); scanner instead of field strength as
  a stratum (the test split is all 3T); the `full_image` metric-mask label in `scripts/report_manifest.py`.
- Only the best-on-val checkpoint was scored; the proposal also asked for the last one. Fb's best epochs are 21-25.
- The sidedness numbers use 3 example slices per run (25th / 50th / 75th SSIM percentile), not the full test set.
- One upright seed per arm; V2's +0.31 has no seed spread.
- The FLAIR ceiling uses the dev half and the apodized metric mask; only its contrasts, not its levels, are set beside
  the knee numbers.
- Recon figures redraw masks with the probe's deterministic thresholds, not the score run's draws, so their per-slice
  numbers differ slightly from the score files.
- Training ran on the lab server, not CoreHPC as proposed (the CoreHPC queue had not started the jobs).

## Figures

- `figures/training_curves.png`: validation SSIM (trainer, whole image, 48 val volumes) and training SSIM per epoch,
  every run; F and Fb converge by epoch ~20, L keeps climbing to 50.
- `figures/recon_1.png`, `recon_2.png`, `recon_3.png`: three tilted test slices (25th / 50th / 75th percentile of
  F_s42_rot's SSIM): target, F / Fb / L recons with |error| ×5, L's mask, and F's and Fb's cumulative masks after each
  step (blue F only, orange Fb only, dark both).
- `figures/probe.png`: w per step for F and Fb, 3 seeds, frozen (turned thresholds) and added (unturned) probes, with
  w_anti.
- `figures/ceiling.png`: knee turning ceiling by |tilt| bin, aligned − anti and aligned − fixed, SSIM and PSNR, 95%
  volume intervals.

## Next steps

1. Run the V1 guard: train the original `cf503ae` LOUPE in an old-torch environment and our port on the same emulated
   data for a few epochs each, and compare, to separate port from data.
2. Settle the data question: download fastMRI's single-coil knee val set (the paper's val and test volumes come from it),
   score L_s42_up and F_s42_up on it, and measure its image realness against our emulation.
3. If tilt adaptivity is still wanted: train L with its map turned by the true angle (an oracle-turn arm) to see whether a
   reconstructor trained with turned masks keeps the +0.28 dB the ceiling shows.

## Reproduce

`bash reports/multistep_adaptivity__seqmri_paper_replication/run.sh` from the repo root. The scripts it calls (`scripts/seqmri_paper/`, the port in `activemri/seqmri_paper/`) are only on the parked branch: run it from a worktree of `exp/multistep_adaptivity__seqmri_paper_replication` (on `main`, `check` reports those five scripts missing; in the branch tip it conforms). Needs the 11 checkpoints
(`~/data/seqmri_checkpoints/seqmri_paper_replication/`, trained by
`scripts/launch/local/multistep_adaptivity__seqmri_paper_replication/train_all.sh` with `scripts/seqmri_paper/train.py`),
the emulated single-coil set from `scripts/seqmri_paper/build_esc_knee.py`, the raw multicoil knee headers for the strata
(CoreHPC), the FLAIR checkpoint `L_1_s42_fscr1_tF`, and one GPU. Check with
`python scripts/report_manifest.py check reports/multistep_adaptivity__seqmri_paper_replication`.
