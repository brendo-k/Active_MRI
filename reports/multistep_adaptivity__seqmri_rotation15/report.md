# Does SeqMRI's multi-step sampler turn its mask with a tilted head on multicoil FLAIR? (2026-12-17)

| | |
|---|---|
| Code | results produced at `e8c7e85` (rotation15: run.sh; convergence check in rot15_figures.py); branch `exp/multistep_adaptivity__seqmri_rotation15` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 96 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |
| Training commit | not recorded for these runs (they predate `run_info.json`) |

**Status: parked.** Verdict (user, 2026-12-17): park.
Branch: `exp/multistep_adaptivity__seqmri_rotation15` @ `db9128b`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__seqmri_rotation15 exp/multistep_adaptivity__seqmri_rotation15`

- **Branch:** `exp/multistep_adaptivity__seqmri_rotation15`. Proposal `bf990d4` (frozen). Training run states:
  - run state 2 `0360c91`: the three frozen arms (CoreHPC jobs 3403920–22);
  - run state 3 `0275b81`: F at sampler lr 1e-5 (job 3461956);
  - run state 4 `6b60cd0`: F at 1e-6 and LOUPE logits at 1e-4 / 1e-5 (jobs 3550689–91);
  - run state 5 `7f942e6`: random-mask warm-up (jobs 3556842–43).

  Job list: `jobs.txt`. Analysis `60b48ed`, `e8c7e85`.
- **Proposal vs outcome** (seed 42, tilted dev half, 307 slices, 20 volumes):

  | # | Frozen criterion | Number [95% CI] | Verdict |
  |---|---|---|---|
  | 1 | Final-step w gap F − Fb, pooled over ±7.5° / ±15°, ≥ +0.3 with CI above 0 (guard: F's ⟨d,d⟩ at 15° ≥ 25% of F_lrs's) | **+0.131 [+0.106, +0.149]**; guard 0.91 (readable) | **not met** |
  | 2 | F − Fb PSNR ≥ +0.10 dB, CI above 0 | **+0.412 [+0.209, +0.672] dB** | met on paper; carried by a weak twin (below) |
  | 2, secondary | F − L PSNR | +0.063 [−0.096, +0.261] dB | tie |
  | 3 | Fail: CI entirely below +0.10 dB and w gap < 0.3 | — | not triggered; criterion 2's pass is explained by the twin, so **inconclusive leaning fail** |

- **Recommendation (12-06, unchanged): park.** Tilt training did not make F's mask turn more than upright training
  did. F's PSNR lead over its twin comes from a twin that learned nothing from tilt training, and F ties LOUPE.

## Question

The SeqMRI paper's teaser shows its sampler turning the mask with a tilted head. Does our 4-step SeqMRI sampler (F) do
that on multicoil FLAIR when every training and val slice is turned by a fixed angle in ±15°? That is a case the
scanner header cannot capture.
- **The adaptivity test:** F against its data-blind twin (Fb), which is the same sampler but never reads the data.
- **The practical comparison:** F against one-step LOUPE (L).

Conventions:
- **PSNR / SSIM:** inside the apodized metric mask, paired per slice.
- **CIs:** 95% volume-cluster bootstrap with 10,000 draws. The proposal said 2,000; the CI bounds move by less than
  0.01 dB.
- **"w":** how far a step's sampling density turns with the head (the proposal's readout b): 0 means it stays put,
  1 means it turns fully.
- **"Swap cost":** the PSNR lost when a slice is reconstructed with a trajectory drawn on a different slice. It
  measures how much F's draws depend on its own data.

## Runs compared

All runs: FLAIR tier F (339 training volumes), R = 8, 10 × 10 calibration centre, 6 × 18 E2E VarNet, 100 epochs,
lr 1e-3 with ×0.1 at epoch 90, batch 16, Muon + LayerNorm, seed 42. Checkpoints are `last_model.pt` under
`checkpoints/<run>` (symlinks to `/export/scratch/bkadota/seqmri_rotation15_sync/runs`, `lrb_r8_sync/runs`).

| Label | Run | What | Tilted dev PSNR, dB | SSIM |
|---|---|---|---|---|
| F | `F_4_s42_rot15_tF` | 4-step SeqMRI sampler, tilt-trained, sampler lr 1e-4 (frozen) | 33.757 | 0.9029 |
| Fb | `Fb_4_s42_rot15_tF` | F's data-blind twin, tilt-trained (frozen) | 33.345 | 0.8966 |
| L | `L_1_s42_rot15_tF` | one-step LOUPE, tilt-trained, logits lr 1e-3 (frozen) | 33.694 | 0.8989 |
| F_up | `F_4_s42_lrs_tF` | F trained upright (lr_bias F_lrs), scored tilted (reference) | 33.585 | 0.9012 |
| Fb_up | `Fb_4_s42_lrs_tF` | Fb trained upright, scored tilted (reference) | 33.368 | 0.8987 |
| L_up | `L_1_s42_fscr1_tF` | LOUPE trained upright (fscr1), scored tilted (reference) | 33.389 | 0.8954 |
| F_1e5 | `F_4_s42_rot15_lrs1e5` | F, sampler lr 1e-5 (exploratory) | 33.868 | 0.9045 |
| F_1e6 | `F_4_s42_rot15_lrs1e6` | F, sampler lr 1e-6 (exploratory) | 33.810 | 0.9025 |
| L_1e4 | `L_1_s42_rot15_lrs1e4` | LOUPE, logits lr 1e-4 (exploratory) | 33.589 | 0.8974 |
| L_1e5 | `L_1_s42_rot15_lrs1e5` | LOUPE, logits lr 1e-5 (exploratory) | 32.933 | 0.8890 |
| F_1e5_warm | `F_4_s42_rot15_lrs1e5_mixdecay` | F_1e5 + random-mask warm-up: 25% of batches use a flat mask, decaying to 0 by epoch 30 (exploratory) | 33.881 | 0.9044 |
| L_warm | `L_1_s42_rot15_mixdecay` | LOUPE + the same warm-up (exploratory) | 33.729 | 0.8993 |

Every run passes the scorer's guards:
- sampled fraction 0.1250 ± 0.0002 of acquired k-space;
- pooled SSIM ≥ 0.80 (0.889–0.905);
- no draws outside the acquired region.

## Methods

1. **Training** (CoreHPC, `scripts/launch/hpc/multistep_adaptivity__seqmri_rotation15/train.sbatch`):
   - `datasets.rotation_max_deg=15`: every slice is turned by its own fixed angle (crc32 of file and slice) with a
     three-shear Fourier rotation of the coil images.
   - Rotated-in image corners are filled with the slice's own coil-covariance noise.
   - k-space is zeroed outside one fixed region: the acquired rectangle intersected with its ±15° rotations (81.7% of
     the rectangle).
2. **Scoring** (`scripts/eval/eval_multistep_adaptivity.py score`): the dev half of FLAIR val, each slice at its fixed
   angle, 2 draws.
   - The 9 tilt-trained runs were scored inside their CoreHPC jobs (`scores/`).
   - The 3 upright controls were scored locally with `--rotation-max-deg 15` (`controls_rot15/`).
   - Swap cost (F runs only): reconstruct with a trajectory drawn on another slice of the same condition.
3. **Readouts and contrasts** (`analysis/rot15_summary.py` → `results/summary.{json,md}`):
   - paired per-slice differences;
   - per acquisition stratum (scanner, field, coils, grid fill) and per protocol: the 1.5 T Aera 198-line, 640-readout
     FLAIR protocol against the rest.
4. **Rotation probe** (readout b, `analysis/rotation_probe.py` → `rotation/`, `figures/rotation_probe.png`):
   - Each upright dev slice is turned to ±7.5° and ±15°, and every step's density is drawn again.
   - With p the density on the upright slice, q the density on the turned slice, and R_θ p the upright density turned
     by interpolation (all standardized over the region outside the calibration centre):
     d = z(R_θ p) − z(p), and w = ⟨z(q) − z(p), d⟩ / ⟨d, d⟩.
   - Pooled over slices and angles.
5. **Teaser recreation** (`teaser/`): F and Fb scored with every slice at −15° and at +15°, with per-step panels.
6. **Spacing diagnostics** (exploratory, `analysis/spacing_diagnostics.py` → `spacing/`, `figures/spacing_masks.png`;
   96 dev slices):
   - g1: 1-px pair correlation of the final mask against its own local density. 1 = independent draws, < 1 =
     neighbours avoided.
   - Exclusion: a later step's probability next to earlier samples, over its local mean.
   - Loss gradient by distance to the nearest sample.
   - Whether the sampler's U-Net can fit "density, but zero next to sampled points".
7. **Curves and panels** (`analysis/rot15_figures.py`):
   - trainer validation PSNR and losses from the slurm logs;
   - the proposal's convergence check (`results/convergence.json`);
   - each run's median-PSNR scorer panel.

## Results

### Frozen arms (`results/summary.md`)

| Contrast | PSNR, dB [95% CI] | SSIM [95% CI] |
|---|---|---|
| F − Fb (criterion 2) | **+0.412 [+0.209, +0.672]** | +0.0063 [+0.0005, +0.0131] |
| Fb − L | −0.349 [−0.439, −0.279] | −0.0023 [−0.0048, −0.0003] |
| F − L | +0.063 [−0.096, +0.261] | +0.0040 [+0.0001, +0.0086] |
| F − F_up (tilt training) | +0.172 [+0.144, +0.199] | +0.0016 |
| Fb − Fb_up (tilt training) | −0.023 [−0.285, +0.188] | −0.0021 |
| L − L_up (tilt training) | +0.304 [+0.243, +0.360] | +0.0035 |
| F_up − Fb_up (both upright-trained, scored tilted) | +0.217 [+0.173, +0.265] | +0.0026 |
| F_up − L_up (both upright-trained, scored tilted) | **+0.196 [+0.072, +0.350]** | +0.0058 |

- **Why criterion 2 passes:** Fb trails LOUPE by 0.35 dB, and tilt training gave it nothing (−0.02 dB), while it gave
  F +0.17 dB and LOUPE +0.30 dB.
- **Upright-trained models on tilted slices:** F leads LOUPE by +0.20 dB, a tilt neither had seen. Once both are
  tilt-trained, LOUPE catches up and the gap closes to +0.06 dB.

### Does the mask turn? (`rotation/summary.json`, `figures/rotation_probe.png`)

| Run | w per step 1 / 2 / 3 / 4 (pooled over angles) | Final-step w [95% CI] | PSNR at 0° / 15°, dB |
|---|---|---|---|
| F (tilt-trained) | 0.476 / 0.700 / 0.710 / 0.697 | 0.697 [0.688, 0.706] | 33.83 / 33.60 |
| Fb (tilt-trained) | 0.000 / 0.368 / 0.510 / 0.567 | 0.567 [0.548, 0.590] | 33.42 / 33.16 |
| F_up (upright) | 0.474 / 0.703 / 0.701 / 0.661 | 0.661 [0.652, 0.671] | 33.69 / 33.36 |
| Fb_up (upright) | 0.000 / 0.420 / 0.536 / 0.548 | 0.548 [0.539, 0.559] | 33.50 / 33.10 |
| L / L_up | 0 (one fixed map) | 0 | 33.77 / 33.51, 33.50 / 33.16 |
| F_1e5 | 0.356 / 0.637 / 0.718 / 0.691 | 0.691 [0.684, 0.698] | 33.94 / 33.70 |

| Gap in final-step w | Value [95% CI] |
|---|---|
| F − Fb (criterion 1) | **+0.131 [+0.106, +0.149]** |
| F_up − Fb_up | +0.113 [+0.099, +0.126] |
| F_1e5 − Fb | +0.124 [+0.105, +0.138] |

- **F's mask does turn:** step 1 already turns about halfway (w ≈ 0.47), reading the tilt from the 10 × 10 centre.
  But it turned as much when trained upright.
- **The twin turns too (w ≈ 0.55):** it never reads the data, so this comes from its own earlier draws, which were
  taken on the turned slice. That leaves F a gap of only +0.13, well short of the +0.3 bar.
- **Lower sampler lr:** 1e-5 turns no further.

### Exploratory arms

| Contrast | PSNR, dB [95% CI] |
|---|---|
| F_1e5 − F (sampler lr 1e-5 vs 1e-4) | +0.111 [+0.081, +0.138] |
| F_1e6 − F_1e5 | −0.057 [−0.083, −0.033] |
| F_1e5 − L | **+0.174 [+0.031, +0.356]** |
| L_1e4 − L (LOUPE logits lr 1e-4 vs 1e-3) | −0.105 [−0.170, −0.027] |
| L_1e5 − L | −0.760 [−0.932, −0.556] |
| F_1e5 − L_1e4 | +0.279 [+0.182, +0.394] |
| L_warm − L (random-mask warm-up) | +0.035 [+0.009, +0.066] |
| F_1e5_warm − F_1e5 | +0.013 [−0.001, +0.028] |
| F_1e5_warm − L_warm | +0.152 [+0.034, +0.302] |

- **Sampler lr:** 1e-5 is the best of the three tried for F.
- **LOUPE logits lr:** lowering it hurts LOUPE. At 1e-5 its mask stays nearly uniform (g1 0.90, below).
- **Warm-up:** worth +0.035 dB to LOUPE and nothing to F.
- **Swap cost:** F's draws depend on its data about as much in every variant: +0.167 (F), +0.172 (F_1e5), +0.146
  (F_1e6), +0.179 dB (F_1e5_warm). For comparison, upright-trained F_up costs +0.191 dB on the same tilted slices.

### By acquisition stratum (`results/summary.md`)

| PSNR, dB [95% CI] (volumes) | F − L | F_1e5 − L | F_up − L_up |
|---|---|---|---|
| Aera 1.5 T, 198 lines, 640 readout (3) | **+0.92 [+0.62, +1.31]** | **+0.97 [+0.65, +1.32]** | +0.83 [+0.60, +1.18] |
| other protocols (17) | −0.10 [−0.14, −0.05] | +0.03 [−0.00, +0.06] | +0.08 [+0.03, +0.13] |
| 1.5 T (6) | +0.50 [+0.13, +0.91] | +0.55 [+0.18, +0.94] | +0.53 [+0.25, +0.84] |
| 3 T (14) | −0.12 [−0.16, −0.08] | +0.01 [−0.02, +0.05] | +0.05 [+0.00, +0.10] |
| narrow grid (9) | +0.31 [+0.02, +0.65] | +0.40 [+0.13, +0.71] | +0.43 [+0.23, +0.66] |
| full grid (11) | −0.14 [−0.18, −0.09] | −0.01 [−0.03, +0.01] | +0.01 [−0.02, +0.03] |
| 4-coil TrioTim (3) | −0.01 [−0.10, +0.11] | +0.07 [+0.01, +0.16] | +0.19 [+0.12, +0.30] |

- **Where F's lead sits:** with or without tilt, it is the three dev volumes of the right-heavy Aera protocol. There,
  F picks the k-space side from the acquired extent (`reports/multistep_adaptivity__phase_fov_geometry/report.md`).
- **On the other 17 volumes:** F ties or trails LOUPE.
- **F − Fb** follows the same split: +1.53 dB on that protocol, +0.21 dB elsewhere.

### Spacing (exploratory; `spacing/masks.json`, `spacing/gradient.json`, `spacing/fit.json`)

| Run | g1, final mask (1 = independent) | Exclusion, steps 2 / 3 / 4 (1 = none) |
|---|---|---|
| F, lr 1e-4 | 0.58 | 0.14 / 0.21 / 0.48 |
| F, lr 1e-5 | 0.53 | 0.03 / 0.08 / 0.17 |
| F, lr 1e-6 | 0.66 | 0.17 / 0.23 / 0.30 |
| Fb, lr 1e-4 | 0.49 | 0.32 / 0.44 / 0.50 |
| L, lr 1e-3 / 1e-4 / 1e-5 | 0.50 / 0.85 / 0.90 | — |

- **What exclusion shows:** F learns to avoid locations next to its earlier samples; at lr 1e-5, 3–17% of the local
  mean probability is left there.
- **The loss gradient does reward spacing:** in F, Fb and L, unsampled locations 1 px from a sample get +0.10 to +0.21
  of a standard deviation in −dL/dm, against +0.30 to +0.39 at 2–3 px.
- **The network is not the bottleneck:** a fresh U-Net fits "density, but zero next to sampled points" in about
  300–1,000 steps at lr 1e-3, and the trained one drops exclusion from 0.10 to 0.003.
- **No location ever reaches p > 0.99.**

This led to the selection-rule study (`reports/multistep_adaptivity__spaced_deterministic_draw/report.md`).

### Convergence (`results/convergence.json`, trainer validation PSNR)

| Run | Slope, epochs 60–90 (dB / 10 epochs) | Gain at lr step (dB) | Slope, epochs 91–100 (dB / 10 epochs) |
|---|---|---|---|
| F | +0.026 | +0.053 | +0.030 |
| Fb | −0.026 | +0.003 | −0.048 |
| L | +0.003 | +0.040 | −0.023 |
| F_1e5 | +0.037 | +0.047 | +0.010 |

- **F is still rising** slowly at epoch 100.
- **Fb declines** from about epoch 40, so the twin is overfitting, not unconverged.

## Conclusions

- **Criterion 1 fails.** Tilt training did not make F's mask turn more than its twin's: the gap is +0.13 against a
  +0.3 bar, and +0.11 when both were trained upright.
- **F's first step reads the tilt from the calibration centre** (w ≈ 0.47), with or without tilt training.
- **Criterion 2 passes on paper only.** F − Fb = +0.41 dB, but Fb trails LOUPE by 0.35 dB and learned nothing from
  tilt training, so most of the gap is a weak twin. F − L = +0.06 dB, a tie.
- **On one seed, F_1e5 (sampler lr 1e-5) leads LOUPE by +0.17 dB [+0.03, +0.36].** Like every F lead in this line,
  it sits on the three right-heavy Aera-protocol volumes (+0.97 dB) and is about 0 elsewhere. That protocol finding is
  explained in `reports/multistep_adaptivity__phase_fov_geometry/report.md`; it is not tilt adaptivity.
- **Upright-trained, F handles an unseen tilt better than LOUPE** (+0.20 dB [+0.07, +0.35]). Hypothesis, untested:
  F's per-slice first step makes it more robust to distribution shift, which a single fixed map cannot be.
- **Lowering LOUPE's logits lr hurts it, and the warm-up adds +0.035 dB.** Neither changes the picture.

## Caveats

- **One seed (42).**
  - The proposal noted 0.3–0.5 dB spread for joint sampler + VarNet training. The later seed-spread study measured
    about 0.05 dB for LOUPE (`reports/loupe_training__seed_spread_r8/report.md`); F's spread is unknown.
  - Seed 43 for F / Fb was not run.
- **Everything after run state 2 was chosen after seeing the frozen results:** the lr arms, warm-up, spacing
  diagnostics, per-protocol split and the convergence table. Their contrasts are exploratory.
- **The twin can see the tilt through its own earlier draws,** because those draws were taken on the turned slice
  (w 0.55). The proposal anticipated this. It makes criterion 1 a stricter test than "does the mask turn at all".
- **The upright controls are out of distribution on tilted slices.** They never saw a tilt or the fixed k-space
  region.
- **The per-protocol stratum has 3 volumes.** Strata with 1–3 volumes give degenerate CIs.
- **Mixed provenance:**
  - The 9 tilt-trained runs were scored in their CoreHPC jobs at their run states.
  - The controls and teaser were scored at `60822fd`, and the probe at `e9f4444` / `6b60cd0`.
  - The probe script changed by 3 lines between them (adding `F_1e5`).
  - The `masks` spacing output was rerun at `60b48ed` and is identical to its first run, plus `F_1e6`.
- **Rerunning `L_1_s42_fscr1_tF` needs the local config copy:** its config under `runs_local/` was repointed to local
  data.
- **wandb:** the CoreHPC runs were logged offline. The local control-scoring wandb logs were moved out of this folder to `/export/scratch/bkadota/seqmri_rotation15_sync/wandb_local/controls_rot15`.

## Figures

- `figures/training_curves.png`: trainer validation PSNR (tilted, own draw), train and validation L1 per epoch, all 9
  tilt-trained runs.
- `figures/recon_<run>.png`: each run's median-PSNR tilted dev slice. Per step: what was seen, the sampling map, the
  loss gradient, the new samples and the mask so far, then the zero-filled image, the reconstruction and the |error|
  map. The 3 controls are included.
- `figures/rotation_probe.png`: w per step and angle for F, Fb, the upright references and F_1e5, plus an example
  slice's densities at −15°, 0° and +15°.
- `teaser/figures/{F,Fb}_4_s42_rot15_tF_at{-15,15}/brain_q*.png`: the teaser recreation. The same slices at −15° and
  +15°, per-step masks, reconstructions and error maps.
- `figures/spacing_masks.png`: mean per-step sampling maps, an example slice and its masks for the spacing runs.

## Next steps

1. **No seed 43** for this design. The tilt question is answered (no gain in turning over the twin).
2. **The useful leftovers have moved:**
   - spacing → `reports/multistep_adaptivity__spaced_deterministic_draw/` (merged);
   - F's protocol lead → `exp/multistep_adaptivity__extent_routed_loupe` (E2).
3. **Optional:** rescore upright checkpoints under unseen shifts (tilt, field, coil drop) as a robustness readout for
   F against LOUPE.
4. **Use sampler lr 1e-5** for any further F training.

## Reproduce

`bash reports/multistep_adaptivity__seqmri_rotation15/run.sh` from the repo root.
- **Needs:**
  - the synced runs and slurm logs in `/export/scratch/bkadota/seqmri_rotation15_sync`;
  - the upright controls in `/export/scratch/bkadota/lrb_r8_sync/runs` and
    `/export/scratch/bkadota/multistep_adaptivity_sync/runs`;
  - GPU 1.
- **Scripts:**
  - `scripts/eval/eval_multistep_adaptivity.py`
  - `scripts/launch/hpc/multistep_adaptivity__seqmri_rotation15/train.sbatch`
  - `reports/multistep_adaptivity__seqmri_rotation15/analysis/rotation_probe.py`
  - `reports/multistep_adaptivity__seqmri_rotation15/analysis/spacing_diagnostics.py`
  - `reports/multistep_adaptivity__seqmri_rotation15/analysis/rot15_summary.py`
  - `reports/multistep_adaptivity__seqmri_rotation15/analysis/rot15_figures.py`
- **Check:** `python scripts/report_manifest.py check reports/multistep_adaptivity__seqmri_rotation15`.
