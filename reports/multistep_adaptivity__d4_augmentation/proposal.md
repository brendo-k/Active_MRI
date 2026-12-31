# Does training on exact 90° rotations and flips make SeqMRI's sampling density follow the scan? (proposal, 2026-11-24)

| | |
|---|---|
| Status | **Frozen 2026-11-24** as the first commit on `exp/multistep_adaptivity__d4_augmentation`. Approved by the owner on 2026-11-24. The success criteria do not change after this commit; any change is stated in the report with its reason. |
| `main` | `70ab8a7`, clean, equal to `origin/main` (pushed 2026-11-24). |

- **Topic / branch / report:** `multistep_adaptivity__d4_augmentation` · `exp/multistep_adaptivity__d4_augmentation` ·
  `reports/multistep_adaptivity__d4_augmentation/`. Roadmap item 3 of `docs/experiments/multistep_adaptivity/`.

## Question

Does training on exact 90° rotations and flips (the 8 symmetries of the square, D4) make the 4-step SeqMRI sampler F
place its samples according to the scan's orientation, as the SeqMRI paper showed for rotated k-space? And does it
change reconstruction quality?

In proposal A (`reports/multistep_adaptivity__seqmri_lr_bias_r8/`), F's density barely followed a 90° rotation of the
input: rotation index w = 0.308 for F_lrs (0 = the density stays put, 1 = it rotates with the anatomy). Two
explanations:
1. nothing in training asks it to: every training scan is upright;
2. the acquired extent (±127 rows × ±98 columns of 320) and the partial-Fourier wedge are fixed in k-space for every
   scan, so the sampler learns a position prior rather than reading the anatomy.

Augmentation rotates the extent and the wedge with the data, so it tests both explanations.

Conventions:
- columns are the phase-encode axis, and DC is index 160 of the 320 × 320 grid;
- PSNR, SSIM and NMSE are the trainer's, inside the apodized per-anatomy metric mask;
- "pooled" means the mean over slices, with each slice's metric normalised by its metric-mask area.

## Control (seed 42, reused)

| Run | What it is | Recipe | Trained at | Local checkpoint |
|---|---|---|---|---|
| F_4_s42_lrs_tF | 4-step SeqMRI sampler, sampler lr 1e-4 (proposal A) | `seqmri_2d`, signed-log input, `sampler.lr=1e-4` | `49be699` | `/export/scratch/bkadota/lrb_r8_sync/runs/` |
| Fb_4_s42_lrs_tF | F's data-blind twin: same sampler, never sees the data | as F, `sampler.data_blind=true` | `49be699` | same |
| L_1_s42_fscr1_tF | one-step LOUPE (fscr1) | `loupe_2d` | `d58087f` | `/export/scratch/bkadota/multistep_adaptivity_sync/runs/` |

Shared settings:
- data: FLAIR tier F, 339 training volumes;
- R = 8, `budget_over=acquired`, 10 × 10 calibration centre;
- recon: 6 × 18 E2E VarNet;
- schedule: 100 epochs, lr 1e-3 with ×0.1 at epoch 90, batch 16, Muon + LayerNorm.

**Rescore check before use.** Each control is rescored on this branch with `eval_multistep_adaptivity.py score`. It is
reused if its pooled PSNR is within ±0.02 dB of its score file and its SSIM is within ±0.001. The score files are
`reports/multistep_adaptivity__seqmri_lr_bias_r8/scores/` and `reports/multistep_adaptivity/fscr1/scores/`. A
control that misses retrains at this branch's run state, about 30 GPU-h for all three. The rescore runs on an RTX
A6000, not the CoreHPC card, so the check cannot be bit-exact.

## Experiment

- **Change:** the same three recipes plus training-time D4 augmentation (`datasets.d4_augment=true`).
- **Draw:** one of the 8 elements, chosen uniformly per slice per iteration, applied to the slice's k-space and target.
- **Validation:** stays upright.
- **Run names:** F_4_s42_d4_tF, Fb_4_s42_d4_tF, L_1_s42_d4_tF.
- **Element definition:**
  - a 90° rotation about index 160 of both axes is `roll(rot90(x, 1, (H, W)), 1, H)`;
  - a flip is `roll(flip(x, axis), 1, axis)`;
  - both commute with the centred FFT, so k-space and image transform identically.
- **Same operation everywhere:** this is the operation A's rotation probe used (`analysis/rotation_probe.py`). One
  shared function serves training, scoring and the probe.
- **Everything per-slice moves with the data.** The acquired extent, the loss region and the apodized metric mask are
  all computed from the batch's k-space, so they move with it.
- **Calibration block does not move.** It is fixed at rows and columns 155–164, which is −5 to +4 about DC and so not
  symmetric. On a flipped or rotated slice it covers −4 to +5 of the transformed anatomy, a one-line shift on each
  axis.
- **Unit tests:**
  - each of the 8 elements commutes with the centred FFT, on [C, H, W, 2] k-space;
  - the stored target equals RSS(IFFT(transformed k-space));
  - the extent and the metric mask of the transformed k-space equal the transformed masks, on real slices;
  - the identity element is bit-exact with no augmentation;
  - validation never augments;
  - each DataLoader worker draws its own elements.

## Readouts

- **a. Upright dev half** (FLAIR, 20 volumes, 307 slices): pooled PSNR, SSIM and NMSE.
- **b. D4-transformed dev half:**
  - every slice under each of the 8 elements (8 × 307), inference only;
  - each scored in its own transformed metric mask;
  - reported pooled over all 8 elements and per element.
- **c. A's rotation probe** on the new runs and the controls:
  - w at every step and summed over steps;
  - ⟨d, d⟩, how far the density is from its own rotated copy (density change under rotation).

## Expected outcomes

- **F_aug's final-step w rises** from about 0.3 toward 1. Fb_aug's later steps rise too, because the zero-filled
  outline of the rotated extent reaches them through their own earlier draws. The F_aug − Fb_aug gap is what remains
  once that outline effect is removed.
- **F_aug's step-0 w rises; Fb_aug's stays at 0** by construction (A: F_lrs 0.308, Fb_lrs 0).
- **L_aug** drifts toward a D4-symmetric compromise. It loses upright PSNR against L and wins on transformed data.
- **The densities may become nearly D4-symmetric.** Then ⟨d, d⟩ → 0 and w is noise.
- **Transformed-data gap grows:** F_aug − Fb_aug on transformed data exceeds A's upright F_lrs − Fb_lrs, which was
  +0.14 dB.
- **F_aug against F_lrs upright: open.** The VarNet gets more effective data, but the sampler loses the orientation
  prior.

## Success criteria (frozen)

1. **Mechanism, read at the final step** (adaptivity lives there).
   - **Bar:** F_aug − Fb_aug w gap ≥ +0.3 with its 95% CI above 0, and F_aug w ≥ 0.8.
   - **Why the twin gap:** Fb sees the same outline through its own draws, so the gap removes the outline effect.
   - **Also reported:** w at every step. Step 0 is secondary, since Fb's step-0 w is 0 by construction.
   - **Caveat:** F's in-loop reconstruction also shows the zero-filled outline, which Fb lacks.
   - **Not read** if F_aug's ⟨d, d⟩ is below 25% of F_lrs's: the density is then nearly symmetric, and the report says
     that instead.
2. **Adaptivity (primary performance):** F_aug − Fb_aug, paired pooled PSNR on the transformed dev half (readout b),
   ≥ +0.10 dB with the CI above 0. Secondary: F_aug − L_aug on the same set, which confounds multi-step with one-step.
3. **Upright cost or benefit** (readout a):
   - F_aug − F_lrs ≥ +0.10 dB with the CI above 0: augmentation helps;
   - F_aug − F_lrs ≤ −0.10 dB with the CI below 0: it hurts;
   - otherwise neutral.
   - The same rules apply to L_aug − L.

All CIs are 95% CIs from 2,000 resamples of whole volumes. On transformed data, a volume's 8 × n slices are resampled
together.

**What each result means**

- **1 passes:** the sampler can learn to follow the scan's orientation (orientation equivariance). A's w < 0.5 came
  from the training distribution.
- **1 fails while ⟨d, d⟩ is healthy:** the position prior survives augmentation. The cause is the extent, the wedge or
  the architecture, not the data.
- **2 passes:** adaptivity has value when orientation changes.
  - **Caveat:** exact D4 commutes with the FFT. Un-rotate, run F_lrs or L, then re-rotate, and you get nearly the
    upright score. It is not exact, because the calibration block is off by one line. The scanner header also gives
    the orientation.
  - **So:** a pass shows learnable equivariance, not a patient-specific gain over a system that reads the header.
  - **Baseline:** that header-aware baseline is reported, at no extra training cost.

## Noise floor and seeds

- **This is a seed-42 screen.** The w CIs resample volumes, not seeds.
- **Seed spread** for joint LOUPE + VarNet training is 0.3–0.5 dB, so no PSNR criterion counts as met on seed 42 alone.
- **Seed 43 is decided by the owner after the screen** (decision 2026-11-24). It would cost about 30 GPU-h, plus
  seed-43 controls where none exist.
- **The report recommends seed 43** if criterion 2 or 3 passes, or if it misses its bar by less than 0.05 dB.

## Compute

- **Training:** 3 runs on CoreHPC through `scripts/launch/hpc/multistep_adaptivity__d4_augmentation/` (trains, then
  scores upright). Rough times: F about 19 h, Fb about 6.5 h, L about 4 h.
- **Validation job first:** the unit tests on a CUDA node.
- **Local work** (lab server, GPUs 0–3, each GPU checked before launch): the control rescore check, transformed
  scoring (6 runs × 8 elements) and the probe, about 3–4 GPU-h.
- **Logging:** wandb.
- **Crashes:** a crashed run reruns in full.

## Watch-outs

- **Out of distribution:** in A's probe, rotated brains cost the upright-trained runs 2.7–10 dB of PSNR. They are now
  in distribution for the _aug runs but not for the controls, so readout b favours the _aug runs by design. The
  primary contrast (criterion 2) compares two _aug runs.
- **Twins:** their later steps read their own draws, which carry the extent's outline.
- **PSNR convention:** use the trainer/scorer convention, not `brain_varnet_width` or `scaling_eval` (they average
  over the zeroed background).
