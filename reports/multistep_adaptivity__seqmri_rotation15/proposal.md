# Does SeqMRI's sampler follow a ±15° head tilt that the scanner header doesn't record? (proposal, 2026-12-03)

| | |
|---|---|
| Status | **Frozen 2026-12-03** as the first commit on `exp/multistep_adaptivity__seqmri_rotation15`. Approved by the owner on 2026-12-03. The success criteria do not change after this commit; any change is stated in the report with its reason. |
| `main` | `aba329a`, clean (origin/main is `70ab8a7`; `aba329a` adds `scripts/diagnostics/seqmri_speed_profile.py`, not pushed). |

- **Topic / branch / report:** `multistep_adaptivity__seqmri_rotation15` · `exp/multistep_adaptivity__seqmri_rotation15` ·
  `reports/multistep_adaptivity__seqmri_rotation15/`. Roadmap item 3 of `docs/experiments/multistep_adaptivity/`.
- Starts from `main`; independent of the unmerged `exp/multistep_adaptivity__d4_augmentation`.

## Question

Recreate the SeqMRI paper's rotation result on our multicoil FLAIR setup.

The original code (root commit `cf503ae`, `activemri/data/real_knee_data.py`):
- gives every slice one fixed angle, uniform in ±15° (`np.random.seed(42)`), on train, val and test;
- rotates k-space with `ndimage.rotate` (cubic spline) before a 128 × 128 centre crop of single-coil knee data;
- shows the 4-step sampler's masks turning with the anatomy, in the teaser figure only. The main tables are unrotated.

**Why it matters, compared with D4** (`reports/multistep_adaptivity__d4_augmentation/`): a tilt of a few degrees is not
in the scanner header, so a fixed mask chosen from the header cannot account for it. This is a case where reading the
data could beat header routing. 90° turns and flips can be undone from the header.

**Measured tilt in our data** (`scripts/diagnostics/head_orientation.py`, committed with this proposal; 158 local FLAIR
volumes, central slices, left-right mirror-symmetry estimate, searched over ±30°):
- per-volume median −0.5°, spread 3.5° SD, 5–95% of volumes between −7° and +3°;
- no head turned 90° or upside down. A full-range search flagged 12 volumes; all 12 are nose-up within about 10° by eye
  (the estimator fails on lesions, low-SNR AXFLAIR_202 scans and top slices).

So ±15° is wider than the tilts we see. It is chosen to match the paper, not to be realistic.

Conventions:
- columns are the phase-encode axis; DC is index 160 of the 320 × 320 grid;
- PSNR, SSIM and NMSE are the trainer's, inside the apodized per-anatomy metric mask, pooled over slices (each slice's
  metric normalised by its metric-mask area);
- a positive angle is counter-clockwise in the displayed image.

## How a slice is rotated (one shared function for training, scoring and the probe)

1. **Rotate the complex coil images** with the three-shear Fourier rotation, on a grid zero-padded to 2× so nothing
   wraps around. Each shear is a 1-D phase ramp, exact for band-limited data. Nothing is interpolated in k-space.
2. **FFT, then keep only one fixed k-space region**, the same for every slice and every angle, 0° included: the
   acquired region intersected with its own rotations by every angle in ±15°.
   - Why fixed: re-imposing the acquired rectangle would leave empty corners whose shape changes with the angle, so the
     data would reveal the tilt (the same leak as D4's turning outline).
   - It keeps the per-slice budget (R = 8 of the acquired region, `budget_over=acquired`) the same at every angle.
   - Cost, measured on the central slice of 12 val volumes: the acquired region is rows ±160 × columns ±112; the fixed
     region keeps 81.7% of it; the dropped area holds 0.6–2.1% of k-space energy, all in the high-frequency diagonal
     corners.
3. **Target** = RSS(IFFT(masked k-space)), so target and k-space always match.
4. **Angles:** one fixed angle per slice, uniform in ±15°, drawn from a generator seeded by (file name, slice index):
   the same every epoch and in every worker. Train, val and test are all rotated, as in the paper.

What stays approximate: the coil sensitivities turn with the head, whereas a real head turns inside a fixed coil array.
The calibration block (10 × 10 centre) stays fixed.

## Arms (seed 42)

Recipe of the F_lrs controls (`reports/multistep_adaptivity__seqmri_lr_bias_r8/`): FLAIR tier F (339 training volumes),
R = 8, 10 × 10 calibration centre, 6 × 18 E2E VarNet, 100 epochs, lr 1e-3 with ×0.1 at epoch 90, batch 16,
Muon + LayerNorm, sampler lr 1e-4.

| Run | What it is |
|---|---|
| F_4_s42_rot15_tF | 4-step SeqMRI sampler (F_lrs recipe), trained and scored on rotated FLAIR tier F |
| Fb_4_s42_rot15_tF | its data-blind twin: same sampler, never sees the data, same rotated data |
| L_1_s42_rot15_tF | one-step LOUPE (fscr1 recipe), same rotated data |

- F − Fb differs only in whether the sampler reads the data: the adaptivity test.
- **Reference only, not criteria:** the upright runs F_4_s42_lrs_tF, Fb_4_s42_lrs_tF and L_1_s42_fscr1_tF scored on the
  rotated dev half. They never saw a tilt or the fixed region, so this is out of distribution for them.
- The left-right mirror is left out (a second change); a possible follow-up.
- Schedule: with fixed angles the training set is the same every epoch, so the 100-epoch recipe is defensible. Risk: D4
  was unconverged on it. The report applies the D4 convergence check (validation-PSNR slope over the 30 epochs before the
  lr step, gain at the step, slope after).

## Readouts

- **a. Rotated dev half** (FLAIR, 20 volumes, 307 slices, at their fixed angles): pooled PSNR, SSIM and NMSE. Also the
  new runs on the same slices at 0° (cost on upright scans).
- **b. Continuous rotation probe.** Each upright dev slice is rotated to −15°, −7.5°, +7.5° and +15° with the shared
  function. With p the step's density (before budget rescaling) on the upright slice, q on the rotated slice, R_θ p the
  upright density rotated by interpolation, and z standardising over the fixed region outside the calibration block:
  d = z(R_θ p) − z(p), w = ⟨z(q) − z(p), d⟩ / ⟨d, d⟩. w = 0: the mask does not move; w = 1: it turns fully with the
  head. Per step and per angle, pooled (sum of numerators over sum of denominators), 95% CI from resampling volumes.
- **c. Teaser recreation:** one dev slice at −15° and +15°, each step's mask, reconstructions and error maps.

## Expected outcomes

- If the sampler reads the data, F's final-step w rises well above Fb's (Fb sees the tilt only through its own earlier
  draws). If not, w stays near A's upright value (about 0.3) and the position prior wins again.
- F − Fb PSNR on the rotated half is at least A's upright gap (+0.14 dB) if tilt gives adaptivity something to do.
- L_rot15 gives up its sharp upright mask for one that suits every tilt; it trails F by about that much.

## Success criteria (frozen)

1. **Mechanism, final step:** F − Fb gap in w, pooled over the four angles, ≥ +0.3 with its 95% CI above 0. Not read if
   F's ⟨d, d⟩ at 15° is below 25% of F_lrs's (a nearly symmetric density makes w noise).
2. **Adaptivity (primary):** F − Fb paired pooled PSNR on the rotated dev half (readout a) ≥ +0.10 dB with its 95% CI
   above 0. Secondary: F − L on the same slices.
3. **Inconclusive:** point estimate between 0 and +0.10 dB, or a CI including 0. **Fail:** CI entirely below +0.10 dB
   and w gap < 0.3.

All CIs: 2,000 resamples of whole volumes.

## Noise floor and seeds

Seed-42 screen, as D4. Seed spread is 0.3–0.5 dB for joint sampler + VarNet training, so no PSNR criterion counts as
met on one seed. Seed 43 for F and Fb (about 26 GPU-h) is the owner's decision after the screen; the report recommends
it if criterion 2 passes or misses by less than 0.05 dB.

## Validation before training (one CUDA job)

Unit tests: angle 0 = the original slice masked to the fixed region, exactly; the three-shear rotation by 90° matches an
exact quarter turn to < 1e-5 relative; +θ then −θ recovers the slice inside the region to < 1e-4; angles deterministic
across workers and epochs; target = RSS(IFFT(stored k-space)); acquired region and budget identical at every angle;
loader time per item.

## Compute

CoreHPC RTX PRO 6000: F about 19 h, Fb about 6.5 h, L about 4 h (about 30 GPU-h). Local scoring and probe, about 3
GPU-h, each GPU's processes checked first. wandb. A crashed run is rerun in full.
