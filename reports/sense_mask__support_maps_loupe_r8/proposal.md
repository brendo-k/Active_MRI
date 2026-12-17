# Do support-restricted sensitivity maps change what joint LOUPE + VarNet learns at R = 8, and what do they cost? (proposal, 2026-12-15)

| | |
|---|---|
| Status | **Frozen 2026-12-15** as the first commit on `exp/sense_mask__support_maps_loupe_r8`. The user approved the plan on 2026-12-15 ("Yes, this is good") and asked for the current best recipe: blue-noise draws and the random-mask warm-up. The criteria below are fixed from this commit on. |
| `main` | `af8ea78`. It is 3 commits ahead of `origin/main` and not pushed: `git fetch` fails on the SSH key, so sync with origin could not be checked. |
| Type | Training: 6 runs on the lab server (GPUs 0–1), then scoring. |

- **Topic:** `sense_mask__support_maps_loupe_r8`
- **Branch:** `exp/sense_mask__support_maps_loupe_r8`
- **Report:** `reports/sense_mask__support_maps_loupe_r8/`
- **Line:** `sense_mask` (`docs/experiments/sense_mask/`). Follow-up to `reports/sense_mask_varnet/` and to the training-free
  bounds-of-support study (artifact 8QFibtbdAztpAxbNMcEHpW, scripts in `/export/scratch/bkadota/support_dc_explore/`).

## Run names

| Name | Plain words |
|---|---|
| `null_s<seed>` | Control. VarNet sensitivity maps RSS-normalised over the whole field of view (`sampler.sense_mask_method=null`, the default on `main`). |
| `pre_s<seed>` | Experiment. Maps zeroed outside the object support, taken as the RSS of the 10 × 10 k-space centre above 0.1 × its maximum (`sampler.sense_mask_method=pre_network`, the flag as shipped). |
| `pilot_{null,pre}` | Reference only, not retrained: the one-seed `sense_mask_varnet` checkpoints (12 cascades, coin-flip draws, 50% data, 50 epochs) rescored on 2026-12-13. |

Seeds 42, 43, 44 for each arm. A pair (`null_s42`, `pre_s42`) shares the seed, data order and initialisation; only the
flag differs.

## Question

The bounds-of-support argument: if the reconstruction knows the object occupies only part of the field of view, aliases
that land outside the object cost nothing, so a regularly spaced (lattice-like) mask becomes well conditioned. The
training-free study confirmed this for lattice and CAIPI masks (κ 693 → 5 on a small slice) and found no gain for
LOUPE-type masks, whose null space the support cannot remove.

The 2026-12-13 rescore of the one-seed pilot found `pre_network` worse than `null`: −1.95 dB on FLAIR inside the head,
−0.73 dB on knee PD and −1.11 dB on PDFS (mostly tissue the support cuts). Its learned mask moved about 1,100 expected
samples from the 64–128 px rings to the far corners, with no lattice.

This experiment asks, with 3 seeds and the current recipe: **when the VarNet's maps are restricted to the support during
joint training, does LOUPE learn a different mask (and a more lattice-like one), and what does it cost in PSNR?** The
user's prediction (2026-12-13): a different pattern, somewhat worse performance.

## Recipe (both arms)

The current best joint LOUPE + VarNet recipe on `main`, at the 20% scale of the seed-spread study:

- `--model sequential --recon varnet --dataset fastmri_local_v1_flair_knee --acceleration 8 --batch-size 16`
- 320 × 320, `budget_over=acquired`, 10 × 10 centre, 6 cascades × 18 channels, Muon + LayerNorm (default)
- `loupe_2d`, straight-through, uniform-noise start (`loupe_vd_init_power=0`), slope 10, sampler lr 1e-3, no anatomy
  conditioning
- 20% of the train volumes (`datasets.limit_volumes=0.2`: 32 volumes), 40 epochs, lr 1e-3 stepped × 0.1 at epoch 36
- **Blue-noise draw** (`sampler.selection=blue_noise`): a fixed blue-noise threshold map, randomly shifted per slice in
  training and unshifted at evaluation, so the evaluation mask is deterministic. It beat coin flips by +0.13 to
  +0.18 dB in all 3 seeds (`reports/multistep_adaptivity__spaced_deterministic_draw/`).
- **Random-mask warm-up** (`sampler.flat_mask_fraction=0.25`, `sampler.flat_mask_decay_epochs=12`): 25% of training
  batches use a flat-density mask at the same budget and update only the reconstructor, falling linearly to 0 by epoch
  12. This is `mixdecay` from `reports/loupe_mask_commitment_r8/` (0.25 → 0 over 30 of 100 epochs, +0.064 dB mean over
  3 seeds) scaled to the same 30% of a 40-epoch run.

Not included: lr 4e-3 (parked), D4 or rotation augmentation, VD start, extent routing (E2, still running).

New combinations, said up front:
- Blue noise has been trained only on FLAIR tier F; never on knee.
- Blue noise and the warm-up have never been trained together. Under `blue_noise`, a flat warm-up batch gets a uniform
  blue-noise mask, not the white flat draw `mixdecay` was validated with.

## Data and scoring

- Each run is scored at `last_model.pt` (epoch 40) on **all local v1 val volumes** (FLAIR, knee PD, knee PDFS), inside
  the trainer's apodized metric mask, with the evaluation (unshifted blue-noise) mask.
- Regions, as in the 2026-12-13 rescore: **trainer** (the metric mask), **kept** (metric mask inside the `pre_network`
  support of that slice), **cut** (metric mask outside it).
- Verdicts are per protocol. Per-scanner / field / coil strata are reported beside the pooled numbers.

## Readouts

- **PSNR_Masked / SSIM_Masked / NMSE** per slice, paired across arms on the same slices.
- **Learned map p** (`sampler.mask_net`, p = sigmoid(slope × logit)) and its comparisons, as in the seed-spread study:
  - smooth band: p blurred with a 4 px normalised Gaussian, correlated inside the acquired region outside the 10 × 10
    centre;
  - pixel band: p minus its smooth band, same correlation;
  - ring sums of p (0–32, 32–64, 64–96, 96–128, > 128 px from DC) and the share of samples right of DC.
- **Conditioning** of the support-restricted DC normal operator, κ, with `support_dc_explore/study_2d.py` (ESPIRiT maps ×
  object support, μ = 1e-3). Measured on each run's evaluation mask for the two slices of the training-free study
  (AXT2_205_6000026, slice 1 = large support 0.74 of the phase FOV, slice 14 = small 0.37). The LOUPE map is static,
  so it is applied to those slices' acquired region at R = 8. Also reported for one large and one small FLAIR val
  slice, descriptive only.
- **PSF** of each evaluation mask: peak / median sidelobe beyond 20 px, descriptive only.
- **Training curves** (train loss, val PSNR, `train/flat_mask_batch`) for all 6 runs; recons with error maps and the
  learned masks for two FLAIR and two knee val slices picked by PSNR rank.

## Noise floor

- 20% coin-flip LOUPE (`J_s4*_p20`, `reports/loupe_training__seed_spread_r8/`): pooled PSNR spread 0.053 dB over 3
  seeds; p smooth-band correlation between seeds 0.977–0.989, pixel band 0.06–0.13.
- The blue-noise + warm-up recipe has no measured floor. Each arm's own 3-seed spread is reported and used; every
  criterion also needs the same sign in all 3 paired seeds.

## Expected outcomes

- **Pattern.** Different: `pre` moves samples out of the 64–128 px rings toward the corners, as in the pilot.
- **Lattice.** Probably none. Blue noise already gives both arms spacing, so a lattice can only come from pixel-level
  structure in the learned p, which blue noise thresholds. A C2 failure therefore does not refute the bounds-of-support
  argument; it says joint LOUPE training does not find a lattice even when the maps would reward one.
- **Cost.** `pre` worse on FLAIR (pilot −1.95 dB; edge ringing and a worse VarNet) and on knee inside the trainer mask
  (tissue cut), near a tie on knee PD in the kept region. The gap may be smaller than the pilot's, because spaced draws
  are where the support helps conditioning.

## Success criteria (decided now)

| # | Readout | Met | Not met |
|---|---|---|---|
| C1 (different pattern) | Smooth-band correlation of p, `pre_s` vs `null_s` of the same seed | below the lowest within-arm between-seed correlation (6 pairs: 3 in each arm) for 3 of 3 seeds | otherwise ("same pattern") |
| C2 (lattice / conditioning) | κ of `pre_s`'s evaluation mask vs `null_s`'s, on both T2 slices; the operator (ESPIRiT maps × object support) is the same for both arms, only the mask differs | κ_pre < κ_null on both slices in 3 of 3 seeds, **and** κ_pre < 500 (half the 1/μ cap) on at least one slice in at least one seed | otherwise |
| C3 (cost), per protocol | `pre − null` PSNR_Masked (trainer region), mean of the 3 paired seed differences | **worse**: mean ≤ −0.10 dB and all 3 seeds < 0; **tie**: \|mean\| < 0.05 dB | otherwise: inconclusive |

C3's kept-region and cut-region PSNR are reported beside it, without a criterion.

**Invalid run** (rerun in full): a crash; pooled SSIM_Masked < 0.80; the evaluation mask's sampled fraction outside
0.1225–0.1275 of acquired k-space; the evaluation mask changing between two validation passes; or
`train/flat_mask_batch` still above 0 after epoch 12.

## Compute plan

- 6 runs, one per card at a time on GPUs 0 and 1 (peak about 41 GiB each). Each card runs both arms (GPU 0: `null_s42`,
  `pre_s43`, `null_s44`; GPU 1: `pre_s42`, `null_s43`, `pre_s44`), so no arm sits on one card.
- About 35–45 min per run, about 2–2.5 h in all; scoring about 45 min.
- Training runs from a detached snapshot of the run-state commit; wandb logging; a crashed run is rerun once, in full.
- Before launch: a smoke run of both arms on tiny data checks the flag reaches the model, the sampled fraction, the
  flat-batch schedule and evaluation-mask determinism.
