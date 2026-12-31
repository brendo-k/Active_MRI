# Does a different sampler parameterization beat LOUPE's free logits for joint training at R=8? (2026-12-08)

| | |
|---|---|
| Code | results produced at `f8fbb67` (loupe_training__sampler_param_r8: run state 3 (report figures)); branch `exp/loupe_training__sampler_param_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 21 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 12 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-30): park, closed together with the other experiments still waiting for a verdict. The agent had recommended
merging the options; the user parked instead, so `density_2d` and the scorer stay on the branch.
Branch: `exp/loupe_training__sampler_param_r8` @ `678a414`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-loupe_training__sampler_param_r8 exp/loupe_training__sampler_param_r8`

Why: no parameterization beats LOUPE's free logits. A U-Net on a constant input ties (−0.048 dB), and the ACS-reading U-Net (−0.180 dB) and the
11-parameter density (−0.145 dB) are worse in all 9 seed pairings. The Poisson-disc follow-up for `density_2d` (Next steps 1) needs this branch.
The scripts this report cites stay on the branch, so `scripts/report_manifest.py check` conforms in a checkout of the branch, not on `main`.

- **Branch:** `exp/loupe_training__sampler_param_r8`. Proposal frozen at `ffdb721`. The runs trained at run state 1
  (`459b554`). The scores were produced on CoreHPC at run state 2 (`7e2f147`), and the figures on the lab server at run
  state 3 (`f8fbb67`). The scoring code is identical at `7e2f147` and `f8fbb67`; `f8fbb67` adds only the figure script.
- **Proposal:** `proposal.md` (approved 2026-12-07; week 2a of the user's 2026-12-03 plan, roadmap item 5).

### Proposal vs outcome

Rules, on 3-seed means of pooled PSNR:
- **better:** mean ≥ +0.10 dB and all 9 seed pairings positive;
- **worse:** mean ≤ −0.10 dB and all 9 pairings negative;
- **tie:** |mean| < 0.05 dB;
- **inconclusive:** anything else;
- **invalid:** pooled SSIM < 0.80 on any run.

| Comparison | Mean difference (95% CI over val volumes) | Pairings positive | Outcome | Expected |
|---|---|---|---|---|
| U0 (U-Net, constant input) vs L | −0.048 dB (−0.065, −0.032) | 1/9 | **tie** | tie or slightly worse ✓ |
| UA (U-Net, ACS input) vs L | −0.180 dB (−0.240, −0.129) | 0/9 | **worse** | — |
| D (11-parameter density) vs L | −0.145 dB (−0.173, −0.117) | 0/9 | **worse** | 0.1–0.3 dB worse ✓ |
| UA vs U0 | −0.132 dB (−0.191, −0.085) | 0/9 | **worse** | tie ✗ |
| Validity: SSIM floor 0.80 on R=8 runs | lowest 0.8597 (D_s42) | — | **valid** | — |

U0 is a tie by the frozen rule, 0.002 dB inside the 0.05 dB line. Its CI excludes zero, and 8 of its 9 pairings are
negative.

### Recommendation (agent's, before the verdict)

**Merge, options only.** No parameterization beats LOUPE, so no default changes.
- **Why merge:** the branch adds `density_2d` (off unless selected), the scorer with the swap and Poisson-disc readouts,
  and tests. The most direct follow-up is to train D with Poisson-disc draws (Next steps 1), and it needs `density_2d`.
- **Alternative:** park, and bring `density_2d` to a new branch if that follow-up runs.

## Question

Is joint LOUPE + VarNet at R=8 limited by how the mask is parameterized? Four samplers trained jointly with the same
VarNet:
- **L:** LOUPE free logits, 102,400 at 320×320.
- **U0:** a U-Net sampler on a constant input.
- **UA:** the same U-Net reading the measured ACS k-space.
- **D:** a low-dimensional density with 11 parameters.

Week 1 found that LOUPE seeds agree on the smooth density but not pixel by pixel (`reports/loupe_training__seed_spread_r8/`),
so D tests whether the smooth density is all that matters. A descriptive addendum (requested by the user) trains L at
R = 12, 16 and 20.

"Pooled PSNR" is the mean over the 1,938 full-val slices, in dB, inside the trainer's apodized metric mask (data range =
slice max), averaged over 2 seeded mask draws. Columns of k-space are the phase-encode axis (figures label them kx).

## Runs compared

All runs share this recipe:
- Data and sampling: full local v1 FLAIR + knee, R=8 unless noted, `budget_over=acquired`, 10×10 pre-selected centre.
- Reconstructor and training: E2E VarNet 6 cascades × 18 channels, Muon + LayerNorm; 100 epochs, recon lr 1e-3, step
  ×0.1 at 90, batch 16.
- Sampler: lr 1e-3, one shared mask, no flat-mask batches.
- Seeds 42, 43, 44, on CoreHPC RTX PRO 6000s (Python 3.14, torch 2.12).
- Checkpoints: `~/scratch/loupe_training__sampler_param_r8/runs/<arm>` on CoreHPC and
  `/export/scratch/bkadota/loupe_training__sampler_param_r8/runs/<arm>` on the lab server.

| Arm | Sampler | Wall time | Pooled PSNR, seeds 42 / 43 / 44 (dB) | Seed range | SSIM | NMSE |
|---|---|---|---|---|---|---|
| L | `loupe_2d`, uniform-noise start, slope 10 | 2.7–2.8 h | 33.844 / 33.812 / 33.794 | 0.050 | 0.862 | 0.00534 |
| U0 | `conv_2d` (chans 64, depth 4), frozen random input (`training.num_step=0`) | 3.7 h | 33.745 / 33.807 / 33.754 | 0.062 | 0.862 | 0.00543 |
| UA | `conv_2d` defaults, reads the measured k-space | 3.7–3.8 h | 33.618 / 33.649 / 33.642 | 0.031 | 0.861 | 0.00558 |
| D | `density_2d`, slope 10 | 2.7–2.9 h | 33.668 / 33.679 / 33.668 | 0.011 | 0.860 | 0.00542 |
| L, R=12 | as L | 2.6–2.8 h | 33.026 / 32.969 / 32.996 | 0.056 | 0.843 | — |
| L, R=16 | as L | 2.8–2.9 h | 32.483 / 32.450 / 32.479 | 0.033 | 0.830 | — |
| L, R=20 | as L | 2.7–2.9 h | 32.093 / 32.065 / 32.092 | 0.028 | 0.820 | — |

All 21 runs finished 100 epochs at the first attempt. The training curves (`figures/curves.png`) flatten by epoch 90 in
every arm, with no divergence.

## Methods

1. **`density_2d`** (`activemri/samplers/density.py`). p(k) = sigmoid(10 · f(k)). f is a radial profile that never
   rises with radius, piecewise linear over 8 knots, on an elliptical radius with a learned aspect ratio, plus a learned
   half-plane step (c · tanh(u / 0.05) along a learned direction). It starts flat. The draw is the same Bernoulli
   straight-through draw after the budget rescale that LOUPE uses.
2. **Validation before training** (CoreHPC job 3453365, `scripts/launch/hpc/loupe_training__sampler_param_r8/validate.sbatch`):
   - 10%-epoch smokes of L, U0, UA, D and L at R=20;
   - the weights outside the sampler start bit-identical across the five arms at seed 42
     (`scripts/diagnostics/sampler_param_r8_checks.py varnet-init`);
   - masks sample 1/R of the acquired k-space;
   - SSIM ≥ 0.3 after the smoke, and the recorded commit.

   All passed.
3. **Guards on the real runs** (`guards.txt`):
   - every run's realised fraction of each slice's acquired k-space is within 0.005 of 1/R on average and within 0.02
     per slice, with nothing outside it (R=8: 0.122–0.128; R=20: 0.048–0.051);
   - all 21 recorded `459b554` with a clean tree (`scripts/diagnostics/seed_spread_r8_checks.py run-info`).
4. **Scores** (`scripts/eval/sampler_param_r8_score.py`, which reuses week 1's scoring loop): each run's `last_model.pt`
   on full val, 2 seeded draws (1234, 4321), per slice (`scores.per_slice.npz`).
5. **Criteria** (`scripts/eval/sampler_param_r8_summary.py` → `summary.json`):
   - differences of 3-seed means and the 9 cross-seed pairings;
   - a 95% bootstrap CI: 2,000 resamples of val volumes within each condition, recomputing every run's pooled mean. It
     covers val-set uncertainty only, not seed uncertainty.
6. **Swap readout:**
   - each L, U0 and D run's final probability map (before the rescale) is written as LOUPE logits into each of week 1's
     9 frozen-mask VarNets (`F_m*_v*`, trained on week-1 LOUPE masks), and that network is scored on it;
   - week 1's 3 joint masks are scored the same way as a reference;
   - U0's map is its U-Net output on its constant input.
7. **Poisson-disc readout** (`scripts/eval/sampler_param_r8_poisson.py`):
   - each D network is also scored on variable-density Poisson-disc masks drawn from its own density, at the same
     per-slice budget, by dart throwing with radius ∝ 1/√p;
   - the scale is bisected to the budget, and the surplus is dropped at random;
   - it is one draw per scorer seed.
8. **Masks** (`scripts/plots/sampler_param_r8_masks.py` → `masks.json`):
   - week 1's agreement statistics over the learnable region per pair of seeds: unsmoothed, smooth-band (4 px Gaussian)
     and pixel-band correlation, top-k Dice, and radial profile;
   - for UA, the correlation between its mean brain and mean knee maps over full val.
9. **Figures:** `scripts/plots/sampler_param_r8_figures.py`.

## Results

**Per condition** (3-seed mean pooled PSNR, dB; difference from L in brackets):

| Arm | Brain (605 slices) | Knee PD (673) | Knee PDFS (660) | All |
|---|---|---|---|---|
| L | 32.922 | 35.975 | 32.435 | 33.816 |
| U0 | 32.888 (−0.033) | 35.928 (−0.047) | 32.374 (−0.061) | 33.769 (−0.048) |
| UA | 32.641 (−0.281) | 35.806 (−0.169) | 32.338 (−0.097) | 33.637 (−0.180) |
| D | 32.760 (−0.162) | 35.705 (−0.270) | 32.434 (−0.001) | 33.672 (−0.145) |

**Reading:**
- U0 is a little below L in every condition.
- UA is furthest below L on brain.
- D matches L on knee PDFS but loses 0.27 dB on knee PD.

**Pairings** (arm seed minus L seed, dB):

| Comparison | Range of the 9 pairings |
|---|---|
| U0 vs L | −0.098 to +0.013 |
| UA vs L | −0.225 to −0.144 |
| D vs L | −0.176 to −0.115 |
| UA vs U0 | −0.189 to −0.096 |

The UA and D gaps exceed the largest L seed range (0.050 dB) about three-fold.

**Swap readout** (mean pooled PSNR over the 9 week-1 frozen-mask VarNets, dB):

| Mask | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| week-1 joint masks (reference) | 33.797 | 33.767 | 33.783 |
| L | 33.796 | 33.767 | 33.780 |
| U0 | 33.668 | 33.740 | 33.298 |
| D | 33.255 | 33.208 | 33.204 |

**Reading:**
- On networks trained for LOUPE masks, the new L masks are interchangeable with week 1's.
- U0 seed 44 loses 0.5 dB; its map dropped the right k-space band (expected samples 3 vs 425–468 for L seeds 42–43).
- D's maps lose 0.55 dB, far more than D's own −0.145 dB. Those networks never saw a smooth-density draw (Caveats).

**Poisson-disc draws of D's density** (pooled PSNR, dB):

| Network | Own Bernoulli draws | Poisson-disc draws | Difference |
|---|---|---|---|
| D_s42 | 33.668 | 33.788 | +0.120 |
| D_s43 | 33.679 | 33.769 | +0.090 |
| D_s44 | 33.668 | 33.775 | +0.107 |

The same density with Poisson-disc spacing gains +0.09 to +0.12 dB, although the networks trained only on Bernoulli
draws. That puts D at 33.78 dB, 0.04 dB below L's mean (33.82).

**Mask agreement across seeds** (means over the 3 pairs; `figures/masks.png`):

| Arm | Unsmoothed corr. | Smooth band | Pixel band | Top-k Dice | Expected samples inside 48 px |
|---|---|---|---|---|---|
| L | 0.565 | 0.976 | 0.135 | 0.538 | 3,655–3,766 |
| U0 | 0.513 | 0.846 | 0.006 | 0.502 | 3,704–3,899 |
| D | 0.995 | 0.995 | 0.804 | 0.963 | 3,798–3,856 |
| L, R=12 | 0.535 | 0.987 | 0.102 | 0.501 | 3,061–3,184 |
| L, R=16 | 0.498 | 0.983 | 0.084 | 0.465 | 2,646–2,744 |
| L, R=20 | 0.467 | 0.974 | 0.073 | 0.427 | 2,336–2,447 |

**Reading:**
- **D converges to one density** from every seed. Its 11 parameters agree closely across seeds:
  - aspect ratio e^a = 0.72–0.73 (wider along kx);
  - a sharp edge at elliptical radius about 1.1 (drop 2.4–2.9 per knot, ×10 in logits);
  - a half-plane step of about 0.07 that lowers the density on the +kx side (angle ±79–86°; seeds 42–43 and seed 44
    reach the same step with opposite signs).
- **U0's maps disagree more than LOUPE's**, both in the smooth band (0.85) and pixel by pixel (0.01).

**UA adaptivity** (`masks.json` → `adaptive`):
- Its mean brain and knee maps correlate 0.88 / 0.91 / 0.89 (seeds 42 / 43 / 44). Its knee map keeps a +kx tongue that
  its brain map lacks (`figures/masks.png`).
- A slice's map correlates 0.96 with its condition's mean on average (minimum 0.51).
- So UA adapts to anatomy, yet it is the lowest arm, 0.28 dB below L on brain.

**Addendum, LOUPE vs R:**
- Seed range: 0.050 / 0.056 / 0.033 / 0.028 dB at R = 8 / 12 / 16 / 20. It does not grow with R.
- Pixel-band agreement falls (0.135 → 0.073), while smooth-band agreement stays 0.97–0.99.
- The right band holds 0 expected samples in all 9 runs at R ≥ 12. At R=8, seed 44 also drops it (18), as week 1's
  seed-44 mask did (20).
- SSIM stays above 0.80 even at R=20 (0.820).

**Repeatability:** the fresh L runs score −0.007 / +0.001 / −0.003 dB from week 1's `J_s42–44`, which used the same
recipe and platform.

## Conclusions

- **No tested parameterization beats LOUPE at R=8.** By the frozen rules, U0 ties, UA and D are worse, and UA is worse
  than U0. Joint-training gains will not come from swapping the sampler's parameterization for one of these.
- **ACS input costs 0.13 dB at fixed parameterization (UA vs U0).** UA's masks do differ by anatomy (brain-knee
  correlation 0.88–0.91), so it is not ignoring its input. Why the adaptation hurts is untested. Hypothesis: harder
  joint optimisation.
- **D's 11 parameters are identifiable** (smooth-band 0.995, seed range 0.011 dB) and give up 0.145 dB under Bernoulli
  draws. Most of that gap is how the samples are drawn, not where the density is: Poisson-disc draws from the same
  density recover +0.09 to +0.12 dB, to 0.04 dB below L. Hypothesis, untested: an 11-parameter density trained with
  well-spaced draws matches LOUPE. This also suggests that LOUPE's pixel-scale structure acts as spacing, not as
  scan-relevant locations.
- **LOUPE is repeatable run to run** (≤ 0.007 dB per seed across two weeks). Its seed range does not grow with R up to 20.
- **The right k-space band:** gone at R ≥ 12 in every seed; at R=8 seed 44 loses it in both week 1 and here.

## Caveats

- **Implementation differs from the proposal's wording:**
  - U0's constant input is switched on with `training.num_step=0`, the only switch the code has for `fixed_input`; the
    proposal names a `sampler.fixed_input` key that does not exist. The effect is as proposed (a frozen random input,
    U-Net learns).
  - D's drops start at −5 (frozen), so its profile needs roughly the first 10 epochs to form. A start nearer the LOUPE
    optimum might shorten that; untested.
- **The swap readout is biased against D.** The 9 frozen-mask VarNets trained only on LOUPE-shaped masks, so they are
  out of distribution on smooth-density draws. The −0.55 dB is not a measure of D's density alone.
- **The Poisson-disc readout is eval-only**, on networks trained with Bernoulli draws. It is one sampler implementation
  (dart throwing with a bisected scale). The +0.10 dB is not a trained result.
- **The bootstrap CIs cover val volumes only**, not seed variation. The 9-pairing sign test is the seed check.
- **U0's tie is borderline:** −0.048 dB against the 0.05 dB tie line, with a CI that excludes zero.
- **SSIM floor:** set for R=8. The addendum reports SSIM against it (all ≥ 0.820) but carries no pass/fail rule.
- **UA and U0 use the `conv_2d` defaults** (chans 64, depth 4, logit limit 6) with no tuning. A smaller or
  differently-regularised U-Net could rank differently.
- **Hardware:** one platform (CoreHPC RTX PRO 6000) for all training and scoring; figures rendered on the lab server
  (RTX A6000). The figures are not used for any number in the tables.
- **Untracked inputs:** checkpoints are untracked (`checkpoints/spr8_*` links to the lab-server copies). wandb logs are
  offline and not yet synced.

## Figures

- `figures/curves.png`: train and val L1 loss, and the trainer's brain / knee val PSNR, per arm and seed against epoch.
- `figures/psnr_by_seed.png`: pooled PSNR per run and arm mean at R=8; L against R for the addendum.
- `figures/masks.png`: probability maps before the rescale. L, U0 and D for seeds 42–44; UA's mean brain and knee maps
  (seed 42); L at R = 12, 16, 20 (seed 42).
- `figures/recons_brain.png`, `figures/recons_knee-PD.png`: the median-PSNR val slice under L_s42. The reference, each
  arm's seed-42 reconstruction, |error| × 5, and the drawn mask.

## Next steps

1. **Train D with Poisson-disc draws.** A differentiable or straight-through Poisson-disc draw, or the variable-density
   draw of `poisson_2d` driven by the learned density, against L at 3 seeds. A tie would mean an 11-parameter density
   plus spacing replaces LOUPE.
2. **Week 2b on LOUPE,** since it remains the best parameterization: greedy initialization, exact-budget Plackett-Luce
   REINFORCE, slope annealing then a frozen-mask fine-tune, and the seed-averaged mask.
3. **Why UA loses:** UA with a smaller U-Net, or with its U0 weights as a warm start (adaptation added after the static
   optimum is found).
4. **Right-band loss in seed 44:** a seed-44-only `mixdecay` run would show whether the band is the 0.03–0.05 dB of L
   seed 44's deficit.

## Reproduce

`bash reports/loupe_training__sampler_param_r8/run.sh scores` regenerates the guards, scores, masks and summary. It needs
the 21 runs (`RUNS`), week 1's runs (`FROZEN_RUNS`) and a GPU: about 3.5 h on an RTX PRO 6000, reusing
`scores.per_slice.npz` unless deleted.

`bash reports/loupe_training__sampler_param_r8/run.sh figures` renders the figures; it needs the runs and the lab
server's data paths.

Check with `python scripts/report_manifest.py check reports/loupe_training__sampler_param_r8`.
