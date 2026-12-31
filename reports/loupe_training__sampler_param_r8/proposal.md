# Proposal: sampler parameterization × conditioning for joint LOUPE + VarNet (R=8), plus LOUPE at R=12/16/20

**Status: approved 2026-12-07** (user: "approved, go with full data and ~10 parameters. Run on core hpc. Run loupe at
higher R values as well, 12, 16, 20"). Branch `exp/loupe_training__sampler_param_r8`, report
`reports/loupe_training__sampler_param_r8/`. Week 2a of the user's 2026-12-03 plan; roadmap item 5 in
`docs/experiments/loupe_training/roadmap.md`. The optimizer fixes of week 2 (greedy initialization, exact-budget
Plackett-Luce REINFORCE, slope annealing then a frozen-mask fine-tune, the seed-averaged mask) are a separate
experiment (2b), proposed after this one picks a parameterization.

## Question

Is joint LOUPE + VarNet at R=8 limited by how the mask is parameterized? Does a U-Net sampler, with a constant input or
with ACS input, or a low-dimensional density beat free per-pixel logits?

Week 1 (`reports/loupe_training__seed_spread_r8/report.md`) found that the seeds' masks agree in the smooth band
(correlation 0.98) but not pixel by pixel (0.13). The density arm D tests directly whether the smooth density is all
that matters.

**Descriptive addendum (user, 2026-12-07):** LOUPE at R=12, 16 and 20, 3 seeds each. Does the seed spread, the mask
agreement and the gap to a fixed pattern change with R? It has no pass/fail rule against the other arms.

## Why full data, not the plan's 20% screen

- At 20%, the three frozen week-1 LOUPE masks scored 0.013 dB apart (F 0.12): 20% data cannot rank masks.
- At 20%, joint runs beat VarNets trained on the same masks frozen by 0.16–0.22 dB, and that vanished at full data
  (−0.02 to +0.01). A 20% screen could report a gain that does not hold.
- At full data the masks did differ: frozen-mask rows 0.064 dB apart in 3/3 VarNet seeds.
- Week-1 full-data runs took about 2.7 h each on CoreHPC RTX PRO 6000s.

## Control (arm L)

Week 1's joint arm, run again on one platform:

| Setting | Value |
|---|---|
| Data | full local v1 FLAIR + knee (`fastmri_local_v1_flair_knee`, `datasets.limit_volumes=1`) |
| Sampling | R=8, `sampler.budget_over=acquired`, `sampler.preselect_num=10`, 320×320 |
| Reconstructor | E2E VarNet, 6 cascades × 18 channels, Muon + LayerNorm (the `main` default) |
| Training | 100 epochs, recon lr 1e-3, step ×0.1 at epoch 90, batch 16, `training.num_step=1` |
| Sampler | `loupe_2d`, uniform-noise start (`loupe_vd_init_power=0`), slope 10, straight-through, sampler lr 1e-3, one shared mask, no flat-mask batches |
| Seeds | 42, 43, 44 |
| Metric | trainer apodized per-anatomy metric mask; full local v1 val; `last_model.pt`; 2 seeded draws (1234, 4321) |
| Platform | CoreHPC, RTX PRO 6000 only, one software stack for every run |

L is rerun rather than reusing week 1's `J_s*` because `main` has changed since. Week 1's full-data `J_s*` (same platform)
become a repeatability check, reported descriptively.

## Experiment arms

Only the sampler differs from L. Same seeds, budget, data and epochs.

| Arm | Sampler | Settings |
|---|---|---|
| L | free logits | as above |
| U0 | U-Net sampler, constant input | `conv_2d`, `sampler.fixed_input=true` (a frozen random input; the U-Net learns), `conv_2d` defaults otherwise (chans 64, depth 4, logit limit 6), sampler lr 1e-3 |
| UA | U-Net sampler, ACS input | `conv_2d` defaults: reads the k-space measured at the step (the pre-selected centre) and the mask, sampler lr 1e-3 |
| D | low-dimensional density, 11 parameters | new `density_2d`, sampler lr 1e-3, slope 10 (below) |

**`density_2d` (D).** logit(k) = slope × f(k), p = sigmoid(logit), then the same budget rescale and Bernoulli
straight-through draw as LOUPE. With ky, kx the offsets from the k-space centre in units of the half-extent:
- elliptical radius r = sqrt((ky·e^(−a))² + (kx·e^(a))²), with a the log-aspect ratio (1 parameter);
- a radial profile, piecewise linear in r over 8 knots evenly spaced on [0, √2]: value b at r = 0, and each next knot
  lower by softplus(d_j), so the profile never rises with r (8 parameters);
- a half-plane term c · tanh(u / 0.05), u = ky·cos θ + kx·sin θ (2 parameters, c and θ), so the density can be
  one-sided as LOUPE's partial-Fourier layouts are (`reports/loss_domain__loupe_loss_partial_fourier/`).

It starts flat: b = 0, d_j = −5, a = c = θ = 0. Its only difference from L is the parameterization; the draw is the
same. A Poisson-disc draw from D's learned density is scored at eval only, as a secondary readout (it cannot pass
gradients in training, and the draw type would be a second difference from L).

**Addendum arms.** `L` at `--acceleration 12`, `16` and `20`, seeds 42–44, everything else as L.

Arm names: `L_s<seed>`, `U0_s<seed>`, `UA_s<seed>`, `D_s<seed>`, `L_r<R>_s<seed>`. 21 runs.

## Noise floor (week 1, full data)

- Joint seed range 0.055 dB (CI 0.037–0.071); within-row VarNet SD 0.030 dB.
- A CAIPI run repeated with the same seed scored 0.26 dB above its twin, so one run can be off by that much.
- The VarNet is built before the sampler from the same seed, so its starting weights should match across arms; the
  validate job checks this. The samplers draw differently from the global random stream during training, so runs are
  not paired beyond the start. The criteria compare arm means, with all 9 cross-seed pairings as the sign check.

## Readouts

1. **Primary:** pooled PSNR per run on full val, plus NMSE and SSIM, and per condition (brain, knee PD, knee PDFS).
2. **Mask quality without co-training:** each static arm's final probability map (L, U0, D) is scored on week 1's 9
   frozen-mask VarNets (`F_m*_v*`, full data), by writing it as LOUPE logits into the network's sampler, as week 1's
   swap scorer did. U0's map is its U-Net output for the constant input. UA's masks vary per slice: its readout is the
   correlation between its brain and knee mean maps and its slice-to-slice variation.
3. **Mask agreement across seeds:** unsmoothed, smooth-band and pixel-band correlation, top-k Dice, radial profile, as in
   week 1 (`scripts/plots/seed_spread_r8_masks.py`).
4. **Addendum:** seed range and mask agreement per R, and L's expected samples inside radius 48 px per R.

## Success criteria (each of U0, UA, D against L, on 3-seed pooled-PSNR means)

| Outcome | Rule |
|---|---|
| Better | mean ≥ +0.10 dB and all 9 arm-vs-L seed pairings positive |
| Worse | mean ≤ −0.10 dB and all 9 pairings negative |
| Tie | \|mean\| < 0.05 dB |
| Inconclusive | anything else |
| Invalid | pooled SSIM < 0.80 on any run: debug and rerun in full, never report it |

UA against U0 uses the same rules: does ACS input help once the parameterization is fixed?

The readout-2 swap scores are supporting evidence for why an arm wins or loses; they do not change the outcome.

## Expected outcomes

| Arm | Expected against L | If it comes out otherwise |
|---|---|---|
| U0 | tie or slightly worse: a U-Net favours smooth maps and loses pixel-level structure | Better: the parameterization alone matters, and 2b builds on U0 |
| UA | ties U0: earlier ACS-input conv samplers gave brain and knee the same mask (r ≥ 0.988, `reports/ADAPTIVITY_MECHANISMS_R8.md`) | Better than U0: the first evidence that adaptivity helps at R=8 |
| D | 0.1–0.3 dB worse if pixel-level structure matters | Tie: 11 parameters do as well as LOUPE's 102,400 logits; the optimum is flat, and a canonical density is enough |

An earlier report (`reports/conv_vs_loupe_r8/`) had a conv sampler about 0.58 dB behind LOUPE. It used the old metric
mask and less data, so it suggests a direction only.

SSIM is expected around 0.86 for the LOUPE-family arms at full data (week 1: 0.859–0.863), NMSE moving opposite to PSNR.

Addendum: PSNR falls with R; the seed range is expected to grow with R, and mask agreement to fall. Hypotheses only.

## Compute plan

- **Validate job** (one RTX PRO 6000; training jobs depend on it with `afterok`): shipped commit and clean tree; test
  suite; 10%-of-an-epoch smokes of L, U0, UA, D and L at R=20; the VarNet starting weights identical across the five at
  seed 42; each smoke recorded the shipped commit; SSIM ≥ 0.3 after the smoke (a bug catcher); the sampled fraction
  within 0.01 of 1/R of each slice's acquired k-space.
- **Training:** 21 runs, about 2.7–4 h each (the U-Net samplers add cost), 6 h limit, 96 GB, 10 CPUs.
- **Scoring:** one job for own-mask scores, the swap readout and mask agreement.
- About 70–90 GPU-hours; roughly one day of wall time if the queue allows.
- Crashed runs are resubmitted in full. Runs log to wandb offline and are synced from the lab server.

## Related, not overlapping

`exp/loupe_training__loupe_competence_gate_r8` (another session) changes when flat-mask batches happen, not how the mask
is parameterized.
