# How should a sampler turn its scores into a mask? Spaced, deterministic and coupled selection (proposal, 2026-12-10)

| | |
|---|---|
| Status | **Frozen 2026-12-10** as the first commit on `exp/multistep_adaptivity__spaced_deterministic_draw`. Approved by the user on 2026-12-10 with one change: **one seed (42) for now**. The decision rule does not change after this commit; any change is stated in the report with its reason. |
| `main` | `df93298`, pushed (`main...origin/main` = 0 0). |

- **Topic / branch / report:** `multistep_adaptivity__spaced_deterministic_draw` ·
  `exp/multistep_adaptivity__spaced_deterministic_draw` · `reports/multistep_adaptivity__spaced_deterministic_draw/`

## Question

Every sampler here (LOUPE `loupe_2d`, SeqMRI `seqmri_2d`) turns its score map into a mask the same way:

1. **Normalization** (`RescaleProbMap`): when the map's mean over the available locations is above the budget share, every
   probability is multiplied by the same factor r = budget share / map mean. The most confident location then has
   probability r, never 1.
2. **Draw**: an independent coin flip per location (`p > u`, u ~ U(0, 1)), so neighbouring locations clump and the
   acquired mask changes from draw to draw.

Measured on the trained rotation15 maps (one example slice per run, `spacing/maps_*.npz` of
`reports/multistep_adaptivity__seqmri_rotation15/`), every map sits in the multiply-down branch:

| Run | r = top probability after normalization |
|---|---|
| L, LOUPE at mask lr 1e-3 | 0.88 |
| F, 4-step SeqMRI at sampler lr 1e-5, steps 1 / 2 / 3 / 4 | 0.33 / 0.42 / 0.59 / 0.95 |

and no location in any run has probability > 0.99. The spacing diagnostics of the same report found that the loss
rewards spacing (a location 1 px from a sample is worth about 0.2 within-band SD less than one 2–3 px away), that the
U-Net can represent a 1-px exclusion, and that F already avoids its earlier steps' samples. What is left is the rule
that turns scores into a mask: it cannot commit (normalization), cannot space within a step (independent draw), and
cannot couple two locations ("acquire these together / not both").

This asks which selection rule is best, and how much of F's 0.1–0.2 dB lead over LOUPE is spacing. Roadmap step 3
(multi-step): if F's lead is mostly a better draw, a static sampler with that draw is the control F has to beat.

"Deterministic" here means: the acquired mask is a fixed function of the network's output, with no random number at
evaluation, so the mask reported is exactly the mask acquired.

## Selection rules (new `sampler.selection` values)

| Rule | Training | Evaluation |
|---|---|---|
| `bernoulli` (existing, control) | normalization + fresh coin flip | normalization + coin flip |
| `blue_noise` | normalization + a fixed blue-noise threshold map (void-and-cluster, one map over the grid, fixed seed), shifted to a random position (with wrap) per slice; the same shift for all of a slice's steps, so later steps fill the gaps of earlier ones. Each location's threshold is still U(0, 1), so E[mask] = p and the straight-through gradient is unchanged | the same map at zero shift: deterministic |
| `capped` | no multiply-down normalization: p_i = sigmoid((z_i − λ) / τ), z = logit of the network's map, λ by bisection so the expected count equals the budget (implicit gradient through λ). Confident locations reach exactly 1. Coin-flip draw from p with the straight-through gradient. τ anneals geometrically from 1 to 0.05 over epochs 0–50, then stays | top-k of z over the available locations (the τ → 0 limit): deterministic, exact budget |
| `capped_pair` | `capped`, selected in 4 rounds of budget / 4; before each round, z ← z − K ⊛ (mask so far), with K a learned 9 × 9 kernel (centre 0, zero at the start, trained with the sampler). Negative K = "acquire together", positive K = "avoid" | same rounds with top-k per round: deterministic |

Not trained: top-k on raw scores (Stage 0 only; it clumps, g1 1.71 in `reports/spacing_vdinit_r8/`) and `dcm` (it bakes
in a variable-density prior, a confound).

## Control and setting

Upright FLAIR tier F, R = 8, 6 × 18 VarNet, 10 × 10 centre, 100 epochs at 1e-3 with ×0.1 at epoch 90, the fscr1 /
seqmri_lr_bias_r8 recipe (`scripts/launch/hpc/multistep_adaptivity__seqmri_lr_bias_r8/`), scored on the FLAIR dev half
with the trainer's apodized metric mask. The tilted (rotation15) data is not used: its code is on an unmerged branch.
Controls are rerun at this branch's run-state commit; nothing is reused for the contrasts.

## Stage 0: evaluation-only swap (no training, local GPUs 0–1)

Existing upright checkpoints `F_4_s42_lrs_tF` (F at sampler lr 1e-4), `F_4_s42_fscr1_tF_r150` (F, shared lr) and
`L_1_s42_fscr1_tF_r150` (LOUPE), each scored with: coin flip (8 draws), blue noise at zero shift, blue noise at 8 random
shifts, top-k on the rescaled map, and the normalization cap r over all dev slices. A lower bound: their VarNets trained
on coin-flip masks.
**Gate:** blue noise − coin flip ≥ +0.03 dB on LOUPE or on either F. Otherwise stop and report.

## Stage 1: trained arms, seed 42 (CoreHPC, RTX PRO 6000)

| Run | Sampler | Selection | Seed |
|---|---|---|---|
| `L_white` | LOUPE (`loupe_2d`, mask lr 1e-3) | `bernoulli` (control) | 42 |
| `L_blue` | LOUPE | `blue_noise` | 42 |
| `L_capped` | LOUPE | `capped` | 42 |
| `L_pair` | LOUPE | `capped_pair` | 42 |
| `F_white` | F (`seqmri_2d`, 4 steps, signed-log input, sampler lr 1e-5) | `bernoulli` (control) | 42 |
| `F_blue` | F | `blue_noise` | 42 |

Within a pair only `sampler.selection` (and for `capped*` its τ schedule) differs. F at sampler lr 1e-5 has only been run
on tilted data, so `F_white` is also its first upright run.

**Compute:** 4 × 5.1 h + 2 × 19.2 h ≈ 59 GPU-hours, about 20 h of wall clock in parallel. Crashed runs are rerun in full.

## Readouts

- PSNR / SSIM / NMSE on the dev half; contrasts are paired over volumes with a volume bootstrap 95% CI (10,000
  resamples). Each model is scored with its deterministic evaluation mask and with 8 random draws (coin flips, blue-noise
  shifts, or coin flips from the final-τ p for `capped*`).
- Spacing `g1`: how often two adjacent pixels are both sampled, relative to independent draws from the mask's own local
  density (1 = independent, 0 = never).
- Achieved acceleration; the learned kernel K of `L_pair`.
- Report: training curves, recons with error maps, per-step masks (coin flip vs blue noise, and the blue-noise map),
  units beside every number, a plain-words label for every run name.

## Noise floor

Joint LOUPE + VarNet seed spread is about 0.05 dB at R = 8 (`reports/loupe_training__seed_spread_r8/`); F's is unknown.
With one seed a pass is **provisional**: it needs seeds 43 and 44 before a merge verdict.

## Expected outcomes

- `L_blue − L_white`: +0.10 to +0.15 dB (Poisson-disc vs coin flip at fixed density +0.10 dB, `spacing_vdinit_r8`;
  11-parameter density with Poisson-disc draws +0.09 to +0.12 dB, sampler_param_r8).
- `F_blue − F_white`: +0.03 to +0.08 dB; F already spaces between steps, so only within-step clumping is removed.
- `L_capped − L_white`: within ±0.05 dB (a fixed top-k mask tied a coin-flip draw, +0.035 dB).
- `L_pair`: near `L_blue`, with a mostly positive (avoiding) K.

## Success criteria (seed 42; provisional until seeds 43–44)

| # | Readout | Success | Inconclusive | Failure |
|---|---|---|---|---|
| 1 (primary) | `L_blue − L_white` | ≥ +0.10 dB and 95% CI above 0 | +0.05 to +0.10 dB, or CI includes 0 | < +0.05 dB |
| 2 | `F_blue − F_white` | ≥ +0.10 dB and CI above 0 | +0.05 to +0.10 dB, or CI includes 0 | < +0.05 dB |
| 3 | Is F's lead spacing? | "mostly spacing" if `F_blue − L_blue` ≤ half of `F_white − L_white` | — | not readable if `F_white − L_white` < +0.10 dB |
| 4 | Cost of determinism (`L_capped − L_white`) | free if within ±0.05 dB | — | costly if < −0.05 dB (the random draw helped training) |
| 5 | Coupling (`L_pair − L_white`) | ≥ +0.10 dB and CI above 0; "just spacing" if within 0.03 dB of `L_blue` | +0.05 to +0.10 dB | < +0.05 dB |
| 6 | Deterministic vs random evaluation, each new arm | free if the deterministic mask is within ±0.02 dB of the mean over 8 random draws | — | — |

Implementation checks (block the analysis, not results): blue-noise arms' `g1` ≤ 0.25 outside the 10 × 10 centre;
achieved acceleration within ±2% of R = 8; SSIM > 0.80.

**What other outcomes mean.** 1 passes and 2 fails: F's ability to read the data is not a better draw, and LOUPE with
blue noise becomes the control the multi-step line must beat. 1 and 2 pass and 3 says "mostly spacing": F's lead was
mainly spacing. 1 fails: a 1-px spacing gain does not survive joint training of mask and VarNet (the earlier
Poisson-disc gains came from fixed masks with only the VarNet trained). 5 passes beyond `L_blue` with negative K
entries: learned "acquire together" coupling is a new finding.

## Follow-up (not in this branch's runs)

Seeds 43–44 for any provisional pass; the best normalization-free rule (`capped` / `capped_pair`) on F.
