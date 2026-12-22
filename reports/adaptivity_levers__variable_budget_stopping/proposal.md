# Proposal: a VarNet trained across k-space budgets, and reference-free stopping on it

- Branch `exp/adaptivity_levers__variable_budget_stopping`, from main dcdf6f4 (local, 10 commits ahead of origin/main).
- Proposed in chat 2026-12-21; the owner answered "Can you try again?" after restoring the CoreHPC login, taken as the go.
- Roadmap: step 2 (choose the acceleration per scan), item 2 of `docs/experiments/adaptivity_levers/roadmap.md`.

## Question
If one LOUPE + VarNet is trained across many k-space budgets, does quality keep rising with more data, and can a
reference-free rule then stop acquisition better than a fixed budget?

Why now: in the exploratory simulation of 2026-12-21 (`/export/scratch/bkadota/reference_free_metrics_r8/stopping_sim`)
a VarNet trained only at R=8 lost quality beyond R=6. Every slice was therefore good enough at 11-13% of k-space, a
perfect rule saved only 1.7 points against a fixed budget, and no reference-free rule beat that fixed budget.

## Arms
All: LOUPE (`loupe_2d`), blue-noise draws, E2E VarNet 6 cascades x 18 channels, FLAIR tier F (every training scan),
10x10 centre, 100 epochs, batch 16, budgets counted over acquired k-space (`flair_arm_args` tier F recipe).

| Arm | Difference | Seeds | Status |
|---|---|---|---|
| `L_blue` (control) | trained at R=8 | 42, 43, 44 | reused: CoreHPC `multistep_adaptivity__spaced_deterministic_draw/runs`, code e47b7a7 (42) and 0f4bea0 (43, 44) |
| `L_range` (experiment) | `sampler.acceleration_range=[4,16]`: each training slice draws R log-uniformly from 4 to 16 (mean 13.5% of k-space) | 42, 43, 44 | train |
| `L_R4` (reference) | trained at R=4 | 42 | train |

R is drawn on the GPU, so data order and blue-noise shifts are those of the same-seed control. Trainer validation stays
at R=8. Confound to state in the report: the controls ran on earlier commits of the same recipe.

## Stopping test
- Ladder: 16 nested masks, 6.25% to 25% of acquired k-space in 1.25-point steps, one blue-noise map per slice.
- Good enough (primary): SSIM within 0.01 of the same slice at 25%. Secondary: SSIM >= 0.90, over the slices that reach
  it on the ladder.
- Rules: stop when a hold-out readout falls to a threshold, or stops falling over 2 steps. Readouts: hold-out energy
  missed (a) relative to the slice's own first step, (b) minus or relative to a floor measured in its fully sampled
  10x10 centre. Each averages 4 different 4-fold splits, the same splits at every step.
- Comparators: one fixed budget, a budget looked up from image SNR, and the oracle (first good-enough step).
- Rule, readout and threshold are chosen on the 40 val scans, aiming at 90% good enough (leave one scan out), then scored
  once on the 40 test scans (615 slices). Those scans were scored once before for PSNR by other models, never for stopping.
- Reported pooled, per scanner stratum, and per scan (a 2D multi-slice scan shortens only if all its slices stop).

## Noise floor
LOUPE + VarNet seed spread at R=8 is about 0.05 dB (`reports/loupe_training__seed_spread_r8/`). Stopping rules are compared
on the same slices of the same model, with a scan-level bootstrap, in each of 3 seeds.

## Success criteria (frozen)
1. Training worked: at R=8 the mean PSNR of `L_range` is no more than 0.15 dB below `L_blue` (val, mean over 3 seeds), and
   its mean PSNR rises at every ladder step up to R=4. `L_range` against `L_R4` at R=4 is reported, not gated.
2. Room to adapt: the oracle's mean budget is at least 2 points of k-space below the fixed budget chosen on val.
   Not met: stop here; no rule can be worth it under this definition.
3. Primary, on test: the chosen rule uses at least 1 point less mean k-space than both the fixed budget and the SNR lookup,
   with a good-enough rate at most 2 points below each, in 3 of 3 seeds, the 95% CI of the saving excluding 0.

Failure: criterion 2 not met, or the rule saves nothing (saving <= 0) against the fixed budget. Otherwise inconclusive.
Where the bars come from: 0.15 dB is 3x the seed spread. 2 points is just above the 1.7 the single-R model left. 1 point is
about 7% of the k-space of a 14% scan, the smallest saving judged worth a decision step.

## Expected
Criterion 1 passes with a 0.05-0.15 dB cost at R=8. Criterion 2 probably passes. Criterion 3 is uncertain: SNR drives both
the residual and the quality a slice can reach, so the SNR lookup may do as well as the residual.

## Compute
4 training runs of about 4.3 h on CoreHPC RTX Pro 6000 (the controls took 4.2-4.4 h), then ladder scoring, about 12 GPU-h.
Crashed runs are rerun in full.
