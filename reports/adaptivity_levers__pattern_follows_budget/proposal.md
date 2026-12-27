# Proposal: let the sampling pattern change with each scan's budget, on Skyra 3T T2

- **Topic / branch:** `adaptivity_levers__pattern_follows_budget`, `exp/adaptivity_levers__pattern_follows_budget`, from main
  `28d424c`.
- **Approved by the user in chat, 2026-12-24.** The question, arms, budgets, controls, criteria and compute are the approved ones; the
  exact definitions below were written out for this commit. The success criteria are frozen with it.
- **Builds on** `adaptivity_levers__skyra_t2_first_look_budget` ("the T2 plan" below), which is still running. Its data split, training
  recipe, budget ladder and control runs are reused; its code is copied into this branch's first run commit.

## Question

The T2 plan gives every scan its own amount of k-space but always samples it with one learned pattern, for longer or shorter. When each
scan gets its own budget, does a pattern that changes with the budget beat one pattern sampled for longer?

This is roadmap step 2 (choose the acceleration per scan). Existing work adapts one of the two: CUTE-MRI (arXiv 2508.14952) adapts the
acceleration with fixed masks.

## Definitions

- **Budget:** share of a slice's acquired k-space, 10 x 10 centre included. R = 1 / budget. The ladder has 16 budgets, 6.25% to 25% in
  1.25-point steps ("points" are percentage points of k-space).
- **First look:** the first 6.25% of k-space (R=16), the same for every scan. The budget is chosen after it, so every mask contains it.
- **Scan PSNR / SSIM:** mean over the scan's slices of the trainer's metric (apodized metric mask).

## Arms

- **Control, `T2_range_s42/43/44`:** the T2 plan's runs. One learned pattern (blue-noise `loupe_2d`), E2E VarNet 6 cascades x 18
  channels, 10 x 10 centre, trained on 620 Skyra T2 scans with a random R from 4 to 16 per slice, 60 epochs. Seed 42 is reused as it is;
  43 and 44 come from that plan's second stage.
- **Experiment, `T2_follow_s42/43/44`:** the same recipe with `sampler.budget_patterns=[4,16]`. Nothing else differs.

**What `budget_patterns` does.** There are two learned patterns, one for R=4 and one for R=16. For a slice at acceleration R:
1. Its own pattern is the blend of the two, linear in log R (on the logits): all of the first at R=4, all of the second at R=16.
2. The first look is drawn from the R=16 pattern at 6.25%.
3. The rest is drawn from the slice's own pattern with the same blue-noise thresholds, until the mask holds exactly the budget.

Both patterns start from the control's random draw, so at the first step both arms make the same masks. Training and scoring use the same
rule.

## How a scan's budget is chosen

The same budget goes to both arms, so any difference comes from where the samples are, not how many there are. For each seed, the T2
addendum's `rings` predictor (energy of the first look in 10 k-space rings, and the noise level) is fitted on the control's 200 predictor
scans and applied to its 227 test scans, unchanged.

## Success criteria (frozen)

Difference = `T2_follow` minus `T2_range` with the same seed, on the same scan at the same budget. Primary number: the mean PSNR
difference over the 227 test scans at the scans' own budgets, averaged over seeds 42, 43 and 44. Its 95% CI is a scan bootstrap within
site of the seed-averaged differences.

- **Success:** at least +0.10 dB, 95% CI above 0, above 0 in 3 of 3 seeds, and a mean SSIM difference that is not negative.
- **Failure:** below +0.05 dB.
- **Inconclusive:** anything else.

**Start:** only if the T2 plan's go/no-go (its criterion 1) passes. If it fails, nothing runs here without a new decision by the user, also
if another predictor looks good enough, because the control's seeds 43 and 44 would then be two extra training runs.

**Early stop:** `T2_follow_s42` against `T2_range_s42` on the 200 predictor scans. It must gain at least 0.10 dB PSNR averaged over the five
budgets from 20% to 25%, and lose no more than 0.05 dB at 12.5%. Otherwise seeds 43 and 44 are not trained and the test scans are not
scored.

## Extra controls (no training, reported, no criterion)

- **One fixed budget:** both arms with every scan at the T2 plan's tuned fixed budget. This shows what the pattern is worth to a site that
  never adapts.
- **Another scan's budget:** the same budgets, shuffled between the test scans (mean over 200 shuffles). If the pattern's gain is the same,
  it comes from matching the pattern to the amount of k-space, not to the scan.

Both are also reported as mean k-space used, mean scan SSIM and share of scans good enough (the T2 plan's definition).

## Expected

- About +0.1 dB at the scans' own budgets, so passing is close to a coin toss. The predicted budgets will mostly sit near 20% to 25%
  (R=5 to 4). On FLAIR, a pattern learned at R=4 beat the all-R pattern there by 0.05 dB (95% CI 0.02 to 0.08) on the network trained for
  every R, and by 0.33 dB on a network trained with it (one seed).
- More at small budgets, which few scans will get: at R=16, a pattern learned there beat one learned at R=8 by 0.4 to 1.1 dB (FLAIR +
  knee runs).
- No gain at 12.5% (R=8), where the blend is halfway.
- If the gain is there only at small budgets, one pattern is enough for a protocol near R=4 to 5.

## Noise floor

About 0.05 dB between seeds of the same recipe, but one same-seed repeat once differed by 0.26 dB
(`reports/loupe_training__seed_spread_r8/`). Hence three seeds, all of which must agree in sign.

## Compute

CoreHPC, one RTX Pro 6000 per run: three training runs of about 5.6 hours each (measured on `T2_range_s42`; plan for 6), one first and the
other two after the early stop, plus one ladder on the predictor scans and three on the test scans. Crashed runs are rerun in full.

## Caveats known now

- The T2 plan's caveats apply: single-point sampling in both in-plane directions stands in for the phase-encode plane of a 3D scan, no
  echo-train effects are modelled, and Skyra 3T stands in for a noisier 0.55 T scanner.
- On 36 FLAIR scans the ring profile predicts the budget about as well as SNR does, not better. That does not matter here, because both
  arms get the same budgets.
- The two-pattern arm has twice the pattern parameters. A gain could in principle come from that and not from following R. The gain
  should then also appear at R=8, where the blend uses both patterns equally.
