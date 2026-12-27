# Does a sampling pattern that changes with each scan's budget beat one pattern sampled for longer? Skyra 3T T2 (2026-12-27)

| | |
|---|---|
| Code | results produced at `271c286` (adaptivity_levers__pattern_follows_budget: scripts for the early stop's figures and a post-hoc mask swap, run.sh); branch `exp/adaptivity_levers__pattern_follows_budget` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 2 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 17 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status: parked.** Verdict (user, 2026-12-27): park. The early stop failed: the pattern that follows the budget is worse than one
  pattern at every budget. Seeds 43 and 44 were not trained and no test scan was scored.
- **Branch:** `exp/adaptivity_levers__pattern_follows_budget` @ `d96b8722d9278067c9e15451dcc3ac236ed211ff`.
  Return to the code with:
  `git worktree add ../SeqMRI-worktrees/exp-adaptivity_levers__pattern_follows_budget exp/adaptivity_levers__pattern_follows_budget`
  `sampler.budget_patterns`, `scripts/eval/analyze_pattern_follows_budget.py` and the CoreHPC launch scripts are not on `main`.
- **Answer:** no, not when the two patterns are learned this way. `T2_follow_s42` is worse than the one-pattern control at every one of
  the 16 budgets: by 0.059 dB at the scans' own budgets, by 0.150 dB at R=8 and by 0.405 dB at R=16.
- **Commits:** proposal `ed786ce`; trained and scored at `a6ae721`; First look budgets
  adopted at `dc85fc7`, before the scores were opened; results produced at `271c286`.
- **Recommendation (at the verdict):** park. The miss is 0.16 dB against a usual seed spread of about 0.05 dB, and the original early-stop rule fails
  as well.

### Proposal vs outcome

`T2_follow_s42` minus `T2_range_s42`, mean PSNR over the 200 predictor scans.

| Early stop | Needed | Measured (95% CI over scans) | Met |
|---|---|---|---|
| Gain at each scan's own First look budget (`amendment_2026-12-26_first_look_budgets.md`) | at least +0.10 dB | **−0.059 dB** (−0.069 to −0.048) | no |
| Loss at 12.5% of k-space (R=8) | at most 0.05 dB | **0.150 dB** (0.145 to 0.155) | no |
| As first frozen in `proposal.md`, decides nothing: average gain over 20% to 25% | at least +0.10 dB | −0.126 dB (−0.139 to −0.113) | no |

- Both versions of the rule stop the experiment, so the change of budgets did not decide the outcome.
- The success criteria on the 227 test scans were not evaluated.
- **The expectation was wrong.** The proposal expected about +0.1 dB at the scans' own budgets, nothing at 12.5% and more at small budgets.

## Question

The T2 plan (`reports/adaptivity_levers__skyra_t2_first_look_budget/`, on its own branch) gives every scan its own amount of k-space but
samples it with one learned pattern, for longer or shorter. Does it help to let the pattern change with the budget as well?

*Budget* is the share of a slice's acquired k-space that is sampled, from 6.25% (R=16) to 25% (R=4) in 16 steps. *First look* is the T2
plan's rule that picks a scan's budget from its first 6.25%. PSNR is in dB, higher is better.

## Runs compared

| Run | In plain words | Trainer validation at R=8 (40 scans) | wandb |
|---|---|---|---|
| `T2_range_s42` (control, reused) | one learned pattern for every budget | 42.80 dB, SSIM 0.991 | in `manifest.json` |
| `T2_follow_s42` (new) | two learned patterns, for R=4 and R=16, blended by each slice's R | 42.67 dB, SSIM 0.991 | `gh5vs19g`, ladder `v3du6k9t` |

- **Shared recipe:** blue-noise LOUPE with an E2E VarNet (6 cascades x 18 channels), 10 x 10 centre, 620 Skyra 3T brain T2 scans, a
  random R from 4 to 16 for every slice, 60 epochs, one RTX PRO 6000 on CoreHPC. The new run differs only in
  `sampler.budget_patterns=[4,16]`.
- **How the pattern follows the budget:** every slice gets the same first 6.25% from the R=16 pattern. The rest comes from the blend of both
  patterns, linear in log R.
- **Jobs:** validation 4006100, training 4006101 (5 h 1 min, 60 epochs, no errors), scoring 4006102.

## Methods

1. **Early stop** (`scripts/eval/analyze_pattern_follows_budget.py early-stop`). Both runs are scored at all 16 budgets on the 200
   predictor scans (3,076 slices). Each scan gets the budget that First look, fitted on the other 199 scans of the control, picks for it.
   Both runs use the same budgets. Intervals are a scan bootstrap within site.
2. **Two references without a criterion** (same script): every scan at the T2 plan's fixed 20%, and the same budgets handed to other scans
   (mean over 200 shuffles).
3. **Mask swap, post-hoc** (`reports/adaptivity_levers__pattern_follows_budget/analysis/swap_masks.py`). Both finished networks reconstruct
   both runs' masks on the 11 predictor scans that are on the lab server (172 slices). With its own masks each network reproduces its
   stored scores (mean difference 0.0001 dB, largest 0.06 dB for one slice).
4. **Patterns, training curves and figures** (`reports/adaptivity_levers__pattern_follows_budget/analysis/figures.py`).

## Results

### 1. Worse at every budget

![Gain by budget](figures/gain_by_budget.png)

| Budget | 6.25% | 8.75% | 12.5% | 15% | 17.5% | 20% | 22.5% | 25% |
|---|---|---|---|---|---|---|---|---|
| `T2_follow` − `T2_range`, dB | −0.405 | −0.247 | −0.150 | −0.080 | −0.007 | −0.040 | −0.121 | −0.221 |
| Scans First look puts there (of 200) | 0 | 0 | 10 | 34 | 30 | 21 | 2 | 9 |

- The loss is smallest around 17.5% and largest at both ends, where each learned pattern is used on its own. The proposal expected the
  opposite.
- SSIM hardly differs at the scans' own budgets (−0.0001).

### 2. The same with one budget for all, and with shuffled budgets

| 200 predictor scans | Mean budget | `T2_range` | `T2_follow` | Difference | Good enough: `T2_range` / `T2_follow` |
|---|---|---|---|---|---|
| Own First look budgets | 17.6% | 38.703 dB | 38.644 dB | −0.059 dB | 91.5% / 90.5% |
| 20% for every scan | 20.0% | 39.249 dB | 39.210 dB | −0.040 dB | 90.0% / 90.5% |
| Another scan's budget | 17.6% | 38.738 dB | 38.676 dB | −0.062 dB | 81.6% / 80.8% |

"Good enough" is the T2 plan's SSIM level for the control.

### 3. The run did learn a different pattern for each budget

![Masks](figures/masks.png)

At 6.25%, 48% of its samples lie within 64 px of the k-space centre, against 33% for the control. The two runs share 21% of their samples there,
51% at 12.5% and 69% at 25%. Above about 17% the control fills up the right half of k-space, which its pattern had learned to skip. The
amendment warned that a gain could come from avoiding that filler; there is no gain, and the control is 0.22 dB ahead at 25%.

### 4. Each network is tuned to its own masks (post-hoc)

![Mask swap](figures/swap_masks.png)

| PSNR against the control, dB (11 scans) | 6.25% | 12.5% | 17.5% | 25% |
|---|---|---|---|---|
| `T2_follow` network, its own masks | −0.50 | −0.15 | 0.00 | −0.21 |
| Control's network, `T2_follow` masks | −1.00 | −0.14 | −0.05 | −0.73 |
| `T2_follow` network, control's masks | −2.72 | −0.09 | −0.23 | −0.75 |

- Given the other run's masks, the control's network loses 1.0 dB at 6.25% and 0.73 dB at 25%, and the new network loses 2.2 dB and 0.54 dB. So this
  test cannot split the loss at the ends into a part for the pattern and a part for the network.
- At 12.5% the two layouts are most alike, and both the new masks (−0.14 dB with the control's network) and the new network (−0.09 dB with the
  control's masks) are slightly worse than the control.

### 5. The gap opens late in training

![Training curves](figures/training_curves.png)

At R=8 the new run was level with or slightly above the control until about epoch 25, then fell behind and ended 0.13 dB lower. The trainer
measures this separately from the scoring above, so the loss is not a scoring error.

## Conclusions

- **Learning one pattern for R=4 and one for R=16, and blending them, does not help here.** One pattern for all budgets is better at every budget
  (one seed).
- **It does not close the gap to a model trained for one budget.** The T2 plan found such a model 0.34 dB better at 20% (test scans, one seed). At 20%,
  `T2_follow_s42` moves the other way, by 0.04 dB (predictor scans).
- **Finished networks are a poor guide to what a pattern gains in training.** The expected +0.1 dB came from comparing patterns on finished networks, and
  section 4 shows how strongly those favour the masks they were trained with.
- **Hypothesis, untested:** the shared network is the limit. With two patterns it has to handle masks that differ more between budgets than the
  control's do.
- **Hypothesis, untested:** the shared first look holds the large budgets back, because every mask has to contain samples chosen for R=16.

## Caveats

- One seed. Seeds of the same recipe usually differ by about 0.05 dB, but one same-seed repeat in this project differed by 0.26 dB
  (`reports/loupe_training__seed_spread_r8/`). That bad luck alone explains a miss of 0.16 dB and a loss at all 16 budgets is unlikely, not impossible.
- This tests one way of following the budget: two patterns, a blend in log R and a shared first look. Other designs were not tried.
- The mask swap was added after the result was known and uses 11 scans.
- Before the scores were opened, the learned patterns had been looked at, and the losses of the first 3 of 60 epochs had been seen.
- The T2 plan's own limits apply: single-point sampling in both in-plane directions, no echo-train effects, one scanner model.
- `T2_follow_s42`'s checkpoint is untracked, in `~/data/seqmri_checkpoints/adaptivity_levers__pattern_follows_budget/`.

## Figures

- `figures/gain_by_budget.png`: the gain at each budget, and where First look puts the scans.
- `figures/masks.png`: both runs' masks at four budgets.
- `figures/swap_masks.png`: each network with its own and with the other run's masks.
- `figures/training_curves.png`: validation PSNR over the epochs, and the difference.

## Next steps

1. Park this line. Do not train seeds 43 and 44.
2. If per-scan budgets are taken up again, test the network first: a few models, each trained for a narrow range of budgets, against one model for all.
3. Judge new pattern ideas by training with them, and use finished networks only to rule ideas out.

## Reproduce

`bash reports/adaptivity_levers__pattern_follows_budget/run.sh`. It needs the T2 plan's commit `4738379` in the repository, both runs' checkpoints, the
new run's ladder on `/export/scratch`, and one GPU for about 5 minutes. Check with
`python scripts/report_manifest.py check reports/adaptivity_levers__pattern_follows_budget`.
