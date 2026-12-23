# Can a reference-free rule stop acquisition better than a fixed budget, on a VarNet trained across budgets? (2026-12-22)

| | |
|---|---|
| Code | results produced at `afaa960` (run state 4: report figures and run.sh for variable_budget_stopping); branch `exp/adaptivity_levers__variable_budget_stopping` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 7 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 38 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-23): park.
Branch: `exp/adaptivity_levers__variable_budget_stopping` @ `82e76d3`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-adaptivity_levers__variable_budget_stopping exp/adaptivity_levers__variable_budget_stopping`

Why: the primary criterion is not met in any of the 3 seeds. The frozen hold-out rule uses as much k-space on test as one fixed
budget (22.6% against 22.5%) and leaves more slices short of good enough (90.2% against 93.3%). Criteria 1 and 2 are met, so the
training option stays on the branch for the next budget experiment. The result covers a separate stop for each slice; one
decision per scan, pooled over its slices, was not tested as a rule.

- **Branch:** `exp/adaptivity_levers__variable_budget_stopping`. Proposal `ad7f32b`, training `2aec424`, ladder scoring `b6dcf98`,
  rule frozen on validation `652a6b6` (before any test scan was scored), figures and `run.sh` `afaa960`.
- **Outcome:** training across budgets worked (criteria 1 and 2 met). The stopping rule **fails** on test (criterion 3): it
  saves nothing against one fixed budget.
- **Recommendation:** park. The training option (`sampler.acceleration_range`, off by default) is worth taking from the branch
  when the next budget experiment starts.

## Proposal vs outcome

"Points" are percentage points of acquired k-space. Brackets are 95% CIs from a scan-level bootstrap.

| # | Frozen criterion | Result | Verdict |
|---|---|---|---|
| 1 | At R=8, `L_range` is at most 0.15 dB below `L_blue` (val, mean of 3 seeds), and its mean PSNR rises at every budget step up to R=4 | −0.028 dB (−0.025 / −0.031 / −0.029); smallest rise 0.140 dB per step | **met** |
| 2 | A perfect rule uses at least 2 points less than the fixed budget (val) | 3.30 points (3.21 / 3.35 / 3.32) | **met** |
| 3 (primary) | On test, the frozen rule saves at least 1 point against the fixed budget and against the SNR lookup, CI above 0, with a good-enough rate at most 2 points lower, in 3 of 3 seeds | see the next table | **not met**, 0 of 3 seeds |

| Criterion 3, test | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Saving against the fixed budget (points) | −0.19 [−0.58, +0.21] | −0.02 [−0.36, +0.33] | +0.04 [−0.32, +0.40] |
| Good-enough rate against the fixed budget (points) | −2.4 | −4.1 | −2.8 |
| Saving against the SNR lookup (points) | −1.03 [−1.48, −0.59] | −0.86 [−1.31, −0.41] | −0.79 [−1.20, −0.39] |
| Good-enough rate against the SNR lookup (points) | −3.6 | −5.2 | −4.6 |

The proposal calls a saving ≤ 0 against the fixed budget a failure. It does not say whether that means the seed mean or each
seed. The mean is −0.06 points, so this report reads it as a failure; seed 44 alone is +0.04.

## Question

If one LOUPE + VarNet is trained across many k-space budgets, does quality keep rising with more data, and can a rule that never
sees the reference then stop each slice better than one fixed budget? This is roadmap step 2 (choose the acceleration per scan).
Budgets are shares of the acquired k-space: 12.5% is R=8 and 25% is R=4. A slice is **good enough** when its SSIM is within
0.01 of its own SSIM at 25%.

## Runs compared

All: FLAIR tier F, LOUPE (`loupe_2d`) with blue-noise draws, E2E VarNet 6 cascades × 18 channels, 10×10 centre, 100 epochs,
batch 16, trained on CoreHPC and scored at `last_model.pt`.

| Run | Plain words | Training code | Trainer validation at epoch 100 |
|---|---|---|---|
| `L_blue_s42/43/44` (control, reused) | trained at R=8 only | `e47b7a7` (42), `0f4bea0` (43, 44) | 34.78 / 34.76 / 34.73 dB, SSIM 0.967 |
| `L_range_s42/43/44` | each training slice gets a random R from 4 to 16 (log-uniform) | `2aec424` | 34.79 / 34.77 / 34.73 dB, SSIM 0.967 |
| `L_R4_s42` (reference) | trained at R=4 only | `2aec424` | 36.57 dB, SSIM 0.977 (at R=4) |

Trainer validation covers half the validation scans (307 slices) and is on a different scale from the ladder scores below.

## Methods

1. **Budget ladder** (`score_budget_ladder.py`): 16 nested masks per slice, 6.25% to 25% in 1.25-point steps, one draw seed.
   Validation: 40 scans, 605 slices. Test: 40 scans, 615 slices.
2. **Hold-out readout**: at each step, the samples outside the centre are cut into 4 folds. Each fold is predicted from the
   others, and the share of its energy the reconstruction misses is recorded, averaged over 4 different splits.
3. **Policies** (`analyze_budget_stopping.py`):
   - *fixed budget*: the smallest one that makes at least 90% of slices good enough;
   - *SNR lookup*: one budget per tertile of image SNR, read at 6.25%;
   - *10 hold-out rules*: 5 readouts, each stopping at a level or when it stops falling over 2 steps (a plateau);
   - *perfect rule*: the first good-enough step, which needs the reference.
4. **Choice**: validation numbers leave one scan out. The cheapest hold-out rule within 2 points of the fixed budget's rate was
   frozen, with one threshold per seed, and applied once to test. It is the hold-out energy missed divided by the energy missed
   on the centre samples the model was given, stopped at a plateau (`over_fitted:plateau`).
5. **Exploratory breakdown** (`variable_budget_stopping_figures.py`), chosen after seeing validation results: whole-scan
   stopping, end slices, and the readouts used as a one-time lookup.

## Results

### 1. Training across budgets works
Mean PSNR (dB) on validation, 605 slices, range over seeds.

| Model | 6.25% | 12.5% (R=8) | 18.75% | 25% (R=4) |
|---|---|---|---|---|
| Trained at R=8 only (`L_blue`) | 30.0–30.5 | 33.47–33.52 | 33.3–33.6 | 30.71–32.03 |
| Trained at random R 4–16 (`L_range`) | 31.98–32.00 | 33.45–33.49 | 34.27–34.35 | 35.01–35.10 |
| Trained at R=4 only (`L_R4`, 1 seed) | 24.94 | 31.00 | 34.25 | 35.42 |

`L_range` matches the control at R=8 and keeps improving, where the control peaks near 16% and then falls. Against the R=4
specialist it is 0.32 to 0.42 dB and 0.004 to 0.005 SSIM lower at R=4 (reported, not gated; one `L_R4` seed).

![Quality along the budget ladder](figures/quality_vs_budget.png)

### 2. No hold-out rule beats a fixed budget
Mean of 3 seeds.

| Policy | Val: k-space used | Val: good enough | Test: k-space used | Test: good enough |
|---|---|---|---|---|
| Perfect rule | 19.2% | 100% | 18.9% | 100% |
| SNR lookup | 21.7% | 93.6% | 21.7% | 94.7% |
| One fixed budget | 22.5% | 92.6% | 22.5% | 93.3% |
| Frozen hold-out rule | 22.5% | 92.6% | 22.6% | 90.2% |
| Other 9 hold-out rules | 23.1–24.3% | 91.3–93.4% | not scored | not scored |

The SNR lookup saves 0.83 to 0.84 points against the fixed budget on test (lowest CI bound 0.50) with a rate 1.1 to 1.8 points
higher. That is below the 1-point bar the proposal set for a rule worth having.

![Policies on test](figures/policies_test.png)

### 3. By scanner (test, mean of 3 seeds)
Cells are k-space used / share of slices good enough.

| Scanner | Scans / slices | Fixed budget | SNR lookup | Frozen hold-out rule | Perfect rule |
|---|---|---|---|---|---|
| Aera 1.5T | 11 / 174 | 22.5% / 85% | 23.0% / 94% | 23.6% / 75% | 21.1% |
| Biograph mMR 3T | 3 / 45 | 22.5% / 90% | 22.7% / 98% | 21.0% / 81% | 20.2% |
| Prisma fit 3T | 6 / 92 | 22.5% / 96% | 21.4% / 97% | 22.0% / 96% | 18.4% |
| Skyra 3T | 15 / 226 | 22.5% / 97% | 21.5% / 99% | 21.7% / 98% | 17.9% |
| TrioTim 3T | 5 / 78 | 22.5% / 100% | 18.8% / 79% | 24.3% / 99% | 16.8% |

The frozen rule does worst on the 1.5T scanner, where it uses more k-space than the fixed budget and still leaves 25% of slices
short. The SNR lookup under-samples TrioTim (79% good enough).

### 4. Whole scans leave little to save (exploratory)
A 2D multi-slice scan ends when its last slice stops.

| Mean k-space per scan | Validation | Test |
|---|---|---|
| One fixed budget | 22.5% | 22.5% |
| Perfect rule, waiting for every slice | 23.1% | 22.9% |
| SNR lookup, waiting for every slice | 22.9% | 23.0% |
| Frozen hold-out rule, waiting for every slice | 25.0% | 25.0% |
| Perfect rule, waiting only for the middle slices | 21.0% | 20.7–20.9% |

In every scan, the slice that needs the most k-space is among the 3 lowest or 3 highest. Those end slices are about 40% of all
slices and need 1.2 points more on average. Ignoring them, a perfect rule would end the scan 1.5 to 1.8 points before the
fixed budget. If a scan counts as done when 90% of its slices are good enough, a perfect rule saves 1.1 to 1.5 points against
the best fixed budget for that target.

![Budget needed per slice and scan, test](figures/needed_budget_test.png)

### 5. The hold-out error carries about the same information as SNR (exploratory)
- **Ranking slices:** at R=8, hold-out energy missed over the held-out centre's correlates with the budget a slice needs
  (Spearman 0.63–0.72 on validation, 0.74–0.80 on test). Image SNR gives −0.65 and −0.73 to −0.74.
- **As a one-time lookup** on validation, it uses 21.3–21.7% of k-space at 92.7–93.7% good enough, against 21.7% at 93.6% for
  SNR. This readout costs 32 extra reconstructions per slice (16 for the hold-out, 16 for its
  floor); SNR costs none.

### 6. Secondary target, SSIM ≥ 0.90 (validation only)
Over the 78% of slices that reach 0.90 by 25% of k-space.

| Policy | K-space used | Good enough |
|---|---|---|
| Perfect rule | 9.7–9.8% | 100% |
| SNR lookup | 15.3–15.6% | 89–90% |
| Hold-out relative to first step, level | 15.7–16.0% | 91% |
| One fixed budget | 18.7–18.8% | 91% |

An absolute target leaves far more room, and both the SNR lookup and one hold-out rule use about 3 points of it. This was not
frozen for test. Per whole scan the perfect rule still needs 20.7–21.1%.

## Conclusions

- One VarNet can serve R=4 to 16 at almost no cost at R=8 (−0.03 dB, below the 0.05 dB seed spread in
  `reports/loupe_training__seed_spread_r8/`), and at 0.3–0.4 dB below a specialist at R=4.
- With this model there is room to adapt per slice (3.2 to 3.6 points), but the hold-out rules do not find it: 0 of 3 seeds pass.
- Image SNR is the better guide so far. It is cheaper, saves about 0.8 points on test, and is matched but not beaten by the
  hold-out error as a lookup.
- Per-slice stopping does not shorten a 2D scan under this target, because an end slice always needs close to the full budget.
- Hypothesis, untested: the relative target (within 0.01 SSIM of 25%) limits the room by construction. Mean SSIM rises about
  0.0025 per step near 25%, so most slices need about 20% whatever their difficulty.

## Caveats

- **Confound:** the controls ran on earlier commits of the same recipe (`e47b7a7`, `0f4bea0`).
- **Fixed after the proposal, before any `L_range` score existed** (`b6dcf98`): policies must match the fixed budget's rate, not
  just 90%; the fitted-centre floor was added beside the held-out-centre floor; samples of earlier steps are carried forward
  (at most 0.1% of a mask). The frozen rule uses that added floor.
- **Held-out-centre floor:** the VarNet never trained with a hole in its centre, so this is not a clean noise floor.
- **Coarse grid:** budgets move in 1.25-point steps, so the fixed budget overshoots its 90% target (92–94%).
- **Exploratory sections 4 to 6** were chosen after seeing validation results. The test numbers in section 4 are descriptive.
- **One draw seed** per ladder, one `L_R4` seed, FLAIR brain only. No echo-train effects are modelled, so this is not a claim
  about SPACE or about real scan time.
- **Test scans** had been scored once before for PSNR by other models, never for stopping.

## Figures

- `figures/training_curves.png`: training loss and trainer validation PSNR per epoch, all 7 runs.
- `figures/quality_vs_budget.png`: mean PSNR and SSIM along the ladder.
- `figures/policies_val.png`, `figures/policies_test.png`: k-space used by each policy, per slice and per scan.
- `figures/needed_budget_val.png`, `figures/needed_budget_test.png`: budget needed by every slice, scan by scan.
- `figures/recons_need_p10.png`, `_p50.png`, `_p90.png`: reference, reconstructions, error maps and masks at four budgets, for
  the validation slices at the 10th, 50th and 90th percentile of needed budget (`scripts/plots/variable_budget_stopping_recons.py`).

![Training curves](figures/training_curves.png)
![Median slice along the ladder](figures/recons_need_p50.png)

## Next steps

1. **Drop hold-out stopping for good quality on 2D scans.** Keep the readout for finding motion-corrupted echo trains
   (exploratory work, `/export/scratch/bkadota/reference_free_metrics_r8`), a different use.
2. **Choose the budget once per scan** from SNR and the header (field, scanner), with an absolute quality target and the end
   slices handled separately. Criteria to be frozen on validation first.
3. **Reuse `sampler.acceleration_range`** for any later budget experiment, so one model covers all R.

## Reproduce

`bash reports/adaptivity_levers__variable_budget_stopping/run.sh` regenerates `results/` and `figures/` from `ladders/`. The
first three steps need no GPU. The reconstruction figures need the seven run folders under `checkpoints/`, the raw fastMRI data
and one GPU. Check with `python scripts/report_manifest.py check reports/adaptivity_levers__variable_budget_stopping`.
