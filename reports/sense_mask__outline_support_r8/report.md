# Does an outline support from the 10 x 10 centre remove the cost of zeroed sensitivity maps? (2026-12-18)

| | |
|---|---|
| Code | results produced at `06d1d16` (analysis: criteria record the as-written SSIM validity separately from the PSNR outcome); branch `exp/sense_mask__outline_support_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 9 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 43 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status:** parked (2026-12-18). The owner chose to park. The outline support fixes the tissue cut (outline − pre
  +0.15 / +1.07 / +0.99 dB, brain / knee PD / knee PDFS), but it still trails maps over the whole FOV by
  −0.15 / −0.19 / −0.33 dB in every seed. The frozen PSNR outcome is "Improved, not viable". The per-protocol SSIM ≥ 0.80
  validity clause was not met as written (knee PDFS about 0.78 in all 9 runs, controls included). The owner's view: that
  clause was set too strictly and should be easier in future criteria.
- **Branch:** `exp/sense_mask__outline_support_r8` @ `d1b7206f3413f05994ebbe63be216485cfc94748`. Proposal `6b7a224`, run
  state `6c09905` (`sampler.sense_mask_method=pre_outline`, the three outline runs), results produced at `06d1d16`.
  Return to the code with:
  `git worktree add ../SeqMRI-worktrees/exp-sense_mask__outline_support_r8 exp/sense_mask__outline_support_r8`
  The `pre_outline` option is not on `main`.
- **Recommendation (at the verdict):** merge was recommended, with parking as an equal option. The outline is a strictly
  better support than the 0.1 threshold, but the experiment's question (does it remove the zeroed-maps cost?) is
  answered no.

### Proposal vs outcome

All differences are trainer-region PSNR in dB, `outline_region` minus a control, paired by seed (42 / 43 / 44).

| Frozen criterion | Bar | Measured | Met |
|---|---|---|---|
| Invalid run | finishes 40 epochs after at most one rerun; trainer SSIM ≥ 0.80 on every protocol | all 9 runs reached epoch 40 at the first attempt; knee-PDFS SSIM is 0.779–0.782 in **all 9 runs, the reused controls included** (outline − null: −0.0018 / −0.0015 / −0.0015) | **not met as written** (see below) |
| M (mechanism) | knee PD outline − pre ≥ +0.5 in 3 of 3 | +1.03 / +1.26 / +0.92 | met |
| Pass, brain | brain outline − null ≥ +0.10 in 3 of 3 | −0.16 / −0.13 / −0.16 | not met |
| Pass, knee | knee PD and PDFS outline − null ≥ −0.05 (mean of 3) | PD −0.19, PDFS −0.33 | not met |
| Cost removed | outline − null ≥ −0.05 (mean of 3) on all three protocols | −0.15 / −0.19 / −0.33 | not met |
| **Outcome** | | **Improved, not viable**, valid only if the knee-PDFS SSIM clause is waived | |
| Reported line: support viable | brain outline − null ≥ −0.30 (mean) | −0.15 | met |

- **About the SSIM row.** I wrote the invalid-run clause per protocol. Knee PDFS sits at about 0.78 SSIM in every run
  of this recipe: the reused controls here, `reports/sense_mask__loss_region_r8/report.md`, the seed-spread report and
  three others list it as a known open issue (SNR-limited protocol).
  - Read literally, the clause makes all nine runs invalid, the controls included. A rerun cannot change that: it is a
    property of the protocol, not a crash.
  - The earlier reports used pooled SSIM ≥ 0.80. On that reading every run is valid (0.849–0.858).
  - The outline arm's PDFS SSIM is within 0.002 of `null` in each seed.
  - The outcome above holds only if you waive the PDFS SSIM clause for this experiment. That is a decision for the
    verdict; I have not changed the frozen criterion.
- **Noise floor.** The seed spread of the `null_region` arm used here (range of the 3 seed means) is 0.08 / 0.25 /
  0.17 dB. The proposal quoted 0.09 / 0.14 / 0.18 dB from the earlier whole-image-loss runs.
  - On knee PD the mean gap (−0.19 dB) is inside the 0.25 dB spread.
  - All 9 paired protocol-by-seed differences outline − null are negative, from −0.13 to −0.38 dB.

## Question

Zeroing the sensitivity maps outside the `pre_network` support (RSS of the IFFT of the 10 x 10 k-space centre
> 0.1 x its max) costs 0.30 / 1.26 / 1.32 dB against maps over the whole FOV, when both are trained with the L1 loss
inside the metric mask (brain / knee PD / knee PDFS).
`reports/sense_mask__zeroed_maps_mechanism_r8/report.md` split that cost into tissue the support cuts (54–86%) and a
brightness offset inside the support. This experiment replaces the threshold with an outline built from the same
10 x 10 centre that cuts almost no tissue. It asks two things:
- Does the outline remove the cost in training?
- Does it also shrink the offset inside the support?

Conventions:
- PSNR and SSIM are per slice inside the trainer's apodized metric mask, peak = the slice's target max, averaged over
  slices.
- "Kept" means the metric mask inside the 0.1 support; "cut" means the metric mask outside it.
- dB differences are arm minus control.

## Runs compared

Recipe of all nine runs:
- joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm, R = 8 over the acquired region, 10 x 10
  preselected centre, blue-noise draw;
- flat-mask warm-up (0.25, decaying to 0 by epoch 12), 40 epochs, batch 16, 20% of local v1 train volumes;
- L1 loss inside the metric mask (`loss.loss_region=metric`).

The only change between arms is the support (`sampler.sense_mask_method`).

| Run | Plain words | Trained at | wandb | Full-val PSNR (dB) | Full-val SSIM | Train time (min) |
|---|---|---|---|---|---|---|
| `null_region_s42` / `s43` / `s44` | maps over the whole FOV (control); reused | `0270e32` | c2x1x32l / xr38obg4 / awb58s2t | 33.09 / 33.14 / 32.98 | 0.857 / 0.858 / 0.857 | 32.7 / 32.4 / 33.0 |
| `pre_region_s42` / `s43` / `s44` | maps zeroed outside the 0.1-threshold support; reused | `0270e32` | jkgk5bbm / 4rv6nomr / n3vkji3v | 32.10 / 32.07 / 32.10 | 0.849 / 0.849 / 0.849 | 34.0 / 32.7 / 32.5 |
| `outline_region_s42` / `s43` / `s44` | maps zeroed outside the outline support; new | `6c09905` | y945bnq3 / 2nkkxfxs / 2hm0bbel | 32.81 / 32.94 / 32.78 | 0.856 / 0.857 / 0.855 | 34.2 / 33.3 / 33.7 |

- **Full-val** means the scorer's pooled metric over all 1,938 val slices.
- **Run checks** (`results/run_checks.json`):
  - every run reached epoch 40;
  - the last flat-mask warm-up batch fell in epoch 10–11;
  - the evaluation mask was deterministic, with sampled fraction 0.125 (min = max);
  - the outline runs clipped 0.1–0.2% of steps.
- **Checkpoints:** `/export/scratch/bkadota/sense_mask__loss_region_r8/runs/<run>` (reused) and
  `/export/scratch/bkadota/sense_mask__outline_support_r8/runs/<run>` (new), linked under `checkpoints/`.

**The outline rule (frozen in the proposal).** From r = RSS of the IFFT of the 10 x 10 centre (scan-time data, no
anatomy label):
1. threshold r > 0.05 x max(r);
2. binary closing with an 8 px disk;
3. fill holes (4-connected);
4. keep the largest 4-connected component;
5. dilate with a 4 px disk.

It is implemented as `outline_support` in `activemri/reconstructors/SensetivityModel_mc.py`, with scipy fill and label
per slice.

**Reuse of the controls.** Two checks support reusing the controls:
- Identity check, run before launch (`results/identity.json`, from `reports/sense_mask__outline_support_r8/analysis/identity.py`): one short epoch at the new code is bit-identical to
  `0270e32` for the 0.1-support and whole-FOV paths (0 of 482 weight tensors differ, equal validation loss). The
  outline changes 481 of 482.
- Rescore check (`results/control_check.json`): `pre_region_s42`, rescored at this branch, matches its stored scores
  exactly (largest per-slice difference 0.0 in PSNR, SSIM, SSE and cut-pixel count, over 1,938 slices).

## Methods

1. **Scoring** (`reports/sense_mask__outline_support_r8/analysis/score_outline.py`). The outline runs' `last_model.pt` goes through the parked scorer
   (`reports/sense_mask__support_maps_loupe_r8/analysis/score.py`, unchanged) on all local v1 val volumes:
   - brain (FLAIR): 40 volumes / 605 slices;
   - knee PD: 20 / 673;
   - knee PDFS: 20 / 660.

   It records per-slice PSNR and SSIM in the trainer, kept, cut and background regions, using the fixed 0.1 support
   for every arm. The controls' scores were made by the same function
   (`reports/sense_mask__loss_region_r8/results`).
2. **Criteria and tables** (`reports/sense_mask__outline_support_r8/analysis/compare.py`). Per protocol, arm and seed it computes slice means; the frozen
   criteria; the arm contrasts per seed; and NMSE in the cut region (pooled over slices, in dB; 0 dB means the output
   is zero there).
3. **Gap split** (`compare.py`, as `decompose.py` of the mechanism report). Per slice, trainer SSE = kept SSE + cut
   SSE. The PSNR gap between two arms splits exactly into:
   - a kept part: the mean over both substitution orders of swapping the kept SSE;
   - a cut part: the rest.

   It is done twice:
   - on the fixed 0.1 regions, using the scorer's float32 SSE;
   - on the outline's own regions, using the saved float16 val images. Those images reproduce the scorer's trainer
     PSNR to within 0.005 dB on every slice.
4. **Production supports** (`reports/sense_mask__outline_support_r8/analysis/screen.py`). The trained `outline_region_s42` sensitivity network's forward is run
   with `pre_outline` and with `pre_network` on every val slice. The support depends only on the k-space centre. It
   is checked against the torch rule and against the 0.1 support the scorer saved.
5. **Kept-region offset** (`reports/sense_mask__outline_support_r8/analysis/image_readouts.py`, `compare.py`; as `offset.py` of the mechanism report).
   - offset = the mean over the kept region of (output − target) / peak; above 0 means too bright.
   - d = arm offset minus `null` offset, same seed and slice.
   - noise floor = the median of target / peak outside both the metric mask and the 0.1 support. It is a per-slice
     noise proxy.
   - Reported per protocol and per scanner stratum (manifest model and field, at least 30 slices): Spearman
     correlation of d with the noise floor.
6. **By scanner** (`compare.py`). The same PSNR contrasts per protocol and scanner stratum (at least 30 slices):
   - the mean over seeds of the stratum mean;
   - the minimum and maximum over the three seeds.
7. **Learned masks** (`compare.py`, parked `masks.py` definitions): smooth-band correlation (4 px Gaussian, over the
   grid minus the 10 x 10 centre) of p = sigmoid(slope x logit) between arms at the same seed, against the lowest
   between-seed correlation within any arm.
8. **Training-free screens**: the analysis that picked the rule, committed and rerun here.
   - `reports/sense_mask__outline_support_r8/analysis/screen.py`, on val. For each candidate rule: support area; the share of the background it zeroes; the
     share of metric-mask area and energy it cuts; and the cut cost. Cut cost = the trainer-region PSNR change from
     zeroing each `null_region` run's saved output outside the support, in dB.
   - `reports/sense_mask__outline_support_r8/analysis/train_screen.py`: the same area readouts on the 20% train split (16 / 8 / 8 volumes).
   - `reports/sense_mask__outline_support_r8/analysis/cg_screen.py`: plain CG-SENSE, with no network, from the `null_region_s42` maps and mask (λ = 0, K = 3
     and 5). Gain = PSNR with the maps zeroed outside the support, minus with the full maps.
9. **Curves** (`reports/sense_mask__outline_support_r8/analysis/curves.py`): wandb histories of the outline runs. The control rows are copied from
   `reports/sense_mask__loss_region_r8/results/curves.csv`.

## Results

### The outline recovers the cut, not the kept-region cost

Trainer-region PSNR (dB), mean of 3 seeds, and the gap split on the fixed 0.1 regions (`results/contrasts.json`,
`decomposition.json`):

| Protocol | null | pre | outline | outline − pre | outline − null | of which kept / cut | pre − null | of which kept / cut |
|---|---|---|---|---|---|---|---|---|
| brain | 32.57 | 32.27 | 32.42 | +0.15 | −0.15 | −0.150 / −0.001 | −0.30 | −0.113 / −0.188 |
| knee PD | 34.91 | 33.65 | 34.72 | +1.07 | −0.19 | −0.180 / −0.011 | −1.26 | −0.181 / −1.080 |
| knee PDFS | 31.65 | 30.33 | 31.31 | +0.99 | −0.33 | −0.278 / −0.052 | −1.32 | −0.600 / −0.718 |

Reading: the outline removes almost all of the cut part. What is left of its gap to `null` sits inside the kept region.
That residual is the same size as `pre`'s on brain and knee PD, and half of `pre`'s on knee PDFS.

The kept parts per seed show which of those is real:

| Protocol | outline − null, kept part (42 / 43 / 44) | pre − null, kept part | outline − pre, kept part |
|---|---|---|---|
| brain | −0.162 / −0.133 / −0.156 | −0.097 / −0.190 / −0.053 | −0.06 / +0.06 / −0.10 |
| knee PD | −0.275 / −0.147 / −0.117 | −0.226 / −0.346 / +0.030 | −0.02 / +0.21 / −0.14 |
| knee PDFS | −0.321 / −0.269 / −0.244 | −0.582 / −0.626 / −0.591 | +0.28 / +0.37 / +0.36 |

Reading:
- On brain and knee PD the kept-region change outline − pre flips sign across seeds, so there is no difference.
- On knee PDFS it is +0.28 to +0.37 dB in every seed.
- The outline arm's kept-region cost is steadier across seeds than `pre`'s (brain −0.13 to −0.16 dB).

**The cut by the outline's own support.** This is the gap split on the outline's own regions
(`decomposition.json: outline_support`). The outline cuts no metric-mask tissue on any brain val slice. It cuts some on
3% of knee PD slices (0.005% of the metric-mask area) and 8% of knee PDFS slices (0.09% of area, 0.05% of energy). Its
cut part of outline − null is 0.000 / −0.003 / −0.026 dB, matching the screen's 0.000 / −0.003 / −0.028.

On the fixed 0.1 regions the PDFS cut part is larger (−0.052 dB). That region is the ring between the two support
edges: the outline arm keeps those pixels and does reconstruct them, but with more error than `null`. Cut-region NMSE
there is −4.3 dB against `null`'s −7.0 dB and `pre`'s 0 dB.

**SSIM in the metric mask** (mean of 3 seeds), null / pre / outline:
- brain: 0.881 / 0.878 / 0.879
- knee PD: 0.911 / 0.899 / 0.910
- knee PDFS: 0.781 / 0.771 / 0.780

### By scanner

Trainer-region PSNR difference (dB), mean of 3 seeds with the seed range in brackets (`results/scanners.csv`):

| Protocol | Stratum | Volumes / slices | null (dB) | outline − null | pre − null | outline − pre |
|---|---|---|---|---|---|---|
| brain | Aera 1.5T | 10 / 154 | 31.64 | −0.15 [−0.20, −0.12] | −0.54 | +0.39 [+0.28, +0.45] |
| brain | Biograph mMR 3T | 2 / 30 | 32.47 | −0.11 [−0.17, −0.08] | −0.03 | −0.08 [−0.15, +0.02] |
| brain | Prisma fit 3T | 3 / 47 | 34.34 | −0.20 [−0.27, −0.11] | −0.36 | +0.16 [+0.06, +0.29] |
| brain | Skyra 3T | 21 / 316 | 32.66 | −0.12 [−0.15, −0.10] | −0.22 | +0.10 [+0.06, +0.19] |
| brain | TrioTim 3T | 4 / 58 | 33.19 | −0.32 [−0.43, −0.26] | −0.21 | −0.11 [−0.24, +0.09] |
| knee PD | Aera 1.5T | 10 / 322 | 34.59 | −0.15 [−0.18, −0.12] | −0.97 | +0.82 [+0.64, +0.98] |
| knee PD | Prisma fit 3T | 2 / 69 | 35.86 | −0.46 [−0.57, −0.28] | −1.72 | +1.27 [+1.07, +1.62] |
| knee PD | Skyra 3T | 8 / 282 | 35.06 | −0.17 [−0.34, −0.06] | −1.48 | +1.30 [+1.19, +1.50] |
| knee PDFS | Aera 1.5T | 10 / 312 | 30.86 | −0.47 [−0.49, −0.45] | −1.77 | +1.29 [+1.29, +1.31] |
| knee PDFS | Biograph mMR 3T | 1 / 38 | 32.35 | −0.29 [−0.46, −0.15] | −1.75 | +1.46 [+1.35, +1.62] |
| knee PDFS | Prisma fit 3T | 2 / 67 | 33.59 | −0.17 [−0.27, −0.06] | −1.13 | +0.96 [+0.89, +1.04] |
| knee PDFS | Skyra 3T | 7 / 243 | 32.00 | −0.20 [−0.25, −0.11] | −0.73 | +0.53 [+0.41, +0.66] |

Reading:
- outline − null is negative in every stratum and every seed.
- The largest residual is knee PDFS on the 1.5T Aera, −0.47 dB. That is the noisiest stratum: its median noise floor
  is 0.149 of peak, against 0.073–0.085 at 3T.
- On two small brain strata, Biograph mMR (2 volumes) and TrioTim (4), `pre` beats the outline by about 0.1 dB, with
  the seed range spanning 0. In both, the 0.1 support cuts almost no tissue (screen cut cost −0.01 and −0.08 dB).

### Brightness offset inside the kept region

Mean of 3 seeds, pooled over slices (`results/offset.json`). |offset| and d are in units of 1e-3 of the slice peak.

| Protocol | mean abs offset: null / pre / outline | d: pre / outline | Spearman (d, noise floor): pre / outline | slices where abs(arm offset) > abs(null offset): pre / outline |
|---|---|---|---|---|
| brain | 3.25 / 4.36 / 4.01 | −0.55 / −0.32 | −0.38 / −0.26 | 64% / 58% |
| knee PD | 3.81 / 5.24 / 4.84 | +1.60 / +1.12 | −0.11 / −0.21 | 71% / 66% |
| knee PDFS | 9.88 / 15.16 / 12.56 | −2.41 / −1.25 | −0.72 / −0.58 | 86% / 77% |

Reading:
- On every protocol the outline arm's offset lies between `null` and `pre`. Its change against `null` is 30–50%
  smaller than `pre`'s.
- The offset still tracks the noise floor: on PDFS, the noisier the slice, the darker the outline arm's kept region,
  as for `pre`.
- On brain and knee PD the smaller offset does not show up in kept-region PSNR (previous section). Only on PDFS does it
  match a kept-region PSNR gain.

By stratum, the knee PDFS Aera 1.5T offset change is −7.3 (pre) and −3.7 (outline) x 1e-3 (`figures/offset_by_scanner.png`).

### Learned masks

The same-seed smooth-band correlations are all ≥ 0.9973 (`results/masks.json`):
- outline vs null: 0.9982–0.9990;
- outline vs pre: 0.9986–0.9989;
- pre vs null: 0.9973–0.9979.

These are above the lowest within-arm between-seed correlation (0.9944, outline s43 vs s44). The support does not
change the learned sampling density, as before.

### The screen, rerun

Cut cost of the support (dB, mean of the three `null_region` runs) and the share of the background it zeroes, on val
(`results/screen_summary.csv`). The worst single slice is in brackets.

| Rule | Brain | Knee PD | Knee PDFS |
|---|---|---|---|
| 0.1 threshold (current `pre_network`) | −0.212 [−4.59] / 91% | −1.099 [−6.92] / 76% | −0.749 [−7.54] / 82% |
| 0.1 threshold, holes filled | −0.062 [−2.57] / 91% | −0.684 [−6.92] / 76% | −0.620 [−7.28] / 82% |
| tight outline f0.1 close8 dil4 | −0.004 [−0.52] / 86% | −0.257 [−3.66] / 65% | −0.382 [−6.29] / 73% |
| **outline f0.05 close8 dil4** | **0.000 [0.00] / 69%** | **−0.003 [−0.55] / 32%** | **−0.028 [−2.15] / 38%** |

Checks and readouts from the rerun:
- **Rule vs production code.** The production `pre_outline` support equals the screen's torch rule on all 1,938 val
  slices (0 pixels differ). The production `pre_network` support equals the 0.1 rule and the scorer's support
  (`results/screen_checks.json`).
- **Cost.** The sensitivity forward takes a median 0.243 s per batch of 16 with `pre_outline`, against 0.201 s with
  `pre_network`.
  - That is +42 ms per step, about 80 s over the roughly 1,890 steps of a run.
  - The outline runs took 33.3–34.2 min, against 32.4–33.0 min for `null` (table above): about +1 min, or 3%.
- **Train split** (`results/screen_train.csv`): the outline cuts 0.000 / 0.012 / 0.009% of the metric-mask area. The
  0.1 threshold cuts 0.174 / 1.801 / 1.000%.
- **By scanner** (`results/screen_scanners.csv`): the outline's cut cost is at most 0.041 dB in every stratum.

**CG-SENSE (no network).** Gain from the support in a plain CG-SENSE solve (λ = 0, `null_region_s42` maps and mask,
trainer region, dB; `results/cg_screen.csv`):

| Support | brain K = 3 / 5 | knee PD K = 3 / 5 | knee PDFS K = 3 / 5 |
|---|---|---|---|
| 0.1 threshold | +0.37 / +0.25 | −0.64 / −0.81 | −0.26 / −0.22 |
| outline | +0.44 / +0.34 | +0.19 / +0.22 | +0.01 / +0.06 |
| tight outline | +0.47 / +0.36 | +0.07 / +0.05 | −0.09 / −0.05 |
| metric mask (oracle; needs full data) | +0.39 / +0.20 | +0.30 / +0.31 | +0.03 / +0.07 |

### Expected outcomes (proposal) against what was measured

| Prediction | Measured |
|---|---|
| Cut part outline − null about 0 (screen: 0.000 / −0.003 / −0.028 dB) | −0.001 / −0.011 / −0.052 on the fixed 0.1 regions; 0.000 / −0.003 / −0.026 on the outline's own regions |
| outline − pre ≈ +0.2 / +1.1 / +0.7 dB from the cut alone | +0.15 / +1.07 / +0.99. Brain and PD as predicted. On PDFS the extra +0.33 dB is the kept part (the smaller offset). |
| Kept region either stays at the `pre` level (−0.11 / −0.18 / −0.60), giving "improved, not viable", or shrinks, most on PDFS | Brain −0.15 and PD −0.18 stay at the `pre` level (no seed-consistent difference). PDFS halves, to −0.28. Outcome: improved, not viable. |
| Pass unlikely | Not passed: brain outline − null is −0.13 to −0.16 dB, not +0.10 |

## Conclusions

- **The tissue cut is fixed.** The outline support removes the 0.1 threshold's cut on every protocol, scanner and seed.
  - outline − pre: +0.15 / +1.07 / +0.99 dB, M met in 3 of 3 seeds.
  - The cut part left is ≤ 0.05 dB.
- **A cost of zeroed maps remains inside the support:** −0.15 / −0.19 / −0.33 dB against maps over the whole FOV, in
  every seed. On brain and knee PD it is the same size as the 0.1 support's kept-region cost.
  - Brain: the share of background zeroed fell from 91% to 69%.
  - Knee PD: it fell from 76% to 32%.
  - In both, the kept part showed no seed-consistent change.
- **On knee PDFS the kept-region cost halves** (−0.60 → −0.28 dB in 3 of 3 seeds), and so does the brightness offset.
  So on PDFS part of the offset depends on the support's extent.
  - Hypothesis, untested: PDFS is the noisiest protocol, and the 0.1 support drops more of its noisy low-signal edge,
    which the network then compensates for with a global brightness shift.
- **Frozen outcome: "Improved, not viable"**, valid only if you waive the knee-PDFS SSIM clause.
- The learned sampling masks do not change with the support (smooth-band correlation ≥ 0.997).
- **For CG-DC:** without a network the outline gains +0.44 / +0.19 / +0.01 dB, where the 0.1 threshold loses 0.64 dB
  on knee PD. If CG-DC is resumed it should use the outline support. Whether the support pays inside a trained network
  is still untested: in the gradient-DC VarNet it has not paid so far.

## Caveats

- **SSIM validity clause.** As written, every run, controls included, is invalid on knee-PDFS SSIM, a known
  protocol-level issue. The outcome above needs that clause waived.
- **Reused controls.**
  - The `null_region` and `pre_region` runs were trained at `0270e32`, the outline runs at `6c09905`.
  - Identity is shown for one short epoch, not for 40 epochs.
  - Rescoring is shown for one control (`pre_region_s42`, bit-identical).
- **Knee PD noise.** The `null_region` seed spread on knee PD (0.25 dB) is larger than the PD mean residual (−0.19 dB).
  The residual rests on the per-seed pairing (3 of 3 negative), not on the mean.
- **Rule chosen on val.** The rule was picked on the same val split used to score the runs. Its parameters were fixed
  before training, and the train split agrees (cut ≤ 0.012% of area).
- **Scanner strata are small.** Brain Biograph mMR (2 volumes), TrioTim (4) and Prisma (3), and PDFS Biograph (1
  volume), carry few volumes. Read their rows as descriptive.
- **The offset is a proxy.** The noise floor is the median background level of the RSS target, not a measured noise
  standard deviation. The PDFS mechanism above is a hypothesis.
- **One sampling density.** Only R = 8, 6 cascades, 20% of the train data and 40 epochs were run.

## Figures

All figures come from `reports/sense_mask__outline_support_r8/analysis/figures.py`.

- `figures/criteria.png`: per-seed contrasts per protocol against the bars and the `null_region` seed spread; the gap
  split into kept and cut parts for outline − null and pre − null.
- `figures/training_curves.png`: training loss, val PSNR (brain, knee) and SSIM on the trainer's val subset, and median
  reconstructor and sensitivity-net gradient norms, for all 9 runs.
- `figures/reconstructions.png`: seed 42, the median slice of outline − pre per protocol. It shows the target, the three
  outputs (sqrt display) and the |error| in the metric mask, with the metric mask, 0.1 support and outline drawn.
- `figures/supports.png`: the three supports on val targets, at the median slice and at the slice the 0.1 threshold
  cuts most, per protocol.
- `figures/masks.png`: the learned p (mean of 3 seeds) of each arm and the outline − null and outline − pre differences.
- `figures/offset_by_scanner.png`: the kept-region offset change against `null`, per scanner stratum and protocol, for
  pre and outline.

## Next steps

1. Find the source of the support-independent kept-region cost (−0.15 dB brain, −0.18 dB PD). Two candidate tests:
   - a learned global scale per slice on the output (is it only the brightness offset?);
   - maps zeroed outside the support only in the data-consistency term, not in the coil combination (is it where the
     zeroing acts?).
2. Resume `exp/sense_mask__cg_dc_support_r8` with the outline support in place of the 0.1 threshold, so the CG-DC test
   does not inherit the knee PD cut.
3. If the PDFS hypothesis matters, vary the support extent on PDFS alone, for example with the tight outline, and
   relate the offset to the dropped edge energy.

## Reproduce

`bash reports/sense_mask__outline_support_r8/run.sh` from the repo root. It needs:
- the nine run directories above;
- the identity-check runs in `/export/scratch/bkadota/sense_mask__outline_support_r8/identity`;
- the control val images in `/export/scratch/bkadota/sense_mask__loss_region_r8/scores`;
- GPU 0, the local v1 raw data, and wandb for `curves.py` (cached in `results/curves.csv`).

Check with `python scripts/report_manifest.py check reports/sense_mask__outline_support_r8`.
