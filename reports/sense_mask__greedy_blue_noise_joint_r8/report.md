# Did the new way of drawing masks, or its spacing kernel, earn the +0.15 dB over the blue-noise baseline? (2026-12-26)

| | |
|---|---|
| Code | results produced at `833b0c1` (sense_mask__greedy_blue_noise_joint_r8: figure of the kernel test, run.sh with the post-hoc checks); branch `exp/sense_mask__greedy_blue_noise_joint_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 9 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 35 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status:** parked (2026-12-26), the owner's verdict. The gain is shared between the drawing method and the kernel, and the masks of
  `greedy_blue` do not follow its learned density, so `null_region` stays the baseline. A sharper generic kernel is the proposed follow-up.
- **Branch:** `exp/sense_mask__greedy_blue_noise_joint_r8` @ `ce7bb2c693073adae79b4d4eb6b57e26a73cc661`.
  Return to the code with:
  `git worktree add ../SeqMRI-worktrees/exp-sense_mask__greedy_blue_noise_joint_r8 exp/sense_mask__greedy_blue_noise_joint_r8`
  `sampler.selection=kernel_halftone`, `sampler.spacing_kernels` and `scripts/data/build_blue_noise_kernel.py` are not on `main`.
  Proposal `38c4e10`, run state `f843f3c` (the three new runs), scoring scripts
  `32c6779`, post-hoc scripts `86434af`, results produced at `833b0c1`.
- **Answer:** by the frozen rule the gain is **shared**. The greedy draw with a generic kernel earns +0.076 dB of the +0.151 dB, and the
  protocol's coil-and-outline kernel the other +0.075 dB.
- **What the kernel share means (post-hoc):** probably sharpness, not coils or outlines. On the networks trained with the protocol
  kernel, a plain Gaussian that is as sharp scores the same (−0.002 dB), and the wider Gaussian used here loses 0.085 dB.
- **Recommendation (at the verdict):** park, and keep `null_region` as the baseline, as the proposal says for a shared result. The next test is the
  greedy draw trained with the sharp Gaussian (3 runs). If it matches `average`, that is the better baseline, with no coil maps or outlines.

### Proposal vs outcome

PSNR differences in dB inside the trainer's metric mask, over 1,938 val slices, paired by seed (42 / 43 / 44).
D = seed-mean of `greedy_blue` − `null_region`. The arms are defined under Runs compared.

| Frozen outcome | Rule | Measured | Met |
|---|---|---|---|
| The drawing method earns it | D ≥ +0.10, positive in 3/3 seeds | D = +0.076 (+0.069 / +0.090 / +0.070) | no |
| The kernel earns it | D ≤ +0.05, and `average` − `greedy_blue` positive in 3/3 seeds | D = +0.076; +0.075 (+0.068 / +0.039 / +0.118) | no |
| **Shared** | D between +0.05 and +0.10, both differences positive in 3/3 seeds | both rows above | **yes** |
| Inconclusive | anything else | | no |
| Invalid run | does not finish 40 epochs after one rerun, or pooled SSIM < 0.80, or more than 0.01 below its same-seed `null_region` | all three finished at the first attempt; pooled SSIM 0.858–0.859, above `null_region` (0.857–0.858) in every seed | none invalid |

- **Close to both boundaries.** D is 0.026 dB from one and 0.024 dB from the other, inside the 0.03 dB the proposal calls close. The
  "shared" band is only 0.05 dB wide, so any result in it is close to an edge.
- **Seed intervals (95% Student-t, 3 seeds):** drawing method +0.046 to +0.106 dB, which excludes zero. Kernel −0.025 to +0.174 dB, which
  does not.
- **The prediction held:** the proposal expected D between +0.05 and +0.12 dB.
- **One statement in the proposal was wrong:** it called the generic kernel narrower than the coil-and-outline kernels. Close to its
  centre it is wider: its weight one pixel away is 0.80, against 0.42–0.60 for the protocol kernels. No criterion depends on it.

![Decision](figures/decision.png)

## Question

The parent experiment (`reports/sense_mask__support_spacing_joint_r8/report.md`) spaced k-space samples by each patient's coils and outline.
Adapting to the patient gained nothing, but its non-adaptive arm, `average`, beat the blue-noise baseline by +0.151 dB. That
arm changed two things at once: how the mask is drawn from the learned density, and which kernel spaces the samples. This experiment
trains the missing combination, the new draw with a generic kernel, to see which of the two earned the gain.

R = 8 means one eighth of the acquired k-space region is sampled. PSNR is in dB, higher is better.

## Runs compared

| Arm | In plain words | Runs | Pooled PSNR, dB (s42 / s43 / s44) | Pooled SSIM |
|---|---|---|---|---|
| `null_region` | the baseline: blue-noise threshold map, no kernel | 3 reused | 33.088 / 33.143 / 32.975 | 0.857 / 0.858 / 0.857 |
| `greedy_blue` | greedy draw, one Gaussian kernel (sigma 1.5 px) for every slice | 3 new | 33.157 / 33.233 / 33.044 | 0.859 / 0.859 / 0.858 |
| `average` | greedy draw, the protocol's mean coil-and-outline kernel | 3 reused | 33.224 / 33.272 / 33.162 | 0.861 / 0.861 / 0.860 |

- **Shared recipe:** joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels), Muon + LayerNorm, R = 8 over the acquired region, 10 × 10
  preselected centre, flat-mask warm-up until epoch 12, 20% of the local v1 training volumes (772 slices), 40 epochs, L1 loss inside
  the metric mask, brain FLAIR + knee PD + knee PDFS.
- **Checkpoints:** new runs in `/export/scratch/bkadota/sense_mask__greedy_blue_noise_joint_r8/runs`, trained at `f843f3c`. `average` was trained at
  `fde90f2`, `null_region` at `0270e32`.
- **The reused arms are comparable:** the training code at `f843f3c` is file-for-file that of `fde90f2`, and a short `average_s42` run repeated on
  2026-12-26 is bit-identical to the one stored on 2026-12-24 (`results/preflight.json`).
- **Training time:** 39 min per new run, against 39–44 min for `average` and 32–33 min for `null_region` (`results/run_checks.json`).

## Methods

1. **Greedy draw** (`activemri/utils/kernel_halftone.py`, `sampler.selection=kernel_halftone`, unchanged from the parent). LOUPE learns the density p. The mask is
   filled one sample at a time, always at the free location with the lowest w ∗ (mask − p), until the slice's exact budget is used.
   w is the spacing kernel. It is redrawn at every training step.
2. **Generic kernel** (`scripts/data/build_blue_noise_kernel.py`). A Gaussian of sigma 1.5 px, the width the repo's blue-noise threshold map is built with.
3. **Scoring** (`analysis/score.py`). All 1,938 val slices, each network with its own masks and with the other greedy arm's kernel on its own
   density. Every mask was checked to hold the exact budget. The reused arms' scores are the parent's, from the same scorer.
4. **Criteria and strata** (`analysis/compare.py`). Intervals in the tables are 95% bootstrap intervals over val volumes of the seed-mean difference.
   They describe the volumes, not the seeds.
5. **Mask statistics** (`analysis/mask_stats.py`), as in the parent.
6. **Post-hoc, added after step 5 showed something unexpected:** whether masks follow the learned density (`analysis/density_follow.py`), and whether
   a sharper generic kernel replaces the protocol kernel (`analysis/kernel_shape.py`). The kernels were fixed and committed (`86434af`) before scoring.

| Script | Writes |
|---|---|
| `scripts/data/build_blue_noise_kernel.py` | the generic kernel (untracked) |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/common.py` | nothing; loads the parent's scorer for the other scripts |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/preflight.py` | `results/preflight.json` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/score.py` | `results/greedy_blue_s*_scores.csv.gz` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/compare.py` | `results/criteria.json`, `contrasts.csv`, `pooled.csv`, `protocol_table.csv` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/mask_stats.py` | `results/mask_stats.csv` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/density_follow.py` | `results/density_follow.csv` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/kernel_shape.py` | `results/kernel_shape.csv`, `kernel_shape_average_s*.csv.gz` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/curves.py` | `results/curves.csv`, `run_checks.json` |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/examples.py` | `examples.npz` (untracked), read by the figures |
| `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/figures.py` | `figures/*.png` |

## Results

### 1. By protocol and object size

| Slices | n | Drawing method: `greedy_blue` − `null_region` | Kernel: `average` − `greedy_blue` | Both: `average` − `null_region` |
|---|---|---|---|---|
| All | 1,938 | +0.076 [+0.067, +0.085] | +0.075 [+0.056, +0.092] | +0.151 [+0.131, +0.170] |
| Brain FLAIR | 605 | +0.064 [+0.056, +0.074] | +0.100 [+0.078, +0.119] | +0.164 [+0.143, +0.183] |
| Knee PD | 673 | +0.094 [+0.078, +0.110] | +0.099 [+0.058, +0.130] | +0.193 [+0.148, +0.232] |
| Knee PDFS | 660 | +0.069 [+0.054, +0.085] | +0.027 [+0.007, +0.043] | +0.096 [+0.075, +0.116] |
| Object under 25% of the field of view | 227 | +0.048 [+0.027, +0.074] | +0.074 [+0.056, +0.091] | +0.121 [+0.096, +0.148] |

The drawing method gains a similar amount on every protocol and is positive in all nine protocol-by-seed cells. The kernel gains 0.10 dB on brain
and knee PD and little on the noisier knee PDFS, where one seed is negative (+0.036 / −0.036 / +0.081).

![Contrasts](figures/contrasts.png)

### 2. By scanner (strata with at least 30 slices)

| Protocol, scanner | Slices / volumes | Drawing method | Kernel |
|---|---|---|---|
| Brain, Aera 1.5 T | 154 / 10 | +0.066 [+0.047, +0.088] | +0.047 [+0.011, +0.087] |
| Brain, Biograph mMR 3 T | 30 / 2 | +0.036 | +0.094 |
| Brain, Prisma fit 3 T | 47 / 3 | +0.035 [+0.015, +0.071] | +0.174 [+0.129, +0.219] |
| Brain, Skyra 3 T | 316 / 21 | +0.067 [+0.057, +0.079] | +0.113 [+0.086, +0.133] |
| Brain, TrioTim 3 T | 58 / 4 | +0.078 [+0.052, +0.106] | +0.111 [+0.038, +0.189] |
| Knee PD, Aera 1.5 T | 322 / 10 | +0.085 [+0.075, +0.096] | +0.102 [+0.082, +0.124] |
| Knee PD, Prisma fit 3 T | 69 / 2 | +0.100 | +0.137 |
| Knee PD, Skyra 3 T | 282 / 8 | +0.103 [+0.063, +0.136] | +0.085 [−0.005, +0.156] |
| Knee PDFS, Aera 1.5 T | 312 / 10 | +0.069 [+0.043, +0.098] | +0.031 [+0.025, +0.038] |
| Knee PDFS, Biograph mMR 3 T | 38 / 1 | +0.080 | +0.054 |
| Knee PDFS, Prisma fit 3 T | 67 / 2 | +0.049 | +0.064 |
| Knee PDFS, Skyra 3 T | 243 / 7 | +0.071 [+0.052, +0.091] | +0.008 [−0.037, +0.044] |

Both steps are positive in every stratum. Intervals are left out where there are one or two volumes.

### 3. Swapping the kernel at test time

Pooled PSNR in dB, mean of 3 seeds, each network keeping its own density. Bold: the kernel it was trained with.

| Network trained with | Generic kernel (sigma 1.5 px) | Protocol kernel | Threshold map |
|---|---|---|---|
| `greedy_blue` | **33.145** | 33.136 | not scored |
| `average` | 33.134 | **33.219** | not scored |
| `null_region` | 33.117 | 33.075 | **33.069** |

The `greedy_blue` networks do not gain from the protocol kernel (+0.014 / −0.056 / +0.017 dB), so the kernel's gain needs a density that was trained with it.

### 4. With the generic kernel, the mask stops following the learned density

Mean over val slices and seeds, preselected centre excluded (`results/mask_stats.csv`, `results/density_follow.csv`).

| Readout | `null_region` | `greedy_blue` | `average` |
|---|---|---|---|
| Samples touching another sample | 50% | 48% | 25% |
| Samples at locations with p under 0.05 | 7% | **42%** | 7% |
| Of the locations with p from 0.5 to 0.9, share sampled (mean p there) | 62% (0.62) | **39% (0.74)** | 58% (0.61) |
| Of the locations with p of 0.9 or more, share sampled (mean p there) | none exist | **38% (0.96)** | none exist |
| Correlation between p and the mask | 0.51 | 0.30 | 0.47 |

- `greedy_blue` learned a nearly on/off density: 5% of all locations have p ≥ 0.9, and the other arms have practically none (`figures/learned_densities.png`).
- The draw does not honour it. It minimises w ∗ (mask − p), and a Gaussian of sigma 1.5 px removes almost all pixel-to-pixel detail
  from p, so samples often land off the peaks.
- With this kernel the greedy draw barely reduces the crowding (48% against 50%). It still gains +0.076 dB, so halved crowding cannot be the whole explanation the
  parent suggested.
- **Hypothesis, untested:** p saturates because the gradient keeps pushing single locations up while the draw does not respond.

### 5. Sharpness seems to be what the protocol kernel adds (post-hoc, no training)

The `average` networks keep their densities and VarNets. Only the kernel of the draw changes (`results/kernel_shape.csv`).

| Kernel of the draw | Weight one pixel away | Change against the protocol kernel, dB (s42 / s43 / s44) |
|---|---|---|
| Protocol kernel (trained with) | 0.42–0.60 | 0 |
| Gaussian, sigma 0.87 px (matched in sharpness) | 0.52 | **−0.002** (+0.015 / −0.007 / −0.012) |
| Gaussian, sigma 1.00 px | 0.61 | −0.006 (−0.015 / −0.003 / +0.001) |
| Protocol kernel averaged over angle | 0.35–0.47 | −0.027 (−0.015 / −0.050 / −0.014) |
| Gaussian, sigma 1.50 px (as `greedy_blue`) | 0.80 | −0.085 (−0.083 / −0.079 / −0.094) |

A plain Gaussian replaces the protocol kernel at no cost, even on networks trained with the protocol kernel. The coil-and-outline shape is not needed at
test time. Whether it is needed in training is open.

![Kernel test](figures/kernel_shape.png)
![Masks and kernels](figures/masks.png)
![Learned densities](figures/learned_densities.png)

### 6. Training curves

![Training curves](figures/training_curves.png)

All nine runs train smoothly. On the trainer's val subset the order of the arm means at epoch 40 is the same as in the full scoring.

### 7. Reconstructions

One slice per protocol and object size, seed 42, the parent's picks (the baseline's median PSNR, before looking at any image). Single slices scatter by
as much as the effects above: on the large knee PD slice `greedy_blue` scores 35.42 dB and the other two 35.46 dB.

![Reconstructions, objects over 25% of the field of view](figures/reconstructions_large_objects.png)
![Reconstructions, small objects](figures/reconstructions_small_objects.png)

## Conclusions

- **The new drawing method is worth having by itself:** +0.076 dB over the threshold map with the same generic blue-noise width, in every seed and protocol.
- **The protocol kernel adds as much again (+0.075 dB)**, positive in 3/3 seeds, but the seed interval includes zero.
- **The kernel share is probably not about coils or outlines.** At test time a Gaussian of the same sharpness does as well. This also fits the parent's
  finding that adapting the kernel to the patient gains nothing.
- **`greedy_blue` as trained here is not a good baseline candidate:** its masks do not follow its learned density.
- **Hypothesis, untested:** trained with a Gaussian of about 0.9 px, the greedy draw reaches the full +0.15 dB.

## Caveats

- Sections 4 and 5 are post-hoc. Section 5 scores networks trained with the protocol kernel, so it cannot show how a network trained with the sharp Gaussian would do.
- `greedy_blue` − `null_region` is the drawing method **with this kernel width**. With a sharper generic kernel the split could move toward the drawing method.
- The two reused arms were known before this experiment, so the criteria had one free number.
- 20% of the training volumes, one acceleration, 2D masks on slices whose two mask axes are not both phase-encode in the real acquisitions.
- Checkpoints, kernels and `examples.npz` are untracked, on `/export/scratch`.
- `pyproject.toml` gains `numba` on this branch, but `uv.lock` was not updated. That has to be done before any merge.

## Figures

- `figures/decision.png`: the measured D against the frozen outcome ranges.
- `figures/contrasts.png`: the three contrasts by protocol, object size and scanner.
- `figures/kernel_shape.png`: the post-hoc kernel test, and how often each arm samples what LOUPE learned.
- `figures/training_curves.png`: training loss, val PSNR and SSIM.
- `figures/masks.png`, `figures/learned_densities.png`: kernels, masks and densities.
- `figures/reconstructions_large_objects.png`, `figures/reconstructions_small_objects.png`: reconstructions with error maps.

## Next steps

1. **Train the greedy draw with the sharp Gaussian (sigma 0.87 px), 3 runs, about 40 min each.** If it beats `null_region` by at least +0.10 dB in 3/3 seeds and
   matches `average`, make it the LOUPE baseline and merge the drawing code.
2. Keep `null_region` as the baseline until then.
3. If the sharp Gaussian becomes the baseline, compute the kernel inside the sampler, so that runs need no kernel file.

## Reproduce

`bash reports/sense_mask__greedy_blue_noise_joint_r8/run.sh`. It needs one GPU, the nine checkpoints and the kernels on `/export/scratch`, the local v1 raw
data, and wandb access for the curves. Check with `python scripts/report_manifest.py check reports/sense_mask__greedy_blue_noise_joint_r8`.
