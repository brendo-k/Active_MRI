# Does the greedy mask draw reach +0.15 dB over the blue-noise baseline with a sharp generic kernel, without coil maps? (2026-12-26)

| | |
|---|---|
| Code | results produced at `ec0aa47` (sense_mask__sharp_greedy_draw_r8: wider axis in the decision figure); branch `exp/sense_mask__sharp_greedy_draw_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 29 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status:** merged on 2026-12-28 (user verdict: merge). `greedy_sharp` is the one-shot LOUPE baseline since then.
- **Branch:** `exp/sense_mask__sharp_greedy_draw_r8`. Proposal `77a2068`, run state `2ca507c` (the three new runs), scoring scripts `a9c5c5f`
  (committed before any score), results and figures at `ec0aa47` (a wider axis in one figure is the only change since).
- **Answer:** yes. `greedy_sharp` gains +0.146 dB over the baseline, positive in 3/3 seeds, and ties `average`, which uses the coil-and-outline
  kernel (difference +0.005 dB). By the frozen rule, **sharpness is enough**.
- **One expectation was missed:** the masks follow the learned density less closely than predicted. 17% of the samples land where p < 0.05.
  About 7% was expected, and `greedy_blue` has 42%.
- **Recommendation:** merge the drawing code and make `greedy_sharp` the baseline for one-shot LOUPE. The global config default stays `bernoulli`,
  and the SeqMRI-line baseline does not change, because SeqMRI was not tested. `uv.lock` gained `numba` 0.68.0, the version of these runs, with the merge.

### Proposal vs outcome

PSNR differences in dB inside the trainer's metric mask, over 1,938 val slices, paired by seed (42 / 43 / 44).
E = seed-mean of `greedy_sharp` − `null_region`. The arms are defined under Runs compared.

| Frozen outcome | Rule | Measured | Met |
|---|---|---|---|
| **Sharpness is enough** | E ≥ +0.10, positive in 3/3 seeds | E = **+0.146** (+0.118 / +0.125 / +0.194) | **yes** |
| The coil-and-outline shape matters in training | E < +0.10, and `average` − `greedy_sharp` positive in 3/3 seeds | E above the bar; +0.005 (+0.018 / +0.004 / −0.006) | no |
| Inconclusive | anything else | | no |
| Invalid run | does not finish 40 epochs after one rerun, or pooled SSIM < 0.80, or more than 0.01 below its same-seed `null_region` | all three finished at the first attempt; pooled SSIM 0.860–0.861, above `null_region` (0.857–0.858) in every seed | none invalid |

- **Not close to the bar:** E is 0.046 dB above it, outside the 0.03 dB the proposal calls close. Each seed alone is above it too.
- **Seed interval (95% Student-t, 3 seeds):** +0.041 to +0.250 dB. It excludes zero but not values under the bar.
- **Prediction for E:** +0.10 to +0.17 dB, held.
- **Prediction for the masks:** about 7% of the samples where p < 0.05, not held (17%). The proposal called the sharpness explanation wrong only for a
  share near 42%, so the outcome stands, but the explanation is incomplete.

![Decision](figures/decision.png)

## Question

Two earlier experiments (`reports/sense_mask__support_spacing_joint_r8/report.md`, `reports/sense_mask__greedy_blue_noise_joint_r8/report.md`) found
that a new, greedy way of drawing masks beats the blue-noise baseline by +0.151 dB when its spacing kernel comes from the protocol's coil maps and
object outlines, but only by +0.076 dB with a wide generic kernel. This experiment trains the greedy draw with a generic kernel as sharp as the
coil-and-outline ones. If it reaches the same gain, no coil maps or outlines are needed, and there is a better fixed mask that every adaptive mask has to beat.

It does **not** test whether knowing the object's outline helps. R = 8 means one eighth of the acquired k-space region is sampled. PSNR is in dB,
higher is better.

## Runs compared

| Arm | In plain words | Runs | Pooled PSNR, dB (s42 / s43 / s44) | Pooled SSIM |
|---|---|---|---|---|
| `null_region` | the baseline: blue-noise threshold map, no kernel | 3 reused | 33.088 / 33.143 / 32.975 | 0.857 / 0.858 / 0.857 |
| `greedy_blue` | greedy draw, wide generic kernel (Gaussian, sigma 1.5 px) | 3 reused | 33.157 / 33.233 / 33.044 | 0.859 / 0.859 / 0.858 |
| `greedy_sharp` | greedy draw, sharp generic kernel (Gaussian, sigma 0.87 px) | **3 new** | 33.206 / 33.268 / 33.168 | 0.860 / 0.861 / 0.860 |
| `average` | greedy draw, the protocol's mean coil-and-outline kernel | 3 reused | 33.224 / 33.272 / 33.162 | 0.861 / 0.861 / 0.860 |

- **Shared recipe:** joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels), Muon + LayerNorm, R = 8 over the acquired region, 10 × 10
  preselected centre, flat-mask warm-up until epoch 12, 20% of the local v1 training volumes (772 slices), 40 epochs, L1 loss inside
  the metric mask, brain FLAIR + knee PD + knee PDFS.
- **The single difference:** `greedy_sharp`, `greedy_blue` and `average` differ only in the kernel file.
- **Checkpoints:** new runs in `/export/scratch/bkadota/sense_mask__sharp_greedy_draw_r8/runs`, trained at `2ca507c`. `greedy_blue` was trained at
  `f843f3c`, `average` at `fde90f2`, `null_region` at `0270e32`.
- **The reused arms are comparable:** the training code is file-for-file that of `f843f3c`, and a short `average_s42` run repeated on 2026-12-26 is
  bit-identical to the stored one (`results/preflight.json`).
- **Training time:** 50–53 min per new run, against 39 min for `greedy_blue` and 32–33 min for `null_region` (`results/run_checks.json`). The draw is the
  same as in `greedy_blue` and runs on the CPU, and other jobs loaded the host during these runs (load average above 100). Epochs started at the usual
  50–60 s and rose to about 70 s. The 39 min is the fair cost of the method, about 20% over the baseline.

## Methods

1. **Greedy draw** (`activemri/utils/kernel_halftone.py`, `sampler.selection=kernel_halftone`). LOUPE learns the density p. The mask is filled one sample
   at a time, always at the free location with the lowest w ∗ (mask − p), until the slice's exact budget is used. w is the spacing kernel. The mask is
   redrawn at every training step.
2. **Sharp generic kernel** (`scripts/data/build_blue_noise_kernel.py --sigma 0.87`). Its weight one pixel away is 0.52, the mean of the protocol kernels'
   (0.42–0.60). The width was fixed before any score was read and was not tuned.
3. **Scoring** (`analysis/score.py`). All 1,938 val slices, each network with its own masks and with the other two greedy kernels on its own density.
   Every mask was checked to hold the exact budget. The reused arms' scores are the stored ones, from the same scorer.
4. **Criteria and strata** (`analysis/compare.py`). Brackets in the tables are 95% bootstrap intervals over val volumes of the seed-mean difference. They
   describe the volumes, not the seeds.
5. **Mask statistics** (`analysis/masks.py`): how many samples touch another sample, and how closely the masks follow p.

| Script | Writes |
|---|---|
| `scripts/data/build_blue_noise_kernel.py` | the sharp kernel (untracked) |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/common.py` | nothing; loads the stored scorer for the other scripts |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/preflight.py` | `results/preflight.json` |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/score.py` | `results/greedy_sharp_s*_scores.csv.gz` |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/compare.py` | `results/criteria.json`, `contrasts.csv`, `pooled.csv`, `protocol_table.csv` |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/masks.py` | `results/mask_stats.csv`, `density_follow.csv` |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/curves.py` | `results/curves.csv`, `run_checks.json` |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/examples.py` | `examples.npz` (untracked), read by the figures |
| `reports/sense_mask__sharp_greedy_draw_r8/analysis/figures.py` | `figures/*.png` |

## Results

### 1. By protocol and object size

| Slices | n | Against the baseline: `greedy_sharp` − `null_region` | What coils and outlines still add: `average` − `greedy_sharp` | Sharp against wide: `greedy_sharp` − `greedy_blue` |
|---|---|---|---|---|
| All | 1,938 | +0.146 [+0.124, +0.167] | +0.005 [−0.012, +0.021] | +0.069 [+0.052, +0.087] |
| Brain FLAIR | 605 | +0.134 [+0.116, +0.152] | +0.030 [+0.016, +0.043] | +0.070 [+0.051, +0.086] |
| Knee PD | 673 | +0.214 [+0.174, +0.252] | −0.021 [−0.060, +0.010] | +0.120 [+0.090, +0.149] |
| Knee PDFS | 660 | +0.086 [+0.059, +0.118] | +0.010 [−0.018, +0.034] | +0.018 [−0.008, +0.048] |
| Object under 25% of the field of view | 227 | +0.076 [+0.054, +0.101] | +0.045 [+0.035, +0.055] | +0.029 [+0.012, +0.044] |

- The gain over the baseline is positive in all nine protocol-by-seed cells. It is largest on knee PD.
- **The tie with `average` is a pooled tie.** `average` stays ahead on brain (+0.030 dB) and on small objects (+0.045 dB), both in 3/3 seeds. It is level or
  behind on the knees. These are secondary readouts with no rule attached.
- Sharp beats wide in 3/3 seeds (+0.049 / +0.035 / +0.124), but its seed interval includes zero (−0.050 to +0.189 dB).

![Contrasts](figures/contrasts.png)

### 2. By scanner (strata with at least 30 slices)

| Protocol, scanner | Slices / volumes | `greedy_sharp` − `null_region` | `average` − `greedy_sharp` |
|---|---|---|---|
| Brain, Aera 1.5 T | 154 / 10 | +0.092 [+0.054, +0.136] | +0.021 [−0.015, +0.055] |
| Brain, Biograph mMR 3 T | 30 / 2 | +0.096 | +0.034 |
| Brain, Prisma fit 3 T | 47 / 3 | +0.141 [+0.130, +0.150] | +0.069 [+0.050, +0.099] |
| Brain, Skyra 3 T | 316 / 21 | +0.145 [+0.128, +0.162] | +0.035 [+0.023, +0.047] |
| Brain, TrioTim 3 T | 58 / 4 | +0.197 [+0.152, +0.250] | −0.008 [−0.063, +0.050] |
| Knee PD, Aera 1.5 T | 322 / 10 | +0.192 [+0.160, +0.233] | −0.004 [−0.022, +0.010] |
| Knee PD, Prisma fit 3 T | 69 / 2 | +0.321 | −0.084 |
| Knee PD, Skyra 3 T | 282 / 8 | +0.213 [+0.136, +0.273] | −0.025 [−0.109, +0.039] |
| Knee PDFS, Aera 1.5 T | 312 / 10 | +0.046 [+0.026, +0.066] | +0.054 [+0.043, +0.066] |
| Knee PDFS, Biograph mMR 3 T | 38 / 1 | +0.223 | −0.088 |
| Knee PDFS, Prisma fit 3 T | 67 / 2 | +0.166 | −0.052 |
| Knee PDFS, Skyra 3 T | 243 / 7 | +0.094 [+0.073, +0.113] | −0.016 [−0.059, +0.018] |

The gain over the baseline is positive in every stratum and every seed. It is smallest on knee PDFS at 1.5 T (+0.068 / +0.065 / +0.006 dB), the only stratum where
the wide kernel does slightly better (`greedy_sharp` − `greedy_blue` = −0.023 dB). Intervals are left out where there are one or two volumes.

### 3. Swapping the kernel at test time

Pooled PSNR in dB, mean of 3 seeds, each network keeping its own density. Bold: the draw it was trained with.

| Network trained with | Wide generic kernel (sigma 1.5 px) | Sharp generic kernel (sigma 0.87 px) | Protocol kernel | Threshold map |
|---|---|---|---|---|
| `greedy_blue` | **33.145** | not scored | 33.136 | not scored |
| `greedy_sharp` | 33.111 | **33.214** | 33.199 | not scored |
| `average` | 33.134 | 33.218 (earlier report, −0.002) | **33.219** | not scored |
| `null_region` | 33.117 | not scored | 33.075 | **33.069** |

The sharp generic and the protocol kernel are nearly interchangeable in both directions (−0.015 and −0.002 dB). Drawing with the wide kernel costs
`greedy_sharp` 0.103 dB, in all three seeds.

### 4. The masks follow the learned density better than with the wide kernel, but not as well as the other two arms

Mean over val slices and seeds, preselected centre excluded (`results/mask_stats.csv`, `results/density_follow.csv`).

| Readout | `null_region` | `greedy_blue` | `greedy_sharp` | `average` |
|---|---|---|---|---|
| Samples touching another sample | 50% | 48% | **30%** | 25% |
| Samples at locations with p under 0.05 | 7% | 42% | **17%** | 7% |
| Of the locations with p from 0.5 to 0.9, share sampled (mean p there) | 62% (0.62) | 39% (0.74) | **45% (0.66)** | 58% (0.61) |
| Share of locations with p of 0.9 or more | 0% | 4.7% | **under 0.1%** | 0% |
| Correlation between p and the mask | 0.51 | 0.30 | **0.39** | 0.47 |

- The density of `greedy_sharp` does not go on/off as `greedy_blue`'s did, but it has scattered bright single locations (`figures/learned_densities.png`) that the
  draw often skips.
- Samples are about as well separated as in `average`.
- Even with the protocol kernel, 12% of the samples drawn from this density fall where p < 0.05, so part of the departure is in the density itself.
- Consequence for later work: p from a `greedy_sharp` network is not an accurate map of how often each location is sampled. Average the drawn masks instead.

![How closely each arm follows its density](figures/density_follow.png)
![Masks and kernels](figures/masks.png)
![Learned densities](figures/learned_densities.png)

### 5. Training curves

![Training curves](figures/training_curves.png)

All twelve runs train smoothly, and the new ones settle with the other greedy arms, above the baseline in SSIM.

### 6. Reconstructions

One slice per protocol and object size, seed 42, the same picks as in the earlier reports (the baseline's median PSNR, chosen before looking at any image).
`greedy_sharp` scores above the baseline on five of the six. On the large knee PD slice it scores below it (35.41 against 35.46 dB), with slightly more smooth error
near the top and bottom of the joint. Differences of this size cannot be seen in the images.

![Reconstructions, objects over 25% of the field of view](figures/reconstructions_large_objects.png)
![Reconstructions, small objects](figures/reconstructions_small_objects.png)

## Conclusions

- **The greedy draw with a sharp generic kernel is a better fixed LOUPE mask than the blue-noise threshold map:** +0.146 dB, 3/3 seeds, every protocol and scanner stratum.
- **On average over these slices it needs no coil maps or outlines:** `average` is ahead by only +0.005 dB, with seeds on both sides of zero.
- **Kernel width matters:** the same draw with a 1.5 px Gaussian gives about half the gain.
- **Hypothesis, untested:** the coil-and-outline kernel still helps a little on brain and on small objects (+0.03 to +0.05 dB). Both came out of a table of 17 groups.
- **Hypothesis, untested:** single locations in p drift upward because the draw does not respond to them, more so for wider kernels.

## Caveats

- The idea for this kernel came from the same val slices that score it. A check on scans not used so far is still missing.
- The three reused arms were known before this experiment, so the criteria had one free number.
- Three seeds. Seed 44 has the largest gain (+0.194 dB), and its baseline is the lowest of the three (32.975 dB).
- 20% of the training volumes, one acceleration, 2D masks on slices whose two mask axes are not both phase-encode in the real acquisitions.
- LOUPE only. SeqMRI draws its samples over several steps and needs its own test.
- Knee PDFS SSIM is 0.78 in all four arms, as in the earlier reports. The validity rule is on pooled SSIM.
- Two widths (0.87 and 1.5 px) were trained here, so 0.87 px is not shown to be the best one. A separate experiment is training 1.0 and 1.5 px on another machine
  (`exp/loupe_training__spacing_width_r8`).
- The kernel file is keyed by slice although every slice has the same Gaussian, so a new dataset needs a new file until the sampler builds it.
- Checkpoints, kernels and `examples.npz` are untracked, on `/export/scratch`.
- The branch adds `numba` to `pyproject.toml` only. `uv.lock` was updated with the merge.

## Figures

- `figures/decision.png`: the measured E against the bar, with the two known greedy arms.
- `figures/contrasts.png`: the three contrasts by protocol, object size and scanner.
- `figures/density_follow.png`: how often each arm samples what LOUPE learned.
- `figures/training_curves.png`: training loss, val PSNR and SSIM.
- `figures/masks.png`, `figures/learned_densities.png`: kernels, masks and densities.
- `figures/reconstructions_large_objects.png`, `figures/reconstructions_small_objects.png`: reconstructions with error maps.

## Next steps

1. Done on 2026-12-28: `numba` added to `uv.lock`, drawing code merged, `greedy_sharp` is the one-shot LOUPE baseline (`AGENTS.md`).
2. Then, on a new branch, let the sampler build the Gaussian itself, so that runs need no kernel file.
3. Read the 1.0 px runs of the other experiment beside this one before fixing the width for good.
4. Test the same draw in SeqMRI before changing that line's baseline.

## Reproduce

`bash reports/sense_mask__sharp_greedy_draw_r8/run.sh`. It needs one GPU, the twelve checkpoints and the kernels on `/export/scratch`, the local v1 raw
data, and wandb access for the curves. Check with `python scripts/report_manifest.py check reports/sense_mask__sharp_greedy_draw_r8`.
