# Does drawing LOUPE's mask one sample at a time with a narrow plain kernel beat blue noise, and does it repeat on CoreHPC? (2026-12-27)

| | |
|---|---|
| Code | results produced at `ade37e3` (loupe_training__spacing_width_r8: inference_only.py keeps six decimals, so that its table rounds as the others); branch `exp/loupe_training__spacing_width_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 18 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 52 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status:** merged on 2026-12-28 (user verdict: merge).
- **Branch:** `exp/loupe_training__spacing_width_r8`. Proposal `254e926`, run state `b4dcd54` (the six runs and their scores), analysis scripts
  `d4de7b4`, scripts of section 8 and two small script fixes up to `ade37e3`.
- **Answer:** yes. The 1.0 px kernel gains **+0.141 dB** over blue noise, positive in 3/3 seeds, which the frozen rule calls a success. The machine
  makes no difference: the same 1.5 px setup differs by −0.001 dB between CoreHPC and Yippee.
- **The narrow width gets the credit, but only just.** 1.0 px beats 1.5 px by +0.066 dB, against a bar of +0.05 dB. Seed 43 shows no effect: +0.006 dB
  against the 1.5 px run on CoreHPC, −0.0001 dB against the identical one on Yippee.
- **One expectation was missed.** The 1.0 px masks are less regular than predicted: 38% of their samples touch another (25–30% expected), and 29% lie
  where the learned density is under 0.05 (7% expected).
- **The gain needs training with the draw** (section 8, added on 2026-12-28). On the finished blue-noise networks the draw alone gives
  −0.003 dB at 0.87 px and +0.021 dB at 1.0 px, and the wide kernel looks best (+0.048 dB).
- **Recommendation:** merge, and make the one-at-a-time draw with a narrow plain kernel the baseline of one-shot LOUPE. Of the two narrow widths
  tried, use 0.87 px (`exp/sense_mask__sharp_greedy_draw_r8`), not 1.0 px: the PSNR is the same (1.0 px is 0.005 dB lower), its masks stay closer to
  the learned density, and its width was set from the coil-and-outline kernels instead of from val scores. The config default stays `bernoulli`. The
  SeqMRI-line baseline, with its LOUPE control, does not change, because SeqMRI was not tested.

### Proposal vs outcome

PSNR differences in dB inside the trainer's metric mask, over 1,938 val slices, paired by seed (42 / 43 / 44).

| Frozen rule | Needed | Measured | Met |
|---|---|---|---|
| **G:** 1.0 px − blue noise | at least +0.10, positive in 3/3 seeds | **+0.141** (+0.122 / +0.090 / +0.211) | **yes** |
| 1.0 px against the coil-and-outline kernel | at most 0.05 below | 0.010 below (−0.014 / −0.039 / +0.023) | **yes** |
| **M,** machine check: 1.5 px on CoreHPC − on Yippee | within ±0.05 | −0.001 (+0.004 / −0.006 / −0.003) | **yes** |
| No invalid run | 40 epochs, pooled SSIM at least 0.80 and at most 0.01 below the same-seed baseline | 40 epochs at the first attempt; SSIM 0.858–0.860, above the baseline in every seed | **yes** |
| **Outcome** | all of the above | | **success** |
| **W:** 1.0 px − 1.5 px, whether the narrow width gets the credit | at least +0.05, positive in 3/3 seeds | **+0.066** (+0.049 / +0.006 / +0.144) | **yes, close to the bar** |
| Scorer check: `greedy_blue_s42` scored on both machines | mean within 0.005 | 0.000, largest slice 0.025 | **yes** |

- **Distance to the bars:** G is 0.041 dB above its bar, more than the 0.03 dB the proposal calls close, though seed 43 alone is below it. W is 0.016
  dB above its bar.
- **Seed intervals (95% Student-t, 3 seeds):** G −0.014 to +0.296 dB, W −0.109 to +0.242 dB. Both include zero: three seeds are few.
- **Predictions that held:** G (+0.10 to +0.17 dB), 1.5 px − blue noise (+0.05 to +0.10; measured +0.075), W (+0.03 to +0.09), M (within ±0.03), and
  the 1.5 px masks. **Not held:** the 1.0 px masks, see section 4.

![The frozen criteria](figures/criteria.png)

## Question

LOUPE learns a density: how often each k-space location should be sampled. A mask still has to be drawn from it. Today's baseline draws with a
blue-noise threshold map. A newer draw places one sample at a time, and each sample pushes later ones away over a distance set by a spacing kernel. On
Yippee it gained +0.151 dB with kernels built from coil maps and object outlines (`reports/sense_mask__support_spacing_joint_r8/report.md`), but only
+0.076 dB with a plain Gaussian of sigma 1.5 px (`reports/sense_mask__greedy_blue_noise_joint_r8/report.md`). This experiment asks whether a narrower
plain Gaussian does as well, whether the width is the reason, and whether the gain repeats on CoreHPC, where the SeqMRI-line runs train.

It is about the best fixed mask, which every adaptive mask has to beat. It does not test adapting to the patient. R = 8 means one eighth of the
acquired k-space region is sampled. PSNR is in dB, higher is better.

## Runs compared

| Arm | How the mask is drawn | Trained on | PSNR, dB (s42 / s43 / s44) | SSIM | NMSE |
|---|---|---|---|---|---|
| `null_region` | the baseline: blue-noise threshold map | Yippee, reused | 33.088 / 33.143 / 32.975 | 0.857 | 0.00647 |
| `greedy_blue` | one at a time, Gaussian of sigma 1.5 px | Yippee, reused | 33.157 / 33.233 / 33.044 | 0.859 | 0.00637 |
| `width_1.5px` | the same as `greedy_blue` | **CoreHPC, 3 new runs** | 33.161 / 33.228 / 33.041 | 0.859 | 0.00634 |
| `width_1.0px` | one at a time, Gaussian of sigma 1.0 px | **CoreHPC, 3 new runs** | 33.210 / 33.233 / 33.185 | 0.860 | 0.00630 |
| `average` | one at a time, the protocol's mean coil-and-outline kernel | Yippee, reused | 33.224 / 33.272 / 33.162 | 0.861 | 0.00631 |
| `greedy_sharp` | one at a time, Gaussian of sigma 0.87 px (sections 5 and 8 only) | Yippee, reused | 33.206 / 33.268 / 33.168 | 0.860 | 0.00633 |

- **Shared recipe:** joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels), Muon + LayerNorm, R = 8 over the acquired region, 10 × 10 preselected
  centre, flat-mask warm-up until epoch 12, 20% of the local v1 training volumes (772 slices), 40 epochs, L1 loss inside the metric mask, brain FLAIR
  + knee PD + knee PDFS.
- **The single difference** between the two new arms is the kernel file. `width_1.5px` differs from `greedy_blue` only in the machine.
- **Machines:** CoreHPC has the RTX PRO 6000, torch 2.12 and Python 3.14. Yippee has the RTX A6000, torch 2.6 and Python 3.13.
- **Checkpoints:** new runs in `/export/scratch/bkadota/loupe_training__spacing_width_r8/runs`, trained at `b4dcd54`, with a copy in
  `~/data/seqmri_checkpoints/loupe_training__spacing_width_r8`. `greedy_blue` was trained at `f843f3c`, `average` at `fde90f2`, `null_region` at
  `0270e32`, `greedy_sharp` at `2ca507c`.
- **Training time:** 24–25 min per run on CoreHPC, against 39 min for `greedy_blue` on Yippee (`results/run_checks.json`).

## Methods

1. **The draw** (`activemri/utils/kernel_halftone.py`, `sampler.selection=kernel_halftone`). The mask is filled one sample at a time, always at the
   free location with the lowest w ∗ (mask − p), until the slice's exact budget is used. p is the learned density and w the spacing kernel. The mask
   is redrawn at every training step. The training code is file for file that of `f843f3c`, which trained `greedy_blue`.
2. **Kernels** (`scripts/data/build_blue_noise_kernel.py --sigma`): one Gaussian for every slice. Its weight one pixel away is 0.61 at 1.0 px and 0.80
   at 1.5 px.
3. **Checks before training** (`analysis/preflight.py`, on a CoreHPC CPU node): all 112 volumes byte for byte those of Yippee, 94 unit tests, the same
   772 training and 1,938 val slices, the 1.5 px kernel equal to `greedy_blue`'s, and settings equal except for the kernel, the data folders and the
   names.
4. **Scoring** (`analysis/score.py`), on CoreHPC right after each training: all 1,938 val slices, each network with its own kernel and with the other
   width. The metric code is that of the reused arms, whose stored scores are used.
5. **Criteria** (`analysis/compare.py`), written before the first run started and not changed since. It was committed only after the runs, with the
   other analysis scripts. Square brackets are 95% bootstrap intervals over val volumes of the seed-mean difference: they describe the volumes, not
   the seeds.
6. **Mask readouts:** share of samples that touch another (above, below, left or right), share that lie where p < 0.05, and how the masks follow p
   (`analysis/density_follow.py`), without the preselected centre. The masks were drawn again on Yippee and follow p exactly as the ones scored on
   CoreHPC.
7. **Added after the comparison had been read** (`analysis/posthoc.py`): the 0.87 px networks of `exp/sense_mask__sharp_greedy_draw_r8` beside the new
   ones (their per-slice scores are read from commit `26b6117`), the 1.0 px networks against `greedy_blue`, and the spread over slices and volumes.
8. **Added on 2026-12-28 for section 8.** `analysis/score_draws.py` draws the masks of finished networks in another way and scores them as in item 4: the
   `null_region` networks with the 0.87 and 1.0 px kernels, the 0.87 px networks with the threshold map. Each network with its own draw repeats its
   stored score on every slice. The scores of the `null_region` networks with the other two kernels are the stored ones of
   `reports/sense_mask__support_spacing_joint_r8`. `analysis/inference_only.py` sets them against training with the draw. `analysis/draw_response.py`
   raises p by 0.1 at isolated locations of three val slices, one per protocol, and counts how often each location and its neighbours are sampled
   in 32 training masks with the rise and 32 without it (about 8,000 locations per seed and draw).

| Script | Writes |
|---|---|
| `scripts/data/build_blue_noise_kernel.py` | the two kernel files (untracked) |
| `reports/loupe_training__spacing_width_r8/analysis/preflight.py` (CoreHPC) | `results/preflight.json` |
| `reports/loupe_training__spacing_width_r8/analysis/score.py` (CoreHPC) | `results/width_*_scores.csv.gz`, `greedy_blue_s42_scores_corehpc.csv.gz` |
| `reports/loupe_training__spacing_width_r8/analysis/compare.py` | `results/criteria.json`, `contrasts.csv`, `pooled.csv`, `protocol_table.csv`, `widths.csv` |
| `reports/loupe_training__spacing_width_r8/analysis/density_follow.py` | `results/density_follow.csv` |
| `reports/loupe_training__spacing_width_r8/analysis/posthoc.py` | `results/by_width.csv`, `narrow_widths.csv`, `volumes.csv`, `slice_spread.csv`, `example_slices.csv` |
| `reports/loupe_training__spacing_width_r8/analysis/score_draws.py` | `results/swapped_*.csv.gz` |
| `reports/loupe_training__spacing_width_r8/analysis/inference_only.py` | `results/inference_only.csv`, `swapped_masks.csv` |
| `reports/loupe_training__spacing_width_r8/analysis/draw_response.py` | `results/draw_response.csv` |
| `reports/loupe_training__spacing_width_r8/analysis/curves.py` | `results/curves.csv`, `run_checks.json` |
| `reports/loupe_training__spacing_width_r8/analysis/examples.py` | `examples.npz` (untracked), read by the figures |
| `reports/loupe_training__spacing_width_r8/analysis/figures.py` | `figures/*.png` |

## Results

### 1. By protocol and object size

| Slices | n | G: 1.0 px − blue noise | W: 1.0 px − 1.5 px | 1.0 px − coil-and-outline |
|---|---|---|---|---|
| All | 1,938 | +0.141 [+0.122, +0.159] | +0.066 [+0.046, +0.084] | −0.010 [−0.029, +0.012] |
| Brain FLAIR | 605 | +0.099 [+0.084, +0.115] | +0.047 [+0.030, +0.064] | −0.065 [−0.080, −0.050] |
| Knee PD | 673 | +0.205 [+0.180, +0.230] | +0.117 [+0.098, +0.136] | +0.012 [−0.028, +0.061] |
| Knee PDFS | 660 | +0.114 [+0.081, +0.150] | +0.033 [−0.008, +0.082] | +0.018 [−0.009, +0.048] |
| Object under 25% of the field of view | 227 | +0.066 [+0.045, +0.091] | +0.021 [+0.007, +0.035] | −0.055 [−0.070, −0.039] |

- G is positive for every protocol and scanner in every seed, and 78 of the 80 val volumes gain (`results/volumes.csv`).
- The coil-and-outline kernel stays ahead on brain and on small objects, in 3/3 seeds each. The 0.87 px kernel trails it there as well, by 0.030 and
  0.045 dB.

![Contrasts by protocol, object size and scanner](figures/contrasts.png)

### 2. The machine makes no difference overall, but small groups of scans repeat poorly

M is the same setup trained twice, so it shows how large a difference has to be before it means anything.

| Slices | n / volumes | M: 1.5 px, CoreHPC − Yippee | By seed (42 / 43 / 44) |
|---|---|---|---|
| All | 1,938 / 80 | −0.001 [−0.011, +0.008] | +0.004 / −0.006 / −0.003 |
| Brain FLAIR | 605 / 40 | −0.012 [−0.022, −0.004] | −0.018 / −0.009 / −0.008 |
| Knee PD | 673 / 20 | −0.006 [−0.026, +0.014] | +0.007 / −0.006 / −0.020 |
| Knee PDFS | 660 / 20 | +0.013 [−0.008, +0.031] | +0.021 / −0.002 / +0.020 |
| Knee PDFS, Aera 1.5 T | 312 / 10 | +0.044 [+0.032, +0.056] | +0.055 / −0.018 / +0.096 |
| Brain, TrioTim 3 T | 58 / 4 | −0.076 [−0.112, −0.039] | −0.094 / −0.039 / −0.095 |
| Knee PDFS, Biograph mMR 3 T | 38 / 1 | −0.107 | −0.210 / +0.016 / −0.128 |

- **All slices together repeat within 0.006 dB in each seed.** W varies far more from seed to seed (standard deviation 0.071 dB against 0.005 dB), so
  its spread comes from the seeds, not from repeating a run.
- **Single scanners do not repeat that well.** The two 1.5 px setups differ there by up to about 0.1 dB, even with 3/3 seeds agreeing. Differences of
  that size between arms, per scanner, are not a finding. This includes the only group with W below zero in 3/3 seeds, knee PDFS at 1.5 T (−0.043 dB).
- Per slice, the repeat has a standard deviation of 0.13–0.18 dB and G one of 0.15–0.26 dB (`results/slice_spread.csv`).

### 3. Swapping the width at test time

PSNR in dB, mean of 3 seeds, each network keeping its own learned density. Bold: the width it was trained with.

| Network trained with | Drawn with 1.0 px | Drawn with 1.5 px | 1.0 px − 1.5 px (s42 / s43 / s44) |
|---|---|---|---|
| 1.0 px | **33.210** | 33.140 | +0.065 / +0.066 / +0.077 |
| 1.5 px | 33.150 | **33.143** | +0.011 / −0.026 / +0.036 |

Finished networks tend to prefer the masks they were trained with: the `average` networks lose 0.085 dB with the 1.5 px kernel
(`reports/sense_mask__support_spacing_joint_r8/report.md`), and the 1.0 px networks lose about 0.07 dB, in every seed. The 1.5 px networks show no
such preference: on average they do as well with the narrow kernel.

### 4. The wider the kernel, the less the masks follow the learned density

Means over val slices and seeds, preselected centre excluded (`results/by_width.csv`, `widths.csv`, `density_follow.csv`; 0.87 px from the other
report).

| Readout | Blue noise | 1.5 px | 1.0 px | 0.87 px | Coil-and-outline |
|---|---|---|---|---|---|
| Samples that touch another sample | 50% | 49% | **38%** | 30% | 25% |
| Samples where p is under 0.05 | 7% | 42% | **29%** | 17% | 7% |
| Correlation between p and the mask | 0.51 | 0.30 | **0.36** | 0.39 | 0.47 |
| Locations with p of 0.9 or more | 0% | 4.7% | **1.4%** | under 0.1% | 0% |
| Of the locations with p from 0.5 to 0.9, share sampled (mean p there) | 62% (0.62) | 39% (0.74) | **44% (0.70)** | 45% (0.66) | 58% (0.61) |

- **Why the prediction for 1.0 px failed:** it came from drawing the densities of the `average` networks with a 1.0 px kernel. Networks that train
  with that kernel learn another density, with more isolated bright locations that the draw then skips (`figures/learned_densities.png`).
- **PSNR does not track one of these readouts alone.** The 1.5 px masks touch as often as blue noise and follow p worst, and still gain +0.075 dB.
- **For later work:** p from these networks is not a map of how often a location is sampled. Average the drawn masks instead.

![How closely each arm follows its density](figures/density_follow.png)
![Kernels and masks](figures/masks.png)
![Learned densities](figures/learned_densities.png)

### 5. The two narrow widths beside each other (added after the frozen comparison)

0.87 px was trained on Yippee in `exp/sense_mask__sharp_greedy_draw_r8`, with the same recipe, seeds and drawing code. PSNR differences in dB over all
1,938 val slices.

| Comparison | Mean | By seed (42 / 43 / 44) |
|---|---|---|
| 0.87 px − blue noise | +0.146 | +0.118 / +0.125 / +0.194 |
| 1.0 px − blue noise (this experiment) | +0.141 | +0.122 / +0.090 / +0.211 |
| **1.0 px − 0.87 px** | **−0.005** | +0.004 / −0.035 / +0.017 |
| 0.87 px − 1.5 px, CoreHPC / Yippee runs | +0.071 / +0.069 | +0.045 / +0.041 / +0.127 and +0.049 / +0.035 / +0.124 |
| 1.0 px − 1.5 px, CoreHPC / Yippee runs | +0.066 / +0.065 | +0.049 / +0.006 / +0.144 and +0.054 / −0.0001 / +0.141 |

- **The two narrow kernels tie,** and both gain about twice as much as 1.5 px.
- **The size of the width effect is stable, its sign in seed 43 is not.** The mean is +0.065 to +0.071 dB for either narrow kernel against either set
  of 1.5 px runs. For 1.0 px, seed 43 is zero within the repeat noise. For 0.87 px it is positive against both sets.
- **No preference by protocol:** 0.87 px leads on brain (by 0.035 dB) and 1.0 px on knee PDFS (by 0.028 dB), in 3/3 seeds each. But these arms were
  trained on different machines, and the same-setup repeat leans the same way (−0.012 and +0.013 dB, section 2).

![Gain and mask readouts by kernel width](figures/kernel_width.png)

### 6. Training curves

![Training curves](figures/training_curves.png)

All runs train smoothly with no late divergence. The validation points are the trainer's small val subset, so they are noisier than the scores above.

### 7. Reconstructions

One slice per protocol and object size, seed 42, the same slices as in the earlier reports. They were fixed from the baseline's median PSNR before
anyone looked at an image.

- The 1.0 px network scores above the baseline on five of the six slices.
- **On the large knee PD slice it scores 0.30 dB below it,** with more smooth error near the top and bottom of the joint. This slice is not typical:
  only 3% of the knee PD slices do as badly or worse with seed 42, and with seeds 43 and 44 the same slice gains +0.42 and +0.50 dB
  (`results/example_slices.csv`).
- Differences of this size are hard to see in the images themselves.

![Reconstructions, objects over 25% of the field of view](figures/reconstructions_large_objects.png)
![Reconstructions, small objects](figures/reconstructions_small_objects.png)

### 8. The gain needs training with the draw (added on 2026-12-28)

The owner asked whether these networks were trained with the new draw or only tested with it, since the gradients could change things. They were
trained with it at every step, the map and the VarNet together. This section measures the other case: the same draws on the finished `null_region`
networks. PSNR minus the blue-noise baseline, dB (seeds 42 / 43 / 44), all 1,938 val slices.

| Kernel | Used only at inference | Used in training too |
|---|---|---|
| 0.87 px | −0.003 (+0.041 / −0.074 / +0.023) | +0.146 (+0.118 / +0.125 / +0.194) |
| 1.0 px | +0.021 (+0.057 / −0.042 / +0.048) | +0.141 (+0.122 / +0.090 / +0.211) |
| 1.5 px | +0.048 (+0.067 / +0.020 / +0.057) | +0.075 (+0.073 / +0.084 / +0.067) |
| coil-and-outline | +0.006 (+0.047 / −0.069 / +0.040) | +0.151 (+0.136 / +0.129 / +0.187) |

- **On finished networks the narrow draws gain almost nothing on average,** although they already spread the samples: 35% of them touch another one at
  0.87 px and 38% at 1.0 px, against 50% with the threshold map, all on the same learned maps.
- **A test on finished networks would have picked the wide kernel,** which gains least once every kernel is trained with.
- **The reverse costs more:** drawn with the threshold map, the 0.87 px networks end 0.108 dB below the baseline (−0.133 / −0.122 / −0.070) and
  0.25 dB below their own draw.

By protocol, only at inference / in training too:

| Kernel | Brain FLAIR | Knee PD | Knee PDFS |
|---|---|---|---|
| 0.87 px | +0.039 / +0.134 | +0.127 / +0.214 | −0.175 / +0.086 |
| 1.0 px | +0.068 / +0.099 | +0.116 / +0.205 | −0.118 / +0.114 |
| 1.5 px | +0.069 / +0.052 | +0.116 / +0.088 | −0.039 / +0.082 |
| coil-and-outline | +0.081 / +0.164 | +0.111 / +0.193 | −0.170 / +0.096 |

The near-zero average at inference hides a split: brain and knee PD gain, knee PDFS loses. Trained with the draw, all three gain.

**The training gradient ignores the neighbours.** The draw itself runs without gradients. LOUPE's map learns as if raising p at one location changed
only how often that location is sampled. The table shows what really happens when p rises at one location, on the same maps (`null_region`) for every
draw: the change in how often the location itself / its four neighbours together are sampled, per unit of p.

| Raised location | Blue noise | 0.87 px | 1.0 px | 1.5 px | What the gradient assumes |
|---|---|---|---|---|---|
| All | +0.99 / 0.00 | +0.67 / +0.06 | +0.59 / +0.26 | +0.45 / +0.69 | +0.60 / 0 |
| p under 0.02 | +0.99 / 0.00 | +0.04 / +0.10 | +0.07 / +0.14 | +0.24 / +0.42 | +0.50 / 0 |
| p from 0.02 to 0.1 | +1.01 / −0.01 | +0.50 / +0.62 | +0.66 / +0.73 | +0.79 / +1.19 | +0.55 / 0 |
| p from 0.1 to 0.3 | +0.98 / +0.01 | +1.56 / +0.03 | +1.15 / +0.39 | +0.46 / +0.69 | +0.71 / 0 |
| p from 0.3 to 0.9 | +0.95 / +0.01 | +1.55 / −0.85 | +1.23 / −0.25 | +0.47 / +0.67 | +0.83 / 0 |

- **With the threshold map the assumption holds:** only the raised location reacts.
- **With every kernel the neighbours react as well.** At 1.5 px they are always sampled more often, in sum more than the raised location itself. At
  0.87 px they are sampled more often where p is low and less often where it is high, which cancels out on average.
- On average over the map the gradient therefore fits a narrow kernel better than a wide one. At single locations it is wrong for both. Whether this
  costs the wide kernel its gain was not tested.

## Conclusions

- **Drawing one sample at a time with a narrow plain kernel gives a better fixed LOUPE mask than the blue-noise threshold map:** +0.141 dB, 3/3 seeds,
  every protocol and scanner.
- **The gain does not depend on the machine:** the same setup gives the same pooled PSNR within 0.006 dB on both, in each seed.
- **Two narrow widths, trained in two separate experiments, give the same gain** (+0.146 dB at 0.87 px, +0.141 dB at 1.0 px).
- **Narrow beats wide on average,** by +0.065 to +0.071 dB. The frozen rule for the 1.0 px width passed, but its 3/3 seeds rest on a seed with no
  effect.
- **No coil maps or outlines are needed for most of the gain.** They still help on brain and on small objects, by 0.03 to 0.07 dB.
- **On these networks the gain comes from training with the draw, not from the draw alone.** A new draw has to be judged by training with it.
- **Hypothesis, untested:** wide kernels gain less because LOUPE's density drifts towards isolated bright locations that the draw skips. A gradient
  that ignores the neighbours could cause this drift, since on average it is furthest off for the wide kernel (section 8).

## Caveats

- **Three seeds.** Both seed intervals include zero, and seed 44 alone contributes half of G. All arms share the seeds, so the comparisons in section
  5 are not independent of each other.
- **The 1.0 px width was picked on val slices** that are among the ones scored here. A check on scans not used so far is still missing, for 0.87 px as
  well.
- **The baseline was not trained on CoreHPC.** G compares two machines and relies on M being zero, which was measured with the 1.5 px arm only.
- 20% of the training volumes, one acceleration, and 2D masks on slices whose two mask axes are not both phase-encode in the real acquisitions.
- LOUPE only. SeqMRI draws its samples over several steps and needs its own test.
- **That the draw alone gains nothing holds for these networks** (20% of the volumes, brain and knee). On networks trained on FLAIR only (339 volumes,
  100 epochs), an exploratory check in another session measured +0.108 dB for LOUPE and +0.054 dB for SeqMRI from the 0.87 px draw alone (seed 42,
  307 slices, `/export/scratch/bkadota/seqmri_weight_map_20261228/README.md`).
- Section 8 does not separate LOUPE's map from the VarNet getting used to the masks: training with the draw changes both.
- The draw responses are averages over many locations on three slices. They say nothing about any single location.
- Knee PDFS SSIM is 0.78 in every arm, as in the earlier reports. The validity rule is on pooled SSIM.
- The Slurm time limit of the queued jobs was lowered from 2.5 to 1.5 hours to start sooner. It changes nothing in the runs.
- Checkpoints, kernels and `examples.npz` are untracked. The branch adds `numba` to `pyproject.toml` only. `uv.lock` was updated on `main` with the merge.

## Figures

- `figures/criteria.png`: G, W and M against their frozen rules.
- `figures/contrasts.png`: the three contrasts by protocol, object size and scanner.
- `figures/kernel_width.png`: PSNR gain and mask readouts for the three plain widths.
- `figures/density_follow.png`: how often each arm samples what LOUPE learned.
- `figures/masks.png`, `figures/learned_densities.png`: kernels, masks and densities, seed 42.
- `figures/training_curves.png`: training loss, val PSNR and SSIM.
- `figures/reconstructions_large_objects.png`, `figures/reconstructions_small_objects.png`: reconstructions with error maps.

## Next steps

1. Done on 2026-12-28: `exp/sense_mask__sharp_greedy_draw_r8` merged first, with `numba` in `uv.lock`, then this branch. The 0.87 px kernel is the
   one-shot LOUPE baseline (`AGENTS.md`).
2. Test the same draw in SeqMRI, against LOUPE with the same draw, before changing that line's baseline. The code has to change first: the sampler and
   the model reject this draw for more than one step. Judge it by training with it, not on finished networks (section 8).
3. Score the 0.87 px and baseline networks on scans that no choice was based on.
4. On a new branch, let the sampler build the Gaussian itself, so that runs need no kernel file.

## Reproduce

`bash reports/loupe_training__spacing_width_r8/run.sh`. It needs one GPU, the checkpoints and kernels on `/export/scratch`, the local v1 raw data,
commit `26b6117` in the repo, the 0.87 px runs and kernel file of that experiment, and wandb access for the curves. The six trainings and their scores
come from CoreHPC (`scripts/launch/hpc/loupe_training__spacing_width_r8`); section 8 is scored by `run.sh`. Check with `python scripts/report_manifest.py check
reports/loupe_training__spacing_width_r8`.
