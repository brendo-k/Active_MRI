# Does spacing the samples for each patient's coils and outline help, when mask and network train together? (2026-12-24)

| | |
|---|---|
| Code | results produced at `280a3fd` (sense_mask__support_spacing_joint_r8: baseline check, post-hoc tables, mask statistics, figure labels); branch `exp/sense_mask__support_spacing_joint_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 45 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status:** parked (2026-12-24), the owner's verdict. Fitting the sample spacing to each patient's coils and outline gained
  nothing over the protocol average (+0.002 dB), which meets the frozen stop rule at R = 8.
- **Branch:** `exp/sense_mask__support_spacing_joint_r8` @ `2b4707ce460ee6bd8307bd3e9838cf08e6504841`.
  Return to the code with:
  `git worktree add ../SeqMRI-worktrees/exp-sense_mask__support_spacing_joint_r8 exp/sense_mask__support_spacing_joint_r8`
  `sampler.selection=kernel_halftone`, `sampler.spacing_kernels` and `scripts/data/build_spacing_kernels.py` are not on `main`.
  Proposal `8e282d4`, run state `fde90f2` (the nine new runs), scoring script `54c51ab`, results produced at `280a3fd`.
- **Answer:** no. Spacing the samples for each patient scores +0.002 dB against the same spacing averaged over the
  protocol. Both beat the blue-noise baseline by 0.15 dB, so that gain does not come from adapting to the patient.
- **Recommendation (at the verdict):** park the patient-specific spacing at R = 8, as the frozen stop rule says. The non-adaptive gain
  deserves its own small experiment (see Next steps).

### Proposal vs outcome

PSNR differences in dB inside the trainer's metric mask, over 1,938 val slices, paired by seed (42 / 43 / 44). The arm names
are defined under Runs compared.

| Frozen criterion | Rule | Measured | Met |
|---|---|---|---|
| Adapting helps | `own` − `average` ≥ +0.10, positive in 3/3 seeds, and each `own` network scores better with its own masks than with average ones | +0.002 (−0.019 / +0.020 / +0.005); own masks − average masks +0.015 / +0.018 / +0.017 | **no** |
| Helps small objects only | the same rule on slices whose object fills under 25% of the field of view, bar +0.15 | +0.060 (+0.043 / +0.079 / +0.059); masks +0.024 / +0.054 / +0.043 | **no** |
| It is really this patient | `own` − `other` ≥ +0.10, 3/3 seeds | +0.031 (+0.014 / +0.059 / +0.020) | **no** |
| Beats the baseline | `own` − `null_region` ≥ +0.10, 3/3 seeds | +0.153 (+0.117 / +0.148 / +0.193) | **yes** |
| Stop this line at R = 8 | `own` − `average` below +0.05, and the small-object row not met | +0.002 | **yes** |
| Inconclusive | anything else | | no |
| Invalid run | does not finish 40 epochs after one rerun, or pooled SSIM < 0.80, or more than 0.01 below its same-seed `null_region` | all nine finished at the first attempt; pooled SSIM 0.860–0.861, above `null_region` (0.857–0.858) in every seed | none invalid |

- **The prediction held:** the proposal expected 0 to +0.05 dB pooled and about +0.1 dB on small objects.
- **The null is informative.** `own` − `average` varies by 0.020 dB (standard deviation) over the seeds. Its 95% Student-t interval over
  the three seeds is −0.047 to +0.051 dB, which excludes the +0.10 dB bar.
- **"Beats the baseline" is not evidence for adapting.** The proposal said so in advance, because the new arms also change how
  the mask is drawn. The non-adaptive `average` arm beats the baseline by the same +0.151 dB.

## Question

Levine & Hargreaves (IEEE TMI 2018, arXiv 1710.07837) choose k-space samples from the coil sensitivities and the bounds of the
object: samples too close together for that coil array and outline measure nearly the same thing. The owner's idea is to use
the same information as a route to patient-specific masks for deep-learning reconstruction. Earlier tests gave such masks
to networks trained on generic ones and found little. This experiment trains the LOUPE density and the VarNet on them from the start, and asks
whether the reconstruction beats the same training with non-adaptive spacing.

R = 8 means one eighth of the acquired k-space region is sampled. PSNR is in dB, higher is better.

## Runs compared

| Arm | In plain words: the spacing is built from | Runs | Pooled PSNR, dB (s42 / s43 / s44) | Pooled SSIM |
|---|---|---|---|---|
| `own` | this patient's coils and this patient's outline | 3 new | 33.205 / 33.292 / 33.167 | 0.861 / 0.861 / 0.861 |
| `average` | the mean `own` kernel over the protocol's training slices: the non-adaptive twin | 3 new | 33.224 / 33.272 / 33.162 | 0.861 / 0.861 / 0.861 |
| `other` | this patient's coils and another patient's outline | 3 new | 33.191 / 33.233 / 33.147 | 0.860 / 0.860 / 0.860 |
| `null_region` | nothing: generic blue noise from a threshold map, the current baseline | 3 reused | 33.088 / 33.143 / 32.975 | 0.857 / 0.858 / 0.857 |

- **Shared recipe:** joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels), Muon + LayerNorm, R = 8 over the acquired
  region, 10 × 10 preselected centre, flat-mask warm-up until epoch 12, 20% of the local v1 training volumes (772 slices),
  40 epochs, L1 loss inside the metric mask, brain FLAIR + knee PD + knee PDFS.
- **Checkpoints:** new runs in `/export/scratch/bkadota/sense_mask__support_spacing_joint_r8/runs`, trained at `fde90f2`; baseline runs in
  `/export/scratch/bkadota/sense_mask__loss_region_r8/runs`, trained at `0270e32`.
- **The baseline may be reused:** at the new run state, the first steps of `null_region_s42` are bit-identical to `0270e32`
  (`results/identity.json`).
- **Training time:** 38–45 min per new run against 32–33 min for the baseline (`results/run_checks.json`).

## Methods

1. **Outline (oracle).** The metric mask of the fully sampled image, holes filled, dilated by 4 px. A real scout could
   not do better, so this is a best case.
2. **Spacing kernel** (`scripts/data/build_spacing_kernels.py`). w(Δk) = the sum over coil pairs of |FFT(S_c · conj(S_c') · outline)|²,
   cropped to ±20 px, with w(0) = 1. It says how much two samples Δk apart repeat each other. The coil maps come from the
   sensitivity network of `null_region_s42`, which reads only the 10 × 10 centre.
3. **Drawing the mask** (`activemri/utils/kernel_halftone.py`, `sampler.selection=kernel_halftone`). LOUPE learns the density p. The mask is
   filled one sample at a time, always at the free location with the lowest w ∗ (mask − p), until the slice's exact budget is
   used. It is redrawn at every training step.
4. **Scoring** (`analysis/score.py`). Every network on all 1,938 val slices with its own masks, and again with the other spacings on
   its own learned density. Each network's own evaluation mask was checked to equal its arm's draw, and every mask to hold
   the exact budget.
5. **Baseline check** (`analysis/baseline_check.py`). The scorer reproduces the published `null_region` scores to within 1e-6 dB on every slice.
6. **Criteria and strata** (`analysis/compare.py`). Intervals in the tables below are 95% bootstrap intervals over val volumes of the seed-mean
   difference. They describe the volumes, not the seeds.
7. **Post-hoc tables** (`analysis/posthoc.py`) and **mask statistics** (`analysis/mask_stats.py`), both chosen after seeing the main result.

| Script | Writes |
|---|---|
| `scripts/data/build_spacing_kernels.py` | the kernels, `results/kernel_slices.csv`, `results/kernels.sha256` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/identity.py` | `results/identity.json` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/score.py` | `results/<network>_scores.csv.gz` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/baseline_check.py` | `results/baseline_check.json` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/compare.py` | `results/criteria.json`, `contrasts.csv`, `pooled.csv`, `protocol_table.csv` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/posthoc.py` | `results/coil_groups.csv`, `small_by_protocol.csv`, `trio_volumes.csv`, `mask_and_network.csv`, `seed_intervals.csv` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/mask_stats.py` | `results/mask_stats.csv` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/curves.py` | `results/curves.csv`, `run_checks.json` |
| `reports/sense_mask__support_spacing_joint_r8/analysis/examples.py` | `examples.npz` (untracked), read by the figures |
| `reports/sense_mask__support_spacing_joint_r8/analysis/figures.py` | `figures/*.png` |

## Results

### 1. By protocol and object size

| Slices | n | `own` − `average` (does adapting help?) | `own` − `other` (this patient's outline?) | `own` − `null_region` | `average` − `null_region` |
|---|---|---|---|---|---|
| All | 1,938 | +0.002 [−0.012, +0.017] | +0.031 [+0.021, +0.041] | +0.153 [+0.135, +0.171] | +0.151 [+0.131, +0.170] |
| Brain FLAIR | 605 | +0.016 [−0.005, +0.043] | +0.017 [+0.008, +0.026] | +0.180 [+0.153, +0.206] | +0.164 [+0.143, +0.183] |
| Knee PD | 673 | −0.014 [−0.043, +0.021] | +0.040 [+0.022, +0.062] | +0.179 [+0.152, +0.209] | +0.193 [+0.148, +0.232] |
| Knee PDFS | 660 | +0.005 [−0.012, +0.023] | +0.034 [+0.014, +0.055] | +0.101 [+0.074, +0.129] | +0.096 [+0.075, +0.116] |
| Object under 25% of the field of view | 227 | +0.060 [+0.036, +0.084] | +0.112 [+0.072, +0.153] | +0.181 [+0.141, +0.224] | +0.121 [+0.096, +0.148] |
| Object 25–40% | 290 | +0.020 [+0.003, +0.036] | +0.047 [+0.024, +0.070] | +0.180 [+0.148, +0.210] | +0.160 [+0.135, +0.185] |
| Object 40% or more | 1,421 | −0.011 [−0.029, +0.009] | +0.015 [+0.004, +0.026] | +0.143 [+0.124, +0.162] | +0.154 [+0.130, +0.178] |

Adapting helps more as the object gets smaller, but large objects make up 73% of the slices and gain nothing. A wrong outline costs more than an
average one, so `own` − `other` overstates what adapting is worth.

![Contrasts](figures/contrasts.png)

### 2. By scanner (strata with at least 30 slices)

| Protocol, scanner | Slices / volumes | `own` − `average` | `own` − `null_region` |
|---|---|---|---|
| Brain, Aera 1.5 T | 154 / 10 | +0.006 [−0.016, +0.029] | +0.119 |
| Brain, Biograph mMR 3 T | 30 / 2 | +0.019 [+0.018, +0.021] | +0.149 |
| Brain, Prisma fit 3 T | 47 / 3 | +0.001 [−0.029, +0.024] | +0.210 |
| Brain, Skyra 3 T | 316 / 21 | −0.006 [−0.020, +0.006] | +0.174 |
| **Brain, TrioTim 3 T** | 58 / 4 | **+0.172 [+0.007, +0.326]** | +0.361 |
| Knee PD, Aera 1.5 T | 322 / 10 | −0.007 [−0.028, +0.017] | +0.181 |
| Knee PD, Prisma fit 3 T | 69 / 2 | −0.066 [−0.077, −0.055] | +0.171 |
| Knee PD, Skyra 3 T | 282 / 8 | −0.009 [−0.070, +0.065] | +0.179 |
| Knee PDFS, Aera 1.5 T | 312 / 10 | −0.015 [−0.032, +0.002] | +0.086 |
| Knee PDFS, Biograph mMR 3 T | 38 / 1 | +0.069 (one volume) | +0.204 |
| Knee PDFS, Prisma fit 3 T | 67 / 2 | +0.033 [+0.016, +0.049] | +0.147 |
| Knee PDFS, Skyra 3 T | 243 / 7 | +0.014 [−0.019, +0.048] | +0.092 |

The gain over the baseline is positive in every stratum. The gain from adapting stays within ±0.07 dB everywhere except on the
TrioTim scans, which the next table looks into.

### 3. Where adapting did more (post-hoc)

| Group, picked after seeing the results | Slices / volumes | `own` − `average`, dB (s42 / s43 / s44) | `own` − `other` | `other` − `average` |
|---|---|---|---|---|
| 4-coil brain scans (all TrioTim) | 58 / 4 | +0.172 (+0.189 / +0.176 / +0.152) | +0.059 | +0.114 |
| Brain scans with 12 or more coils | 547 / 36 | between −0.019 and +0.021 per coil count | | |
| Small objects, knee PD | 73 / 20 | +0.157 (+0.155 / +0.191 / +0.125) | +0.288 | −0.131 |
| Small objects, knee PDFS | 53 / 18 | +0.037 (−0.023 / +0.053 / +0.083) | +0.069 | −0.032 |
| Small objects, brain | 101 / 40 | +0.002 (−0.003 / +0.011 / −0.002) | +0.006 | −0.005 |

- **The TrioTim scans are the only 4-coil scans in the val set.** Two of the four gain +0.29 and +0.36 dB, the other two
  +0.02 and +0.00 dB (`results/trio_volumes.csv`). `other` uses the right coils and the wrong outline and already gets
  +0.114 of the +0.172 dB, so about two thirds of that gain comes from the coils and one third from the outline.
- **In knee PD the outline itself matters on small objects:** the wrong one costs 0.29 dB against the right one.
- These are leads, not findings: many groups were looked at, and the 4-coil group has only 4 volumes.

### 4. Swapping the spacing at test time

Pooled PSNR in dB, mean of 3 seeds, each network keeping its own learned density (`results/pooled.csv`). Bold: the spacing it was trained with.

| Network trained with | Spacing `own` | Spacing `average` | Spacing `other` | Greedy draw, generic blue-noise kernel | Threshold-map blue noise |
|---|---|---|---|---|---|
| `own` | **33.221** | 33.205 | 33.178 | 33.065 | not scored |
| `average` | 33.228 | **33.219** | 33.188 | 33.134 | not scored |
| `other` | 33.218 | 33.203 | **33.190** | 33.119 | not scored |
| `null_region` | 33.074 | 33.075 | 33.040 | 33.117 | **33.069** |

- **This patient's masks do score slightly better**, by 0.008–0.017 dB over average ones in the three new arms. The network trained on them is
  not better for it: on the same average masks, the `own` networks score −0.034 / +0.001 / −0.012 dB against the `average`
  networks (`results/mask_and_network.csv`).
- **The baseline networks gain +0.048 dB** (+0.067 / +0.020 / +0.057) from the greedy draw with their own generic kernel, with no retraining.

### 5. What the new arms change in the mask

Mean over val slices and seeds, preselected centre excluded (`results/mask_stats.csv`).

| Readout | `own` | `average` | `other` | `null_region` | `null_region` density, greedy generic draw |
|---|---|---|---|---|---|
| Samples touching another sample (up, down, left or right) | 25% | 25% | 26% | 50% | 48% |
| Samples within 64 px of the k-space centre | 44% | 45% | 45% | 46% | 47% |
| Samples within 32 px of the k-space centre | 15% | 16% | 16% | 16% | 17% |

- The broad layout barely moves. The crowding of neighbours halves.
- The greedy draw alone does not remove the crowding from the baseline's density (48% against 50%), so it is built into the density that the
  baseline learned. The new arms learned densities that leave gaps between samples (`figures/learned_densities.png`).

![Masks, objects over 25% of the field of view](figures/masks_large_objects.png)
![Masks, small objects](figures/masks_small_objects.png)
![Learned densities](figures/learned_densities.png)

### 6. Training curves

![Training curves](figures/training_curves.png)

All 12 runs train smoothly. The three new arms overlap from the end of the warm-up on, and finish above the baseline in SSIM on the trainer's val subset.

### 7. Reconstructions

One slice per protocol and object size, seed 42, picked by the baseline's median PSNR before looking at any image. Single slices scatter by
more than the effects above. On the large knee PD slice, for example, `average` and the baseline tie at 35.46 dB and `own` scores 35.36 dB.

![Reconstructions, objects over 25% of the field of view](figures/reconstructions_large_objects.png)
![Reconstructions, small objects](figures/reconstructions_small_objects.png)

## Conclusions

- **Adapting the sample spacing to each patient does not pay at R = 8** on this data, even with a perfect outline and with mask and network trained
  together: +0.002 dB, seed interval −0.047 to +0.051 dB.
- **A real scout outline would not rescue it**, because the oracle outline is already the best case.
- **A protocol-wide spacing kernel with the greedy draw improves on the baseline by +0.151 dB** (3/3 seeds, and all nine protocol-by-seed cells positive).
  This is a better static mask, not adaptation.
- **Hypothesis, untested:** the baseline gain comes from halving the number of touching samples. The masks are consistent with it. The
  experiment cannot separate the greedy draw from the coil-and-outline kernel, because no arm trained with the greedy draw and
  a generic kernel.
- **Hypothesis, untested:** adapting pays where coils are few or where a small object has high signal. Both post-hoc groups fit it.

## Caveats

- `own` − `null_region` and `average` − `null_region` mix two changes, the drawing method and the kernel.
- Section 3 is post-hoc. The TrioTim interval rests on 4 volumes, and intervals for one-volume groups in the csv files have zero width.
- "Small object" describes slices, not small patients: the 227 slices come from 78 of the 80 volumes.
- 20% of the training volumes, one acceleration, 2D masks on slices whose two mask axes are not both phase-encode in the real acquisitions.
- The kernels come from learned coil maps built on the 10 × 10 centre, not from calibrated maps.
- The +0.10 dB bar needed a small seed spread. It was met: paired differences varied by 0.02–0.04 dB.
- The checkpoints, kernels and `examples.npz` are untracked, on `/export/scratch`. Kernel hashes are in `results/kernels.sha256`.
- `pyproject.toml` gains `numba` on this branch, but `uv.lock` was not updated. That has to be done before any merge.

## Figures

- `figures/contrasts.png`: every contrast by protocol, object size and scanner, with the frozen bars.
- `figures/training_curves.png`: training loss, val PSNR and SSIM.
- `figures/masks_large_objects.png`, `figures/masks_small_objects.png`: kernels and masks of the example slices.
- `figures/learned_densities.png`: the learned density of each arm on a knee slice.
- `figures/reconstructions_large_objects.png`, `figures/reconstructions_small_objects.png`: reconstructions with error maps.

## Next steps

1. **Find out what earned the +0.15 dB (3 runs).** Train the greedy draw with the generic blue-noise kernel. If it matches `average`, the simple version is
   the better baseline and needs no coil maps or outlines. If it does not, the protocol kernel is worth keeping. About 40 min per run.
2. **If patient-specific spacing is to be tried again, do it where the leads point:** few coils, or high-signal small objects, with enough volumes to test it.
3. Keep `null_region` as the baseline until step 1 is decided.

## Reproduce

`bash reports/sense_mask__support_spacing_joint_r8/run.sh`. It needs one GPU, the 12 checkpoints and the kernels on `/export/scratch`, the local v1 raw data, and
wandb access for the curves. Check with `python scripts/report_manifest.py check reports/sense_mask__support_spacing_joint_r8`.

Run both on the experiment branch, where the check prints `conforms`. On `main` the check lists one problem, that
`scripts/data/build_spacing_kernels.py` does not exist: the script is parked on the branch with the sampler code.
