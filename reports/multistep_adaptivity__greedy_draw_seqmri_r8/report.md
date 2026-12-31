# Does SeqMRI improve when it trains with the one-at-a-time mask draw? (2026-12-28)

| | |
|---|---|
| Code | results produced at `2751016` (multistep_adaptivity__greedy_draw_seqmri_r8: masks.py also measures how one-sided and how crowded the masks are); branch `exp/multistep_adaptivity__greedy_draw_seqmri_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 14 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 71 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-30): park.
Branch: `exp/multistep_adaptivity__greedy_draw_seqmri_r8` @ `cbcda97`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__greedy_draw_seqmri_r8 exp/multistep_adaptivity__greedy_draw_seqmri_r8`

Why: the gain is real but below the frozen bar. With the one-at-a-time draw SeqMRI gains +0.066 dB [+0.054, +0.077], +0.097 and +0.035 dB in its two repeats, where each needed
+0.05 dB. Most of it needs no training: the draw used only at test gives +0.045 dB. LOUPE gains about twice as much (+0.128 dB), so SeqMRI's lead shrinks from +0.088 to +0.050 dB.
SeqMRI keeps blue noise in training; the code for the draw over several steps stays on the branch.

- **Branch:** `exp/multistep_adaptivity__greedy_draw_seqmri_r8`. Proposal `0e11749`, run state `ec821f9` (all five runs and their scores), analysis
  `2751016`.
- **Answer:** a little, but not enough for the frozen bar. SeqMRI gains **+0.066 dB** [+0.054, +0.077] on average, with +0.097 and +0.035 dB in its two
  repeats. The second repeat misses the bar of +0.05 dB, so the outcome is **"small"**, not a success.
- **Nearly all of the gain comes from the draw itself, not from training with it.** Switched on only at test, in the same networks, the new draw already
  gives SeqMRI +0.045 dB and LOUPE +0.120 dB. Ten epochs of training with it add nothing that can be told from noise.
- **LOUPE gains about twice as much:** +0.128 dB, and its three networks agree within 0.011 dB. SeqMRI's lead over LOUPE shrinks from +0.088 to
  +0.050 dB. All of that lead comes from one scan protocol, 3 of the 20 volumes. On the other 17, LOUPE is ahead by 0.10 dB with the new draw.
- **Recommendation:** park. SeqMRI keeps blue noise in training, as the frozen table says. The new draw can be switched on at test for free, and SeqMRI
  and LOUPE should be compared with the same draw.

### Proposal vs outcome

PSNR differences in dB inside the trainer's metric mask, on the FLAIR dev half (20 volumes, 307 slices). Brackets are 95% intervals from resampling
volumes.

| Frozen rule | Needed | Measured | Met |
|---|---|---|---|
| **1. SeqMRI: new draw − blue noise** | at least +0.05 in each of 2 repeats, interval above 0 | +0.097 / +0.035; mean +0.066 [+0.054, +0.077] | **no: "small"** |
| 2. SeqMRI: training adds to using the draw only at test | positive in both repeats, interval above 0 | +0.046 / −0.004; mean +0.021 [+0.011, +0.032] | no |
| 3. LOUPE: new draw − blue noise, by the rule of 1 | at least +0.05 in each of 3 networks, interval above 0 | +0.135 / +0.124 / +0.127; mean +0.128 [+0.101, +0.157] | yes |
| 4. SeqMRI's lead over LOUPE (no bar) | | +0.088 [−0.060, +0.273] with blue noise, +0.050 [−0.102, +0.241] with the new draw | |
| Checks that block the analysis | all | all passed (`results/checks.json`) | yes |

- **The miss is within the noise between repeats, but the bar stays as frozen.** Two runs of one SeqMRI setting differ by up to 0.061 dB. From four such
  pairs, one run has an SD of 0.026 dB. That puts about ±0.07 dB (95%) on the mean of +0.066 dB, which the volume interval does not show
  (`results/repeat_noise.json`, `results/posthoc.json`).
- **The control makes the two repeats differ:** the new-draw runs agree within 0.002 dB, their blue-noise controls are 0.061 dB apart.
- **The other 20 validation volumes were not scored,** because the rule asks for them only after a success.
- **Predictions that held:** the size of 1 (+0.06 to +0.12), 2 (+0.01 to +0.06, on average) and 3 (+0.12 to +0.20), and a shrinking lead. **Not held:**
  that SeqMRI's network would hardly move in 10 epochs. Its first-step density changed by 38% to 53% in all four runs.

![Gains with the new draw](figures/gains.png)

## Question

A sampler learns how densely to sample each part of k-space; a mask still has to be drawn from that density. The older draw compares the density with a
blue-noise threshold map. The new draw places one sample at a time, and each sample pushes later ones away over about a pixel (a Gaussian of sigma
0.87 px). It has been the baseline of one-shot LOUPE since 2026-12-28, after LOUPE gained +0.146 dB by training with it
(`reports/sense_mask__sharp_greedy_draw_r8/report.md`). SeqMRI picks its samples in 4 steps, each based on what it has measured so far, and still used
blue noise.

Does SeqMRI gain when it trains with the new draw, and does it keep its lead over LOUPE? R = 8 means one eighth of the acquired k-space is sampled. PSNR
is in dB, higher is better.

## Runs compared

| Arm | Sampler | Draw in training and at test | Runs | PSNR, dB | SSIM | NMSE |
|---|---|---|---|---|---|---|
| `F_greedy` (new) | SeqMRI, 4 steps | one at a time, 0.87 px | r1 / r2 | 33.683 / 33.682 | 0.899 / 0.899 | 0.00417 / 0.00417 |
| `F_shifted` (control) | SeqMRI, 4 steps | blue noise | r1 / r2 | 33.586 / 33.647 | 0.898 / 0.898 | 0.00425 / 0.00421 |
| `L_greedy` (new) | LOUPE, 1 step | one at a time, 0.87 px | s42 / s43 / s44 | 33.633 / 33.617 / 33.601 | 0.895 / 0.895 / 0.895 | 0.00434 / 0.00436 / 0.00439 |
| `L_shifted` (control) | LOUPE, 1 step | blue noise | s42 / s43 / s44 | 33.498 / 33.493 / 33.474 | 0.893 / 0.893 / 0.892 | 0.00445 / 0.00446 / 0.00449 |

- **Starting networks:** finished blue-noise baselines trained on 339 FLAIR volumes for 100 epochs. Both SeqMRI repeats start from `F_blue_s42`, the
  only one there is, with fine-tuning seeds 142 and 143. The LOUPE runs start from `L_blue_s42/43/44` with seeds 142, 143 and 144.
- **Recipe, equal in all ten runs:** 10 epochs on the 80 local FLAIR volumes (1,211 slices), batch 16, 6 × 18 VarNet, Muon + LayerNorm, 10 × 10
  preselected centre. Learning rates: VarNet 1e-4, LOUPE's map 1e-3, SeqMRI's U-Net 1e-5, all × 0.1 for epochs 9 and 10.
- **The single difference** within a pair is the draw (`checks.py` compares the saved settings).
- **Where:** the new runs were trained at `ec821f9` on the lab server (A6000), in `/export/scratch/bkadota/multistep_adaptivity__greedy_draw_seqmri_r8/runs`.
  The controls were trained the same day at `0f00637` by `multistep_adaptivity__fixed_learned_map_r8` and are reused.
- **Training time:** 69 min per SeqMRI run against 67 min with blue noise, and 17 min against 16 min for LOUPE.

## Methods

1. **The draw over several steps** (`activemri/utils/kernel_halftone.py`, `sampler.selection=kernel_halftone`, `sampler.spacing_sigma=0.87`). A mask is
   filled one sample at a time, always at the free location where w ∗ (mask − p) is lowest. p is the learned density and w the Gaussian. With four
   steps, each step starts from what the earlier steps took minus what they asked for, so new samples keep away from earlier ones too. For one step it
   is the LOUPE draw, bit for bit.
2. **Scores** (`analysis/collect_scores.sh`): last checkpoint, each sampler's fixed test draw. The five controls and the four starting networks are also
   scored with the new draw switched on only at test.
3. **Checks** (`analysis/checks.py`): the starting networks repeat their stored scores within 0.001 dB on average, and with the new draw at test the
   scores of the earlier evaluation-only pilot, whose rule this branch implements, within 0.0001 dB. Every run finished 10 epochs, sampled 12.5%, and
   kept its SSIM.
4. **Criteria** (`analysis/compare.py`): committed before the results existed and not changed since. Differences are paired by slice and averaged over the
   repeats; intervals resample the 20 volumes (10,000 draws).
5. **Noise between repeats** (`analysis/repeat_noise.py`): four SeqMRI settings were fine-tuned twice from `F_blue_s42`, three of them by the other
   experiment. The SD of one run is the root mean square of the four differences, over √2.
6. **Masks** (`analysis/masks.py`): share of samples with another one directly above, below, left or right, and how far the densities moved from the
   starting network's. The preselected centre is left out. How crowded and how one-sided the masks are was added after the comparison had been read.
7. **Added after the comparison had been read** (`analysis/posthoc.py`): how many volumes gain, the interval that the noise between repeats implies, and the
   lead over LOUPE with all runs averaged.

| Script | Writes |
|---|---|
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/collect_scores.sh` | `results/scores/` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/checks.py` | `results/checks.json` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/compare.py` | `results/criteria.json`, `contrasts.csv` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/repeat_noise.py` | `results/repeat_noise.json` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/posthoc.py` | `results/posthoc.json`, `networks.csv` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/masks.py` | `results/masks.csv` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/curves.py` | `results/curves.csv` |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/examples.py` | `examples.npz` (untracked), read by the figures |
| `reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/figures.py` | `figures/*.png` |

## Results

### 1. The draw helps, training with it does not measurably

Mean PSNR in dB, and the gain over blue noise.

| Networks | Blue noise | New draw only at test | Trained with the new draw |
|---|---|---|---|
| SeqMRI, fine-tuned (2 repeats) | 33.616 | 33.661 (+0.045 [+0.035, +0.057]) | 33.682 (+0.066 [+0.054, +0.077]) |
| LOUPE, fine-tuned (3 networks) | 33.488 | 33.609 (+0.120 [+0.097, +0.145]) | 33.617 (+0.128 [+0.101, +0.157]) |
| SeqMRI, finished network without fine-tuning | 33.653 | **33.706** (+0.054) | |
| LOUPE, finished networks without fine-tuning (3) | 33.504 | 33.615 (+0.111) | |

- **The gain at test is solid.** It compares a network with itself, so the noise between training runs does not enter.
- **Training adds +0.021 dB in SeqMRI,** with a noise between repeats of about ±0.07 dB, and +0.008 dB [−0.004, +0.020] in LOUPE.
- **The best SeqMRI network is the finished one with the new draw switched on at test.** Fine-tuning on 80 volumes does not improve on the baselines
  from 339 volumes: trained and tested with the same draw, SeqMRI ends 0.02 to 0.04 dB below them and LOUPE within 0.02 dB.
- In all 20 volumes the new draw beats blue noise for SeqMRI, on the average of the repeats. SSIM and NMSE agree (`results/contrasts.csv`).

### 2. SeqMRI's lead over LOUPE belongs to one protocol

PSNR differences in dB. The lead compares `F_*_r1` with `L_*_s42`, as frozen.

| Slices | n / volumes | SeqMRI's gain | LOUPE's gain | Lead with blue noise | Lead with the new draw |
|---|---|---|---|---|---|
| All | 307 / 20 | +0.066 [+0.054, +0.077] | +0.128 [+0.101, +0.157] | +0.088 [−0.060, +0.273] | +0.050 [−0.102, +0.241] |
| 198-line protocol | 48 / 3 | +0.030 [+0.004, +0.067] | +0.034 [+0.003, +0.056] | +0.891 [+0.543, +1.221] | +0.878 [+0.534, +1.183] |
| Other scans | 259 / 17 | +0.073 [+0.064, +0.082] | +0.146 [+0.122, +0.172] | −0.061 [−0.105, −0.009] | −0.103 [−0.153, −0.053] |

- **In the 198-line protocol the strong half of k-space is on the other side.** SeqMRI moves its samples there, LOUPE's single map cannot
  (`reports/multistep_adaptivity__phase_fov_geometry/report.md`). The draw changes nothing about that.
- **Everywhere else LOUPE is ahead with the new draw.** With all runs averaged, SeqMRI − LOUPE on the other scans goes from −0.023 [−0.065, +0.028] to
  −0.097 [−0.145, −0.049] dB, and on all slices from +0.128 to +0.066 dB (`results/posthoc.json`).

![SeqMRI's lead over LOUPE](figures/lead.png)

### 3. Training with the draw brings SeqMRI's samples closer together again

Share of the samples that touch another one.

| Networks | Blue noise | New draw only at test | Trained with the new draw |
|---|---|---|---|
| SeqMRI (r1 / r2) | 45% / 43% | 35% / 34% | 42% / 44% |
| LOUPE (s42 / s43 / s44) | 49% / 51% / 52% | 25% / 26% / 28% | 22% / 23% / 26% |

- **The draw spaces LOUPE's samples more than SeqMRI's.** SeqMRI samples more densely where it samples: 33% to 36% of the points around a sample (9 × 9
  patch) are taken as well, against 27% to 30% in LOUPE. That leaves less room. Both favour one side of k-space, with 88% to 89% of the samples in
  SeqMRI and 81% to 87% in LOUPE.
- **After training with it, SeqMRI's samples touch almost as often as with blue noise,** because the learned densities changed. In LOUPE training spreads
  the samples a little further. Why the two differ was not tested.

![Masks by step](figures/masks.png)

### 4. Training curves

![Training curves](figures/training_curves.png)

No run diverges. The new draw is ahead from the first epoch, as expected if the draw itself brings the gain. LOUPE's validation PSNR falls by 0.01 to
0.03 dB over the ten epochs with either draw.

### 5. Reconstructions

One slice per scan group, picked by the control's median PSNR before anyone looked at an image. The draw changes these slices by at most 0.12 dB, which
cannot be seen. On the 198-line slice SeqMRI's error map is visibly weaker than LOUPE's (32.5 against 31.4 dB).

![Reconstructions](figures/reconstructions.png)

## Conclusions

- **The new draw helps SeqMRI, but less than half as much as LOUPE:** +0.045 against +0.120 dB at test, in the same networks.
- **Ten epochs of training with the draw add nothing measurable to either sampler.**
- **By the frozen rule SeqMRI keeps blue noise in training:** one of two repeats is below the bar.
- **On these data SeqMRI's lead over LOUPE rests on one protocol.** With the better draw LOUPE is ahead on the other 17 volumes.
- **Hypothesis, untested:** SeqMRI gains less because it samples a smaller area more densely, where there is less room to space the samples.

## Caveats

- **Two repeats from one starting network.** Their noise is as large as the difference between passing and missing the bar.
- **Ten epochs on 80 volumes are not a full training.** In LOUPE trained from scratch on brain and knee, the draw helped only when it was trained with
  (`reports/loupe_training__spacing_width_r8/report.md`, section 8). Whether a full SeqMRI training with it gains more is open.
- **The dev half is not fresh.** The pilot had already seen the gain at test on these 20 volumes. The kernel width was set in LOUPE and not tuned for
  SeqMRI.
- **The controls come from another branch.** Its training code differs in options that blue-noise runs do not use, and this branch reproduces the
  starting networks' stored scores.
- FLAIR only, one acceleration, and 3 volumes of the 198-line protocol.
- `posthoc.py` with the averaged leads, and the crowding of the masks, were added after the comparison had been read.
- Checkpoints and `examples.npz` are untracked.

## Figures

- `figures/gains.png`: gain over blue noise, trained with the draw and only at test.
- `figures/lead.png`: SeqMRI − LOUPE by draw and scan group.
- `figures/masks.png`: the masks of both samplers with both draws, coloured by step.
- `figures/training_curves.png`: training loss and validation PSNR per epoch.
- `figures/reconstructions.png`: reconstructions and error maps.

## Next steps

1. Keep blue noise for training SeqMRI. The code of the draw over several steps stays on this branch.
2. Use the new draw at test for both samplers whenever SeqMRI is compared with LOUPE.
3. Learn the spacing instead of picking it by hand, in LOUPE, where a gain of 0.05 dB can be seen: its three networks agreed within 0.011 dB here.
4. Only if SeqMRI's own gain matters later: train it from scratch with the draw on all 339 volumes, with several seeds per arm.

## Reproduce

`bash reports/multistep_adaptivity__greedy_draw_seqmri_r8/run.sh`. It needs one GPU with about 12 GB free, the checkpoints on `/export/scratch` and the
local v1 raw data, and takes about 20 min. The five trainings were started with
`scripts/launch/local/multistep_adaptivity__greedy_draw_seqmri_r8/run_queue.sh`. Check with
`python scripts/report_manifest.py check reports/multistep_adaptivity__greedy_draw_seqmri_r8`.
