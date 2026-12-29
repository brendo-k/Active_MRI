# Does training on one fixed threshold map, or on a learned one, beat random shifts? (proposal, 2026-12-28)

| | |
|---|---|
| Status | **Frozen 2026-12-28** as the first commit on `exp/multistep_adaptivity__fixed_learned_map_r8`. The user approved the three-version fine-tuning test in chat ("Sure try it"). The decision rule does not change after this commit; any change is stated in the report with its reason. |
| `main` | `2acf62e`, pushed (`main...origin/main` = 0 0) |

- **Topic / branch / report:** `multistep_adaptivity__fixed_learned_map_r8` · `exp/multistep_adaptivity__fixed_learned_map_r8` ·
  `reports/multistep_adaptivity__fixed_learned_map_r8/`
- **Changed since the outline the user approved:** LOUPE gets two versions, not three (its own map is already learned per point, so a second one is the
  same model), and SeqMRI gets a second repeat (one repeat cannot pass). About 5 h on GPUs 0-1 instead of 3 h.

## Question

Every baseline (LOUPE and 4-step SeqMRI) draws its mask by comparing the sampler's probabilities p with a blue-noise threshold map u: a location is
sampled where s p > u, with s set so the count meets the budget. This is exactly "top M of log p - log u" (0 points differ over 307 slices, pilot
`/export/scratch/bkadota/seqmri_weight_map_20261228`), the form of Sun et al. (IEEE TCI 2024): a map is subtracted and the top M points are taken.
In training u moves to a random position for every slice; at test it stays put.

The user asks whether a more deterministic SeqMRI is better, and whether a weight map subtracted at each step helps. So:

1. Does training on the one map used at test (no random shift) beat training on random shifts?
2. In SeqMRI, does learning that map per point add to it? SeqMRI's U-Net is convolutional and cannot place single points; a map can.

It matters for roadmap step 3 (multi-step sampling): a pass changes how both samplers are trained from here on.

## Versions

All runs fine-tune a finished baseline network for 10 epochs. `shifted`, `fixed` and `learned` differ only in `sampler.blue_noise_map`.

| Version | Threshold map in training | At test |
|---|---|---|
| `shifted` (control) | the blue-noise map at a random shift per slice, as the baselines trained | the map at zero shift |
| `fixed` | the map at zero shift for every slice | the same |
| `learned` | the zero-shift map with a learned offset per location, u' = sigmoid(logit(u) + 10 w), w = 0 at the start; one map shared by the four steps | the same, with the learned w |

For the small thresholds that decide which points are sampled, `learned` is "top M of log p - log u - 10 w": a learned map is subtracted at every step.
There is no hand-made prior.

**How w learns.** SeqMRI passes the final loss only to the last step's draws; earlier draws are credited through the in-loop reconstructions. A map
trained that way would get almost no credit for steps 1-3. So w gets its own gradient: the derivative of the loss by the final mask, through the
standard straight-through surrogate of the step that decided each location. The U-Net's gradient is unchanged, and the forward pass is too.

| Runs | Sampler | Starting network | Fine-tuning seed (data order, shifts) |
|---|---|---|---|
| `L_shifted_s42`, `_s43`, `_s44` | LOUPE | `L_blue_s42`, `_s43`, `_s44` | 142, 143, 144 |
| `L_fixed_s42`, `_s43`, `_s44` | LOUPE | the same | the same |
| `F_shifted_r1`, `_r2` | SeqMRI | `F_blue_s42` (the only one) | 142, 143 |
| `F_fixed_r1`, `_r2` | SeqMRI | the same | the same |
| `F_learned_r1`, `_r2` | SeqMRI | the same | the same |

LOUPE has no `learned` version: its p is already one free value per location, so subtracting another learned map is the same model.

**Recipe, equal in all runs.** The baselines' recipe (`selection_arm_args {L,F}_blue_s<seed>`: FLAIR, R = 8 of the acquired k-space, 10 x 10 centre,
6 x 18 VarNet, Muon + LayerNorm, batch 16) with: all weights loaded from the baseline's last checkpoint, a fresh optimizer, 10 epochs; VarNet and
sensitivity net at lr 1e-4 (the baselines' final rate); samplers at the rate they had for epochs 1-90 (LOUPE's map 1e-3, SeqMRI's U-Net 1e-5); w at
1e-3 with slope 10, LOUPE's map rate; every rate x 0.1 for epochs 9-10. Training data: the 80 FLAIR volumes on this server (1,211 slices, 76 steps per
epoch). The baselines trained on 339 volumes, so gains are read against `shifted`, never against the baseline.

## Noise floor

From-scratch seed spread is about 0.05 dB (`reports/loupe_training__seed_spread_r8/`). Fine-tuning runs share their start, data order and schedule, so
their noise should be smaller; it is measured here as `F_shifted_r2 - F_shifted_r1` and as the spread of each contrast over its repeats. The choice of
shift does not matter at test (SD of the mean PSNR 0.0024 dB over 8 shifts, pilot).

## Readouts

- **PSNR / SSIM / NMSE** on the FLAIR dev half (20 volumes, 307 slices) in the trainer's apodized metric mask, last checkpoint, map at zero shift
  (`eval_multistep_adaptivity.py score --draw-seeds 0`). Contrasts are paired per slice, averaged over the repeats, with a 95% interval from
  resampling volumes (10,000 draws). Also per scanner group.
- **Where a gain comes from:** each version's masks decoded by the control's VarNet and the reverse (`cross`).
- **How far the masks moved:** share of samples that differ from the starting network's mask, and how often neighbouring points are both sampled.
- **Against the free alternative:** the controls with the pilot's best test-time draw (measured spacing map + swaps), which gave +0.068 dB on SeqMRI
  and +0.153 dB on LOUPE without training.
- **SeqMRI minus LOUPE** for each version, because the project wants that gap to grow.
- Report: training curves, reconstructions with error maps, per-step masks, the learned map.

## Expected outcomes

- LOUPE `fixed - shifted`: +0.03 to +0.10 dB. The VarNet sees one mask, and the gradient of p refers to the points actually sampled.
- SeqMRI `fixed - shifted`: 0 to +0.04 dB. Only the VarNet can use it.
- SeqMRI `learned - fixed`: +0.02 to +0.08 dB. The map can move single points, as the pilot's better draws did (+0.068 dB).
- Evidence against: our from-scratch deterministic rules lost 0.2 to 1.4 dB, mostly because their samples clumped. The fixed map starts from an
  even pattern, but nothing stops p or w from undoing it.

## Success criteria (dev half)

| # | Contrast | Success | Small | No effect | Harm |
|---|---|---|---|---|---|
| 1 | LOUPE `fixed - shifted`, mean of 3 networks | >= +0.05 dB, above 0 in all 3, 95% interval above 0 | interval above 0, below the bar | interval includes 0 | interval below 0 |
| 2 | SeqMRI `fixed - shifted`, mean of 2 repeats | >= +0.05 dB, above 0 in both, interval above 0 | same | same | same |
| 3 | SeqMRI `learned - fixed`, mean of 2 repeats | >= +0.05 dB, above 0 in both, interval above 0 | same | same | same |

The bar is the from-scratch seed spread, and less than the better test-time draw gives SeqMRI for free. A SeqMRI pass is provisional: it rests on one
starting network. Any pass is then scored on the other 20 validation volumes and must keep its sign before a merge is recommended.

**If criterion 1 is not met**, both LOUPE versions are rerun with the map at lr 1e-4 (6 runs, about 1 h), to tell "determinism does not help" from "the
mask moved too fast". Descriptive only.

**Checks that block the analysis:** each starting network reproduces its stored dev PSNR within 0.002 dB on this branch's code; `learned` starts with
`fixed`'s masks; sampled fraction 0.125 +/- 0.002 with no sample outside the acquired region; pooled SSIM >= 0.80 and within 0.01 of the control.

**What the outcomes mean.**
- 3 passes: a learned map is worth subtracting at each step. Next: train it at full length on all 339 volumes (CoreHPC), with a data-blind twin.
- 2 passes, 3 does not: determinism helps, learning the map does not. Next: full-length training with the fixed map.
- 1 passes, 2 and 3 do not: it helps LOUPE more, which narrows SeqMRI's lead.
- None passes: keep random shifts in training and use the better draw at test time.

## Compute

GPUs 0-1 (A6000). LOUPE about 20 min per run, SeqMRI about 75 min per run: 12 runs, about 9.6 GPU-hours, 5 h of wall clock. The first repeat of every
SeqMRI version and all LOUPE runs come first (about 3 h). Crashed runs are rerun in full. Checkpoints:
`~/data/seqmri_checkpoints/multistep_adaptivity__fixed_learned_map_r8/`.
