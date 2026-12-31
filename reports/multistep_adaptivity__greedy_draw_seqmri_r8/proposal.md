# Does SeqMRI improve when it trains with the one-at-a-time mask draw? (proposal, 2026-12-28)

| | |
|---|---|
| Status | **Frozen 2026-12-28** as the first commit on `exp/multistep_adaptivity__greedy_draw_seqmri_r8`. The user approved it in chat ("Yeah, sure"). The success criteria do not change after this commit; any change is stated in the report with its reason. |
| `main` | `e439761`, clean and in sync with `origin/main` |
| Type | Fine-tuning on the lab server, GPUs 0 and 1: 5 new runs. The 5 control runs belong to another experiment and are reused |

- **Topic / branch / report:** `multistep_adaptivity__greedy_draw_seqmri_r8` · `exp/multistep_adaptivity__greedy_draw_seqmri_r8` ·
  `reports/multistep_adaptivity__greedy_draw_seqmri_r8/`
- **It follows from** `reports/sense_mask__sharp_greedy_draw_r8/` and `reports/loupe_training__spacing_width_r8/`, which tested the draw in LOUPE only.

## Question

A sampler learns how densely to sample each part of k-space; a mask still has to be drawn from that density. Since 2026-12-28 one-shot LOUPE draws its
masks one sample at a time, and each sample pushes later ones away over about a pixel (a Gaussian of sigma 0.87 px). Trained with it, LOUPE gained
+0.146 dB over the blue-noise draw (3 seeds, brain and knee). SeqMRI picks its samples in 4 steps and still uses blue noise, because the code rejects the
new draw for more than one step.

**Does SeqMRI gain when it trains with the new draw, and does it keep its lead over LOUPE?** Every adaptive result in this project is SeqMRI against LOUPE,
so both need the same, best draw.

## Change

One setting: `sampler.selection=kernel_halftone` with a 0.87 px Gaussian, in place of `blue_noise`.

- **One step** (LOUPE, unchanged): the mask is filled one sample at a time, always at the free location where w ∗ (mask − p) is lowest. p is the density and w
  the Gaussian.
- **Four steps** (SeqMRI, new code): each step starts from what the earlier steps took minus what they asked for, w ∗ (samples so far − densities so far), so
  new samples keep away from earlier ones too. The preselected 10 x 10 centre pushes nothing, as in LOUPE. This is the rule of an earlier evaluation-only
  pilot (`/export/scratch/bkadota/seqmri_draw_noise_20261227`), which lost nearly the whole gain without the carry-over (+0.006 instead of +0.054 dB).
- **Randomness:** in training, fresh noise of up to 0.1 w(0) in the field per slice and step; at test, one fixed noise map. The straight-through gradient is
  unchanged.

## Runs

All runs fine-tune a finished blue-noise baseline (FLAIR, 339 volumes, 100 epochs) for 10 epochs.

| New run | Sampler | Starting network | Fine-tuning seed | Control (blue noise, same start and seed) |
|---|---|---|---|---|
| `F_greedy_r1` | SeqMRI, 4 steps | `F_blue_s42` | 142 | `F_shifted_r1` |
| `F_greedy_r2` | SeqMRI, 4 steps | `F_blue_s42` (the only one) | 143 | `F_shifted_r2` |
| `L_greedy_s42` | LOUPE, 1 step | `L_blue_s42` | 142 | `L_shifted_s42` |
| `L_greedy_s43` | LOUPE, 1 step | `L_blue_s43` | 143 | `L_shifted_s43` |
| `L_greedy_s44` | LOUPE, 1 step | `L_blue_s44` | 144 | `L_shifted_s44` |

- **Controls:** trained today by `multistep_adaptivity__fixed_learned_map_r8` at its run state `0f00637`, read from
  `/export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8`. Not retrained here.
- **Recipe, equal in all ten runs** (that experiment's `finetune_arm_args`): FLAIR, R = 8 of the acquired k-space, 10 x 10 centre, 6 x 18 VarNet, Muon +
  LayerNorm, batch 16; all weights from the baseline's last checkpoint, a fresh optimizer, 10 epochs on the 80 local FLAIR volumes (1,211 slices); VarNet and
  sensitivity net at lr 1e-4, LOUPE's map at 1e-3, SeqMRI's U-Net at 1e-5, every rate x 0.1 for epochs 9-10. The data order depends on the seed only.
- **Reference without training:** the five control networks drawn with the new draw only at test time. It shows how much of a gain is free.

## Readouts

- PSNR, SSIM and NMSE on the FLAIR dev half (20 volumes, 307 slices) in the trainer's apodized metric mask, last checkpoint, each sampler's fixed test draw
  (`eval_multistep_adaptivity.py score --draw-seeds 0`). Contrasts are paired per slice and averaged over the repeats, with a 95% interval from resampling
  volumes (10,000 draws). Also per scanner group.
- Share of samples that touch another one, and how far the masks moved from the starting network's.
- Training curves, reconstructions with error maps, masks of each SeqMRI step.

## Success criteria (dev half)

**1. Primary: SeqMRI, new draw minus blue noise (`F_greedy` − `F_shifted`).**

| Outcome | Rule |
|---|---|
| **Success** | at least +0.05 dB in each of the two repeats, and the 95% interval of their mean above 0 |
| Small | interval above 0, but a repeat below +0.05 dB |
| No effect | interval includes 0 |
| Harm | interval below 0 |

A success is then checked on the other 20 validation volumes, for both arms, and must keep its sign before a merge is recommended.

Secondary, reported beside it and without influence on it:

- **2. Does training with the draw add to using it only at test time?** `F_greedy` minus the control networks with the new draw at test: it adds if positive in
  both repeats with the interval above 0.
- **3. LOUPE:** `L_greedy` − `L_shifted`, by the rule of 1 over the three networks.
- **4. SeqMRI's lead over LOUPE** with each draw (`F_greedy_r1` − `L_greedy_s42` against `F_shifted_r1` − `L_shifted_s42`).

The bar is the from-scratch seed spread of about 0.05 dB (`reports/loupe_training__seed_spread_r8/`). A SeqMRI success is provisional: both repeats start from
one network.

## Expected outcomes

- **1:** +0.06 to +0.12 dB. The draw alone gave the finished `F_blue_s42` +0.054 dB [+0.043, +0.064] on these slices, so a gain near the bar needs no training at all.
- **2:** +0.01 to +0.06 dB, mostly from the VarNet getting used to the masks: at lr 1e-5 SeqMRI's U-Net hardly moves in 10 epochs.
- **3:** +0.12 to +0.20 dB; the draw alone gave `L_blue_s42` +0.108 dB.
- **4:** the lead shrinks, because LOUPE gains more. With the draw at test only it fell from about +0.14 to +0.08 dB.

| Result | Meaning |
|---|---|
| 1 succeeds, 2 adds | SeqMRI should train with the new draw. Next proposal: train SeqMRI and LOUPE with it from scratch on all 339 volumes (CoreHPC). The SeqMRI-line baseline changes only after that |
| 1 succeeds, 2 does not add | The draw helps, but fine-tuning adds nothing to it. The same next proposal, with less to expect; the draw can already be used at test for free |
| 1 is small or shows no effect | SeqMRI keeps blue noise in training |
| The lead in 4 falls to about 0 | On these data SeqMRI's advantage does not survive a better draw for both |

## Checks that block the analysis

- **Same draw as before:** for one step, the masks from the new setting equal those from the kernel file bit for bit.
- **Nothing else changed:** `F_blue_s42` and `L_blue_s42` with blue noise reproduce their stored dev PSNR (33.653 and 33.516 dB) within 0.002 dB on this branch.
- **Same four-step rule as the pilot:** with the new draw at test, `F_blue_s42` gives the pilot's 33.706 dB and `L_blue_s42` its 33.624 dB, within 0.005 dB.
- **Every scored run:** 10 epochs, pooled SSIM at least 0.80 and within 0.01 of its control, sampled fraction 0.125 ± 0.002, no sample outside the acquired region.

## Not tested

Full-length training, scans other than FLAIR, other accelerations, and other kernel widths. Fine-tuning gains are read against fine-tuned controls only, never
against the baselines, which saw 339 volumes.

## Compute

GPUs 0 and 1 (A6000), after the other experiment's queue. LOUPE about 25 min and SeqMRI about 85 min per run (the controls' times plus about 15% for the draw,
which runs on the CPU): about 4 GPU-hours, 2.5 h of wall clock. A crashed run is rerun in full. Checkpoints, scores and logs:
`/export/scratch/bkadota/multistep_adaptivity__greedy_draw_seqmri_r8/`; runs log to wandb.
