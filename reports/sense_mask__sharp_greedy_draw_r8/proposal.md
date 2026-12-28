# Proposal: sense_mask__sharp_greedy_draw_r8

Shown to the owner in chat on 2026-12-26 and approved the same day ("then run on gpu 0 and 1"). Frozen in this commit; the success
criteria are not edited after it.

- **Topic / branch:** `sense_mask__sharp_greedy_draw_r8`, branch `exp/sense_mask__sharp_greedy_draw_r8`, report
  `reports/sense_mask__sharp_greedy_draw_r8/`.
- **Question:** does the greedy way of drawing masks reach the full +0.15 dB over the blue-noise baseline with a sharp generic spacing
  kernel, so that no coil maps or outlines are needed?
- **Why it matters:** if it does, there is a better fixed mask, and every adaptive mask has to beat it. This is about the baseline. It
  does not test whether the object's outline helps.

## Arms (seeds 42-44)

| Arm | In plain words | Seed-mean gain over the baseline | Runs |
|---|---|---|---|
| `null_region` | the baseline: threshold-map blue noise | 0 | reused, trained at `0270e32` |
| `greedy_blue` | greedy draw, wide generic kernel (Gaussian, sigma 1.5 px) | +0.076 dB | reused, trained at `f843f3c` |
| `average` | greedy draw, the protocol's mean coil-and-outline kernel | +0.151 dB | reused, trained at `fde90f2` |
| `greedy_sharp` | greedy draw, sharp generic kernel (Gaussian, sigma 0.87 px) | to be measured | **3 new** |

- **The single difference:** `greedy_sharp` differs from `greedy_blue` and `average` only in the kernel file.
- **Why 0.87 px:** its weight one pixel away (0.52) is the mean of the protocol kernels' (0.42-0.60). It was fixed in
  `reports/sense_mask__greedy_blue_noise_joint_r8/analysis/kernel_shape.py` before any score was read, and is not tuned here.
- **Code:** `sampler.selection=kernel_halftone`, ported unchanged from run state `f843f3c`.
- **Recipe (all arms):** joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm, R = 8 over the acquired region,
  10 x 10 preselected centre, flat-mask warm-up (0.25 decaying to 0 by epoch 12), 20% of local v1 train volumes, 40 epochs,
  L1 and PSNR inside the apodized metric mask, brain FLAIR + knee PD + knee PDFS.

## Readouts

- **Primary:** trainer-region PSNR (dB), slice mean over the 1,938 val slices, each network with its own evaluation masks, paired by
  seed.
- Also SSIM, results by protocol and scanner, whether the masks follow the learned density, the share of samples that touch a
  neighbour, each network with the other kernels, training curves, reconstructions with error maps and masks.

## Success criteria (frozen before any run)

The three reused arms are already known, so **only one number is free**: E = the seed-mean of `greedy_sharp` - `null_region`. Because
`average` - `null_region` is fixed at +0.151 dB, E >= +0.10 also means that `greedy_sharp` is within about 0.05 dB of `average`.

| Outcome | Rule | Recommendation that follows |
|---|---|---|
| **Sharpness is enough** | E >= +0.10 dB, and `greedy_sharp` - `null_region` positive in 3/3 seeds | make it the LOUPE baseline and merge the drawing code |
| **The coil-and-outline shape matters in training** | E < +0.10 dB, and `average` - `greedy_sharp` positive in 3/3 seeds | keep `null_region` as the baseline |
| **Inconclusive** | anything else | keep `null_region` as the baseline |

- **Invalid run:** does not finish 40 epochs after one full rerun, or pooled SSIM below 0.80, or more than 0.01 below its same-seed
  `null_region`.
- **Noise floor:** paired differences between arms varied by 0.01-0.04 dB (standard deviation over seeds) in the two parent
  experiments. A result within 0.03 dB of the +0.10 dB bar will be called close to it.

## Expected outcome

- **E between +0.10 and +0.17 dB.** Without retraining, this kernel changed the `average` networks by -0.002 dB
  (+0.015 / -0.007 / -0.012).
- **Masks that follow the learned density:** about 7% of samples where p < 0.05, as in `null_region` and `average`. A share near the
  42% of `greedy_blue` would mean that the sharpness explanation is wrong, even if the score passes.

## Limits known in advance

- The idea came from the same val slices that score it, so a pass still needs checking on other scans.
- A greedy-draw run takes about 20% longer than the baseline (39 against 32-33 min).
- LOUPE only. SeqMRI would need its own test.

## Compute

3 new runs on GPUs 0 and 1 only, about 40 min each, about 1.5 h in all, then about 1 h of scoring. Crashed runs are rerun in full. Before
launch: the unit tests; the training code is file-for-file run state `f843f3c`; a short `average_s42` run is bit-identical to the stored
one, so the reused arms still belong to this code and environment; every slice has a kernel; the GPUs' processes and owners.
