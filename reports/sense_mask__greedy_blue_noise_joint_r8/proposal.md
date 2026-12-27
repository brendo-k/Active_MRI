# Proposal: sense_mask__greedy_blue_noise_joint_r8

Approved 2026-12-26 ("Run the three follow up tests", after the parked parent experiment's report proposed them as next
step 1). Frozen in this commit; the success criteria are not edited after it.

- **Topic / branch:** `sense_mask__greedy_blue_noise_joint_r8`, branch `exp/sense_mask__greedy_blue_noise_joint_r8`, report
  `reports/sense_mask__greedy_blue_noise_joint_r8/`.
- **Question:** the parent experiment (`reports/sense_mask__support_spacing_joint_r8/`) found that a non-adaptive arm,
  `average`, beats the blue-noise baseline by +0.151 dB. That arm changed two things at once: how the mask is drawn (a greedy
  draw instead of a threshold map) and which spacing it follows (the protocol's coil-and-outline kernel instead of generic
  blue noise). Which of the two earned the gain?
- **Why it matters:** if the drawing method is enough, there is a better static baseline for every arm of the project that
  needs no coil maps and no outlines. This is about the baseline, not about adapting to the patient.

## Arms (seeds 42-44)

| Arm | How the mask is drawn | Spacing kernel | Runs |
|---|---|---|---|
| `null_region` | threshold-map blue noise | none | reused, trained at `0270e32` |
| `greedy_blue` | greedy draw at every step | generic: one Gaussian, sigma 1.5 px, the same for every slice | **3 new** |
| `average` | greedy draw at every step | the protocol's mean coil-and-outline kernel | reused, trained at `fde90f2` |

- `greedy_blue` - `null_region` is the drawing method. `average` - `greedy_blue` is the kernel.
- **The kernel** is the Gaussian the repo's threshold map is built from (`CLUSTER_SIGMA` in `activemri/utils/blue_noise.py`), and
  the one the parent scored as "greedy draw, generic blue-noise kernel" without retraining.
- **Code:** the parent's `sampler.selection=kernel_halftone`, ported unchanged from its branch. `greedy_blue` differs from
  `average` only in the kernel file.
- **Recipe (all arms):** joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm, R = 8 over the acquired region,
  10 x 10 preselected centre, flat-mask warm-up (0.25 decaying to 0 by epoch 12), 20% of local v1 train volumes, 40 epochs,
  L1 and PSNR inside the apodized metric mask, brain FLAIR + knee PD + knee PDFS.

## Readouts

- **Primary:** trainer-region PSNR (dB), slice mean over the 1,938 val slices, each network with its own evaluation masks,
  paired by seed.
- Also SSIM, NMSE, results by protocol and scanner, each `greedy_blue` network with the `average` kernel's masks and the
  reverse, the share of samples that touch a neighbour, training curves, reconstructions with error maps and masks.

## Success criteria (frozen before any run)

The two reused arms are already known, so `average` - `null_region` = +0.151 dB is fixed and **only one number is free**:
D = the seed-mean of `greedy_blue` - `null_region`. The kernel's share is then 0.151 - D.

| Outcome | Rule |
|---|---|
| **The drawing method earns it** | D >= +0.10 dB, and `greedy_blue` - `null_region` positive in 3/3 seeds |
| **The kernel earns it** | D <= +0.05 dB, and `average` - `greedy_blue` positive in 3/3 seeds |
| **Shared** | D between +0.05 and +0.10 dB, and both differences positive in 3/3 seeds |
| **Inconclusive** | anything else |

- **Invalid run:** does not finish 40 epochs after one full rerun, or pooled SSIM below 0.80, or more than 0.01 below its
  same-seed `null_region`.
- **Noise floor:** paired differences between arms varied by 0.02-0.04 dB (standard deviation over seeds) in the parent, so three
  seeds resolve roughly 0.05-0.10 dB. A result within 0.03 dB of a boundary will be called close to it in the report.
- **What each outcome leads to (a recommendation, not a decision):** drawing method: propose the greedy draw with the generic
  kernel as the LOUPE baseline. Kernel: keep the protocol kernel as an option worth its set-up cost. Shared or inconclusive: keep
  `null_region` as the baseline.

## Expected outcome

D between +0.05 and +0.12 dB. Without retraining the greedy generic draw gave the baseline networks +0.048 dB
(+0.067 / +0.020 / +0.057). Training with it lets LOUPE learn a density with gaps between samples, which the parent's arms did
(25% of samples touch a neighbour, against 50% in the baseline), so more than +0.048 dB is likely. The generic kernel is narrower
than the coil-and-outline kernels, so some of the gain may stay with those.

## Compute

3 new runs on GPUs 0 and 1 only, about 40 min each, about 1.5 h in all, then about 1 h of scoring. Crashed runs are rerun
in full. Before launch: the parent's unit tests; the training code is file-for-file the parent's run state `fde90f2`; a short `average_s42`
run is bit-identical to the one stored by the parent's identity check, so the reused arms still belong to this code and
environment; every slice has a kernel; the GPUs' processes and owners.
