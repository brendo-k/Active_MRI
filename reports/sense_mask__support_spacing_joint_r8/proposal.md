# Proposal: sense_mask__support_spacing_joint_r8

Approved 2026-12-24 ("Sure run", to the proposal shown in chat). Frozen in this commit; the success criteria are not
edited after it.

- **Topic / branch:** `sense_mask__support_spacing_joint_r8`, branch `exp/sense_mask__support_spacing_joint_r8`, report
  `reports/sense_mask__support_spacing_joint_r8/`.
- **Question:** if LOUPE and the VarNet train on masks whose samples are spaced for each patient's coils and object
  support, does the reconstruction beat the same training with non-adaptive spacing?
- **Why it matters:** the owner's idea (after Levine & Hargreaves, IEEE TMI 2018, arXiv 1710.07837) is that the bounds
  of the object's support should shape the sampling mask, as a route to patient-specific acquisition. Every test so far
  gave such masks to networks trained on generic ones. Joint training is the untested part.

## Background (exploratory, training-free; not this experiment's evidence)

Folders under `/export/scratch/bkadota/`: `sense_mask__support_spacing_20261223`, `sense_mask__levine_hargreaves_20261223`,
`sense_mask__spacing_design_check_20261223`. On 254 val slices, LOUPE density and VarNet of `null_region_s42`:

| Spacing compared | All slices | Object under 25% of the field of view (49 slices) |
|---|---|---|
| this patient - another patient | +0.045 dB [+0.034, +0.057] | +0.142 dB [+0.101, +0.187] |
| this patient - protocol average | +0.014 dB [+0.006, +0.021] | +0.086 dB [+0.061, +0.109] |

Another patient's support actively hurts, so it overstates what adapting is worth. The protocol average is the
non-adaptive twin.

## Arms (seeds 42-44)

| Arm | Plain words: the spacing is built from | Runs |
|---|---|---|
| `own` | this patient's coils and support | 3 new |
| `average` | the average kernel over the protocol's training slices | 3 new |
| `other` | this patient's coils and another patient's support | 3 new |
| `null_region` | generic blue noise (the current baseline) | reused from `exp/sense_mask__loss_region_r8` (trained at `0270e32`) |

- **The only difference between the new arms** is the spacing kernel, w(dk) = sum over coil pairs of
  |FFT(S_c conj(S_c') support)|^2 (Levine & Hargreaves), cropped to +-20 px and normalised to w(0) = 1. LOUPE still
  learns the density.
- **Drawing the mask** (`sampler.selection=kernel_halftone`, new): at every training step the greedy halftone adds, one
  at a time, the free location with the lowest w * (mask - p), until the slice's exact budget. Training adds uniform
  jitter in [0, 0.1) to the field so that draws differ; evaluation uses one fixed jitter map. The straight-through gradient is the
  control's, with each location's threshold drawn given its outcome (U(0, p) if taken, U(p, 1) if not).
- **Support (oracle):** the metric mask of the fully sampled image, holes filled, dilated 4 px. This is a best case: if
  it fails, a real scout outline would too.
- **Coil maps for the kernels:** the sensitivity network of `null_region_s42`, which reads only the 10 x 10 centre.
  Kernels are computed once and are the same for every seed. The networks being trained keep their own `null` maps.
- **Another patient:** one random slice of another volume of the same protocol and split, fixed per slice.
- **Recipe (all arms):** as `null_region`: joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm,
  R = 8 over the acquired region, 10 x 10 preselected centre, flat-mask warm-up (0.25 decaying to 0 by epoch 12), 20% of
  local v1 train volumes, 40 epochs, L1 and PSNR inside the apodized metric mask, brain FLAIR + knee PD + knee PDFS.

## Readouts

- **Primary:** trainer-region PSNR (dB), slice mean over the 1,938 val slices, each network with its own arm's masks,
  paired by seed.
- **Mask swap:** every new network also scored with the other two arms' masks (its own density).
- **Small objects:** slices whose oracle support fills under 25% of the field of view.
- Also NMSE, SSIM, results by protocol and scanner stratum, training curves, reconstructions with error maps and masks.

## Success criteria (frozen before any run)

| Outcome | Rule |
|---|---|
| **Adapting helps** | `own` - `average` >= +0.10 dB on average and positive in 3/3 seeds, and each `own` network scores better with its own masks than with average ones |
| **Helps small objects only** | the same rule on the small-object slices, with a +0.15 dB bar |
| **It is really this patient** | `own` - `other` >= +0.10 dB on average and positive in 3/3 seeds |
| **Beats the baseline** | `own` - `null_region` >= +0.10 dB on average and positive in 3/3 seeds |
| **Stop this line at R = 8** | `own` - `average` below +0.05 dB on average, and the small-object row not met |
| **Inconclusive** | anything else |

- **Invalid run:** a run that does not finish 40 epochs after one full rerun, or pooled SSIM below 0.80, or more than
  0.01 below its same-seed `null_region`.
- **Noise floor:** pooled `null_region` is 33.09 / 33.14 / 32.98 dB (0.16 dB range), so 0.10 dB is about the smallest
  effect three seeds can show.
- `own` - `null_region` also contains the change of drawing method (greedy instead of a threshold map), which was worth
  +0.071 dB without retraining. It is a baseline check, not evidence for adapting.

## Expected outcomes

- `own` - `average`: 0 to +0.05 dB pooled, so probably below the bar; about +0.1 dB on small objects. In the
  training-free check the small-object slices were all near one end of the volume, not small patients.
- A pass would mean that training lets the network use patient-specific spacing that a generic-mask network cannot.

## Compute

9 new runs on GPUs 0 and 1 only, about 65 min each (control 32-34 min plus the per-step halftone), 5-6 h, then about
1 h of scoring. Crashed runs are rerun in full. Before launch: unit tests; the identity check (the first steps of
`null_region_s42` at the new run state are bit-identical to `0270e32`, else the control is retrained); every mask holds
its exact budget; a smoke run; the GPUs' processes and owners.
