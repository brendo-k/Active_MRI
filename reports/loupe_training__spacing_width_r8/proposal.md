# Proposal: loupe_training__spacing_width_r8

Approved by the owner on 2026-12-26: the six runs and their success and failure rules were shown on a decision page, and the owner
moved them from the lab server (Yippee) to CoreHPC ("Run the 6 spacing on corehpc"). Frozen in this commit; the success criteria are
not edited after it.

- **Topic / branch:** `loupe_training__spacing_width_r8`, branch `exp/loupe_training__spacing_width_r8`, report
  `reports/loupe_training__spacing_width_r8/`.
- **Question:** LOUPE's mask can be drawn one sample at a time, each sample pushing later ones away over a distance set by a spacing
  kernel. With a plain Gaussian kernel, so without coil maps or outlines: does a narrow one (sigma 1.0 px) beat today's blue-noise
  draw, does the gain come from the narrow width, and does it repeat on a second machine?
- **Why it matters:** if it does, there is a better fixed mask, and every adaptive mask has to beat it. The SeqMRI-line runs train on
  CoreHPC, so a new baseline has to hold there too. This is about the baseline, not about adapting to the patient.

## Already known (Yippee, same recipe, seeds 42 / 43 / 44)

| Runs | How the mask is drawn | Spacing kernel | PSNR gain over the baseline |
|---|---|---|---|
| `null_region` | threshold-map blue noise, today's baseline | none | 0 |
| `greedy_blue` | one sample at a time | Gaussian, sigma 1.5 px | +0.076 dB (+0.069 / +0.090 / +0.070) |
| `average` | one sample at a time | the protocol's mean coil-and-outline kernel | +0.151 dB (+0.136 / +0.129 / +0.187) |
| `greedy_sharp` | one sample at a time | Gaussian, sigma 0.87 px | **not known**: training since 21:42 on 2026-12-26 in `sense_mask__sharp_greedy_draw_r8`, no score read here |

**Overlap, stated openly.** The 1.5 px runs repeat `greedy_blue`, and 1.0 px is close to `greedy_sharp`: without retraining, the two
narrow kernels changed the `average` networks by -0.006 and -0.002 dB. What the six runs add is a comparison of two widths trained on
one machine, and a repeat of the gain on another card, torch and Python.

## Arms (6 new runs, CoreHPC)

| Arm, seeds 42-44 | How the mask is drawn | Spacing kernel |
|---|---|---|
| `width_1.0px` | one sample at a time | Gaussian, sigma 1.0 px, the same for every slice |
| `width_1.5px` | one sample at a time | Gaussian, sigma 1.5 px, the same for every slice |

- **The single difference** between the two arms is the kernel file. `width_1.5px` differs from `greedy_blue` only in the machine.
- **Code:** `sampler.selection=kernel_halftone`; `activemri/`, `configs/` and `train.py` are file-for-file run state `f843f3c`, which
  trained `greedy_blue`.
- **Recipe:** the baseline's own settings file, with the data folders of CoreHPC: joint LOUPE-2D + E2E VarNet (6 cascades x 18
  channels), Muon + LayerNorm, R = 8 over the acquired region, 10 x 10 preselected centre, flat-mask warm-up (0.25 decaying to 0 by
  epoch 12), 20% of local v1 train volumes (772 slices), 40 epochs, L1 and PSNR inside the apodized metric mask, brain FLAIR +
  knee PD + knee PDFS.
- **Data:** the same 32 training and 80 validation volumes. Every file has the same size on both machines (checked 2026-12-26).

## The machine is a second difference, so it gets its own check

- Yippee has the RTX A6000, torch 2.6.0 and Python 3.13; CoreHPC the RTX PRO 6000, torch 2.12.0 and Python 3.14. The blue-noise
  baseline exists only on Yippee.
- `width_1.5px` - `greedy_blue` has the same code, kernel, data and seeds on both sides, so it measures the machine.
- For scale: a same-seed repeat on one machine differed by 0.027 dB at this data size (`reports/loupe_training__seed_spread_r8/`), and
  one network scored on both machines by at most 0.002 dB (`reports/multistep_adaptivity__extent_routed_loupe/`).

## Readouts

- **Primary:** trainer-region PSNR (dB), slice mean over the 1,938 val slices, each network with its own evaluation masks, paired by
  seed.
- Also SSIM, NMSE, results by protocol and scanner, the share of samples that touch another, whether the masks follow the learned
  density, each network with the other width, training curves, reconstructions with error maps and masks.
- **Scoring** runs on CoreHPC right after each training, with the metric code that scored the reused arms. As a check,
  `greedy_blue_s42` is scored there as well and has to match its Yippee score within 0.005 dB; if it does not, all six are rescored
  on Yippee.

## Success criteria (frozen before any run)

G = seed mean of `width_1.0px` - `null_region`. W = seed mean of `width_1.0px` - `width_1.5px`. M = seed mean of `width_1.5px` -
`greedy_blue`.

| Outcome | Rule | Recommendation that follows |
|---|---|---|
| **Success** | G >= +0.10 dB, positive in 3/3 seeds, and `width_1.0px` at most 0.05 dB below `average` | the draw with a narrow plain kernel becomes the LOUPE baseline |
| **Failure** | G < +0.05 dB | keep `null_region` as the baseline |
| **Inconclusive** | anything else | keep `null_region` as the baseline |

- **The narrow width gets the credit** if W >= +0.05 dB and positive in 3/3 seeds. Both arms ran on one machine, so this does not
  depend on M.
- **Machine check:** M within +-0.05 dB. Otherwise a success or failure read across the two machines does not count, the outcome is
  inconclusive, and the next step is to train the blue-noise baseline on CoreHPC (3 runs, for the owner to approve). This rule was added
  when the runs moved to CoreHPC, before any run; the others are the approved ones.
- **Invalid run:** does not finish 40 epochs after one full rerun, or pooled SSIM below 0.80, or more than 0.01 below its same-seed
  `null_region`.
- **Noise floor:** paired differences between arms varied by 0.01-0.04 dB (standard deviation over seeds) in the earlier experiments.
  A result within 0.03 dB of a bar will be called close to it.

## Expected outcome

- **G between +0.10 and +0.17 dB**, and `width_1.5px` - `null_region` between +0.05 and +0.10 dB, as on Yippee.
- **W between +0.03 and +0.09 dB**, so the 0.05 dB bar for the width may be missed by noise alone.
- **M within +-0.03 dB.**
- **Masks:** about 25-30% of samples touch another at 1.0 px and about 48% at 1.5 px. About 7% of samples fall where the learned
  density is under 0.05 at 1.0 px, against about 42% at 1.5 px.
- **If G passes and W does not,** the new draw helps whatever the width. **If G fails here while `greedy_sharp` passes on Yippee,** the
  gain does not carry over to CoreHPC, and the baseline should not change before it has been trained there.

## Limits known in advance

- The width of 1.0 px was picked on networks trained with another kernel, on val slices that are part of the ones scored here, so a
  pass still needs checking on other scans.
- 20% of the local training volumes, one acceleration, LOUPE only. SeqMRI needs its own test.
- Two narrow widths, 0.87 px on Yippee and 1.0 px here, are not compared head to head. If both pass, that is a gain for a narrow
  kernel, not a ranking of the two.

## Compute

6 runs, one RTX PRO 6000 each, 16 CPU cores (the draw runs on the CPU), `gpu` partition. About 40 min each on Yippee's cards, plus
about 10 min of scoring. All 14 of these cards are busy tonight; Slurm's estimate for the first start is about 08:30 on 2026-12-27.
Crashed runs are rerun in full. wandb is offline on CoreHPC and synced from Yippee. Before launch, on a CoreHPC CPU node: a clean
checkout of the run-state commit; the unit tests with CoreHPC's Python and torch; the 1.5 px kernel equal to `greedy_blue`'s; a kernel
for every slice; both arms' resolved settings equal to `greedy_blue`'s except for kernel, folders and names.
