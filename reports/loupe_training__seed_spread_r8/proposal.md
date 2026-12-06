# Proposal: where does the seed spread of joint LOUPE + VarNet come from? (R=8)

**Status: approved 2026-12-03** with every recommended option: plain LOUPE in the joint arm, the full 3×3 frozen-mask
grid, and the 20% / 40-epoch replicate. Line `loupe_training`. Branch `exp/loupe_training__seed_spread_r8`, report
`reports/loupe_training__seed_spread_r8/`, CoreHPC folder `~/scratch/loupe_training__seed_spread_r8`.

This is week 1 of the 2026-12-03 plan, and the seed pilot in `docs/idea.md` ("Seeds"). Week 2 (sampler parameterization and
optimizer fixes) gets its own proposal after Gate 1, because which arms it needs depends on this result.

## Question

Rerunning joint LOUPE + VarNet training with a new seed changes PSNR. How much of that change is the mask (a different mask
that is better or worse), how much is the VarNet's own training noise, and how much is run-to-run nondeterminism? Do masks
from different seeds sample the same k-space locations?

Every mask comparison in this repo is judged against this spread (AGENTS.md), and widening the gap between effect and
spread is the stated main goal. The answer picks the story:

- **The masks differ in quality.** Joint training is unstable, and week 2 fixes the optimizer.
- **The masks differ in location but score the same.** The optimum is flat (non-identifiable), and a canonical mask is the
  right object.
- **The VarNet carries the spread.** Learned-mask comparisons need seed controls (a protocol result).

## What earlier runs already show

- **The spread at this operating point is small.** Pooled PSNR on full local v1 val after 100 epochs:
  - 12 cascades, lr 1e-3 control: 33.820 / 33.799 / 33.824 dB for seeds 42 / 43 / 44, a range of 0.025 dB
    (`reports/loupe_mask_commitment_r8/report.md`);
  - 12 cascades, `mixdecay`: 33.885 / 33.896 / 33.854 dB, a range of 0.042 dB (same report);
  - 6 cascades, lr 1e-3 control: 33.81 to 33.88 dB over 2 seeds (`reports/varnet_loupe_lr_schedule_r8/report.md`).
- **The 0.3–0.5 dB in AGENTS.md matches small-data runs, not this operating point.** A frozen mask with 3 VarNet seeds on
  brain-only quarter data spread 0.44 dB (`reports/brain_static_vs_loupe/`). At 20% data and 400 epochs, seed 43 sat 0.1 to
  1.3 dB below seeds 42 and 44 in the cosine, warmup-stable-decay and lr 5e-4 arms, though not in the step arms
  (`reports/varnet_loupe_lr_schedule_r8/report.md`).
- **Nondeterminism is the same order as the full-data spread.** Two runs with the same config and seed differed by
  0.03 dB (brain_static_vs_loupe follow-up, brain quarter data). Training is not bit-deterministic.
- **Masks from different seeds share their shape and differ in pixel detail.** The probability map p correlates 0.50 to
  0.60 between seeds of one arm, and 0.80 to 0.89 between arms of one seed. After smoothing, any two full-data masks
  correlate 0.89 to 0.999 (`reports/varnet_loupe_lr_schedule_r8/report.md`, Results 6). The pixel detail follows the start
  mask's seed.
- **On brain quarter data the VarNet dominated.** Cross-swaps put the mask effect at 0.11 dB or less and the VarNet effect
  at 0.15 to 0.49 dB (brain_static_vs_loupe swap test).

## Fixed recipe (every run)

- Data: full local v1 FLAIR + knee, 160 training volumes, read from the CoreHPC copy `~/scratch/data/fastmri/{anatomy}/data`
  (as in `loupe_mask_commitment_r8` round 1).
- R=8 with `sampler.budget_over=acquired`, 320×320, 10×10 pre-selected centre.
- E2E VarNet, 6 cascades × 18 channels, Muon + LayerNorm (both defaults on `main`). Batch 16, 100 epochs, recon lr 1e-3 with
  a ×0.1 step at epoch 90, validation every 5 epochs.
- LOUPE, where the mask is learned: `loupe_2d`, uniform-noise start (`loupe_vd_init_power=0`), slope 10, mask lr 1e-3,
  straight-through, one shared mask, no flat-mask batches.
- Seeds 42, 43, 44. `training.seed` sets the VarNet's initial weights, the batch order, the training mask draws and, in the
  joint arm, the mask's starting noise.
- One card type for every run and every score: CoreHPC RTX PRO 6000. A job that lands on any other card exits before it
  trains.

## Arms

| Run names | In plain words | What changes | What it isolates |
|---|---|---|---|
| `J_s42`, `J_s43`, `J_s44` | joint LOUPE + VarNet | nothing: mask and VarNet train together | the total spread |
| `C_s42`, `C_s43`, `C_s44` | fixed CAIPI + VarNet | `caipi_2d` 2×4 lattice (R=8), cut to each slice's acquired region; only the VarNet trains | VarNet training noise on a hand-designed mask |
| `C_s42_rep` | CAIPI, repeated | identical to `C_s42` | run-to-run nondeterminism |
| `F_m<m>_v<v>`, m and v in {42, 43, 44} (9 runs) | frozen learned mask, fresh VarNet | `J_s<m>`'s final mask, frozen; a new VarNet with seed v | mask quality (m), VarNet seed (v), and their interaction |

The F grid contains the plan's two arms. Column v=42 is "each seed's mask, one common VarNet seed", and row m=42 is "one mask,
three VarNet seeds". The full 3×3 crossing costs 4 more runs than those two arms. It gives each mask three VarNets, so a
mask's quality is an average over VarNet seeds, and the interaction can be measured.

**Freezing keeps the probability map, not one binary draw.** Each F run copies `J_s<m>`'s logits into every condition slot
and freezes them (`sampler.fixed_mask_checkpoints` with keys brain, knee-PD and knee-PDFS, and
`sampler.anatomy_conditioning=true`). The VarNet trains on fresh draws from that fixed p, and is scored on the same two draws
as J. So an F run differs from its J run in one way only: the mask no longer learns. `docs/idea.md` freezes one draw for
deployment. That would add a second change: the VarNet specializes to one pattern, and the draw's spacing quality enters
(spacing alone was worth 0.17 to 0.39 dB in the spacing test). It belongs in the final comparison, not in this
decomposition.

**Swap scoring (no training).** Each J and F VarNet is also scored on the two learned masks it did not train on. For a mask
pair (a, b), the VarNets trained on the third mask c favour neither of them. Their score on a minus their score on b
compares the two masks on the same network, free of VarNet-seed noise. This is the method of `brain_static_vs_loupe_swap.py`
on `exp/brain_own_learned_mask__brain_static_vs_loupe`.

## Scoring and readouts

- **Score.** `last_model.pt` at epoch 100, on full local v1 val (80 volumes, 1,938 slices), inside the trainer's apodized
  metric mask, data range = slice max, with the same 2 seeded mask draws (1234, 4321) for every run (`score` in
  `scripts/eval/varnet_train_speed_eval.py`). PSNR (dB), SSIM and NMSE, pooled and per condition (brain, knee-PD,
  knee-PDFS). The gate reads pooled PSNR.
- **Mask agreement.** Over the three J masks (three seed pairs), on p = sigmoid(slope × logit) before the per-slice budget
  rescale, inside the acquired extent and outside the pre-selected centre:
  - Pearson correlation of p, unsmoothed;
  - the same correlation in the smooth band (normalized 4 px Gaussian blur) and in the pixel band (the rest), as in
    `reports/ADAPTIVITY_MECHANISMS_R8.md`;
  - Dice of the top-k binarized masks (k = each map's own expected sample count). It is compared with chance (the sampling
    density) and with two independent draws from the same p (what draw noise alone gives);
  - the radial profile: mean p in 4 px rings of k-space radius, and the expected sample count inside radius 48 px;
  - the right-band count (`scripts/plots/loupe_mask_commitment_r8_masks.py`).
- **PSNR decomposition**, each with a bootstrap 95% CI over val volumes:
  - total spread: range and SD over the J runs;
  - VarNet training noise on a fixed mask: over the C runs, and over v within each F row;
  - nondeterminism: the absolute difference `C_s42_rep` − `C_s42`;
  - the F grid as a two-way layout (3 masks × 3 VarNet seeds, one run per cell): mask, VarNet-seed and residual mean squares,
    and variance components;
  - co-adaptation: `J_s<m>` minus the mean of F row m (the joint VarNet on its own mask, against fresh VarNets on the frozen
    mask);
  - swap: the neutral-network mask differences above.

## Expected outcomes

- J pooled PSNR about 33.8 to 33.9 dB (the 6-cascade control scored 33.81 to 33.88). SSIM about 0.86 pooled and 0.78 on
  knee-PDFS (the known open issue). CAIPI scores below LOUPE; only its spread matters here.
- Most likely at full data: the J range is 0.03 to 0.10 dB, and the mask factor is not significant. The masks correlate 0.5
  to 0.6 in the pixel band and at least 0.9 in the smooth band. That reads as B and C below: non-identifiable masks and a
  VarNet-dominated spread.
- If the masks do differ in quality by 0.05 dB or more, joint training is unstable and week 2's fixes are the next step.

## Gate 1 (frozen)

"Row mean" is an F row's pooled PSNR averaged over its three VarNet seeds: the quality of mask m when a VarNet is trained on
it.

1. **A, mask quality differs.** All three must hold:
   - the best row mean minus the worst row mean is at least 0.05 dB;
   - the best row beats the worst under every VarNet seed (3 of 3);
   - the mask factor is significant in the two-way layout (F statistic at least 6.94, p < 0.05 with 2 and 4 degrees of
     freedom).
2. **B, flat optimum.** A is not met. The J masks disagree in pixel detail (mean pixel-band correlation over the three pairs
   below 0.8) and agree in density (mean smooth-band correlation at least 0.9).
3. **C, the VarNet carries the spread.** A is not met, and the VarNet-seed and residual components together make up at
   least two thirds of the F grid's variance.

B and C can hold together. Then the story is non-identifiable masks plus a VarNet-dominated spread.

- **Too small to decompose.** If the J range is below 0.05 dB, the full-data result is reported descriptively, and the gate
  is read on the 20% / 40-epoch replicate, if it is run. Without the replicate, the gate reads "no seed spread to explain
  at full local v1": the protocol story loses its force at this data size, and B can still be read from mask agreement.
- **Inconclusive.** A's 0.05 dB gap is met but its sign or significance condition is not, or the variance-component CIs
  cover both A and B/C.
- **Validity guards (debug before reading the gate).**
  - Pooled SSIM is at least 0.80 in every run.
  - Each F run's frozen p is bit-identical to its J run's p at epoch 100.
  - The same mask gives the same two draws whichever network is scored on it.
  - The CAIPI runs sample 1/8 (±1%) of each slice's acquired region.
  - Every run recorded the shipped commit, with a clean tree.

## The same design at 20% data and 40 epochs

This is the varnet_train_speed setup: `datasets.limit_volumes=0.2` (772 training slices), 40 epochs, ×0.1 at epoch 36,
validation every 5 epochs. The same 16 runs, named with a `_p20` suffix (`J_s42_p20`, `C_s42_rep_p20`, `F_m42_v43_p20`, ...).
The F runs here freeze the masks of the 20% J runs. Every run is scored on the same full val as the full-data runs. Week 2's
screen runs here with 3 seeds per arm, so it needs a noise floor measured here, and the earlier evidence says the spread is
large in this regime. About 20 min per run, about 6 GPU-hours in all.

Gate 1 and its validity guards are applied to each operating point separately, with the same thresholds.

## Compute

- **Validation job** (about 1 h on one RTX PRO 6000):
  - the shipped commit, with a clean tree;
  - the test suite on the node, with CUDA visible;
  - smokes of J, C and F, each 10% of one epoch (F is fed the smoke J checkpoint), scored with a slice limit;
  - checks of the CAIPI realised fraction, of the frozen p against its source, of SSIM at least 0.3 after the smoke (a bug
    catcher, not a quality bar), and of the commit each run recorded.
- **Wave 1**, after validation passes: the 3 J runs and the 4 C runs at each operating point.
- **Wave 2**: the 9 F runs at each operating point. Each starts after its J run (`afterok`), and only if that J checkpoint
  reached its last epoch.
- **Scoring job** after all runs: 16 own-mask scores and 24 swap scores per operating point.
- A 6-cascade run takes about 87 s per epoch on a CoreHPC RTX PRO 6000, so 2.5 to 3 h per run with validation. Full data is
  16 runs, about 45 GPU-hours; the 20% replicate adds about 6; scoring adds about 6. Wall time is about one day if 7 to 9
  cards are free at once (the partition has 14 RTX PRO 6000). The plan's 3 GPU-days assumed 7 h per run.
- Crashed runs are rerun in full (no resume). Job IDs go in `reports/loupe_training__seed_spread_r8/jobs.txt`.

## Code

- **Run state 1** (the training launch): no training code changes. New launch scripts in
  `scripts/launch/hpc/loupe_training__seed_spread_r8/`: `common.sh` (recipe and arm arguments), `validate.sbatch` and
  `train.sbatch`.
- **Run state 2** (written while the runs train): the scorer with swap support, the mask-agreement script and the summary
  that applies this gate.
