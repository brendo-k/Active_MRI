# Proposal: sense_mask__cascade_supervision_r8

Approved 2026-12-21 ("Yes, write the proposal for the 2×2 and start"). Frozen in this commit; the success criteria are
not edited after it.

- **Topic / branch:** `sense_mask__cascade_supervision_r8`, branch `exp/sense_mask__cascade_supervision_r8`, report
  `reports/sense_mask__cascade_supervision_r8/`.
- **Question:** Does a loss on every cascade's image raise the final reconstruction quality of our joint LOUPE + E2E
  VarNet, and does it change the cost of zeroing the sensitivity maps outside the object outline?
- **Why it matters:** the reconstruction is the yardstick for every adaptive mask, so a recipe-level gain helps every
  comparison. The support line (the user's goal: the calibration outline as a patient-specific constraint that improves
  the reconstruction and lets the mask adapt) depends on whether the outline's cost is a "working space" cost: the
  whole-FOV-maps network can store content outside the object between cascades, and the outline network cannot.

## Background (exploratory, evaluation only; not part of this experiment's evidence)

A per-cascade probe of the nine existing networks (`/export/scratch/bkadota/sense_mask__noise_probes_20261221/`,
`cascade_probe.py`, `results/cascade_summary.txt`) decoded each cascade's k-space state with the network's own output
step (decode of the last cascade reproduces the output to <= 0.044 dB). In every network, cascades 1-5 swing in
brightness (kept-region gain 0.4-1.9x) and score below the zero-filled input on 61-100% of slices (raw PSNR); only
cascade 6 is final quality. After a per-slice brightness fit, cascades 2 and 4 mostly beat the input and 1, 3 and 5 do
not. The whole-FOV-maps network holds 3-11x the input's coil-image energy outside the outline support at odd cascades;
the zeroed-maps networks hold 0.2-0.7x. Learned DC weights are 0.80-1.07 in every cascade.

Literature: an unweighted loss on every step beats a last-step loss in unrolled networks (Chen et al., Entropy 2025,
+0.2 to +3.5 dB, ImageNet with Gaussian sensing, not MRI); FLAT (arXiv 2512.03020) gains +0.71 dB on Brainweb from
per-cascade supervision alone (one run per arm); GLEAM-style per-cascade targets trail E2E-VarNet by 0.47-0.57 dB
(arXiv 2610.33695).

**What is tested:** Chen-style deep supervision toward the target at weight 1. Not FLAT: no interpolation-path
targets, no step-size schedule (our DC weights are already smooth). A null result here does not test FLAT.

## Arms (2 x 2, seeds 42-44; region L1 everywhere)

| Arm | Plain words | Maps | Loss | Runs |
|---|---|---|---|---|
| `null_region` | control: maps over the whole FOV, loss on the final output only | `null` | final | reused from `exp/sense_mask__loss_region_r8` (trained at `0270e32`) |
| `outline_region` | maps zeroed outside the outline support, loss on the final output only | `pre_outline` | final | reused from `exp/sense_mask__outline_support_r8` (trained at `6c09905`) |
| `null_cascade` | maps over the whole FOV, loss on the final output plus every cascade | `null` | final + cascades | new |
| `outline_cascade` | maps zeroed outside the outline support, loss on the final output plus every cascade | `pre_outline` | final + cascades | new |

- **Recipe (all arms):** joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm, R = 8 over the
  acquired region, 10 x 10 preselected centre, blue-noise draw, flat-mask warm-up (0.25 decaying to 0 by epoch 12),
  20% of local v1 train volumes, 40 epochs, `loss.loss_region=metric`, all 3 protocols (brain FLAIR, knee PD, knee
  PDFS). Metric mask: apodized. Outline support = `pre_outline` with its frozen defaults (calibration RSS > 0.05 x max,
  closed 8 px, holes filled, largest component, dilated 4 px), ported unchanged from `d1b7206`.
- **The single change:** `loss.cascade_weight=1` (new key, default 0). Loss = L1(output) + w x mean over cascades
  c = 1..5 of L1(decode_c), every L1 inside the slice's metric mask. decode_c is cascade c's coil k-space state passed
  through the final output step: SENSE coil combination with the run's maps, then the model's output image (coil images
  S x, zeroed outside the acquired k-space extent, RSS). The last cascade is the output and is not counted twice.
  Gradients reach the VarNet, the sensitivity network and the LOUPE mask, as the final loss's do.
- **Reuse condition:** with `cascade_weight=0`, the first training steps of `null_region_s42` at the new run state are
  bit-identical to `0270e32`, and those of `outline_region_s42` to `6c09905`. The new arms' first steps must differ.
  If either control is not identical, both controls are retrained (6 more runs) before any comparison.

## Readouts

- **Final quality (primary):** trainer-region PSNR (dB), slice mean over the 1,938 val slices (the merged scorer's
  `PSNR_Masked`), paired by seed. Also per protocol and per scanner stratum, and SSIM.
- **Did the loss take effect (required):** `cascade_probe.py` on all 12 networks: per-cascade PSNR, brightness-fitted
  PSNR, kept-region brightness gain, energy outside the outline support relative to the input.
- **Mask:** same-seed correlation of the learned LOUPE probability map with its final-loss control, beside the
  between-seed correlation of the controls (the intermediate losses also feed the mask gradient).
- Training curves (final and each cascade's loss), reconstructions with error maps and masks, by protocol.

## Expected outcomes

- **Mechanism:** cascades 1-5 rise to within a few dB of the output and stop swinging in brightness. Because the loss
  scores only inside the metric mask, `null_cascade` can still store content outside the support; `outline_cascade`
  cannot.
- **Final PSNR, gain = `<maps>_cascade - <maps>_region`:** prior between -0.2 and +0.1 dB, leaning slightly negative.
  With only 6 cascades and the last one doing most of the work now, forcing every cascade to be an image spends
  capacity (GLEAM), unless the scratch use is wasteful (Chen, FLAT).
- **Interaction, outline gain - null gain:** negative if the outside working space carries weight (the null network
  keeps it, the outline network loses its only scratch, the intermediate images); about 0 if the scratch that matters
  is the in-image brightness swing both arms use.

## Success criteria (frozen before any run)

Gain = pooled trainer-region PSNR of `<maps>_cascade_s` minus `<maps>_region_s`, same maps, same seed s.

| Outcome | Criterion |
|---|---|
| **Stabilisation transfers** | gain >= +0.05 dB in both arms, in 3 of 3 seeds each |
| **Workspace matters** | outline gain - null gain <= -0.05 dB in 3 of 3 seeds |
| **Stabilisation closes the support cost** | outline gain - null gain >= +0.05 dB in 3 of 3 seeds, and `outline_cascade - null_cascade` >= -0.05 dB (mean of 3 seeds) |
| **Deep supervision hurts (GLEAM holds)** | gain <= -0.05 dB in both arms, in 3 of 3 seeds each |
| **Inconclusive** | none of the above for a row: reported with its numbers |

The rows are read independently (the first or fourth with the second or third).

- **Loss took effect (gate on every row):** for each new network, the mean over cascades 1-5 of the per-cascade raw
  PSNR (dB, probe) exceeds its control's by >= 3 dB. If a network fails this, its row is reported as "loss did not take
  effect", not as a stabilisation result.
- **Invalid run:** a run that does not finish 40 epochs after one full rerun, or pooled SSIM < 0.80, or pooled SSIM
  more than 0.01 below its control. No per-protocol SSIM rule (knee PDFS sits at about 0.78 in every run of this recipe).
- **Noise floor:** pooled `null_region` 32.97-33.14 dB over seeds (0.17 dB range); `outline_region` 32.78-32.94 dB.
  `outline_region - null_region` is -0.28 / -0.20 / -0.19 dB (s42 / s43 / s44). Same-seed pairs and the 3-of-3 sign rule
  are the guard; a same-seed CAIPI repeat once differed by 0.26 dB.

## Compute

6 new runs, 3 back to back on each of GPUs 0 and 1 (about 35-45 min each; peak memory measured in a smoke run first,
the outline runs peaked at about 34 GiB), about 2-2.5 h. Scoring and the probe about 1 h on the same GPUs. GPUs 2-3 are
not used. Crashed runs are rerun in full. Before launch: unit tests, the identity check (short runs of both controls at
old and new code, one short run with the flag on), and a check of the GPUs' processes and owners.
