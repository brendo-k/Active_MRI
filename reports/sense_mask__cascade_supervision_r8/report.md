# Does a loss on every VarNet cascade raise final quality, and does it change the cost of outline-zeroed maps? (2026-12-22)

| | |
|---|---|
| Code | results produced at `432f8c8` (analysis: sense_mask__cascade_supervision_r8 map symmetry against longer runs); branch `exp/sense_mask__cascade_supervision_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 67 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Status:** parked (2026-12-23), the owner's verdict. A loss on every cascade made the intermediate images good and the
  final output worse (−0.35 / −0.45 dB on average), and it did not settle whether the space outside the object matters.
- **Branch:** `exp/sense_mask__cascade_supervision_r8` @ `2efc0dd4544cf9bdcab80d9ba5ba012a15249c01`.
  Return to the code with:
  `git worktree add ../SeqMRI-worktrees/exp-sense_mask__cascade_supervision_r8 exp/sense_mask__cascade_supervision_r8`
  `loss.cascade_weight` and `pre_outline` are not on `main`. Proposal `2d19a86`; run state `cf5edd1` (`loss.cascade_weight`,
  default 0, and `pre_outline` ported unchanged from `d1b7206`); analysis `8f89470`, `ec5d372` and `432f8c8`.
- **Recommendation (at the verdict):** park. Neither frozen row is met. The direction is clear, though: a loss on every cascade lowered
  final PSNR in all 6 same-seed pairs, by −0.35 dB (null maps) and −0.45 dB (outline maps) on average. It did not
  change the outline's cost in a consistent direction.

### Proposal vs outcome

Gain = pooled trainer-region PSNR of `<maps>_cascade` minus `<maps>_region`, same maps, same seed (dB, seeds 42 / 43 / 44).
Interaction = outline gain minus null gain.

| Frozen criterion | Bar | Measured | Met |
|---|---|---|---|
| Gate: the loss took effect | per new network, mean raw PSNR over cascades 1–5 minus its control's ≥ +3 dB | null +12.5 / +14.3 / +11.8; outline +12.7 / +12.4 / +12.4 | met, 6 of 6 |
| Invalid run | 40 epochs; pooled SSIM ≥ 0.80; pooled SSIM ≥ control − 0.01 | all 12 reached epoch 40 at the first attempt; pooled SSIM 0.847–0.858; drop vs control −0.0014 to −0.0095 | none invalid (`outline_cascade_s43` is 0.0005 inside the bar) |
| Stabilisation transfers | gain ≥ +0.05 in both maps arms, 3 of 3 seeds | null −0.22 / −0.43 / −0.42; outline −0.03 / −0.98 / −0.34 | not met |
| Deep supervision hurts (GLEAM holds) | gain ≤ −0.05 in both maps arms, 3 of 3 seeds | same numbers: null 3 of 3; outline 2 of 3 (s42 −0.034) | not met, by 0.016 dB in one seed |
| Workspace matters | interaction ≤ −0.05 in 3 of 3 | +0.19 / −0.55 / +0.07 | not met |
| Stabilisation closes the support cost | interaction ≥ +0.05 in 3 of 3, and mean `outline_cascade − null_cascade` ≥ −0.05 | +0.19 / −0.55 / +0.07; −0.32 | not met |
| **Outcome** (two rows, read independently) | | **effect of the loss: Inconclusive; interaction with the maps: Inconclusive** | |

- **Prediction:** I predicted a gain of −0.2 to +0.1 dB, leaning negative. The measured means, −0.35 and −0.45 dB, fall
  below that range.
- **Noise floor:** the pooled `null_region` seed range is 0.17 dB. Five of the six gains lie below −0.2 dB. The sixth,
  outline s42, is −0.03 dB.

## Question

Our E2E VarNet's intermediate cascades are not images. In an earlier evaluation-only probe, cascades 1–5 swung in
brightness (0.4–1.9× the target) and most scored below the zero-filled input; only the last cascade reached final
quality. Three recent papers report that supervising every step of an unrolled network helps:

- Chen et al., Entropy 2025: an unweighted loss on every step, not MRI;
- FLAT, arXiv 2512.03020: per-cascade targets;
- GLEAM, arXiv 2610.33695, reports the opposite trend.

The experiment asks two questions:

1. Does adding the L1 of every cascade's decoded image to the loss (`loss.cascade_weight=1`) raise final quality?
2. Does it change the cost of zeroing the sensitivity maps outside the object outline?

The outline network cannot use the space outside the object as scratch between cascades; the whole-FOV network can.
Units: PSNR in dB inside the trainer metric mask, with the slice's target max as peak, averaged over slices. SSIM is in the
same mask.

## Runs compared

Joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels), Muon + LayerNorm, R = 8 over the acquired region, 10 × 10
preselected centre, blue-noise draw, flat-mask warm-up (0.25 decaying to 0 by epoch 12), 20% of local v1 train volumes,
40 epochs, L1 inside the metric mask (`loss.loss_region=metric`). Seeds 42–44 for every arm.

| Arm | Plain words | Trained at | Pooled PSNR, s42 / s43 / s44 (dB) | Pooled SSIM |
|---|---|---|---|---|
| `null_region` | control: maps over the whole FOV, loss on the output only | `0270e32` (reused, `reports/sense_mask__loss_region_r8`) | 33.09 / 33.14 / 32.98 | 0.857 / 0.858 / 0.857 |
| `outline_region` | maps zeroed outside the outline support, output loss only | `6c09905` (reused, `reports/sense_mask__outline_support_r8`) | 32.81 / 32.94 / 32.78 | 0.856 / 0.857 / 0.855 |
| `null_cascade` | maps over the whole FOV, loss on the output plus every cascade | `cf5edd1` (new) | 32.87 / 32.72 / 32.56 | 0.855 / 0.852 / 0.852 |
| `outline_cascade` | maps zeroed outside the outline support, loss on the output plus every cascade | `cf5edd1` (new) | 32.78 / 31.96 / 32.44 | 0.854 / 0.847 / 0.851 |

Every run reached epoch 40 at the first attempt. The new runs took 39–46 min, against 32–34 min for the controls.

## Methods

1. **The loss.** `loss = L1(output) + w × mean over c = 1..5 of L1(decode_c)`, with w = 1 and every L1 inside the
   slice's metric mask. `decode_c` is cascade c's 16-coil k-space state passed through the output step: SENSE
   combination with the run's maps, the coil images S·x zeroed outside the acquired k-space extent, then RSS. Gradients
   reach the VarNet, the sensitivity network and the LOUPE mask. Tests: `tests/test_cascade_loss.py` (10 tests). Each
   intermediate decode equals the output of the network cut after that cascade, bit for bit. The fused and eager paths
   agree to < 1e-12 in float64. Weight 0 leaves the forward and the loss unchanged.
2. **Identity check** (`reports/sense_mask__cascade_supervision_r8/analysis/identity.py`, `scripts/launch/local/sense_mask__cascade_supervision_r8/identity_check.sh`).
   One-epoch runs of both controls at their original commits and at `cf5edd1`: 0 of 482 weight tensors differ and the
   validation loss is identical. With `cascade_weight=1`, 481 of 482 tensors differ. The reused controls are therefore
   what this branch trains with the flag off.
3. **Scoring** (`reports/sense_mask__cascade_supervision_r8/analysis/score_cascade.py`): the parked region scorer (`reports/sense_mask__support_maps_loupe_r8/
   analysis/score.py`), run unchanged on all 1,938 local v1 val slices with the deterministic evaluation mask. Rescoring
   `null_region_s42` and `outline_region_s42` at this branch reproduces their stored per-slice scores exactly (maximum
   difference 0.0 on every column).
4. **Per-cascade probe** (`reports/sense_mask__cascade_supervision_r8/analysis/cascade_probe.py`, all 12 networks, all val slices). The state after cascade c
   (c = 0 is the zero-filled input) is decoded with the network's own output step and scored:
   - raw PSNR;
   - PSNR after a least-squares brightness fit;
   - brightness, as mean decode / mean target inside the metric mask within the outline support;
   - coil-image energy outside the outline support, relative to the input's energy there;
   - coil-image energy in the unscored rim (inside the outline, outside the metric mask), relative to the input's
     energy there.

   The decode of cascade 6 reproduces the forward's output to ≤ 0.036 dB per slice.
5. **Comparison** (`reports/sense_mask__cascade_supervision_r8/analysis/compare.py`):
   - the frozen criteria;
   - per-protocol tables;
   - the same contrasts per scanner stratum (manifest model and field strength, strata with ≥ 30 slices);
   - learned LOUPE maps: p = sigmoid(slope × logit), smooth-band correlation (4 px Gaussian, the parked `masks.py`)
     within an arm between seeds and between arms at the same seed, and the share of p in rings of distance from DC.
6. **Map symmetry** (`reports/sense_mask__cascade_supervision_r8/analysis/map_symmetry.py`): the share of p right of DC at 32–98 columns, rows within 127 of
   DC, from the final checkpoints; by epoch it is read off the saved val figures, which match the checkpoints within 0.02.
   Added after the results were first reported; not part of the frozen plan.
7. **Curves** (`reports/sense_mask__cascade_supervision_r8/analysis/curves.py`), from wandb. **Per-cascade images** (`reports/sense_mask__cascade_supervision_r8/analysis/cascade_images.py`): one
   median-gain slice per protocol, seed 42. **Figures** (`reports/sense_mask__cascade_supervision_r8/analysis/figures.py`).

## Results

### Final quality

Trainer-region PSNR in dB; arm columns are means of 3 seeds; gains are per seed (42 / 43 / 44).

| Protocol | null_region | outline_region | null_cascade | outline_cascade | gain, null | gain, outline | interaction | null_region seed range |
|---|---|---|---|---|---|---|---|---|
| pooled | 33.07 | 32.84 | 32.71 | 32.39 | −0.22 / −0.43 / −0.42 | −0.03 / −0.98 / −0.34 | +0.19 / −0.55 / +0.07 | 0.17 |
| brain | 32.57 | 32.42 | 32.28 | 32.12 | −0.17 / −0.38 / −0.32 | −0.04 / −0.63 / −0.23 | +0.12 / −0.26 / +0.09 | 0.08 |
| knee PD | 34.91 | 34.72 | 34.41 | 34.19 | −0.37 / −0.56 / −0.57 | −0.01 / −1.07 / −0.52 | +0.35 / −0.50 / +0.05 | 0.25 |
| knee PDFS | 31.64 | 31.31 | 31.38 | 30.81 | −0.12 / −0.34 / −0.35 | −0.05 / −1.21 / −0.27 | +0.07 / −0.87 / +0.08 | 0.17 |

- **Gains:** all 18 protocol × maps × seed gains are negative, from −0.01 to −1.21 dB.
- **Interaction:** positive in s42 and s44 on every protocol, negative in s43 on every protocol.
- **Support cost, outline minus null:** −0.23 dB pooled with the output loss (−0.28 / −0.20 / −0.19 dB per seed) and
  −0.32 dB with the every-cascade loss (−0.09 / −0.76 / −0.12 dB per seed).
- **SSIM** falls by 0.004–0.008 per protocol (mean of 3 seeds).

By scanner stratum (`results/scanners.csv`, 12 protocol × scanner strata), the mean gain is negative in every stratum:
from −0.10 to −0.72 dB with null maps and from −0.27 to −0.78 dB with outline maps. The interaction's mean is negative
in all four knee PDFS strata (−0.07 to −0.38 dB), but each of them has one positive seed. In brain and knee PD
strata it ranges from −0.08 to +0.09 dB.

### Did the loss take effect? Per-cascade probe

Pooled over all val slices, cascades 1–5. Each cell gives the range over cascades and seeds of the per-seed value:
the slice mean for PSNR and brightness, the slice median for energy ratios.

| Arm | raw PSNR (dB) | fitted PSNR (dB) | brightness (1 = right) | slices below the input | energy outside outline / input | energy in rim / input |
|---|---|---|---|---|---|---|
| `null_region` | 15.1–28.6 | 17.4–29.2 | 0.44–1.28 | 5–100% | 1.2–18.7 | 1.2–19.7 |
| `outline_region` | 14.3–24.1 | 19.3–28.3 | 0.40–1.36 | 67–100% | 0.37–1.0 | 1.4–5.3 |
| `null_cascade` | 31.1–32.7 | 31.4–33.0 | 0.99–1.00 | 0–0.9% | 0.69–2.9 | 1.3–3.1 |
| `outline_cascade` | 31.2–32.7 | 31.4–32.9 | 0.99–1.00 | 0–0.3% | 0.49–1.0 | 1.6–2.8 |

- **The swing is gone.** With the every-cascade loss, every intermediate decode is an image within 1.6 dB of the
  output (cascade 5: −0.03 to +0.18 dB), its brightness is right, and PSNR rises from cascade to cascade. In
  `outline_cascade_s43` the last cascade adds nothing (cascade 5 beats the output by 0.03 dB). In the controls, odd
  cascades sit at 14–22 dB.
- **The scratch space is not gone:**
  - `null_cascade` still holds 1.7–2.1× the input's coil energy outside the outline at cascades 1–5 (mean over seeds of
    the slice median; output 2.2×, against 2.6× for `null_region`);
  - `outline_cascade` holds 1.8–2.2× the input's energy in the unscored rim, against 1.9–3.7× for `outline_region`.

  So the 2×2 compares scratch outside the object with scratch in a thin rim, not scratch with none. The proposal
  expected this, since the loss scores only inside the metric mask.

### Learned masks

| Readout | null_region | null_cascade | outline_region | outline_cascade |
|---|---|---|---|---|
| share of p within 32 px of DC, s42 / s43 / s44 | 0.153 / 0.151 / 0.155 | 0.162 / 0.160 / 0.163 | 0.158 / 0.156 / 0.160 | 0.166 / 0.167 / 0.162 |
| share of p beyond 128 px | 0.149 / 0.151 / 0.144 | 0.139 / 0.141 / 0.136 | 0.146 / 0.142 / 0.148 | 0.141 / 0.122 / 0.137 |
| smooth-band correlation, between seeds | 0.9977–0.9983 | 0.9948–0.9984 | 0.9944–0.9984 | 0.9881–0.9950 |
| smooth-band correlation with the same-seed control | — | 0.9966 / 0.9969 / 0.9972 | — | 0.9969 / 0.9859 / 0.9975 |

- **Every cascade-loss map moves p toward the centre.** The share within 32 px rises by 0.002–0.011 in all 6 pairs,
  and the share beyond 128 px falls by 0.005–0.021.
- **Null maps:** all three same-seed correlations with the control (0.9966–0.9972) fall below that control's
  between-seed range (0.9977–0.9983), so the loss moves the map more than a change of seed does.
- **`outline_cascade_s43`, the outlier:** its correlation with its control is the lowest (0.986), and its p beyond
  128 px is the lowest (0.122). It is also the run with the largest PSNR loss (−0.98 dB), the largest SSIM drop
  (−0.0095), and a val curve that trails from about epoch 9 (`figures/training_curves.png`).
- **The maps are only weakly one-sided** (`reports/sense_mask__cascade_supervision_r8/analysis/map_symmetry.py`). Longer training on more data gives
  a clear partial-Fourier shape; every run at this budget does not. Share of p right of DC at 32–98 columns (0.5 =
  symmetric, 0 = one-sided):

  | Training | s42 / s43 / s44 |
  |---|---|
  | `null_region` | 0.35 / 0.34 / 0.33 |
  | `null_cascade` | 0.34 / 0.36 / 0.35 |
  | `outline_region` | 0.35 / 0.35 / 0.34 |
  | `outline_cascade` | 0.35 / 0.37 / 0.35 |
  | seed-spread study, FLAIR + knee, 20% of volumes, 40 epochs | 0.37 / 0.40 / 0.37 |
  | seed-spread study, FLAIR + knee, all volumes, 100 epochs | 0.15 / 0.16 / 0.11 |
  | blue-noise study, FLAIR only, all volumes, 100 epochs | 0.07 / 0.06 / 0.02 |

  The new loss moves the share by −0.006 to +0.021. In the four arms it falls from 0.42–0.44 at epoch 10 to 0.32–0.36 at
  epoch 40, so the maps had not settled when training stopped.
- In `figures/masks.png`, the cascade-loss maps lose part of the bright cross through DC (the central column and row)
  and gain a diffuse disc around the centre.

### Training

- **Output L1 at the last epoch:** 0.0277–0.0280 for the controls; 0.0278–0.0287 for the cascade arms (equal at s42,
  0.0006–0.0009 higher at s43 and s44).
- **Intermediate L1:** at the last epoch, cascade 1 reaches 0.031–0.033, against 0.028–0.029 at cascade 5.
- **Clipping:** the cascade arms clip 0.2–2.7% of steps, against 0.1–0.2% for `outline_region`; `null_region`'s share
  was not recorded. At w = 1 the summed loss is about twice the output loss.

## Conclusions

- **Stabilising every cascade did not help final quality here.** Per-cascade L1 at weight 1 makes cascades 1–5
  monotone, correctly scaled images, a +12 to +14 dB rise in their raw PSNR. Yet the output loses −0.35 dB
  (null maps, 3 of 3 seeds) and −0.45 dB (outline maps, 2 of 3 seeds ≤ −0.05 dB) pooled. The sign is the same in all
  18 protocol × maps × seed pairs and in the mean of every scanner stratum. The frozen "hurts" row misses by 0.016 dB in one seed, so the outcome is Inconclusive
  as written. The direction matches GLEAM, not Chen or FLAT.
- **No evidence that the outside working space matters.** The interaction changes sign across seeds (+0.19 / −0.55 /
  +0.07 dB pooled). Its one large value comes from a single run, `outline_cascade_s43`, whose learned mask also moved
  the most.
- **The loss also moves the mask.** All six cascade-trained maps put more probability near DC. Hypothesis, untested:
  blurry early decodes reward low-frequency samples, so the intermediate terms pull LOUPE toward the centre, and that
  shift costs the final output. The cross-decode in Next steps would test it.
- **The scratch use changed form, not amount.** The swing between bright and dark intermediate images disappears, but
  the null network still writes 1.7–2.1× the input's energy outside the object, and both arms write about 2× into the
  unscored rim.

## Caveats

- **The learned masks are not converged, so this budget cannot answer mask-shape questions.** With 20% of the volumes and
  40 epochs, the maps are still tilting toward one side of k-space at the last epoch and end at a right-of-DC share of
  0.33–0.37, against 0.11–0.16 for the same model on all volumes for 100 epochs. The statements above about where the loss
  moves the mask, and the earlier finding that zeroed maps barely change the mask
  (`reports/sense_mask__outline_support_r8/report.md`), hold for this budget only. The PSNR contrasts are likewise
  measured at this budget.
- **The weight was not tuned.** Only w = 1 was tested. At w = 1 the five intermediate terms together weigh as much as
  the output, and the summed loss raises the share of clipped steps. Muon and Adam are largely insensitive to loss scale,
  but clipping is not. A small or decaying weight, or detaching the mask from the intermediate terms, are untested.
- **This is not FLAT.** It is Chen-style supervision toward the final target. A null or negative result here does not
  test FLAT's interpolation-path targets.
- **One run drives the interaction and the outline mean.** `outline_cascade_s43`: −0.98 dB, SSIM drop 0.0095 (0.0005
  inside the invalid bar). Without it, the outline gain would be −0.03 / −0.34 dB. The frozen rule keeps it.
- **The mask link is correlational.** The probe's energy readouts and the mask shift describe the networks; they do
  not show cause.
- **The reused controls were trained at other commits** (`0270e32`, `6c09905`). The identity check covers the first
  epoch bit for bit, and the rescore covers scoring for seed 42 of each control arm.
- **The per-cascade image check was relaxed after it failed.** `reports/sense_mask__cascade_supervision_r8/analysis/cascade_images.py` first required pixel
  agreement within 5e-3 of the peak. Batch-of-one eager decodes differ from the scorer's batch-of-16 fused outputs by
  up to 1.6% of the peak at single pixels, so the check became: identical evaluation mask and PSNR within 0.05 dB
  (observed ≤ 0.01 dB). It feeds only the `cascade_images_*.png` figures.
- **The probe ran split by arm** over GPUs 0 and 1.

## Figures

- `figures/criteria.png`: gains, interaction and support costs per protocol, with seed dots, the ±0.05 dB bars and
  the control seed range.
- `figures/cascades.png`: per-cascade raw and fitted PSNR, brightness, and energy outside the outline and in the rim,
  pooled and per protocol, one line per seed.
- `figures/cascade_images_brain.png`, `cascade_images_knee-PD.png`, `cascade_images_knee-PDFS.png`: every cascade's
  decode with its error map and evaluation mask, for the four arms at seed 42.
- `figures/reconstructions.png`: targets, outputs of the four arms, error maps and evaluation masks, one
  median-gain slice per protocol, seed 42.
- `figures/masks.png`: mean learned p per arm and the cascade-minus-control differences.
- `figures/map_symmetry.png`: one learned map per arm and per reference study on one colour scale, each with its column
  profile and that profile mirrored.
- `figures/training_curves.png`: output L1, val PSNR and SSIM on the trainer's val subset, reconstructor gradient
  norm, and each cascade's L1 for the cascade arms.

## Next steps

1. **Cross-decode** (evaluation only): put each cascade-trained mask into its same-seed control's VarNet and the
   reverse, to split the −0.35 dB into a mask part and a VarNet part.
2. **If the line continues:** one single-change run, with the intermediate terms detached from the LOUPE mask, or with
   w = 0.1. Prior: small.
3. **For the support line**, the open path is a data-consistency step that uses the maps (MoDL / J-MoDL-style CG). Start
   with the training-free check of LOUPE's straight-through gradient against a finite-difference density gradient under
   CG with the outline support.

## Reproduce

`bash reports/sense_mask__cascade_supervision_r8/run.sh` needs:

- the 12 checkpoints listed in `run.sh`;
- the reused controls' score files and val images;
- the local v1 raw data;
- one of GPUs 0–1;
- wandb access, only if `results/curves.csv` is deleted.

Check with `python scripts/report_manifest.py check reports/sense_mask__cascade_supervision_r8`.
