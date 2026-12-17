# Do support-restricted sensitivity maps change what joint LOUPE + VarNet learns at R = 8, and what do they cost? (2026-12-16)

| | |
|---|---|
| Code | results produced at `c15bff7` (analysis: order-free 2 x 2 split of the mask swap (network and mask effects averaged over the other factor, interaction)); branch `exp/sense_mask__support_maps_loupe_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 6 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 56 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Branch:** `exp/sense_mask__support_maps_loupe_r8`. Frozen proposal `0087f19`
  (`reports/sense_mask__support_maps_loupe_r8/proposal.md`); training code and scorer `5f8ff1d` (run state 1, all 6
  runs); analysis scripts `f9a51e2`; results and this report in `b216952`; diagnostics of why `pre` costs dB
  (evaluation only) `052b61d` and `c15bff7` (order-free swap split), results in the commits after them.
- **Status:** parked (2026-12-16). The owner agreed to park: `pre_network` maps cost 1.6–3.4 dB per protocol in all
  3 seeds and the mask does not move toward a lattice. The diagnostics point at the whole-image training loss, which
  scores a background the zeroed maps cannot reach; the follow-up restricting the loss to the scored region is a new
  experiment on its own branch. All 6 runs are valid (checks below).
- **Branch:** `exp/sense_mask__support_maps_loupe_r8` @ `e7f57717ffe87aaf4ca688cff1baa6192d259809`. Return to the code with:
  `git worktree add ../SeqMRI-worktrees/exp-sense_mask__support_maps_loupe_r8 exp/sense_mask__support_maps_loupe_r8`
- **Recommendation (at the verdict):** park. Zeroing the VarNet's maps outside the support costs 1.6–3.4 dB per protocol in every seed
  (C3 "worse" everywhere), and the learned mask moves toward the centre, not toward a lattice (C2 not met; C1 met by a
  thin margin). The support itself is not what costs: an exact `pre_network` model loses nothing measurable inside the
  head. On brain the trained `pre` models leak signal into the background, which the whole-image training loss scores
  and their maps cannot reach; on knee PDFS the mask and the network both cost, with a strong interaction (see
  "Why `pre` costs dB"). Keep
  `sense_mask_method=null` as the default. That default lives only in `configs/config.yaml`; the
  dataclass default in `activemri/config.py` (line 146) is still `'pre_network'`, so options built without the yaml get
  the losing arm. Changing it is a separate small fix on `main`, not part of this branch.

## Proposal vs outcome

| # | Frozen criterion | Number | Verdict |
|---|---|---|---|
| C1 (different pattern) | smooth-band correlation of p, `pre_s` vs `null_s` (same seed), below the lowest within-arm between-seed correlation, 3 of 3 seeds | same-seed 0.973 / 0.978 / 0.978 (s42 / s43 / s44) vs floor 0.983 (within-arm range 0.983–0.994) | **met** (3 of 3), margin 0.005–0.011; two of the three values fall inside the 0.977–0.989 between-seed range of the 20% coin-flip recipe, so the pass rests on this recipe's tighter seed agreement |
| C2 (lattice / conditioning) | κ_pre < κ_null on both T2 slices in 3 of 3 seeds, **and** κ_pre < 500 somewhere | with the object support (the frozen operator): κ 976–983 for every run, slice and seed (ceiling ≈ 1/μ = 1,000); κ_pre < κ_null on slice 1 only (by 2–3 units), never on slice 14 | **not met** (both parts) |
| C3 (cost), brain FLAIR | `pre − null` PSNR, mean of 3 paired seeds; worse if ≤ −0.10 dB and all 3 < 0 | **−3.36 dB** (−2.45 / −4.05 / −3.56) | **worse** |
| C3, knee PD | same | **−1.57 dB** (−1.60 / −1.51 / −1.61) | **worse** |
| C3, knee PDFS | same | **−1.67 dB** (−1.80 / −1.66 / −1.55) | **worse** |
| Invalid-run checks | crash; pooled SSIM < 0.80; sampled fraction outside 0.1225–0.1275; evaluation mask not deterministic; flat batches after epoch 12 | no crash (all reached epoch 40); pooled SSIM 0.822–0.853; fraction 0.1250 (max 0.12501); deterministic in all 6; last flat batch in epoch 11 | **all valid** |

Expected outcomes from the proposal, checked:
- *"`pre` moves samples out of the 64–128 px rings toward the corners, as in the pilot."* **Not seen; the shift reverses.**
  `pre` puts fewer samples beyond 128 px (brain 2.2–2.8% of samples vs 7.2–8.4% for `null`; knee 13.5–15.2% vs
  17.6–19.1%) and more within 96 px of DC.
- *"Lattice: probably none."* Confirmed: κ sits at the ceiling for both arms, and the PSF side-peak ratio does not
  separate the arms.
- *"The gap may be smaller than the pilot's."* **Not met; it is 1.5–2× larger.** Pilot (one seed, 12 cascades,
  coin-flip draws, 50% data) `pre − null`: brain −1.95, PD −0.73, PDFS −1.11 dB. Here: −3.36, −1.57, −1.67 dB. The
  recipe differs from the pilot in four ways (blue noise, warm-up, 6 cascades, 20% data), so this report does not
  attribute the difference.

## Question

The bounds-of-support argument: if the reconstruction knows the object fills only part of the field of view (FOV),
aliases that fall outside the object cost nothing, so a regularly spaced (lattice-like) mask becomes well conditioned.
A training-free study confirmed this for lattice and CAIPI masks and found no gain for LOUPE-type masks. This experiment
asks, with 3 seeds and the current best recipe: **when the VarNet's sensitivity maps are zeroed outside the object
support during joint training, does LOUPE learn a different mask, a more lattice-like one, and what does it cost?**

Conventions: R = 8 of the acquired k-space; PSNR in dB inside the trainer's apodized metric mask, peak = each slice's
target maximum, averaged over slices; "px from DC" is the radius on the 320 × 320 k-space grid; `pre − null` < 0 means
the support-restricted arm is worse.

## Runs compared

| Run | Plain words | wandb | Full-val PSNR (dB) | Full-val SSIM | Train time |
|---|---|---|---|---|---|
| `null_s42` | control: maps RSS-normalised over the whole FOV (`sampler.sense_mask_method=null`, default on `main`), seed 42 | `o10zrz55` | 32.98 | 0.852 | 34.6 min |
| `null_s43` | control, seed 43 | `bvo2db2s` | 32.87 | 0.852 | 34.3 min |
| `null_s44` | control, seed 44 | `w7rejy97` | 32.89 | 0.853 | 33.5 min |
| `pre_s42` | experiment: maps zeroed outside the support, the RSS of the 10 × 10 k-space centre > 0.1 × its max (`pre_network`), seed 42 | `fyjxm9ag` | 31.04 | 0.825 | 34.0 min |
| `pre_s43` | experiment, seed 43 | `wb0bhjz4` | 30.52 | 0.828 | 33.8 min |
| `pre_s44` | experiment, seed 44 | `9lcv80n5` | 30.69 | 0.822 | 34.0 min |

Both arms: joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels, Muon + LayerNorm), `fastmri_local_v1_flair_knee`,
R = 8 over the acquired region, 10 × 10 preselected centre, slope 10, uniform start, sampler lr 1e-3, VarNet lr 1e-3
stepped × 0.1 at epoch 36, 40 epochs, batch 16, 20% of the train volumes (brain FLAIR 16 / knee PD 8 / knee PDFS 8
volumes, 772 slices). **Blue-noise draw** (fixed threshold map, random shift per slice in training, unshifted at
evaluation) and **random-mask warm-up** (25% of batches get a flat-density blue-noise mask and update only the VarNet,
falling linearly to 0 by epoch 12). A pair (`null_s42`, `pre_s42`) shares the seed, data order, initialisation and
warm-up schedule (checked: identical per-epoch flat-batch shares). Runs live in
`/export/scratch/bkadota/sense_mask__support_maps_loupe_r8/runs/` and were trained on GPUs 0–1 from a detached snapshot
of `5f8ff1d`. Full-val numbers are the trainer's pooled metric over all 1,938 val slices (`results/<run>_summary.json`).

## Methods

1. **Scoring** (`reports/sense_mask__support_maps_loupe_r8/analysis/score.py`): each run's `last_model.pt` (epoch 40) on all local v1 val volumes (brain FLAIR
   40 volumes / 605 slices, knee PD 20 / 673, knee PDFS 20 / 660), through the trainer's validation path with the
   unshifted evaluation mask. Each slice's error is split into regions built from its fully sampled k-space, the same
   for both arms: **trainer** (the apodized metric mask), **kept** (trainer ∩ the `pre_network` support of that slice),
   **cut** (trainer outside the support: tissue `pre` zeroes), **background**. Per-slice PSNR = 10 log10(peak² / MSE in
   the region). Also checks that the evaluation mask is identical across two passes, and the sampled fraction of
   acquired k-space.
2. **C3 and strata** (`reports/sense_mask__support_maps_loupe_r8/analysis/compare.py`): per protocol and seed, the mean over slices of the trainer- and
   kept-region PSNR, then the paired `pre_s − null_s` difference. The cut region holds few pixels per slice (0.3% of
   brain, 1.0% of PD and 1.3% of PDFS metric pixels), so it is reported as pooled NMSE = 10 log10(Σ squared error /
   Σ target energy) over the protocol's slices (0 dB = an all-zero output). Strata: field and scanner model, coil
   count, acquired phase lines (from `configs/datasets/fastmri_local_v1/manifest.csv`) and support-size tertiles
   within each protocol.
3. **C1 and mask readouts** (`reports/sense_mask__support_maps_loupe_r8/analysis/masks.py`): p = sigmoid(10 × logit) of each run's learned map, before the
   sampler's per-slice budget rescale, compared over the grid minus the 10 × 10 centre. Smooth band = p blurred by a
   normalised 4 px Gaussian; pixel band = p minus the smooth band; Pearson correlations over all 15 pairs. Ring shares
   of the actual evaluation masks (samples per slice by distance from DC), share right of the DC column, and the PSF
   side-peak ratio (largest |IFFT(mask)|² beyond 20 px from the centre over its median there).
4. **C2** (`reports/sense_mask__support_maps_loupe_r8/analysis/kappa.py`): κ of the normal operator A(x) = Σ_c conj(w s_c) Fᴴ M F (w s_c x) + μx, μ = 1e-3, with
   unit-norm ESPIRiT maps s_c (BART ecalib, crop 0), w = the object support (`object`) or 1 (`rss`), and M = the run's
   evaluation mask on that slice. Extreme eigenvalues by CG–Lanczos Ritz values and a power iteration. κ cannot exceed
   (1 + μ)/μ ≈ 1,000. Slices: brain val T2 `AXT2_205_6000026` slice 1 (support 0.74 of the phase FOV) and slice 14
   (0.37), as frozen; descriptive pair FLAIR `AXFLAIR_201_6003015` slice 1 (0.70) and 14 (0.42).
5. **Training curves** (`reports/sense_mask__support_maps_loupe_r8/analysis/figures.py`) from wandb: per-epoch mean training loss and the trainer's own val
   readouts (every 5 epochs, on the 20%-limited val subset: 390 slices). The flat-batch schedule
   (`train/flat_mask_batch`) was read from the same runs for the validity check.

Diagnostics of why `pre` costs dB (evaluation only, existing checkpoints, all 1,938 val slices):

6. **Edge profile** (`reports/sense_mask__support_maps_loupe_r8/analysis/edge_profile.py`): every pixel's signed
   distance to its slice's support edge (px; < 0 inside, holes count as outside), then per distance bin the mean
   output − target, |output − target|, output and target, as fractions of the slice's target max. Biograph mMR scans
   are kept apart.
7. **Support-only ceiling** (`reports/sense_mask__support_maps_loupe_r8/analysis/ceiling.py`): the true coil images
   of the fully sampled k-space, times the support, cut to the acquired extent, then RSS: the output of a
   `pre_network` model with exact maps and the true image. Scored by region like method 1.
8. **Leakage readouts** (`reports/sense_mask__support_maps_loupe_r8/analysis/leakage.py`), from each model's own
   maps S and its decode x of its own mask: share of the coil images' k-space energy, Σ_c |FFT(S_c x)|², outside the
   acquired extent (the part the output's extent cut deletes); the same share for the maps alone; background fill =
   mean output / mean target outside the support; map coherence = Σ |Σ_c conj(S_c) c_c|² / Σ RSS(S)² RSS(c)² over the
   kept region (c = true coil images; 1 = the maps span them).
9. **Mask swap** (`reports/sense_mask__support_maps_loupe_r8/analysis/swap.py`): each seed's two models decode both
   arms' evaluation masks through `reconstruct_from_mask`; kept-region PSNR. Own-mask decodes reproduce method 1
   exactly (largest per-slice difference 0.000 dB). Tables: `reports/sense_mask__support_maps_loupe_r8/analysis/why.py` (`results/why_summary.json`);
   figures: `reports/sense_mask__support_maps_loupe_r8/analysis/diagnostic_figures.py`.

## Results

### Cost by protocol and region (C3)

| Protocol | `null` PSNR (dB, s42 / s43 / s44) | `pre` PSNR (dB) | `pre − null`, trainer (dB) | `pre − null`, kept (dB) | cut NMSE, `null` → `pre` (dB) | `pre − null` SSIM |
|---|---|---|---|---|---|---|
| brain FLAIR | 32.19 / 32.15 / 32.24 | 29.74 / 28.10 / 28.68 | **−3.36** (−2.45 / −4.05 / −3.56) | −3.29 (−2.39 / −3.99 / −3.50) | −16.1 → −2.5 | −0.058 |
| knee PD | 34.74 / 34.60 / 34.62 | 33.14 / 33.09 / 33.01 | **−1.57** (−1.60 / −1.51 / −1.61) | −0.61 (−0.64 / −0.54 / −0.65) | −15.9 → 0.0 | −0.016 |
| knee PDFS | 31.90 / 31.77 / 31.72 | 30.10 / 30.12 / 30.17 | **−1.67** (−1.80 / −1.66 / −1.55) | −1.00 (−1.14 / −0.98 / −0.88) | −10.6 → 0.0 | −0.011 |
| all 1,938 slices | 32.98 / 32.87 / 32.89 (pooled) | 31.04 / 30.52 / 30.69 (pooled) | −2.16 (−1.94 / −2.35 / −2.20) | −1.58 | −11.2 → −0.1 | −0.027 |

`pre` is worse in every protocol and seed, by 30–80× the 0.05 dB seed spread of the 20% coin-flip recipe. In brain the
loss is inside the support (kept −3.29 dB ≈ trainer −3.36 dB). In knee the kept region loses −0.61 of PD's −1.57 dB and
−1.00 of PDFS's −1.67 dB; the rest is the cut tissue, which `pre` outputs as exactly zero on knee (cut NMSE 0.0 dB) and
nearly so on brain (−2.5 dB). `null`'s seed spread is 0.09 / 0.14 / 0.18 dB
(brain / PD / PDFS); `pre`'s brain spread is 1.6 dB.

### Where the brain loss comes from

| Brain readout | s42 | s43 | s44 |
|---|---|---|---|
| `pre − null`, all 40 volumes (dB) | −2.45 | −4.05 | −3.56 |
| without the 2 Biograph mMR volumes (dB) | −2.37 | −3.90 | −2.46 |
| median over volumes (dB) | −2.27 | −3.91 | −2.31 |
| `pre` SSIM, all / without Biograph | 0.819 / 0.822 | 0.822 / 0.823 | 0.806 / 0.822 |

The two Biograph mMR volumes (3T, 12 and 14 coils, 256 acquired lines) collapse for `pre` in a seed-dependent way. Mean
PSNR on `AXFLAIR_209_6001370`: `null` 33.6–33.7 dB in all seeds, `pre` 29.2 / 25.0 / **3.4** dB (SSIM 0.78 / 0.84 /
0.38); on `6001399`: `null` 30.4–30.5, `pre` 26.8 / 24.9 / 11.4 dB. In `pre_s44` the output reaches 2.5× the target
maximum in bright blotches just inside the support edge (`figures/reconstructions.png`, bottom row); `pre_s43` shows
bright rims along the edge, `pre_s42` row-wise streaks. The support itself covers the head normally on these slices, and
`null` is clean, so this is the `pre` VarNet's own failure, not a scoring or support defect. Without these volumes brain
is still **−2.91 dB** (mean of −2.37 / −3.90 / −2.46), "worse" by the frozen rule.

### Brain strata (`pre − null`, dB, mean of 3 seeds; full table in `results/strata_pre_minus_null.csv`)

| Stratum | Volumes / slices | `null` PSNR (dB) | `pre − null` (dB, range over seeds) |
|---|---|---|---|
| 1.5T Aera | 10 / 154 | 31.44 | −3.33 (−3.59 to −3.06) |
| 3T Skyra | 21 / 316 | 32.23 | −2.98 (−4.56 to −2.16) |
| 3T Prisma fit | 3 / 47 | 33.83 | −3.32 (−4.30 to −2.72) |
| 3T TrioTim (4 coils) | 4 / 58 | 32.74 | −1.04 (−1.33 to −0.76) |
| 3T Biograph mMR | 2 / 30 | 32.05 | −11.93 (−24.68 to −4.04) |
| support tertile: large | 34 / 202 | 33.49 | −2.55 (−3.14 to −2.11) |
| support tertile: middle | 40 / 201 | 32.46 | −3.44 (−4.01 to −2.41) |
| support tertile: small | 40 / 202 | 30.64 | −4.07 (−5.10 to −2.84) |

Every stratum of every protocol is worse in all 3 seeds. In brain the cost grows as the support shrinks (−2.6 → −4.1 dB
from the largest to the smallest third of slices) and is smallest on the 4-coil TrioTim scans. Knee strata range from
−0.88 dB (PD, middle support tertile) to −2.59 dB (PD, the one 348-line volume).

### Learned mask (C1, ring shares, PSF)

| Readout | `null` (s42 / s43 / s44) | `pre` (s42 / s43 / s44) |
|---|---|---|
| smooth-band correlation, between seeds of the same arm | 0.983 / 0.992 / 0.989 (pairs 42–43 / 42–44 / 43–44) | 0.994 / 0.992 / 0.992 |
| smooth-band correlation, `pre_s` vs `null_s` (same seed) | 0.973 / 0.978 / 0.978 | |
| brain samples by distance from DC, 0–32 / 32–64 / 64–96 / 96–128 / > 128 px (%, rounded) | 18 / 33 / 26 / 16 / 8 (s42) | 22 / 36 / 28 / 12 / 3 (s42) |
| brain samples beyond 128 px (%) | 8.4 / 7.2 / 7.2 | 2.8 / 2.2 / 2.6 |
| knee samples beyond 128 px (%) | 19.1 / 17.9 / 17.6 | 15.2 / 13.5 / 13.9 |
| share of samples right of the DC column, brain | 0.43 / 0.45 / 0.42 | 0.42 / 0.42 / 0.41 |
| PSF side-peak ratio, brain, median over slices | 22.7 / 19.7 / 24.2 | 21.5 / 23.4 / 27.3 |
| PSF side-peak ratio, knee PD, median | 20.0 / 18.6 / 22.0 | 20.2 / 17.7 / 22.1 |
| committed share of p (p < 0.05 or > 0.95) | 0.52 / 0.53 / 0.54 | 0.61 / 0.62 / 0.60 |

The arms learn measurably different maps (C1 met, by 0.005–0.011 in correlation), and the difference is a radial shift
of samples toward DC, away from the outer ring, with a few full phase-encode columns that `pre` samples more often
(`figures/masks.png`, top row). The PSF side-peak ratios overlap, so neither mask has lattice-like coherent aliasing.
Knee PD and PDFS share one evaluation mask per run (no anatomy conditioning; both fill the 320 grid).

### Conditioning (C2)

| Slice (support / phase FOV) | Support weight | κ `null` (3 seeds) | κ `pre` (3 seeds) |
|---|---|---|---|
| T2 `205_6000026` sl 1 (0.74) | object | 978.2–978.5 | 976.0–976.3 |
| T2 `205_6000026` sl 14 (0.37) | object | 979.7–980.3 | 981.5–982.9 |
| T2 sl 1 | none (`rss`) | 974.5–975.5 | 971.9–972.8 |
| T2 sl 14 | none | 981.5–981.9 | 980.4–980.6 |
| FLAIR `201_6003015` sl 1 (0.70), descriptive | object | 979.2–979.9 | 977.6–978.6 |
| FLAIR sl 14 (0.42), descriptive | object | 981.3–981.8 | 982.2–982.4 |

Every mask leaves a near-null direction (λ_min ≈ 2 × 10⁻⁵ of λ_max, below μ), so κ sits at the μ-set ceiling of about
1,000 with or without the support. The 1–3 unit differences between arms are not signal; C2 is uninformative rather
than a near miss.

### Training curves

`figures/training_curves.png`: `null`'s val PSNR on the trainer's subset rises from 30.1–30.4 dB at epoch 10 to
32.4–32.6 dB at epoch 40; `pre`'s stays at 29.9–30.8 dB from epoch 10 on, and its SSIM flattens at 0.80–0.82. `pre`'s training loss
(L1 over the whole FOV) is 2.8× `null`'s at epoch 40 (0.066 vs 0.024). The three seeds of each arm track each other.

### Why `pre` costs dB (evaluation-only diagnostics)

Three facts from the code frame these results. The training loss is L1 over the whole image, background included
(`activemri/models/sequential_sampling.py:1079`); only the reported metric is limited to the head or knee outline.
The output image is the RSS over coils of S_c x with each coil's k-space cut to the acquired extent (`_coil_rss`), and
with `pre_network` maps S_c = 0 outside the support. The E2E VarNet's data-consistency step, M(k − y) on each coil's
k-space (`activemri/reconstructors/VarNet.py:490–494`), does not use the maps at all; they enter only around each
cascade's U-Net and in the output.

**The support itself costs almost nothing inside the head** (`results/null_s42_ceiling_slices.json`, mean over slices):

| Protocol | support-only ceiling, trainer region (dB) | kept region (dB) | trained arms (dB, trainer) |
|---|---|---|---|
| brain FLAIR | 57.5 | 61.0 | 28.1–32.2 |
| knee PD | 65.4 | 140 (exact) | 33.0–34.7 |
| knee PDFS | 80.8 | 142 (exact) | 30.1–31.9 |

A `pre_network` model with exact maps and the true image would lose only the cut tissue and a little edge ringing
(brain is acquired on 60–80% of the k-space columns; knee on all of them). The 2–4 dB the trained `pre` models lose
inside the support is learned behaviour, not a limit of the support.

**Mask swap: brain and knee PD lose in the network; on knee PDFS both mask and network cost** (kept-region PSNR, dB,
s42 / s43 / s44; each model decodes both arms' masks):

| Protocol | total (`pre − null`) | `null` network on `pre`'s mask − on its own | `pre` network on `null`'s mask − `null`/`null` | network effect, order-free | mask effect, order-free | interaction |
|---|---|---|---|---|---|---|
| brain FLAIR | −2.39 / −3.99 / −3.50 | −0.35 / −0.16 / −0.20 | −5.59 / −4.14 / −3.63 | **−3.82 / −3.98 / −3.46** | +1.42 / −0.01 / −0.03 | +3.55 / +0.32 / +0.33 |
| knee PD | −0.64 / −0.54 / −0.65 | −0.12 / −0.15 / −0.01 | −1.12 / −0.82 / −0.75 | **−0.82 / −0.61 / −0.70** | +0.18 / +0.06 / +0.04 | +0.60 / +0.43 / +0.11 |
| knee PDFS | −1.13 / −0.98 / −0.88 | −1.37 / −0.69 / −0.65 | −1.22 / −1.11 / −1.04 | **−0.49 / −0.70 / −0.64** | **−0.65 / −0.28 / −0.24** | +1.46 / +0.82 / +0.81 |

Order-free effects average over the other factor: network effect = `pre` minus `null` network, mean over both masks;
mask effect = `pre`'s minus `null`'s mask, mean over both networks; interaction = the network effect on `pre`'s mask
minus on `null`'s (> 0: each `pre` network is co-adapted to its own mask). Brain and knee PD are network-driven in
either order. On knee PDFS the split depends on the order (on `pre`'s mask the networks tie; on `null`'s the `pre`
network loses 1.0–1.2 dB), so both factors contribute (`figures/mask_swap.png`).

**On brain, `pre` hides most of its coil-image energy in the unacquired columns, and that fills the background**
(`results/why_summary.json`):

| Brain readout | `null` (s42 / s43 / s44) | `pre` (s42 / s43 / s44) | exact `pre_network` model |
|---|---|---|---|
| coil-image energy outside the acquired extent (% of Σ_c \|FFT(S_c x)\|²) | 0.03 / 0.03 / 0.04 | **82.7 / 26.7 / 90.5** | 0.05 |
| map energy outside the acquired extent (%) | 0.02 / 0.02 / 0.06 | 0.30 / **27.7** / 0.14 | 1.1 |
| background fill outside the support (mean output / mean target) | 1.09 / 1.09 / 1.07 | 0.53 / 0.39 / 0.49 | 0 |
| map coherence with the true coil images, kept region | 0.940 / 0.940 / 0.940 | 0.899 / 0.696 / 0.919 | 1 |

On knee every `pre` run has 0% outside the extent (there are no unacquired columns), fills none of the background,
and its maps are as coherent as `null`'s (PD 0.953–0.960 vs 0.957–0.961; PDFS 0.810–0.815 vs 0.810–0.814).

Why the energy fills the background: outside the support S_c x = 0, so the output there is exactly minus the
component of S_c x that lies in the unacquired columns, which the extent cut removes. A `pre` model can put signal
into the background only by building that component, an out-of-band extrapolation that takes far more energy than
the signal it paints. Seeds 42 and 44 build it in the image x, seed 43 in its maps (28% of map energy out of band,
coherence 0.70). The cut runs along columns, so its residue rings along rows: the horizontal bands across the head
and background in `figures/background_leak_example.png`.

**Where the error sits** (`results/edge_bands.json`, brain without Biograph mMR, fraction of slice max): `pre`'s
\|error\| is 1.3× `null`'s deeper than 20 px inside the support (0.023–0.025 vs 0.019) and 2.0–2.8× within 4 px of the
edge (0.028–0.039 vs 0.014). Outside the support `pre`'s brain output falls from 0.06–0.08 at the edge to 0.02–0.03
beyond 10 px (target 0.08); knee `pre` outputs exactly 0 there. On knee PD `pre`'s \|error\| equals `null`'s deeper
than 20 px and is 1.5–1.7× within 4 px of the edge (`figures/edge_profile.png`).

**Brain by scanner** (`pre` columns: mean of 3 seeds):

| Scanner | Slices | Acquired columns (share of grid) | Background outside the support (share of slice max) | `pre` energy outside the extent | `pre` background fill | `pre − null`, kept (dB) |
|---|---|---|---|---|---|---|
| 3T TrioTim | 58 | 0.61 | **0.025** | 0.59 | 0.26 | **−0.99** |
| 3T Skyra | 316 | 0.69 | 0.074 | 0.69 | 0.54 | −2.94 |
| 1.5T Aera | 154 | 0.60 | 0.100 | 0.70 | 0.33 | −3.22 |
| 3T Prisma fit | 47 | 0.70 | 0.061 | 0.68 | 0.66 | −3.27 |
| 3T Biograph mMR | 30 | **0.80** | 0.077 | 0.41 | 0.60 | **−11.93** |

The loss is smallest where there is least background to fill (TrioTim, 2.5% of max) and largest where the unacquired
band is narrowest (Biograph mMR, 20% of columns; 2 volumes), where `pre_s44` overshoots by +0.33 to +0.60 of the
slice max within 20 px inside the edge. This is consistent with the leak, not evidence for it: the pattern rests on
its two ends (TrioTim: 4 volumes, also 4 coils and a row cut, rows 0.80 acquired; Biograph mMR: 2 volumes), and the
middle three scanners do not follow the background level (Aera has the most background, 0.100, and costs about as
much as Prisma fit, 0.061). Within the other brain slices the per-slice `pre − null` kept PSNR falls as the
out-of-band energy rises in 2 of 3 seeds (Spearman −0.29 / −0.50 / −0.06, s42 / s43 / s44), and as the background
level rises (−0.25 / −0.19 / −0.33).

## Conclusions

- **Support-restricted maps cost 1.6–3.4 dB per protocol at R = 8 with the current recipe** (C3 worse in all three
  protocols, all three seeds). The cost is not only the cut tissue: on brain FLAIR it is entirely inside the support
  (−3.3 dB kept), and on knee the kept region loses 0.6–1.0 dB.
- **The learned mask changes, but not toward a lattice.** `pre` concentrates samples within 96 px of DC and drops the
  outer ring (brain beyond 128 px: 2–3% vs 7–8% of samples). That is the opposite of the one-seed pilot's shift to the
  corners. κ is at the ceiling for both arms, and the PSF side peaks do not separate them.
- **The support-restricted VarNet is fragile on some scans**: two Biograph mMR brain volumes lose 3.6–30 dB against
  `null`, worst in seed 44, with edge blow-ups inside the support. Removing them leaves brain at −2.9 dB.
- **The support is not what costs; how the `pre` models were trained around it is.** An exact `pre_network` model
  scores 57–61 dB inside the brain support and is exact inside the knee support. The trained brain `pre` models put
  27–91% of their coil-image energy into k-space columns the scan never acquired (`null`: 0.03%) and so fill 39–53%
  of the background that their zeroed maps cannot reach and the whole-image L1 loss scores. Knee has no unacquired
  columns: no leak, and a much smaller network effect (order-free −0.6 to −0.8 dB on PD; on PDFS −0.5 to −0.7 dB
  plus a mask effect of −0.2 to −0.7 dB). Brain's network effect is −3.5 to −4.0 dB.
- **Hypothesis, untested:** the leak is what costs the brain dB inside the head; its residue rings along rows from the
  edge. The scanner pattern is consistent with it (−1.0 dB where the background is faint, −11.9 dB where the
  unacquired band is narrowest, both on few volumes), but no intervention has removed the leak. The decisive test is training with the loss restricted to
  the scored region, so there is no background to fill.
- **The bounds-of-support conditioning gain cannot reach this VarNet.** Its data-consistency step works on each
  coil's k-space and never uses the maps, and for LOUPE masks the support leaves κ at its cap (C2, and the
  training-free study). The support only changes what each cascade's U-Net sees and writes, and what the output
  shows.
- The bounds-of-support argument is not refuted. LOUPE's straight-through training never moves toward a lattice, so
  the masks the support would help never arise; the test only shows that joint LOUPE training does not find one.

## Caveats

- **The diagnostics are evaluation-only and correlational.** They show that brain `pre` models leak signal through
  the extent cut and that their loss tracks the background they have to fill; they do not show that removing the leak
  would recover the dB. The diagnostics were added after the first version of this report; the frozen criteria are
  unchanged.
- The mask swap scores co-adapted pairs against mismatched ones, and the interaction is large (+0.1 to +3.6 dB), so
  any split into mask and network depends on the order; the table gives both orders and their average.
- The support-only ceiling uses exact maps and the true image. It bounds what the support alone costs, not what a
  trained model can reach (even `null`'s maps have coherence 0.94 on brain).
- The narrow-band (Biograph mMR) end of the scanner pattern rests on 2 volumes.
- **New recipe without a measured noise floor**: blue noise + warm-up + knee had not been trained before. Each arm's
  own spread is reported; `null`'s is 0.09–0.18 dB per protocol, `pre`'s brain spread is 1.6 dB (mostly the
  Biograph collapse).
- **The pilot comparison crosses four recipe changes** (cascades, draw, warm-up, data fraction), so the reversed ring
  shift and the larger gap are not attributed to any one of them.
- **C2 is uninformative at μ = 1e-3**: every LOUPE mask leaves a null direction, so κ is capped near 1,000. A smaller μ
  or a different readout (e.g. the count of eigenvalues below a threshold) would be needed to rank LOUPE masks.
- κ slices are T2 brain slices, out of distribution for these FLAIR/knee models; the LOUPE map is static, so only the
  acquired-region budget rescale depends on the slice.
- Knee PDFS SSIM is 0.776–0.778 for `null` (below the 0.80 "healthy" bar per protocol). This is the known PDFS level of
  this recipe (noise-limited 1.5T Aera scans), not specific to this experiment; pooled SSIM passes.
- 20% of the train volumes (16 brain volumes; Biograph mMR is 23 of the 339 FLAIR train volumes, and the subset's
  scanner mix was not inspected) and 40 epochs; the full-data effect is not measured.
- Figure slices were picked by the median `pre − null` difference within each protocol (and one worst case), not by
  PSNR rank as the proposal said.
- The `cut` region is small (0.3–1.3% of metric pixels), so its NMSE is pooled, not per slice.

## Figures

- `figures/pre_minus_null.png`: `pre − null` PSNR per protocol, whole metric mask vs kept region, dots = seeds.
- `figures/reconstructions.png`: target, `null_s42`, `pre_s42` (or `pre_s44`), |error| ×4 inside the metric mask, and
  the support (white) vs metric mask (grey), for the median brain, knee PD and knee PDFS slices and the Biograph failure.
- `figures/masks.png`: mean learned p per arm and their difference; mean evaluation masks; sample shares by distance
  from DC for brain and knee PD (bars = seed range).
- `figures/training_curves.png`: training loss and the trainer's val PSNR / SSIM for all 6 runs (grey = warm-up).
- `figures/edge_profile.png`: \|error\| and mean output vs target against signed distance to the support edge, per
  protocol, all seeds.
- `figures/mask_swap.png`: kept-region PSNR of the four network × mask decodes minus `null`/`null`, per protocol.
- `figures/background_leak_example.png`: the median brain slice (seed 43, −3.39 dB) at full window and at 0–0.15 of
  the slice max, with the support edge: `pre`'s horizontal bands in the background and across the head.

## Next steps

1. **Loss-region test** (training, needs a small trainer change; no such option exists on `main`): `null` and `pre`
   with the L1 loss restricted to the trainer metric mask, 3 seeds each, same recipe. Prediction if the leak is the
   cause: brain `pre`'s out-of-band energy falls below 1% and its kept-region gap shrinks to knee PD's level
   (about −0.6 dB) or less.
2. **Test bounds-of-support where it applies**: a fixed lattice or CAIPI mask (where support cut κ 693 → 5 in the
   training-free study) with a VarNet trained on `null` vs `pre_network` maps, 3 seeds; with the loss restricted as
   in 1, or the same leak will confound it.
3. **Soft support**: taper the maps at the support edge instead of zeroing them; a softer edge also narrows the leak
   path.

## Reproduce

`bash reports/sense_mask__support_maps_loupe_r8/run.sh` from the repo root. Needs the six run directories in
`/export/scratch/bkadota/sense_mask__support_maps_loupe_r8/runs/` (linked as `checkpoints/<run>` for the manifest),
the local v1 raw data, BART for κ, GPUs 0–1, and wandb access for the curves (or the cached `results/curves.csv`).
Check with `python scripts/report_manifest.py check reports/sense_mask__support_maps_loupe_r8`.
