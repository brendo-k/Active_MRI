# What is in the FLAIR set, by scanner, coils and field, and how SNR and contrast differ between those subsets (2026-12-10)

| | |
|---|---|
| Code | results produced at `df93298` (AGENTS.md: document the volume viewer tool); branch `main` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 0 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 12 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |
| Working tree | 1 tracked files were modified when the manifest was written |

## Question

What acquisition subsets make up the fastMRI FLAIR data we train on (scanner model, field strength, coil count, matrix),
and how do the subsets differ in SNR, signal intensity and tissue contrast (cortex vs white matter, CSF suppression)?
The aim is a standard set of strata for future per-subset analysis. A per-volume sidecar, `configs/datasets/fastmri_local_v1/flair_strata.csv` (headers for all 419 volumes; image
statistics for the 160 local ones; no model results), lets any analysis join these strata by `file`.

Conventions:
- SNR is a unitless amplitude ratio.
- Intensity ratios are unitless.
- PSNR is in dB.
- "Grid fill" is the fraction of the 320 x 320 training grid that holds acquired k-space.

## Runs compared

No new training. Reconstruction PSNR comes from the existing joint LOUPE + VarNet models in
`reports/loupe_training__seed_spread_r8/report.md`:
- runs `J_s42`, `J_s43` and `J_s44`, R=8, 6 cascades, 100 epochs, trained on FLAIR + knee tier S;
- each scored on its own masks, under the apodized metric mask;
- pooled FLAIR PSNR 33.77–33.85 dB over the three seeds.

Here PSNR is the 3-seed mean per slice, averaged over each volume's slices: 40 val volumes, 605 slices.

## Methods

1. **Header strata** (`reports/flair_dataset_census/analysis.py`): the 419 FLAIR rows of
   `configs/datasets/fastmri_local_v1/manifest.csv`, joined to the ISMRMRD header census (`census_brain.json.gz`) for
   TE, slice thickness, site and coil name. The 32 census FLAIR volumes left out of the manifest are listed separately.
2. **Image statistics** (`scripts/data/flair_image_census.py`). These use the 160 local volumes (tier S 80, val 40,
   test 40), whose scanner mix matches the manifest within 2 percentage points. Each slice that survives the loader's
   energy filter is taken on the training grid: readout crop, then 320 x 320.
   - **Noise covariance Ψ** (coils x coils) comes from air pixels at least 20 px outside the trainer's metric mask
     (about 40k px per slice). Cross-check: the readout band just outside the cropped FOV gives a median 0.92 of the
     air estimate (range 0.60–0.95). The band reads slightly low because of the anti-alias filter roll-off.
   - **SNR map** of the RSS image, linearised: SNR = |m| / sqrt(½ mᴴΨm / |m|²), where m is the coil-image vector.
     This accounts for coil noise correlation.
   - **Brain mask:**
     - Otsu threshold on the smoothed log image inside the head.
     - A 5 px erosion cuts the brain off from the scalp.
     - Every solid component at least 30% the size of the largest is kept, so both hemispheres survive when the falx
       splits them. The scalp ring is excluded because its area is less than 0.7 of its hole-filled area.
     - The mask is then dilated back, closed and hole-filled.
   - **Tissue ROIs**, on the middle 50% of the kept slices:
     - N4 bias correction comes first.
     - CSF is the smoothed (σ = 1.5 px) corrected intensity below ⅓ of the brain median, eroded by 1 px.
     - Cortex is the ribbon 1–5 px inside the brain edge, minus CSF (below ½ of the median).
     - Deep WM is ≥ 20 px (about 14 mm) from the edge and ≥ 3 px from CSF, with its brightest 5% dropped to exclude
       lesions.

     Intensity-only Gaussian mixtures were tried first. They failed because the FLAIR GM/WM histogram is not bimodal.
   - **Tissue signal** is corrected for the RSS noise floor: sqrt(max(mean(RSS²) − tr Ψ, 0)).
     - "Raw RSS" ratios skip this correction.
     - "N4" ratios also divide each ROI by its mean N4 bias field. The ROIs are radial (edge vs depth), which is the
       axis along which receive and transmit bias vary.
     - "Floor from band noise" rescales Ψ by the band/air ratio, as a sensitivity check.
     - "Noise floor / WM" = sqrt(tr Ψ) / WM signal. A raw CSF/WM near this value means CSF can't be told apart from noise.
   - **Other quantities:**
     - WM SNR = WM signal / median noise SD in WM.
     - Cortex–WM CNR = (cortex − WM) / WM noise SD.
     - "WM / loader norm" is WM intensity after the loader's per-slice normalisation, i.e. divided by the max of the
       RSS of the central 10 x 10 k-space.
     - "Noise ceiling" = per slice 20 log10(slice max / RMS noise SD in the metric mask), averaged over slices. This
       uses the scorer's data range (slice max) and the scorer's mask, so it is the PSNR a perfect reconstruction would
       score if its only error were the reference's own noise.
3. **Grouping and correlation** (`reports/flair_dataset_census/analysis.py`; example figure by
   `reports/flair_dataset_census/render_examples.py`):
   - medians [IQR] by scanner, coil group and within-scanner factors;
   - Spearman ρ between per-volume features (160 volumes);
   - recon PSNR against the features (40 val volumes, `recon_psnr_val.csv`).

## Results

### Composition: the factors are confounded

| field | model | site(s) | coils | readout | acquired PE lines | grid fill | TE (ms) | volumes (train / val / test) |
|---|---|---|---|---|---|---|---|---|
| 1.5T | Aera | 3 NYU sites | 12–20 (mostly 16, 20) | 512 or 640 | 160–256 (median 198) | 0.40–0.73 | 86–96 | 78 / 10 / 11 |
| 3T | Skyra | CBI + TH | 12–20 (16, 20) | 640 | 184–224 | 0.57–0.70 | 81–126 | 134 / 21 / 15 |
| 3T | Prisma_fit | CBI | 16, 20 | 640 | 224 | 0.70 | 81 | 47 / 3 / 6 |
| 3T | Biograph_mMR (PET-MR) | CBI | 8–16 (mostly 12, 14) | 640 | 256 | 0.80 | 90 | 23 / 2 / 3 |
| 3T | TrioTim | Clinical Cancer Ctr | 4–6 | 512 | 170–221 | 0.42–0.55 | 76–78 | 57 / 4 / 5 |

- Every volume is Siemens TSE "AX FLAIR_FBB" with TR 9000 ms, TI 2500 ms and refocusing flip 150°.
- Slice thickness is 5 mm except 14 manifest volumes at 3 mm (Skyra 9, Aera 5).
- **1.5T means Aera:** field strength cannot be separated from scanner.
- **TrioTim** is also the only 4–6-coil subset, is 512-readout only, and comes from one site.
- **Out of the manifest:** of the 32 census FLAIR volumes left out, 5 failed coil QC (one 2-ch TxRx head coil, one
  Body_18, three 24-ch) and 27 are unused official-val volumes.
- Full tables are in `tables.md`.

### Image statistics by scanner (160 local volumes, median [IQR])

| field | model | n | WM SNR | cortex–WM CNR | cortex / WM raw | cortex / WM N4 | CSF / WM raw RSS | noise floor / WM | CSF / WM floor-corrected | WM / loader norm | noise ceiling (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.5T | Aera | 40 | 20.8 [16.4, 25.8] | 4.0 [2.3, 5.3] | 1.21 [1.13, 1.25] | 1.09 [1.05, 1.12] | 0.27 [0.24, 0.29] | 0.25 [0.21, 0.30] | 0.11 [0.06, 0.16] | 0.75 [0.69, 0.78] | 34.9 [33.1, 36.3] |
| 3T | Skyra | 68 | 32.4 [28.1, 34.9] | 3.0 [1.3, 4.8] | 1.09 [1.05, 1.14] | 1.04 [1.01, 1.07] | 0.19 [0.18, 0.22] | 0.14 [0.13, 0.15] | 0.15 [0.12, 0.19] | 0.82 [0.78, 0.86] | 36.7 [35.5, 38.5] |
| 3T | Prisma_fit | 20 | 36.6 [31.8, 40.5] | 4.2 [2.4, 5.8] | 1.11 [1.07, 1.15] | 1.06 [1.04, 1.10] | 0.20 [0.19, 0.23] | 0.12 [0.11, 0.13] | 0.18 [0.14, 0.20] | 0.85 [0.83, 0.89] | 38.1 [36.4, 39.8] |
| 3T | Biograph_mMR | 10 | 25.9 [22.7, 26.8] | 2.3 [0.4, 2.9] | 1.10 [1.02, 1.12] | 1.05 [1.00, 1.06] | 0.20 [0.18, 0.23] | 0.16 [0.14, 0.18] | 0.12 [0.10, 0.13] | 0.80 [0.78, 0.82] | 34.0 [33.6, 34.4] |
| 3T | TrioTim | 22 | 39.9 [38.5, 43.4] | 2.3 [0.7, 3.1] | 1.06 [1.02, 1.08] | 1.03 [1.00, 1.05] | 0.20 [0.18, 0.21] | 0.06 [0.06, 0.06] | 0.20 [0.18, 0.22] | 0.86 [0.83, 0.88] | 40.9 [40.3, 41.4] |

- **SNR:** 1.5T Aera has about 0.6x the WM SNR of 3T Skyra/Prisma.
- **Cortex/WM contrast:** 1.5T stays highest after N4, but the gap shrinks: raw 1.21 vs 1.06–1.11, N4 1.09 vs
  1.03–1.06. Roughly half of the raw difference follows the bias field.
- **CSF at 1.5T** sits at the RSS noise floor: raw CSF/WM 0.27 against a floor of 0.25. 29 of 40 Aera volumes have
  raw CSF within 1.2x of the floor, and 7 come out at 0 after correction. At 1.5T, CSF suppression cannot be measured.
- **CSF at 3T** (Prisma, TrioTim) can be measured: floor-corrected CSF/WM is 0.18–0.20, with the floor at 0.06–0.12.
- **Band-noise sensitivity:** rescaling the floor by the band/air ratio moves CSF/WM by ≤ 0.02, so the CSF numbers
  don't depend on that choice.

### Within-scanner contrasts (one factor at a time)

| contrast | n | WM SNR | cortex / WM N4 | CSF / WM corrected | noise ceiling (dB) |
|---|---|---|---|---|---|
| Skyra 16 ch | 33 | 32.4 [28.0, 35.1] | 1.05 | 0.15 | 36.7 |
| Skyra 20 ch | 32 | 32.5 [27.9, 34.0] | 1.02 | 0.13 | 37.4 |
| Aera 640 readout (0.69 mm rows) | 27 | 17.5 [15.7, 21.9] | 1.09 | 0.10 | 33.8 |
| Aera 512 readout (0.86 mm rows; 256 rows on the grid) | 13 | 27.6 [23.7, 30.4] | 1.09 | 0.12 | 37.2 |

- **Coils:** 16 vs 20 coils on the same scanner leaves WM SNR unchanged.
- **Pixel size:** on Aera, the 512-readout volumes have 1.25x larger rows and 1.6x the WM SNR, with the same contrast.
  The 512 Aera volumes also come mostly from different sites (LOC, TH).
- **Slice thickness** can't be tested locally: only 1 local Skyra volume is 3 mm.

### Correlations (160 local volumes, Spearman ρ)

| | WM SNR | cortex / WM raw | cortex / WM N4 | CSF / WM corrected | CSF / WM raw | WM / loader norm |
|---|---|---|---|---|---|---|
| field (T) | +0.61 | −0.45 | −0.33 | +0.33 | −0.54 | +0.50 |
| TE (ms) | −0.70 | +0.42 | +0.29 | −0.41 | +0.43 | −0.52 |
| coils | −0.31 | +0.22 | +0.11 | −0.30 | +0.16 | −0.19 |

- **Field and TE** dominate SNR and contrast. They are strongly correlated with each other (ρ = −0.68).
- **Coil count** has a weak negative correlation with SNR. Within a scanner it disappears, so the across-scanner
  correlation comes from the 4-coil TrioTim.
- **Normalised intensity:** what the network sees as WM intensity after normalisation also tracks field strength.
  It is 0.75 at 1.5T vs 0.80–0.86 at 3T.

### Reconstruction PSNR by subset (40 val volumes, joint LOUPE + VarNet R=8, 3-seed mean)

| field | model | n | recon PSNR (dB) | WM SNR | noise ceiling (dB) | ceiling − recon (dB) |
|---|---|---|---|---|---|---|
| 1.5T | Aera | 10 | 31.9 [29.9, 33.5] | 16.6 | 34.8 | 2.6 |
| 3T | Skyra | 21 | 32.9 [32.1, 33.6] | 32.4 | 36.3 | 3.2 |
| 3T | Prisma_fit | 3 | 34.7 | 36.1 | 39.8 | 4.2 |
| 3T | Biograph_mMR | 2 | 32.8 | 26.7 | 36.2 | 3.3 |
| 3T | TrioTim | 4 | 34.6 | 38.9 | 40.7 | 6.1 |

| feature | ρ with recon PSNR | p |
|---|---|---|
| noise ceiling | +0.90 | <0.001 |
| WM SNR | +0.51 | 0.001 |
| field | +0.33 | 0.04 |
| grid fill | +0.03 | 0.87 |
| coils | −0.06 | 0.72 |
| cortex / WM raw | −0.01 | 0.95 |

- **Noise ceiling:** per-volume recon PSNR follows the reference's own noise ceiling (ρ = +0.90). Both use the slice
  max, so part of this is built in.
- **Gap to the ceiling:** the gap, which cancels the peak, still rises with SNR (ρ = +0.66, p < 0.001).
  - Low-SNR volumes reconstruct within about 2.6 dB of their ceiling, so the noisy reference limits their PSNR.
  - High-SNR volumes sit about 6 dB below theirs.
  - The gap also falls with coil count (ρ = −0.40, p = 0.01), again driven by the 4-coil TrioTim.
- **Grid fill and contrast** do not predict PSNR.
- **SNR-matched field effect:** after fitting PSNR on ln(WM SNR) and grid fill (+2.7 dB per e-fold SNR, R² = 0.27),
  the 1.5T residual is −0.14 dB. On this sample, the 1.5T deficit is about what its SNR predicts.

## Conclusions

- **Strata:** FLAIR has five effective strata: 1.5T Aera, 3T Skyra, Prisma, Biograph and TrioTim. Scanner model is the
  natural stratum because field, site, coil count and matrix are nested inside it. Add readout (512/640) inside Aera.
- **Field:** 3T against 1.5T is the biggest physical split. 3T has 1.6x the WM SNR. 1.5T keeps more cortex/WM contrast
  after N4 (1.09 vs 1.03–1.06), but about half of the raw contrast difference is bias field.
- **Coil count does not matter** for image SNR within a scanner (Skyra 16 vs 20 ch). It is not a useful stratum by
  itself, except that the 4–6 ch TrioTim subset is distinct as a whole.
- **Pixel size (readout 512 vs 640) changes SNR by 1.6x** within Aera.
- **Recon PSNR differences between subsets mostly track the reference's noise level.** Report SNR or the noise
  ceiling beside per-subset PSNR. Hypothesis, untested: apparent per-subset adaptivity gains could reflect how noisy
  the reference is rather than anatomy or hardware.
- **CSF/WM needs the noise-floor correction.** At 1.5T it is unmeasurable against the noise floor; on raw RSS,
  1.5T would look poorly suppressed.

## Caveats

- **ROI geometry is crude.**
  - The cortex ribbon partial-volumes with sulcal CSF and the brain edge.
  - Deep WM can include deep GM on lower slices.
  - Lesions above the 95th percentile are excluded only roughly.
  - Thresholds (½ and ⅓ median, 1–5 px, 20 px, solidity 0.7) were chosen after looking at about 25 overlays. They
    were checked visually (`figures/examples_by_scanner.png`), not against a reference segmentation.
  - The middle 50% of kept slices sits mostly above the ventricles, so CSF comes from few pixels: 6 volumes (5 Aera,
    1 Skyra) have an empty CSF core.
- **N4 is not ground truth either.** It can absorb real radial contrast, so the raw and N4 cortex/WM bracket the true
  value. They don't settle it.
- **Brain-mask failures:** 23 of 1,239 middle slices (18 volumes) still have a one-sided mask (hemisphere balance
  below 0.6; column `one_sided_slices`).
- **Noise estimate:** the air estimate assumes ghost-free air. A few 4-coil TrioTim volumes have band/air at
  0.62–0.77, suggesting ghosting in the air, which would underestimate their SNR. TrioTim already has the highest SNR,
  so the ranking holds.
- **Recon join is small:** 40 val volumes, with 2–4 volumes for Prisma, Biograph and TrioTim. It uses one model
  family (joint LOUPE + VarNet, FLAIR+knee tier S).
- **Uncommitted code:** the scripts were uncommitted when the results were produced, so the manifest records
  `df93298` plus a dirty tree. `scripts/report_manifest.py` also got a guard for a missing `checkpoints/` directory.
- **No runs to list:** `report_manifest.py check` flags "manifest lists no runs", because no checkpoint was used. The
  recon PSNR comes from the cached per-slice scores in `reports/loupe_training__seed_spread_r8/full.per_slice.npz`.
- **Signal intensity** is reported only as ratios and after the loader's normalisation. Raw receiver units are
  arbitrary across scanners.

## Figures

- `figures/metrics_by_scanner.png`: per-volume strip plots by scanner of SNR, CNR, cortex/WM (raw and N4), CSF/WM (corrected, raw) against the noise floor, normalised intensity and noise ceiling.
- `figures/metrics_by_coil_group.png`: the same by coil group.
- `figures/snr_vs_coils.png`: WM SNR against receive channels, coloured by scanner.
- `figures/recon_psnr_vs_snr.png`: val recon PSNR against WM SNR, noise ceiling and grid fill.
- `figures/examples_by_scanner.png`: lowest-, median- and highest-SNR volume per scanner, with brain mask and ROIs.

## Next steps

1. **Group future validation by stratum.** Report scanner (5 levels) and readout beside pooled numbers by joining
   `flair_strata.csv` on `file`, and add the noise ceiling or WM SNR as a covariate.
2. **Use a less noise-bound PSNR target.** Score against a denoised or SNR-matched reference, or report "ceiling −
   recon", so subset comparisons are not dominated by reference noise.
3. **Test slice thickness and site:** rerun the image census on CoreHPC tier F (339 FLAIR) to get enough 3 mm and
   per-site volumes.
4. **Same census for T2 and knee:** knee is PD/PDFS x 1.5T/3T.

## Reproduce

`bash reports/flair_dataset_census/run.sh`: CPU only, about 25 min for the image census with 24 workers. It needs the
local FLAIR raw files in `/export/scratch/bkadota/fastmri_raw/brain` and `reports/loupe_training__seed_spread_r8/full.per_slice.npz`.
Check with `python scripts/report_manifest.py check reports/flair_dataset_census`.
