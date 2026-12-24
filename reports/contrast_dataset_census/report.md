# Brain T2, brain T1 and knee PD / PDFS by scanner, coils and field: SNR, signal and contrast (2026-12-19)

| | |
|---|---|
| Code | results produced at `060c693` (contrast_dataset_census: T2, T1 and knee PD/PDFS strata by scanner, coils and field, with SNR and noise ceilings); branch `main` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 0 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 98 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |
| Working tree | 2 tracked files were modified when the manifest was written |

Code note: the T1 results come from `scripts/data/image_census.py` with an uncommitted change on top of `060c693`
(the T1 bright-tail rule in `tissue_rois`); `analysis.py` was also uncommitted (T1 now uses the full brain metric set). Both changes are committed in the same
commit as this report revision.

Companion of `reports/flair_dataset_census/report.md`: the same census for the other fastMRI contrasts. First version
committed 2026-12-14 (`060c693`). This revision (2026-12-19) measures brain statistics and T1 tissue classes inside
SynthStrip brain masks, and explains the knee PD / PDFS SNR gap.

## Question

How does each fastMRI contrast other than FLAIR break down by scanner, receive coils and field strength? How do
reference SNR, signal level and tissue contrast vary across those subsets? Where per-slice reconstruction scores
exist, does recon PSNR follow reference SNR? Conventions:

- **SNR** is the linearised RSS SNR of the fully sampled reference, |m| / sqrt(½ mᴴΨm / |m|²), with the coil noise
  covariance Ψ estimated from air pixels. It is a unitless ratio.
- **Noise ceiling** ("reference noise PSNR") is 20 log10(slice max / RMS noise SD inside the trainer's metric mask),
  averaged over slices. It is the PSNR a noise-free recon would score against the noisy reference, using the scorer's
  data range.
- **Images** are on the trainer's grid: readout oversampling cropped, 320 × 320, energy filter 0.2, brain row flip.
- **Statistics** are medians with interquartile ranges (IQR) across volumes.

## Runs compared

No training runs. Data, and the recon scores joined to it:

| Set | Volumes measured | Source | Recon scores joined |
|---|---|---|---|
| Brain T2 | 160 local v1 (S 80 + val 40 + test 40) of 380 in the manifest | `/export/scratch/bkadota/fastmri_raw/brain` | 20 val (the dev half of val): `Tc_free_s42` from `reports/loss_domain__loupe_sense_phase_knee_r8`. LOUPE + VarNet 6×18, R=8, coil-image L1 loss, seed 42, mean of 2 mask draws; mean over the 20 volumes 34.95 dB |
| Knee PD / PDFS | 80 + 80 local v1 of 190 + 190 | `/export/scratch/bkadota/fastmri_raw/knee` | 40 val: joint LOUPE + VarNet R=8 `J_s42/43/44` (3-seed mean) from `reports/loupe_training__seed_spread_r8`; volume mean PD 35.90, PDFS 32.30 dB |
| Brain T1 (AXT1 / AXT1PRE / AXT1POST) | all 340 / 327 / 1,236 on CoreHPC (train + val) | `~/scratch/data/fastmri/brain/data` on CoreHPC, CPU jobs | none (no T1 model exists) |

Sidecars for later analyses: `configs/datasets/fastmri_local_v1/t2_strata.csv` and `knee_strata.csv` (headers for
every manifest volume, image metrics for the local ones) and `results/t1_strata.csv` (every CoreHPC T1 volume).
Recon scores are kept apart, in `results/{knee,t2}_recon_psnr_val.csv`.

## Methods

1. **Header strata.** Read from the CoreHPC ISMRMRD header census. For T2 and knee this is
   `configs/datasets/fastmri_local_v1/census_{brain,knee}.json.gz`, joined to the manifest. For T1 it is
   `results/census_t1.json.gz`, written by `scripts/data/fastmri_header_census.py` via
   `scripts/data/corehpc_t1_census/headers.sbatch`. Script: `reports/contrast_dataset_census/analysis.py`.
2. **Image census.** Run per volume by `scripts/data/image_census.py`, which reuses the FLAIR census helpers in
   `scripts/data/flair_image_census.py`:
   - **Noise.** Ψ comes from air pixels at least 20 px outside the metric mask. A slice with fewer than 2,000 air
     pixels uses Ψ pooled over the rest of its volume (knee: 300 of 5,383 slices; brain: none).
   - **Floor correction.** Tissue intensities are corrected for the RSS noise floor: sqrt(mean(RSS²) − tr Ψ).
   - **Middle half.** Statistics use the middle half of the slices the loader keeps.
   - **Brain mask (T2, T1).** SynthStrip (the `freesurfer/synthstrip` apptainer image) runs on the RSS volume of the
     trainer grid, with voxel size from the header (0.57–0.69 mm in plane, 5 mm slices), less a 2 px rim and within
     the metric mask. The files don't record which slice end is superior, so SynthStrip runs in both slice orders and
     the larger mask wins: the wrong order gives a smaller mask (larger / smaller volume ratio 1.29–2.60 on T2,
     1.02–3.31 on T1, median 1.74 and 1.86). Every one of the 2,063 brain volumes picked the same order (first slice
     inferior).
   - **Segmentation-free region (every contrast).** Knee: the metric mask less a 3 px rim. Brain: the brain mask.
     N4 bias correction runs inside the region, then the census records the median, 90th- and 99th-percentile pixel
     SNR, q90 / q10 of the bias- and floor-corrected intensity, and the median over the loader's normalisation factor.
   - **Tissue classes (brain).** CSF / GM / WM are 3-class Otsu intensity classes of the N4-corrected, smoothed log
     image inside the brain mask, each eroded by 1 px. T2: WM < GM < CSF, and WM drops its brightest 5% (lesions).
     T1: CSF < GM < WM, and WM drops its darkest 5%. On T1 the brightest 2% of the brain (vessels, sinus,
     enhancement) is left out of the Otsu fit and of WM. Without that, on one Aera AXT1 pilot volume those pixels took
     the top class and WM was labelled GM.
3. **Brain T1 on CoreHPC.** The census ran as CPU job arrays (`scripts/data/corehpc_t1_census/`, job IDs in its
   README) in a venv that adds SimpleITK to the `dl` env. 1,903 volumes, none failed.
4. **Recon join.** Per-volume recon PSNR (mean over slices) is joined to the image metrics. The script reports
   Spearman ρ (a rank correlation) of recon PSNR with SNR, noise ceiling, coils and field, and the gap
   (noise ceiling − recon PSNR).
5. **Examples.** `render_examples.py` draws the lowest-, median- and highest-SNR volume of each scanner (brain: by WM
   SNR), with the measured region and the tissue classes overlaid.

## Results

All tables: `tables.md`. Headline numbers follow.

**Header strata.** Each contrast has a different scanner mix. Field strength is tied to scanner model everywhere,
so "1.5T vs 3T" always means "Aera (or Avanto) vs the rest".

| Set | 1.5T | 3T | Coils | Notes |
|---|---|---|---|---|
| T2, manifest 380 | Aera 90 | Skyra 155, Prisma 51, TrioTim 59, Biograph 25 | 4 (TrioTim only), 8–20 | Matches FLAIR's scanner counts by design. 3,113 census T2 left out, including **801 Avanto 1.5T (4–6 ch)**. Readout 640 on Aera, 768 on 3T |
| Knee, manifest 380 | Aera 190 | Skyra 140, Biograph 38, Prisma 12 | 15 for every volume (knee coil) | Coils and grid can't stratify: all volumes are 15 ch, 3 mm, and fill the 320 grid. Prisma has only 6 PD / 6 PDFS volumes. No TrioTim |
| T1, CoreHPC 1,903 | Aera 545, Avanto 473 | Skyra 389, TrioTim 250, Biograph 137, Prisma 109 | 2–24 | **AXT1 = Aera 286 + Skyra 54 only**. AXT1PRE has no Avanto. Avanto and TrioTim T1 are 4–6 ch. 7 volumes fall outside 4–20 ch |

T1 sequences differ by field. 1.5T (Aera, Avanto): TR ≈ 420–500 ms, TE ≈ 9.5 ms, 224–226 lines (70% grid fill).
3T: TR ≈ 250 ms, TE ≈ 2.6–3.4 ms, TI = 300 ms, 320 lines (full grid). So field, scanner, sequence and grid fill are one
confound for T1.

**Reference SNR (median pixel of the measured region) / noise ceiling (dB), by scanner** (FLAIR row = its deep-WM ROI
from the FLAIR report, not the same region):

| Class | Avanto | Aera | Skyra | Prisma | Biograph | TrioTim |
|---|---|---|---|---|---|---|
| FLAIR (deep WM) | – | 20.8 / 34.9 | 32.4 / 36.7 | 36.5 / 38.1 | 25.9 / 34.0 | 39.8 / 40.9 |
| T2 | – | 20.3 / 38.5 | 31.0 / 44.0 | 33.0 / 43.9 | 24.4 / 40.5 | 31.9 / 40.1 |
| T1 | – | 21.2 / 41.0 | 35.3 / 37.3 | – | – | – |
| T1PRE | – | 23.5 / 41.3 | 33.1 / 39.7 | 34.5 / 40.5 | 27.6 / 38.6 | 30.3 / 37.3 |
| T1POST | 25.2 / 40.3 | 24.7 / 42.5 | 35.4 / 41.8 | 37.7 / 43.0 | 28.9 / 40.6 | 31.7 / 40.0 |
| Knee PD | – | 24.1 / 39.2 | 44.4 / 43.5 | 43.1 / 43.2 | 38.9 / 43.4 | – |
| Knee PDFS | – | 6.1 / 31.5 | 11.0 / 35.6 | 11.9 / 36.0 | 9.6 / 34.8 | – |

Volumes per cell are in `tables.md` §3. Readings:

- **Field and scanner.** 1.5T Aera has the lowest SNR in every contrast: 0.60–0.71× Skyra for brain (T1 0.60, T2 0.65,
  FLAIR 0.64, T1POST 0.70, T1PRE 0.71) and 0.54–0.55× for knee. Avanto T1POST matches Aera (25.2 vs 24.7).
- **Biograph mMR** (the PET-MR) is the lowest of the 3T scanners in every contrast.
- **The noise ceiling tracks SNR only within a contrast.** On T1, Aera has the lowest SNR but the highest ceiling.
  The ceiling's data range is the slice maximum, and slice peak / loader norm is 2.46 on Aera AXT1 against 1.56 on
  Skyra AXT1. Hypothesis, untested (where the peak pixel lies was not recorded): the T1 slice peak is scalp fat, which
  the 1.5T T1 sequence (TE ≈ 9.5 ms, TR ≈ 420 ms) makes much brighter than brain.

**Knee PD vs PDFS: fat suppression, not field.** Ratios of per-protocol medians (`tables.md` §2):

| Ratio of medians | Noise SD per coil | Median signal | Pixel SNR, median | Pixel SNR, 90th pct | Pixel SNR, 99th pct |
|---|---|---|---|---|---|
| Skyra 3T / Aera 1.5T, PD | 0.83 | 1.82 | 1.84 | 1.92 | 1.81 |
| Skyra 3T / Aera 1.5T, PDFS | 0.78 | 1.50 | 1.81 | 1.68 | 1.73 |
| PD / PDFS, Aera | 1.13 | 4.66 | 3.95 | 3.13 | 3.29 |
| PD / PDFS, Skyra | 1.19 | 5.66 | 4.03 | 3.58 | 3.46 |
| PD / PDFS, Prisma (4 + 3 vol) | 1.18 | 5.04 | 3.63 | 3.94 | 2.77 |
| PD / PDFS, Biograph (6 + 11 vol) | 1.19 | 6.10 | 4.06 | 4.60 | 4.64 |

The knee field effect is 1.7–1.9× in SNR for both protocols. The 4× gap is between protocols on the same scanner and the
same 15-channel knee coil, with near-identical headers (TR 2,600–3,000 ms, TE 27–33 ms). Noise differs by under 20%,
so the gap is signal: the median signal is 4.7–6.1× lower on PDFS. Fat suppression nulls marrow and subcutaneous fat,
most of the knee cross-section. Even the brightest 1% of pixels, fat on PD and fluid on PDFS, differ by 2.8–4.6×. A
median-pixel SNR therefore compares different tissues across PD and PDFS. Comparisons across scanners within one
protocol are like for like.

**Coils.** Coil count doesn't raise SNR within a scanner. Spearman ρ(SNR, coils) within a scanner runs from −0.43 to
+0.15 (T2: Skyra −0.32, Aera −0.27; T1PRE: Skyra −0.43; T1POST: −0.25 to +0.15; T1: −0.09 to −0.04). On T2 Skyra,
16 ch gives a higher WM SNR than 20 ch: 24.0 [21.0, 25.3] against 20.2 [18.2, 22.8]. Pooled over scanners, ρ takes
either sign (T2 −0.21, T1POST +0.28). That is scanner mix: the 4–6 ch volumes are TrioTim (3T) and Avanto (1.5T). As
for FLAIR, coil count is a proxy for scanner, not an SNR factor.

**Brain tissue contrast** (N4-corrected, inside the brain mask; median [IQR]):

| Scanner | T2 WM SNR | T2 GM / WM | T2 CSF / WM | T1PRE WM SNR | T1PRE GM / WM | T1POST GM / WM | T1 (AXT1) GM / WM |
|---|---|---|---|---|---|---|---|
| Avanto 1.5T | – | – | – | – | – | 0.80 [0.78, 0.83] | – |
| Aera 1.5T | 15.1 [13.0, 17.0] | 1.58 [1.52, 1.63] | 2.80 [2.61, 2.97] | 26.0 [22.9, 28.4] | 0.75 [0.74, 0.77] | 0.81 [0.78, 0.84] | 0.80 [0.77, 0.85] |
| Skyra | 22.7 [19.8, 25.0] | 1.89 [1.76, 1.98] | 3.94 [3.60, 4.24] | 36.1 [33.8, 39.6] | 0.80 [0.77, 0.81] | 0.84 [0.81, 0.87] | 0.78 [0.75, 0.80] |
| Prisma | 23.3 [22.2, 24.6] | 1.93 [1.78, 2.04] | 4.04 [3.79, 4.22] | 38.0 [36.0, 41.5] | 0.79 [0.78, 0.81] | 0.84 [0.81, 0.86] | – |
| Biograph | 18.7 [16.8, 20.4] | 1.61 [1.56, 1.76] | 3.05 [2.84, 3.44] | 30.5 [29.4, 31.3] | 0.80 [0.77, 0.82] | 0.84 [0.81, 0.85] | – |
| TrioTim | 24.0 [22.3, 26.2] | 1.54 [1.48, 1.60] | 2.62 [2.53, 2.84] | 33.0 [31.7, 34.5] | 0.78 [0.76, 0.79] | 0.81 [0.79, 0.83] | – |

- **T2.** GM/WM and CSF/WM are highest on Skyra and Prisma (1.89–1.93 and 3.9–4.0) and lower on Aera, Biograph and
  TrioTim (1.54–1.61 and 2.6–3.1). TrioTim has high SNR but the least contrast. The ordering follows echo time, not
  field: Skyra and Prisma use TE 113 ms (TR 6.2–6.4 s), against TE 102–107 ms elsewhere. Longer TE gives more T2
  weighting. This is an association across 5 scanners, not a within-scanner test.
- **T1.** GM/WM is 0.75–0.84 and CSF/WM 0.48–0.59 in every series and scanner (`tables.md` §2). The spread between
  scanners (≤ 0.09 in GM/WM) is small next to T2's (0.39). T1POST runs 0.03–0.05 higher than T1PRE on the same
  scanner. Aera T1PRE has the lowest GM/WM (0.75). The 1.5T spin echo (TE 9.4 ms) and the 3T sequence (TI 300 ms)
  give similar GM/WM.

**Reconstruction PSNR against the reference** (`figures/recon_psnr_vs_ceiling.png`):

| Set | Spearman ρ, recon PSNR vs noise ceiling | ρ vs SNR | Ceiling − recon PSNR, median by scanner |
|---|---|---|---|
| Knee (40 val, 3 seeds) | +0.97 | +0.80 (median pixel) | PDFS: Aera −0.35, Skyra 1.44, Prisma 1.53, Biograph 1.88 dB. PD: Aera 3.22, Skyra 6.42, Prisma 5.77 dB |
| Brain T2 (20 val, 1 seed) | +0.94 | +0.66 (WM) | Aera 5.59, Skyra 7.60 dB (Prisma, TrioTim n = 1) |

As for FLAIR (ρ = +0.90), recon PSNR ranks volumes almost exactly as the reference noise does.

- **Knee PDFS on Aera sits on the noise line.** These volumes score at or slightly above their noise ceiling (gap
  −0.35 dB). At R = 8 the sampled lines carry the reference noise exactly, so error can fall up to about 0.6 dB
  (10 log10(8/7)) below the noise. These volumes are noise-limited: their PSNR measures the reference noise, not the
  recon.
- **High-SNR volumes have the most headroom.** The gap grows with SNR (knee ρ(gap, SNR) = +0.93; T2 +0.77). The
  high-SNR 3T PD and T2 volumes are 6–8 dB below their noise ceiling. That is where recon or mask changes can show.

## Conclusions

- **Report by scanner and protocol.** Every contrast has a field ↔ scanner confound: 1.5T is Aera (plus Avanto for
  T1POST and the unused T2). For T1 the sequence and grid fill change with field too. Knee coils carry no information
  (always 15). For brain contrasts, coil count is a scanner proxy, not an SNR factor: within-scanner ρ(SNR, coils) is
  −0.43 to +0.15.
- **The field effect on SNR is 1.4–1.9×.** Aera 1.5T has the lowest SNR in every contrast: 0.60–0.71× Skyra for
  brain and 0.54–0.55× for knee.
- **The 4× knee PD / PDFS SNR gap is fat suppression, not noise.** Same coil, near-identical headers and noise within
  20%; the median signal is 4.7–6.1× lower on PDFS. Don't compare median-pixel SNR across PD and PDFS.
- **Recon PSNR follows reference noise in every contrast measured.** ρ = +0.97 knee, +0.94 T2, +0.90 FLAIR. The usable
  headroom is in high-SNR 3T volumes: 6–8 dB below the ceiling for PD and T2, 1.4–1.9 dB for 3T PDFS. On Aera PDFS,
  differences between methods are mostly differences in reproducing noise.
- **The noise ceiling is set by the brightest pixel, not by brain SNR.** On T1 a scanner's ceiling is inverted
  against its brain SNR. Hypothesis, untested: the brightest pixel is scalp fat, and brain T1 recon PSNR would rank
  scanners by scalp-fat brightness rather than brain SNR.
- **Tissue contrast varies by scanner on T2, not on T1.** T2 GM/WM follows TE (1.54–1.93). T1 GM/WM is 0.75–0.84 on
  every scanner and series.

## Caveats

- **Tissue classes are intensity classes.** The class next to WM takes a share of cortex: on T2 the CSF class takes
  bright cortex, on T1 it takes dark cortex. CSF/WM is a CSF + GM mixture, and GM/WM is approximate on both. WM
  ratios and the segmentation-free columns are the robust ones. FLAIR (geometric ROIs) and T2 / T1 (intensity
  classes) ratios are not measured the same way.
- **Post-hoc choices.** Thresholds were picked after looking at pilot volumes: 2 px brain rim, 3 px knee rim, 2,000 air
  pixels, 3 classes, and the 2% T1 bright tail (chosen on one Aera AXT1 volume, then checked visually on 2 volumes
  per scanner per T1 series). Brain-mask quality was checked visually on 1 T2 volume per scanner and on the example
  figures, not against manual masks.
- **Slice order.** The larger-mask rule decides the slice order. 7 of 1,903 T1 volumes had a mask-volume ratio below
  1.2 (the two orders nearly agree); all volumes picked the same order, consistent with the files storing slices
  inferior to superior.
- **Knee noise has no readout-band check.** The knee fills its oversampled readout, so there is no noise-only band
  and `band_over_air` is NaN. One consistency check exists: Aera PDFS recon sits 0.35 dB above its noise ceiling,
  inside the 0.58 dB data-consistency bound. If Ψ were badly overestimated, the recon would land well beyond that
  bound. For brain, band / air is 0.90 (T2) and 0.89 (T1) median, consistent with the FLAIR census.
- **Flagged T1 volumes, none excluded.**
  - 2 Aera volumes (`file_brain_AXT1_202_2020412`, `file_brain_AXT1POST_202_6000322`) have noise coherence 0.73–0.79
    (median 0.16) and WM SNR 2.5–3.9: likely corrupted noise or interference.
  - 4 volumes have GM/WM outside 0.6–1.0, and the CSF class covers up to 60% of the brain on one Aera AXT1
    (`file_brain_AXT1_202_2020559`; median 12%).
  - Large lesions break the classes: on `file_brain_AXT1_202_2020181` (enhancing lesions, `figures/examples_T1.png`)
    most of the WM is labelled GM. These are patient scans, so such volumes are spread through every stratum; the
    medians are robust to them, single-volume tissue ratios are not.
- **Recon joins are thin.**
  - T2: one seed of a non-default loss arm (coil-image L1), 20 volumes, 4 scanners with n ≥ 1.
  - Knee: 40 volumes. Biograph PD has no val volume.
  - No T1 recon model exists.
- **Uncommitted code.** The T1 results come from `scripts/data/image_census.py` with the T1 bright-tail change, which
  was uncommitted when they were produced (see the provenance block) and is committed with this report. T2 and knee results are unaffected by that
  change (it applies to T1 only).

## Figures

- `figures/cross_contrast_snr.png`: median reference SNR and noise ceiling per contrast × scanner.
- `figures/recon_psnr_vs_ceiling.png`: recon PSNR against noise ceiling, knee (3 seeds) and T2 (1 seed), with the
  identity line.
- `figures/t2_by_scanner.png`, `t1_by_scanner.png`, `t1pre_by_scanner.png`, `t1post_by_scanner.png`,
  `knee_pd_by_scanner.png`, `knee_pdfs_by_scanner.png`: per-volume metrics by scanner (bar = median).
- `figures/examples_T2.png`, `examples_T1.png`, `examples_T1PRE.png`, `examples_T1POST.png`: lowest-, median- and
  highest-WM-SNR volume per scanner, with the brain mask (yellow) and the CSF (blue) / WM (green) / GM (orange)
  classes.
- `figures/examples_PD.png`, `examples_PDFS.png`: the same for knee, by median pixel SNR, with the measured region.

## Next steps

1. Score recon PSNR with a brain-only data range (for example the 99.9th percentile inside the brain mask). Test
   whether the T1 ceiling inversion goes away and whether scanner rankings change.
2. Compare knee PD and PDFS on a matched tissue (muscle or cartilage) instead of the median pixel, if a
   protocol-independent SNR is needed.
3. Stratify future knee results by protocol × scanner, and flag noise-limited volumes (ceiling − recon < 1 dB: Aera
   PDFS) so they don't dominate mean-PSNR comparisons.
4. Recheck FLAIR's geometric ROIs against SynthStrip masks, and add the 801 Avanto T2 and the Avanto T1POST volumes as
   an out-of-distribution 1.5T 4–6 ch stratum when testing scanner routing.

## Reproduce

`bash reports/contrast_dataset_census/run.sh` from the repo root. It is CPU only and needs the local fastMRI v1
volumes in `/export/scratch/bkadota/fastmri_raw`, apptainer, and the SynthStrip image at
`/export/scratch/bkadota/tools/synthstrip/synthstrip.sif` (`apptainer pull synthstrip.sif
docker://freesurfer/synthstrip:latest`). The T1 parts run on CoreHPC following
`scripts/data/corehpc_t1_census/README.md`. Check with
`python scripts/report_manifest.py check reports/contrast_dataset_census`.
