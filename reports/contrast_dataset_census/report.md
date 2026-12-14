# Brain T2, brain T1 and knee PD / PDFS by scanner, coils and field: SNR, signal and contrast (2026-12-11)

| | |
|---|---|
| Code | results produced at `c9596c2` (flair_dataset_census: FLAIR strata by scanner, coils and field, with SNR and tissue contrast); branch `main` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 0 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 98 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

Code note: `scripts/data/image_census.py`, `scripts/data/corehpc_t1_census/` and this folder's scripts were written on top
of `c9596c2` and were uncommitted at the time of writing.

Companion of `reports/flair_dataset_census/report.md`: the same census for the other fastMRI contrasts.

**Status note (added 2026-12-14 at commit time).** After this text was written (12-11 15:07 PST), SynthStrip was
installed (`/export/scratch/bkadota/tools/synthstrip/synthstrip.sif`) and the T2 census was rerun with SynthStrip brain
masks (`scripts/data/image_census.py`, 12-11 17:56); `analysis.py` then regenerated `tables.md` and the figures. The
deep-region T2 results are kept in `results/deep_region_run/`. `tables.md` is authoritative. In the text below, the T2
SNR row of the scanner table is updated (+0.9 to +2.6 to the SNR, noise ceilings unchanged); other T2 statements that
describe the deep region, and the remarks that SynthStrip is not installed, predate the rerun. Knee and T1 rows are
unchanged.

## Question

How does each fastMRI contrast other than FLAIR break down by scanner, receive coils and field strength? How do
reference SNR, signal level and tissue contrast vary across those subsets? Where per-slice reconstruction scores
exist, does recon PSNR follow reference SNR? Conventions:

- **SNR** is the linearised RSS SNR of the fully sampled reference, |m| / sqrt(½ mᴴΨm / |m|²), with the coil noise
  covariance Ψ estimated from air pixels.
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
| Brain T1 (AXT1 / AXT1PRE / AXT1POST) | all 340 / 327 / 1236 on CoreHPC (train + val) | `~/scratch/data/fastmri/brain/data` on CoreHPC, CPU jobs | none (no T1 model exists) |

Sidecars for later analyses: `configs/datasets/fastmri_local_v1/t2_strata.csv` and `knee_strata.csv`, which hold the
headers for every manifest volume and the image metrics for the local ones, and `results/t1_strata.csv`, which holds
every CoreHPC T1 volume. Recon scores are kept apart, in `results/{knee,t2}_recon_psnr_val.csv`.

## Methods

1. **Header strata.** Read from the CoreHPC ISMRMRD header census. For T2 and knee this is
   `configs/datasets/fastmri_local_v1/census_{brain,knee}.json.gz`, joined to the manifest. For T1 it is
   `results/census_t1.json.gz`, newly written by `scripts/data/fastmri_header_census.py` via
   `scripts/data/corehpc_t1_census/headers.sbatch`. Scripts: `reports/contrast_dataset_census/analysis.py`.
2. **Image census.** Run per volume by `scripts/data/image_census.py`, which reuses the FLAIR census helpers in
   `scripts/data/flair_image_census.py`:
   - **Noise.** Ψ comes from air pixels at least 20 px outside the metric mask. A slice with fewer than 2,000 air
     pixels uses Ψ pooled over the rest of its volume (knee: 300 of 5,383 slices).
   - **Floor correction.** Tissue intensities are corrected for the RSS noise floor: sqrt(mean(RSS²) − tr Ψ).
   - **Middle half.** Statistics use the middle half of the slices the loader keeps.
   - **Segmentation-free region (every contrast).** Knee: the metric mask less a 3 px rim. Brain: the *deep region*,
     at least 30 px (≈ 20 mm) inside the head edge, so scalp and skull are excluded. N4 bias correction runs inside
     the region, then the census records:
     - median pixel SNR ("brain SNR" / "knee SNR");
     - q90 / q10 of the bias- and floor-corrected intensity, a segmentation-free contrast spread;
     - the median over the loader's normalisation factor.
   - **Tissue classes (T2 only).** CSF / GM / WM are 3-class Otsu intensity classes inside the deep region, each eroded
     by 1 px. WM drops its brightest 5% (lesions). Ratios are given raw and N4-corrected.
3. **Brain T1 on CoreHPC.** The census ran as CPU job arrays (`scripts/data/corehpc_t1_census/`) in a venv that adds
   SimpleITK on top of the `dl` env. 1,903 volumes, none failed.
4. **Recon join.** Per-volume recon PSNR (mean over slices) is joined to the image metrics. The script reports
   Spearman ρ (a rank correlation) of recon PSNR with SNR, noise ceiling, coils and field, and the gap
   (noise ceiling − recon PSNR).
5. **Examples.** `reports/contrast_dataset_census/render_examples.py` draws the lowest-, median- and highest-SNR
   volume of each scanner, with the measured region and the T2 classes overlaid.

## Results

All tables: `tables.md`. Headline numbers follow.

**Header strata.** Each contrast has a different scanner mix. Field strength is tied to one scanner model
everywhere, so "1.5T vs 3T" always means "Aera (or Avanto) vs the rest".

| Set | 1.5T | 3T | Coils | Notes |
|---|---|---|---|---|
| T2, manifest 380 | Aera 90 | Skyra 155, Prisma 51, TrioTim 59, Biograph 25 | 4 (TrioTim only), 8–20 | Matches FLAIR's scanner counts by design. 3,113 census T2 left out, including **801 Avanto 1.5T (4–6 ch)**. Readout 640 on Aera, 768 on 3T |
| Knee, manifest 380 | Aera 190 | Skyra 140, Biograph 38, Prisma 12 | 15 for every volume (knee coil) | Coils and grid can't stratify: all volumes are 15 ch, 3 mm, and fill the 320 grid. Prisma has only 6 PD / 6 PDFS volumes. No TrioTim |
| T1, CoreHPC 1,903 | Aera 545, Avanto 473 | Skyra 389, TrioTim 250, Biograph 137, Prisma 109 | 2–24 | **AXT1 = Aera 286 + Skyra 54 only**. AXT1PRE has no Avanto. Avanto and TrioTim T1 are 4–6 ch. 7 volumes fall outside 4–20 ch |

T1 sequences differ by field. 1.5T (Aera, Avanto): TR ≈ 420–500 ms, TE ≈ 9.5 ms, 224–226 lines (70% grid fill).
3T: TR ≈ 250 ms, TE ≈ 2.6–3.4 ms, TI = 300 ms, 320 lines (full grid). So field, scanner, sequence and grid fill are one
confound for T1.

**Reference SNR (median pixel of the measured region) and noise ceiling, by scanner** (FLAIR row = its deep-WM ROI from
the FLAIR report, not the same region):

| Class | Avanto | Aera | Skyra | Prisma | Biograph | TrioTim |
|---|---|---|---|---|---|---|
| FLAIR (deep WM) | – | 20.8 / 34.9 dB | 32.4 / 36.7 | 36.5 / 38.1 | 25.9 / 34.0 | 39.8 / 40.9 |
| T2 | – | 20.3 / 38.5 | 31.0 / 44.0 | 33.0 / 43.9 | 24.4 / 40.5 | 31.9 / 40.1 |
| T1 | – | 21.2 / 41.0 | 35.3 / 37.3 | – | – | – |
| T1PRE | – | 23.7 / 41.3 | 33.1 / 39.7 | 34.5 / 40.5 | 27.7 / 38.6 | 30.3 / 37.3 |
| T1POST | 25.2 / 40.3 | 24.8 / 42.5 | 35.0 / 41.8 | 37.5 / 43.0 | 28.9 / 40.6 | 31.6 / 40.0 |
| Knee PD | – | 24.1 / 39.2 | 44.4 / 43.5 | 43.1 / 43.2 | 38.9 / 43.4 | – |
| Knee PDFS | – | 6.1 / 31.5 | 11.0 / 35.6 | 11.9 / 36.0 | 9.6 / 34.8 | – |

Volumes per cell are in `tables.md` §3. Readings:

- **Field and scanner.** 1.5T Aera has the lowest SNR in every contrast: 0.60–0.72× the 3T Skyra level for brain,
  and 0.55× for knee.
- **Biograph mMR** (the PET-MR) is the lowest of the 3T scanners in every contrast.
- **PDFS** has about 4× less SNR than PD on the same scanner. Its noise ceiling is 31.5–36 dB, the lowest of any
  set.
- **The noise ceiling tracks SNR only within a contrast.** On T1, Aera has the lowest SNR but the highest ceiling.
  The ceiling's data range is the slice maximum, and slice peak / loader norm is 2.3–2.5 on Aera T1 against 1.6 on
  Skyra AXT1. Hypothesis, untested (where the peak pixel lies was not recorded): the T1 slice peak is scalp fat,
  which the 1.5T T1 sequence (TE ≈ 9.5 ms, TR ≈ 420 ms) makes much brighter than brain.

**Coils.** Coil count doesn't raise SNR within a scanner. Spearman ρ(SNR, coils) within a scanner runs from −0.43 to
+0.13 (T2: Skyra −0.36, Aera −0.24; T1PRE: Skyra −0.43; T1POST: −0.25 to +0.13). On T2 Skyra, 16 ch gives a higher
WM SNR than 20 ch: 23.3 [20.7, 25.3] against 20.1 [17.6, 22.4]. Pooled over scanners, ρ takes either sign (T2
−0.23, T1POST +0.27). That is scanner mix: the 4–6 ch volumes are TrioTim (3T) and Avanto (1.5T). As for FLAIR, coil
count is a proxy for scanner, not an SNR factor.

**T2 tissue contrast** (N4-corrected; 160 volumes):

| Scanner | WM SNR | GM / WM | CSF / WM | Noise floor / WM |
|---|---|---|---|---|
| Aera 1.5T (40) | 14.8 [12.8, 17.0] | 1.58 [1.49, 1.63] | 2.75 [2.58, 2.97] | 0.34 |
| Skyra (68) | 22.2 [19.7, 24.7] | 1.85 [1.71, 1.94] | 3.87 [3.55, 4.18] | 0.20 |
| Prisma (20) | 23.0 [21.8, 24.3] | 1.90 [1.74, 1.96] | 3.99 [3.67, 4.16] | 0.20 |
| Biograph (10) | 18.5 [16.7, 20.1] | 1.61 [1.53, 1.73] | 3.12 [2.90, 3.41] | 0.22 |
| TrioTim 4 ch (22) | 23.7 [22.1, 25.7] | 1.52 [1.45, 1.57] | 2.60 [2.54, 2.80] | 0.10 |

T2 GM/WM and CSF/WM contrast is highest on Skyra and Prisma (1.85–1.90 and 3.9–4.0) and lower on Aera, Biograph and
TrioTim (1.5–1.6 and 2.6–3.1). The TrioTim has high SNR but the least contrast. The ordering follows the echo time,
not field: Skyra and Prisma use TE 113 ms (TR 6.2–6.4 s), against TE 102–107 ms on Aera, Biograph and TrioTim
(`tables.md` §2). Longer TE gives more T2 weighting. This is an association across 5 scanners, not a within-scanner
test.

**T1 and knee contrast spread.** The q90 / q10 spread is segmentation-free:

- **T1:** 1.6–2.0 in every series and scanner, a flat contrast (`tables.md` §2).
- **Knee PD:** 3.9–4.2 on every scanner.
- **Knee PDFS:** 4.3 on Aera against 2.9–3.3 on 3T. Hypothesis: at 1.5T the low SNR (6) stretches the low quantile
  despite the floor correction.

**Reconstruction PSNR against the reference** (`figures/recon_psnr_vs_ceiling.png`):

| Set | Spearman ρ, recon PSNR vs noise ceiling | ρ vs SNR | Ceiling − recon PSNR, median by scanner |
|---|---|---|---|
| Knee (40 val, 3 seeds) | +0.97 | +0.80 | PDFS: Aera −0.35, Skyra 1.44, Prisma 1.53, Biograph 1.88 dB. PD: Aera 3.22, Skyra 6.42, Prisma 5.77 dB |
| Brain T2 (20 val, 1 seed) | +0.94 | +0.67 | Aera 5.59, Skyra 7.60 dB (Prisma, TrioTim n = 1) |

As for FLAIR (ρ = +0.90), recon PSNR ranks volumes almost exactly as the reference noise does.

- **Knee PDFS sits on the noise line.** The Aera 1.5T volumes score at or slightly above their noise ceiling
  (gap −0.35 dB). At R = 8 the sampled lines carry the reference noise exactly, so error can fall up to about 0.6 dB
  (10 log10(8/7)) below the noise. These volumes are noise-limited: their PSNR measures the reference noise, not the
  recon.
- **High-SNR volumes have the most headroom.** The gap grows with SNR (knee ρ(gap, SNR) = +0.93; T2 +0.79). The
  high-SNR 3T PD and T2 volumes are 6–8 dB below their noise ceiling. That is where recon or mask changes can show.

## Conclusions

- **Report by scanner and protocol.** Every contrast has a field ↔ scanner confound: 1.5T is Aera (plus Avanto for
  T1POST and T2). For T1 the sequence and grid fill change with field too. Knee coils carry no information (always
  15). For brain contrasts, coil count is a scanner proxy, not an SNR factor: within-scanner ρ(SNR, coils) is −0.43 to
  +0.13.
- **Aera 1.5T has the lowest SNR in every contrast: 0.55–0.72× Skyra.** Knee PDFS on Aera has SNR ≈ 6 and its
  recon PSNR sits on the noise ceiling (gap −0.35 dB). Differences between methods on those volumes are mostly
  differences in reproducing noise.
- **Recon PSNR follows reference noise in every contrast measured.** ρ = +0.97 knee, +0.94 T2, +0.90 FLAIR. The usable
  headroom is in high-SNR 3T volumes: 6–8 dB below the ceiling for PD and T2, 1.4–1.9 dB for 3T PDFS.
- **The noise ceiling is set by the brightest pixel, not by brain SNR.** On T1 a scanner's ceiling is inverted against
  its brain SNR (Aera T1: lowest SNR, highest ceiling). Hypothesis, untested: the brightest pixel is scalp fat, and
  brain T1 recon PSNR would rank scanners by scalp-fat brightness rather than brain SNR.
- **Tissue contrast is measurable only on T2 here.** GM/WM and CSF/WM are highest on Skyra and Prisma, which run the
  longest TE (113 ms), and lowest on TrioTim, Aera and Biograph. No T1 GM/WM or CSF value is reported (see
  Caveats).

## Caveats

- **Brain regions are geometric and not a brain mask.**
  - The FLAIR brain extraction (Otsu + erosion) keeps the scalp on T2 / T1 TSE, so brain statistics use the deep
    region (≥ 30 px inside the head edge). This excludes most cortex near the vertex and the scalp. On some
    T1POST / T1PRE slices with a small head it still reaches the skull.
  - SynthStrip would be the better tool, but it isn't installed and installing it was not allowed in this session.
- **The T2 classes are intensity classes.** The CSF class also takes bright cortex, so CSF/WM is a CSF + GM mixture and
  understates pure CSF contrast. FLAIR (geometric ROIs) and T2 (intensity classes) tissue ratios are not measured the
  same way.
- **T1 tissue classes were tried and rejected.**
  - A 3-class split put most of the brain in the middle class and made the top "WM" class a bright rim or vessels.
  - A 2-class split labelled GM as CSF.
  - Both ran on all 1,903 T1 volumes (`~/scratch/t1_dataset_census/run1_3class`, `run2_2class` on CoreHPC) and were
    replaced. The figures are not kept.
- **Post-hoc choices.** Thresholds and regions were picked after looking at pilot volumes: 30 px deep region, 3 px knee
  rim, 2,000 air pixels, and the T2 class count.
- **Knee noise has no readout-band check.** The knee fills its oversampled readout, so there is no noise-only band
  and `band_over_air` is NaN. One consistency check exists: Aera PDFS recon sits 0.35 dB above its noise ceiling,
  inside the 0.58 dB data-consistency bound. If Ψ were badly overestimated, the recon would land well beyond that
  bound. For brain, band / air is 0.90 (T2) and 0.89 (T1) median, consistent with the FLAIR census.
- **Flagged T1 volumes.**
  - 3 Aera T1 volumes (`file_brain_AXT1_202_2020412`, `file_brain_AXT1POST_202_6000322`,
    `file_brain_AXT1_202_2020241`) have noise coherence 0.5–0.8 (median 0.16) and SNR < 7: likely corrupted noise or
    interference.
  - The 2-coil Skyra T1 gives a degenerate q90 / q10.
  - None were excluded.
- **Recon joins are thin.**
  - T2: one seed of a non-default loss arm (coil-image L1), 20 volumes, 3 scanners with n ≥ 1.
  - Knee: 40 volumes. Biograph PD has no val volume.
  - No T1 recon model exists.
- **Code timing.** The knee census ran on an intermediate version of `scripts/data/image_census.py`. Rerunning the
  final version on 8 knee volumes (4 PD, 4 PDFS) reproduces every numeric column exactly. T2 and T1 ran on the final
  version.
- **Uncommitted code.** The scripts were uncommitted when the results were produced (see the provenance block).

## Figures

- `figures/cross_contrast_snr.png`: median reference SNR and noise ceiling per contrast × scanner.
- `figures/recon_psnr_vs_ceiling.png`: recon PSNR against noise ceiling, knee (3 seeds) and T2 (1 seed), with the
  identity line.
- `figures/t2_by_scanner.png`, `t1_by_scanner.png`, `t1pre_by_scanner.png`, `t1post_by_scanner.png`,
  `knee_pd_by_scanner.png`, `knee_pdfs_by_scanner.png`: per-volume metrics by scanner (bar = median).
- `figures/examples_T2.png`, `examples_T1.png`, `examples_T1PRE.png`, `examples_T1POST.png`, `examples_PD.png`,
  `examples_PDFS.png`: lowest-, median- and highest-SNR volume per scanner, with the measured region (and the T2
  classes).

## Next steps

1. Install a contrast-agnostic skull stripper (SynthStrip) in a separate env. Then redo T1 / T2 tissue ROIs inside a
   real brain mask, and recheck FLAIR's geometric ROIs against it.
2. Score recon PSNR with a brain-only data range (for example the 99.9th percentile inside the deep region). Test
   whether the T1 scalp-fat ceiling inversion goes away and whether scanner rankings change.
3. Stratify future knee results by protocol × scanner, and flag noise-limited volumes (ceiling − recon < 1 dB: Aera
   PDFS) so they don't dominate mean-PSNR comparisons.
4. Add the 801 Avanto T2 and the Avanto T1POST volumes as an out-of-distribution 1.5T 4–6 ch stratum when testing
   scanner routing.

## Reproduce

`bash reports/contrast_dataset_census/run.sh` from the repo root. It is CPU only and needs the local fastMRI v1
volumes in `/export/scratch/bkadota/fastmri_raw`. The T1 parts run on CoreHPC following
`scripts/data/corehpc_t1_census/README.md`. Check with
`python scripts/report_manifest.py check reports/contrast_dataset_census`.
