# Why do zeroed (pre_network) sensitivity maps still cost under the region loss? (2026-12-18)

| | |
|---|---|
| Code | results produced at `5bb82f7` (analysis: offset by scanner stratum; null and pre outputs in maps_and_errors); branch `exp/sense_mask__zeroed_maps_mechanism_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 6 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 30 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Branch:** `exp/sense_mask__zeroed_maps_mechanism_r8`. Evaluation only, no training. Proposal `359cd97`
  (`reports/sense_mask__zeroed_maps_mechanism_r8/proposal.md`); analysis scripts in the commits after it, the last at
  `5bb82f7`, which produced every result here.
- **Status:** merged on 2026-12-18 (user verdict: merge).
- **Recommendation:** merge (evaluation scripts and this report only; no code under `activemri/` changes). The study
  answers the user's question as far as decoding the trained runs can: the remaining cost is mostly tissue the support
  rule cuts off, and inside the support it is a per-slice brightness offset of the trained network, not the maps,
  ringing or hidden aliasing. Whether that offset comes from losing the background as a noise reference is a hypothesis
  that needs a training run.

## Proposal vs outcome

This study had predictions, not pass/fail criteria (evaluation only). Each is marked seen / not seen.

| Prediction (frozen at `359cd97`) | Measured | Verdict |
|---|---|---|
| Cut tissue is >= 70% of the knee gap and about half of the brain gap | cut part / gap: knee PD 86%, knee PDFS 54%, brain 62% | PD and brain **seen**; PDFS **not seen** (54%) |
| Pre and null maps overlap > 0.99 in the kept interior, both close to S_ideal | pre vs null 0.995-0.997, inside the seed floor (null vs null 0.995-0.998); both overlap S_ideal equally (0.97 / 0.98 / 0.90) | **seen** |
| Both map ceilings > 10 dB above the achieved PSNR | the readout is not a ceiling: knee PDFS reaches 31.0-31.7 dB against a "ceiling" of 29.4-29.6 dB; renamed SENSE-combination fidelity (Methods 2); it lands 4.6-5.5 dB above the achieved kept PSNR on brain and knee PD, and 1.4-2.3 dB below it on knee PDFS | **not seen**; the readout also turned out not to be a ceiling |
| The kept-region gap sits within ~5 px of the support edge (ringing), so removing the extent cut (probe a) recovers part of brain's | per pixel pre's excess is largest at the edge (0-2 px: 2.0 / 1.7 / 1.5 x null), but 65% / 90% / 78% of the extra kept error is deeper than 16 px; removing the extent cut costs both arms the same (brain -0.18 / -0.19 dB, knee 0) | **not seen** |
| A looser support (0.05) recovers most of the knee cut part without costing the kept region | trainer region +0.07 (PD) / +0.30 (PDFS) dB, but kept region -0.94 / -0.26 dB (the network never saw that support) | **not seen** |

Of the proposal's "what would change the plan" branches, two apply: "kept gap spread through the interior, not at the
edge: the network, not ringing; next = the CG-DC branch" and, on knee PD, "cut part dominates: the support rule is the
cost; next = a looser or dilated support in training". The maps branch (interior overlap < 0.98) does not.

## Question

Under the metric-region L1 the `pre_network` arm (sensitivity maps zeroed outside the support = RSS of the IFFT of
the 10 x 10 k-space centre > 0.1 x its max) still trails the `null` arm (maps over the whole field of view): brain
-0.30 dB, knee PD -1.26 dB, knee PDFS -1.32 dB (trainer-region PSNR, mean of seeds 42-44,
`reports/sense_mask__loss_region_r8/report.md`). The two arms learn the same mask (smooth-band correlation 0.997-0.998),
so the gap is in the maps and the network. **Where is it, how do the maps differ, and how does zeroing them change the
output?**

Conventions: PSNR in dB, peak = the slice's target max, MSE over the region's pixels, mean over slices. Regions:
*trainer* = the apodized metric mask the trainer scores; *kept* = trainer inside the support; *cut* = trainer outside the
support. Errors e = (output - target) / peak. "pre - null" < 0 means the zeroed maps are worse. Seeds are paired.

## Runs compared

| Run | Plain words | wandb | Trainer-region PSNR (dB): brain / knee PD / knee PDFS |
|---|---|---|---|
| `null_region_s42/43/44` | maps over the whole FOV, L1 only inside the metric mask | `c2x1x32l`, `xr38obg4`, `awb58s2t` | 32.57 / 34.91 / 31.64 (seed mean) |
| `pre_region_s42/43/44` | maps zeroed outside the support, L1 only inside the metric mask | `jkgk5bbm`, `4rv6nomr`, `n3vkji3v` | 32.27 / 33.65 / 30.33 (seed mean) |

Both: joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels, Muon + LayerNorm), R = 8 of the acquired region, blue-noise
draw, flat-mask warm-up, 40 epochs, 20% of local v1 train, trained at `0270e32` (merged on main as `7854888`). Scored on
all 1,938 local v1 val slices (brain FLAIR 605, knee PD 673, knee PDFS 660), each run's deterministic evaluation mask.
Every decode in this study that uses a run's own maps and mask reproduces the merged scorer's per-slice PSNR exactly
(max difference 0.000 dB, `maps_probes.py` and `coil_state.py` assert it).

## Methods

1. **Kept / cut split** (`analysis/decompose.py`, no GPU): per slice, trainer SSE = kept SSE + cut SSE, so the
   pre - null trainer PSNR gap splits exactly into a kept part and a cut part (mean of the two substitution orders).
   Cut floor = pre's pooled cut SSE / cut target energy (1 = zero output). Per protocol, seed and brain scanner.
2. **Maps** (`analysis/maps_probes.py`, `analysis/map_seeds.py`): overlap(S, T) = |sum_c conj(S_c) T_c| per pixel (1 =
   equal up to a per-pixel phase, which the RSS loss leaves free), target^2-weighted over the kept interior (> 8 px
   from the support edge) and the kept edge band. Against S_ideal = c / RSS(c) from the fully sampled coil images c, the
   maps for which S^H c = RSS(c). Seed floor = the same overlap between seeds of one arm. *SENSE-combination fidelity*
   = PSNR of the output path at x = S^H c (no undersampling, no network); it is not a ceiling, since a network can
   output any magnitude through unit-norm maps.
3. **Output error** (`analysis/output.py`, `analysis/offset.py`, from the saved float16 val images): pre/null MSE
   by depth inside the support; spectrum of e x kept in radial |k| bins (|k| / k_max < 0.02 = within 3.2 px of the
   centre, inside the 10 x 10 always-sampled block); per-slice kept-region PSNR gap after removing each slice's kept-mean
   error, and after removing its smooth part (Gaussian, sigma 8 px); per-slice offset = kept-mean error against the
   slice's background noise floor (median target / peak outside the metric mask and support).
4. **Decode probes** (`analysis/maps_probes.py`; out of distribution, since no network was trained this way): output
   without the extent cut; pre network with the null run's maps (phase-aligned per pixel, zeroed); pre network with a
   looser support (0.05, 0.02); null network with its maps zeroed; null network with pre's raw maps outside the support
   (never trained there, since zeroed in training).
5. **Coil state** (`analysis/coil_state.py`): the VarNet carries one k-space per coil; from the final coil images g
   (plain cascade loop, same arithmetic as the fused path): share of energy outside the support, error against c
   outside and inside, share of the central 10 x 10 k-space energy carried by content outside the support, and the
   data residual ||M(k - y)||^2 / ||My||^2. Probe: zero every coil image outside the support after each cascade.
6. **Learned DC weights** (`analysis/dc_weights.py`) of every cascade.
7. **Plain CG-SENSE** (`analysis/cg_sense.py`, seed 42 maps and mask, no network): K CG steps on
   min ||M F S x - y||^2 + lambda ||x||^2 with the null run's maps, full or times the support; real measured data,
   so signal outside the support is model mismatch for the support maps. Feeds the CG-DC proposal.

## Results

### 1. Most of the gap is tissue the support cuts off

| Protocol | pre - null (dB) | cut part (dB) | kept part (dB) | cut share of gap | cut area / energy (% of metric mask) | pre cut floor | null cut NMSE |
|---|---|---|---|---|---|---|---|
| brain | -0.301 (-0.24 to -0.38) | -0.188 (-0.187 to -0.188) | -0.113 (-0.05 to -0.19) | 62% | 0.2 / 0.0 | 0.90 | 0.026 |
| knee PD | -1.261 (-1.04 to -1.42) | -1.080 (-1.07 to -1.09) | -0.181 (+0.03 to -0.35) | 86% | 1.0 / 0.1 | 1.00 | 0.028 |
| knee PDFS | -1.318 (-1.30 to -1.36) | -0.718 (-0.71 to -0.73) | -0.600 (-0.58 to -0.63) | 54% | 1.2 / 0.3 | 1.00 | 0.201 |

Ranges are over seeds. The cut rim is tiny (<= 1.2% of the metric mask, <= 0.3% of its energy), but null reconstructs it
to an NMSE of 0.03 while pre outputs zero there (floor 1.0; brain 0.90 because the extent cut rings a little signal
into it), and since PSNR is a per-slice log of mean error, a rim of zeros costs a full dB on knee. The cut part is the
same in every seed (range <= 0.02 dB): it is the support rule, not training noise. Brain by scanner (seed means):

| Scanner | volumes | pre - null (dB) | cut part | kept part |
|---|---|---|---|---|
| Aera | 10 | -0.54 | -0.36 | -0.18 |
| Biograph mMR | 2 | -0.03 | -0.01 | -0.02 |
| Prisma fit | 3 | -0.36 | -0.19 | -0.17 |
| Skyra | 21 | -0.22 | -0.14 | -0.08 |
| TrioTim | 4 | -0.21 | -0.07 | -0.14 |

### 2. The maps are the same inside the support

| Overlap, target^2-weighted | brain | knee PD | knee PDFS |
|---|---|---|---|
| null vs S_ideal, kept interior / edge | 0.969 / 0.891 | 0.981 / 0.816 | 0.900 / 0.544 |
| pre vs S_ideal, kept interior / edge | 0.970 / 0.891 | 0.982 / 0.820 | 0.902 / 0.543 |
| pre vs null, same seed, interior / edge | 0.997 / 0.989 | 0.996 / 0.969 | 0.995 / 0.962 |
| seed floor null vs null (across seeds), interior / edge | 0.998 / 0.993 | 0.996 / 0.978 | 0.995 / 0.982 |
| seed floor pre vs pre (across seeds), interior / edge | 0.996 / 0.989 | 0.996 / 0.977 | 0.995 / 0.973 |
| SENSE-combination fidelity, kept (dB): null / pre | 37.16 / 37.05 | 39.47 / 40.24 | 29.38 / 29.59 |
| achieved, kept (dB): null / pre | 32.57 / 32.45 | 34.90 / 34.70 | 31.66 / 31.03 |

Inside the support the two arms' maps agree as closely as two seeds of one arm, and fit the ideal maps equally well.
They part only in the edge band, slightly (pre vs null 0.989 / 0.969 / 0.962 against seed floors of 0.989-0.993 /
0.977-0.978 / 0.973-0.982). Swapping maps confirms it: the
pre network decoding with the null run's maps changes kept PSNR by -0.03 / -0.17 / -0.11 dB (brain / PD / PDFS), never
up. Knee PDFS maps are poor for both arms (0.90 interior, 0.54 at the edge) and the network out-reconstructs its own
SENSE combination by 2 dB.

### 3. Inside the support, pre's extra error is a per-slice brightness offset

Depth (`figures/depth_profile.png`): per pixel pre's excess is largest at the edge (0-2 px: 2.0 / 1.7 / 1.5 x null)
but those pixels are few; 65% / 90% / 78% of pre's extra kept-region squared error lies deeper than 16 px. Spectrum of
e x kept: 72% / 40% / 93% (seed ranges 49-92% / -77 to +102% / 90-95%) of pre's extra error power is within 3.2 px of
the k-space centre: a smooth, image-wide error. Removing each slice's kept-mean error removes it:

| Kept-region pre - null (dB, saved float16 images) | brain s42 / s43 / s44 | knee PD | knee PDFS |
|---|---|---|---|
| raw | -0.10 / -0.20 / -0.06 | -0.25 / -0.39 / +0.04 | -0.62 / -0.67 / -0.63 |
| after removing each slice's mean error | -0.02 / -0.13 / +0.01 | -0.02 / +0.01 / +0.16 | +0.02 / -0.03 / +0.07 |
| after removing its smooth part (sigma 8 px) | -0.03 / -0.13 / -0.01 | -0.03 / -0.07 / +0.08 | +0.03 / -0.02 / +0.05 |

The offset tracks the slice's noise level (`figures/offset_vs_noise.png`, `results/offset.json`):

| Per-slice offset (mean e in kept region) | brain | knee PD | knee PDFS |
|---|---|---|---|
| Spearman(pre - null offset, background noise floor) | -0.38 | -0.11 | -0.72 |
| quietest quartile, null / pre | +0.0025 / +0.0032 | +0.0040 / +0.0055 | +0.0041 / +0.0076 |
| noisiest quartile, null / pre | -0.0032 / -0.0066 | -0.0013 / -0.0005 | -0.0226 / -0.0327 |
| slices where pre's offset is larger | 64% | 71% | 86% |
| mean abs offset, null / pre | 0.0032 / 0.0044 | 0.0038 / 0.0052 | 0.0099 / 0.0152 |

On brain and knee PDFS both arms make quiet slices too bright and noisy slices too dark, and pre makes the same error
larger (PDFS: spread 0.027 -> 0.040 of peak across quartiles). On knee PD pre is instead brighter than null at every
noise level (+0.001 to +0.003 of peak) and the link to noise is weak (Spearman -0.11). Mean absolute offset is
1.3-1.5x null's in all three.

By scanner (seeds pooled; strata with >= 30 slices; d = pre - null offset in units of peak):

| Stratum | brain: slices / Spearman / mean d | knee PD | knee PDFS |
|---|---|---|---|
| Aera 1.5T | 154 / -0.59 / -0.0026 | 322 / -0.33 / +0.0015 | 312 / -0.62 / -0.0073 |
| Skyra 3T | 316 / -0.27 / +0.0001 | 282 / +0.05 / +0.0017 | 243 / -0.57 / +0.0012 |
| Prisma fit 3T | 47 / -0.06 / +0.0010 | 69 / +0.05 / +0.0018 | 67 / -0.37 / +0.0032 |
| TrioTim 3T | 58 / +0.28 / +0.0004 | - | - |
| Biograph mMR 3T | 30 / -0.49 / -0.0016 | - | 38 / +0.18 / +0.0050 |
| slice-weighted within-scanner Spearman (pooled) | -0.29 (-0.38) | -0.13 (-0.11) | -0.53 (-0.72) |

The link to noise holds inside the large strata (Aera brain, Aera and Skyra PDFS), so it is not only a scanner
difference, but the net darkening of pre is mostly Aera 1.5T, the noisiest stratum, which also has the largest brain
gap (-0.54 dB, section 1). On the 3T scanners pre is slightly brighter than null. On PDFS the darkening sits in mid-intensity tissue (target 0.2-0.4 of
peak: 51% of pixels, 61% of pre's extra error), not only in the dimmest pixels.

### 4. What it is not

| Probe (kept-region PSNR change vs the network's own decode, dB; mean of 3 seeds, range) | brain | knee PD | knee PDFS |
|---|---|---|---|
| null network, output without the extent cut | -0.18 (-0.17 to -0.18) | 0.00 | 0.00 |
| pre network, output without the extent cut | -0.19 (-0.16 to -0.24) | 0.00 | 0.00 |
| pre network with null run's maps (phase-aligned, zeroed) | -0.03 (-0.02 to -0.03) | -0.17 (-0.10 to -0.32) | -0.11 (-0.07 to -0.20) |
| pre network, support threshold 0.05 | -0.08 | -0.94 | -0.26 |
| pre network, support threshold 0.02 | -0.87 | -3.47 | -1.17 |
| null network with its maps zeroed outside the support | -9.06 (-7.8 to -10.4) | -9.84 (-8.3 to -12.2) | -8.34 (-7.5 to -9.8) |
| null network with pre's raw maps (never trained outside the support) | -1.76 | -1.88 | -0.69 |

- **Not edge ringing:** the extent cut costs both arms the same on brain and nothing on knee.
- **Not the maps:** see section 2; swapping maps never helps the pre network.
- **Not hidden aliasing:** the zero-filled SENSE image puts 0.9% / 0.4% / 0.7% of its energy outside the support,
  against 1.2% / 0.3% / 2.0% for the fully sampled image, so the pre U-Net is not missing aliased copies.
- **Not the DC weight:** learned per-cascade DC weights are 0.78-1.22 in both arms (`results/dc_weights.json`); pre's
  third cascade is higher (1.06-1.22 vs 0.96-1.01), the rest overlap.

### 5. The null network uses the region outside the support; pre's is faithful

| Final per-coil images g (mean of 3 seeds) | brain | knee PD | knee PDFS |
|---|---|---|---|
| truth: energy outside the support (% of coil-image energy) | 9.3 | 3.1 | 13.1 |
| null / pre: energy outside the support (%) | 8.4 / 1.7 | 3.6 / 0.5 | 8.9 / 2.7 |
| truth: central-k energy carried by content outside the support (%) | 0.07 | 0.05 | 0.11 |
| null / pre: the same (%) | 7.3 / 0.07 | 3.1 / 0.05 | 7.0 / 0.09 |
| null / pre: error inside the support (% of the true coil images' energy) | 7.3 / 6.5 | 4.5 / 4.2 | 20.2 / 17.5 |
| null / pre: data residual at sampled locations (%) | 11.7 / 1.1 | 5.1 / 0.8 | 18.3 / 3.3 |
| projecting coil images onto the support after each cascade: null / pre kept-region change (dB) | -8.9 / -2.0 | -9.7 / -1.5 | -8.0 / -0.5 |

Pre's coil state is physically faithful: what it keeps outside the support carries the true share of the central
k-space, it fits the measured samples to 1-3%, and its coil images inside the support are closer to the truth than
null's. The null network instead keeps about 100 x the true low-frequency content outside the support, leaves 5-18% of
the measured samples unfitted, and collapses by 8-10 dB when that region is removed (by projection or by zeroing its
maps). With maps over the whole FOV, the E2E VarNet uses the per-coil background as working space; zeroed maps remove it.

### 6. Plain CG-SENSE: the support helps a little and survives real data

| Kept-region PSNR (dB), seed 42 maps and mask, no network | brain full / support | knee PD | knee PDFS |
|---|---|---|---|
| lambda 0, K = 3 | 29.38 / 29.82 | 32.80 / 32.92 | 27.13 / 27.14 |
| lambda 0, K = 5 | 29.52 / 29.85 | 32.73 / 32.59 | 26.57 / 26.59 |
| lambda 0, K = 20 (noise amplified) | 18.18 / 16.57 | 12.97 / 12.02 | 15.90 / 15.18 |
| lambda 0.01, K = 5 | 29.29 / 29.65 | 32.41 / 32.36 | 26.51 / 26.52 |
| lambda 0.05, K = 10 | 27.36 / 27.77 | 29.68 / 29.74 | 25.55 / 25.58 |

At the best early-stopped K the support gains +0.33 to +0.44 dB on brain, about +0.1 on knee PD and nothing on PDFS, in
line with the training-free bound (<= 0.7 dB at LOUPE density); signal outside the support does not break the solve,
though it hurts once CG over-iterates (K = 20). All of this is 1.8-3.9 dB below the trained networks' kept-region PSNR.

## Conclusions

- **The support rule is most of the cost.** Tissue outside the 10 x 10-centre support is <= 1.2% of the metric mask,
  but zeroing it costs -0.19 (brain), -1.08 (knee PD) and -0.72 (knee PDFS) dB, identically in every seed.
- **Inside the support, the cost is a per-slice brightness offset of the trained network**, not the maps (same up to
  the seed floor, swap does not help), not edge ringing (extent-cut probe equal in both arms), not aliasing hidden
  outside the support, and not the DC weight. Removing each slice's kept-mean error leaves -0.13 to +0.16 dB.
- **The offset grows with the slice's noise level**, as a miscalibration both arms share and pre amplifies
  (Spearman -0.72 on PDFS pooled, -0.53 within scanner); the net darkening sits mostly on Aera 1.5T. *Hypothesis, untested:* the null U-Net sees the noise-only background, which tells it the
  RSS noise bias of the target; pre's U-Net sees zeros there. A concrete route: each cascade's NormUnet scales its input
  by the mean and std over the whole image (`activemri/reconstructors/VarNet.py`, `norm`), which include the background
  noise for null and zeros for pre, so pre's scale depends on how much of the image the support zeroes.
- **The two networks use the coil space differently.** Null keeps working content outside the support and does not
  fit the data tightly; pre is data-faithful. Zeroing the maps of a null-trained network costs 8-10 dB, so the support
  can only be judged on networks trained with it.
- **For the CG-DC branch:** a plain CG-SENSE solve gains +0.33 to +0.44 dB (brain) from the support with real data at the
  best K, so the support can pay inside a solve, but only by about the size of the remaining brain kept gap.

## Caveats

- Evaluation only; every probe that changes maps, supports or the coil state is out of distribution for the trained
  networks, and is read as "what this network does", not as what a network trained that way would do.
- The offset analysis is correlational. The noise floor is a proxy (median RSS background). The pre - null offset also
  correlates with support area (Spearman +0.17 / +0.10 / +0.35) and with the true energy share outside the support
  (-0.39 / -0.06 / -0.61), so "noise level" and "how much signal the support drops" are not separated. Scanner strata
  are small outside Skyra and Aera (30-69 slices from 1-4 volumes).
- Output-error readouts use the float16 images the merged scorer saved; their kept gaps differ from the float32 scorer
  by <= 0.01 dB.
- The spectrum's "sampled" split only tracks radius here (the centre is always sampled) and is not a data-consistency
  readout; only the radial share is reported.
- CG-SENSE uses seed 42's maps and mask only.
- The kept / cut split uses the 0.1 support of the fully sampled k-space centre, the same support the pre arm used.

## Figures

- `figures/maps_and_errors.png`: per protocol (seed 42, slice at the 25th-percentile gap), target with supports, the
  null and pre outputs with their PSNR, one coil of the ideal / null / pre maps, pre vs null map overlap, |error| of both arms and their difference in the metric mask.
- `figures/depth_profile.png`: MSE against depth inside the support and each band's share of pre's extra error.
- `figures/offset_vs_noise.png`: per-slice kept-region offset of null and pre by noise-floor quartile.
- `figures/probes.png`: decode probes, trainer and kept region.
- `figures/masks.png`: learned p(k) of null and pre (seed 42), their difference, and an evaluation mask.
- Training curves of these runs: `reports/sense_mask__loss_region_r8/figures/training_curves.png`.

## Next steps

1. **CG-DC branch** (`exp/sense_mask__cg_dc_support_r8`, proposal pending the user's approval): the support inside the
   Gram matrix; also removes the per-coil working space the null network relies on.
2. **Noise-reference test** (training): pre maps in the expand step only, with the U-Net seeing the full-FOV coil
   combination, or the background noise level fed as an input; predicts the brightness offset shrinks.
3. **Support rule:** a support from a larger calibration region or a dilated outline, trained (not decoded), to recover
   the cut tissue that is most of the knee cost.
4. **Brightness calibration in both arms:** a per-slice gain/offset head or an RSS-bias-aware loss, since null shows
   the same noise-dependent offset at a smaller size.

## Reproduce

`bash reports/sense_mask__zeroed_maps_mechanism_r8/run.sh` from the repo root with the dl env active. Needs the six
run directories (`checkpoints/null_region_s4*`, `pre_region_s4*` -> `/export/scratch/bkadota/sense_mask__loss_region_r8/runs`),
the merged scorer's saved images, the local v1 val data and GPU 0 (about 15 GB per job, about 20 min per decode pass).
Check with `python scripts/report_manifest.py check reports/sense_mask__zeroed_maps_mechanism_r8`.

Scripts, in run order (shared helpers in `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/common.py`):

- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/decompose.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/maps_probes.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/map_seeds.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/coil_state.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/cg_sense.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/output.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/offset.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/dc_weights.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/probes_table.py`
- `reports/sense_mask__zeroed_maps_mechanism_r8/analysis/figures.py`
