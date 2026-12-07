# Echo-train simulator for variable-flip-angle 3D FSE (SPACE / CUBE)

Status: v1 module + tests on branch `feat/echo-train-sim` (2026-11-20). Wired into `SequentialSampling` behind
`echo_train.enabled` (off by default) on 2026-12-01, after the user settled decisions 1, 2, 4 and 5 (see
[Pipeline wiring](#pipeline-wiring-2026-12-01)); committed as 4f09531. On 2026-12-03 the user chose decision 6 (a):
the reconstructor knows W and thermal noise makes the weighting lose information (see
[Option (a)](#option-a-reconstructor-knows-w-plus-thermal-noise-2026-12-03)). Option B (segmented tissues, [below](#option-b-segmented-tissues-each-read-with-its-own-echoes-2026-12-03)) followed the same day, behind `echo_train.tissue_model`. No experiment has run with either yet.

## Why

Roadmap step 3 (multi-step sequential sampling) is blocked for SPACE: the order-free multistep oracle
(`reports/multistep_adaptivity/`) treats a k-space sample as the same whenever it is acquired. In SPACE each sample is
read at one echo of a long variable-flip-angle train, so the echo it lands on weights its signal. All our data is
already acquired, so the weighting has to be simulated on fully sampled k-space.

## Scope (user decisions, 2026-11-20)

| Decision | v1 choice | Later |
|---|---|---|
| Data | fastMRI (has a reference), 2D slice as a ky-kz plane | in-house 3D SPACE; Stanford 3D FSE knees (20 fully sampled CUBE volumes) |
| Tissue parameters | **Option A**: one representative (T1, T2) per contrast, so one weight per echo | B: segmentation + literature values; C: quantitative maps (e.g. SAFE 3D MRF brains) |
| Echo order | fixed radius rule (below) | learned assignment |
| Refocusing train | CUBE train of Tamir's T2 Shuffling knee scan (vendored) | the user's own SPACE protocol trains |

The proxy is the ky-kz plane: every multistep run (`seq_adapt_2d`, `loupe_2d`, `seqmri_2d`) uses 2D point masks, so a
fastMRI slice stands in for one ky-kz plane and each mask pixel is one readout. At R=8 a 320x320 slice keeps about 12k
readouts, which is about 150 trains of 80 echoes (about 3.5 min at TR 1.4 s), a plausible SPACE scan.

## Physics model (`activemri/physics/epg.py`)

- **EPG** for a CPMG train, batched over tissues and B1, differentiable in flips, T1, T2 and B1. Conventions follow
  Hargreaves / Weigel 2010, as in T2 Shuffling's `FSE_signal.m`: excitation 90 deg about phase pi/2, refocusing about
  phase 0, signal = F+0 after each echo spacing, one crusher unit per half echo spacing, 2N+2 orders (no truncation).
- **Train**: 83 refocusing pulses (120 deg, then down to about 51 deg, then ramping up to 120 deg), ESP 6.168 ms,
  2 echoes skipped, 80 kept (TE 18.5-506 ms), from `utcsilab/t2shuffling-support` `data/knee/` (license next to it).
- **Steady state (verified)**: the magnetization is spoiled between trains, so every train starts from the same Mz.
  The echoes are exactly linear in the starting Mz (test, to 1e-12): Z0 that recovers mid-train never reaches an echo in
  crushed CPMG. The TR/T1 steady state is therefore one global scale, which the centre normalisation cancels, along with
  any history across trains. Only the echo index within a train matters.
- **Assumptions** (stated, not modelled):
  - Non-selective 3D excitation (no slice profile), B1 = 1, no diffusion, no off-resonance, no T2 decay during the readout.
  - The fastMRI image is treated as proton density x contrast at TE_eff. The weighting fastMRI's own 2D TSE already
    holds (its view order is unknown) is ignored. This is a second-order error.

## Forward model (`activemri/physics/echo_train.py`)

```
acquired(k) = mask(k) * M(k) * kspace(k) [+ noise top-up],   M(k) = s[n(k)] / s[c]
```

- `s` = EPG echo amplitudes of the contrast's representative tissue. `c` = the centre echo, the kept echo nearest
  TE_eff. `n(k)` = the echo at which location k is read.
- **Echo order rule** (`echo_index`): the acquired locations are ranked by normalised radius (each axis scaled by its own
  length), the ranks are cut into ETL equal bins, and the bins take echoes centre-out from c (c, c+1, c-1, c+2, ...).
  - Trade-off: the rule depends on the mask. A fixed |k|-to-echo map over the full grid would pile a variable-density
    mask's samples onto the few central echoes. That breaks one sample per echo per train. Ranking within the mask keeps
    every echo at an equal count (±1) by construction.
  - The rank is piecewise constant in the mask, so no gradient flows through the echo assignment. The mask gradient
    still flows through the sampled values.
- **Multi-step** (`stepwise_echo_modulation`): a train's order has to be fixed when it is played, so each step (a block of
  trains: about 37 trains per step at K=4, about 9 at K=16) ranks only its own samples, and every step spans all echoes.
  One step reduces to the single-step rule.
- **Noise** (`top_up_noise`): scaling measured k-space also scales its noise. Where M < 1, fresh noise of std
  sqrt(1 - M^2) * sigma restores the source level sigma. Sigma has to be measured per volume, from a noise region or
  the k-space corners, not set to 0.02, which is about 100x too high. Not chosen yet.
- **Target**: the unweighted fully sampled image (contrast at TE_eff, no blur). The reconstructor then has to undo the
  echo-train blur too. The alternative is the weighted fully sampled image. Open decision 2.

## Representative tissues (option A, 3 T, Stanisz et al. MRM 2005)

| Contrast | Tissue | T1 / T2 (ms) | TE_eff -> centre echo |
|---|---|---|---|
| knee PD, PDFS | cartilage | 1240 / 37 | 25 ms -> echo 1 (24.7 ms) |
| brain T2 | grey matter | 1820 / 99 | 100 ms -> echo 13 (98.7 ms) |
| brain FLAIR | white matter | 1084 / 69 | 120 ms -> echo 16 (117.2 ms); inversion not modelled |

The fastMRI brain data mixes 1.5 T and 3 T; v1 uses the 3 T values for all of it.

What the CUBE train gives on a variable-density R=8 mask (320², 11,952 samples), M over the acquired samples:

| Contrast | M min | M max | M mean |
|---|---|---|---|
| knee PD (cartilage) | 0.002 | 1.11 | 0.20 |
| brain T2 (GM) | 0.13 | 1.51 | 0.59 |
| brain FLAIR (WM) | 0.05 | 1.99 | 0.58 |

**The knee row is a warning, not a result.** An 80-echo, 500 ms train with the centre at echo 1 leaves short-T2
cartilage at 0.2% weight at the edge of k-space. A clinical PD CUBE/SPACE uses a much shorter train (the Stanford 3D FSE
protocol reportedly used ETL 40, TR/TE 1550/25 ms). Before any knee result we need a PD-appropriate train. Open decision 1.

## PSF check: the centre-out rule rings when c > 0

`psf_check.png` (git-ignored, next to this doc) uses the R=8 variable-density mask above, plus one fastMRI val slice
per anatomy with the full grid weighted.

| Contrast | PSF half-max radius, mask only -> weighted | PSF energy at r = 2-20 px | Full-grid weighted vs reference (gain-matched) |
|---|---|---|---|
| knee PD, c=1 | 2 -> 3 px | 0.09 -> 0.65 | 23.4 dB (file1001275, middle slice) |
| brain T2, c=13 | 2 -> 2 px | 0.09 -> 0.33, bumps at about 6 and 11 px | 37.3 dB (AXT2_209_6000992, middle slice) |
| brain FLAIR-like, c=16 | 2 -> 2 px | 0.09 -> 0.34, bumps at about 6 and 11 px | (no slice run) |

- With c > 0 the alternation gives neighbouring radius bins echoes c+j and c−j. M therefore jumps between thin annuli
  (brain T2: about 0.76 vs 1.5), and the jumps repeat until the earlier echoes run out at about 2c bins. Then comes one
  bright annulus and a smooth decay. In image space this gives **ring sidelobes**. This is a property of the rule, not
  of SPACE.
- Knee (c=1) shows almost no ringing. It is dominated by **blur** from the 500 ms train: a PSF energy of 0.65 in the
  first 20 px, and 23 dB on the full grid. Short-T2 cartilage does not survive this train; see open decision 1.
- **So the ordering rule is not settled** (open decision 5). Candidates:
  - (a) Keep centre-out alternating. Simple, but it rings for any c > 0.
  - (b) Linear in one axis (echo monotone in signed ky, kz across trains). This is closer to the vendor SPACE ordering:
    the weighting is smooth, so there are no rings, but the blur is one-sided.
  - (c) Radius-monotone from the first kept echo (c = 0). The contrast then comes from the variable-flip-angle design's
    equivalent TE (Busse 2006), not from where the centre sits. This needs a train designed for each contrast.

## Validation

Done (`tests/test_epg.py`, `tests/test_echo_train.py`, 22 tests, CPU):
- EPG equals a line-by-line numpy port of `FSE_signal.m` + Hargreaves' `epg_rf`/`epg_grelax`/`epg_grad` on the full CUBE
  train, to 1e-12, for 3 tissues.
- EPG equals an independent isochromat Bloch simulation (spins spread over one crusher cycle) to 1e-10 in magnitude, on
  the first 30 echoes of the train (complex phase not compared). The echoes are linear in the starting Mz.
- An all-180 deg train gives exp(-n ESP/T2). The first echo is sin^2(alpha_1/2) exp(-ESP/T2). The CPMG echoes are real.
  `gradcheck` passes for the flips and T2.
- Echo rule: every echo holds an equal share (±1) of a variable-density mask. The centre is read at the centre echo
  with weight 1. The rank is monotone in radius. The stepwise rule equals the single-step rule per step. The noise
  top-up restores sigma.

Planned:
- Optional, against a real scanner: put the T2 Shuffling knee slice's fitted maps through the operator and compare the
  result with its 23k measured per-echo samples. This needs option B/C machinery (per-pixel T2), so it waits.

## Pipeline wiring (2026-12-01)

User decisions (2026-12-01): ordering **linear in ky** (decision 5 (b)); **designed trains per contrast** from
`vfa_design.py` until the real SPACE trains arrive (decision 1); **unweighted target** (decision 2); **no noise top-up**
in v1 (decision 4). Option A tissues stay (one per contrast).

- Config: the top-level `echo_train` block in `configs/config.yaml` (ordering, ESP 5 ms, max flip 180 deg, reference
  tissue T1/T2 1000/100 ms for the design, and per contrast the tissue, train length and optional centre echo). Brain
  FLAIR and T2 use 128 echoes, knee PD and PDFS 40. `slice_contrast` names a slice's contrast from its condition (knee) or
  its file name (brain). Run names gain `echo-linear-ky`.
- `EchoTrainSimulator` (echo_train.py) designs one train per train length, normalises each contrast's echoes to its
  centre echo (default length // 2 for linear_ky, where a symmetric mask puts ky = 0), and caches the designed flips
  under `~/.cache/seqmri/echo_trains` (design about 1 min on CPU for 128 echoes; `SEQMRI_CACHE_DIR` overrides).
- Calibration: the pre-selected centre is read before step 0 at the centre echo, so it keeps weight 1. The first step
  reads the unweighted centre, and the sensitivity net and ACS header, which read only the centre, are unchanged.
- Steps (`_sample_steps`): each step's new samples are one block of trains, ranked among themselves. A location keeps the
  weight of the step that read it, so every step reads `y * W * M_i` with weights fixed by the steps before it (causal),
  and the final reconstruction gets `M * W * y`. A not-yet-acquired location carries the weight the latest step's
  ranking would give it, so a straight-through mask gradient there sees a weighted value, not an unweighted one.
  The weights carry no gradient.
- K = 1 (LOUPE) reduces to one block, so the LOUPE and multi-step arms run under the same physics.
- The forward needs `echo_contrasts` and returns `echo_weights`. `reconstruct_from_mask`, `cross_decode` and
  `step_panels` take the forward's weights and refuse to run without them on an echo-train model, because the final
  mask alone cannot say which step read which location. `eval_multistep_adaptivity.py` passes them since 2026-12-03.
- Refused with echo trains: line masks, the clairvoyant `sampler_input='full'`, SSDU / pseudo targets, and
  `counterfactual_step`.
- Default-train weights on an R=8 variable-density 320x320 mask (12,839 samples), one block: FLAIR 0.75-5.49 (mean 1.10),
  T2 0.92-4.26 (mean 1.09), knee 0.52-3.95 (mean 1.21). The first echoes sit above the plateau, so one ky edge is up to
  5x brighter.
- Tests: `tests/test_echo_train_pipeline.py`. A CPU smoke run (2026-12-01) went through the real config, model
  builder and manifest loader on a mixed FLAIR / knee PD / PDFS batch: 4 steps, the final VarNet reconstruction,
  finite and nonzero sampler gradients, and the step figures.
- **Physics alone, full sampling.** Every acquired location of a slice read as one linear-ky block, compared with the
  unweighted image inside the metric mask, on 16 training slices: FLAIR 31.0-37.4 dB (SSIM 0.918-0.966), knee PD
  36.3-42.0 dB (SSIM 0.961-0.987), knee PDFS 27.9-38.2 dB (SSIM 0.913-0.964). The weighting costs brain about as much as
  knee. (A first check that ranked all 320 columns put FLAIR's brightest and dimmest echoes on its empty columns and
  gave 62-64 dB; that was wrong.)
- **Caveat for the first experiment.** Under option A with no noise top-up, the acquisition is exactly W times the
  unweighted acquisition, with W known and above 0, so no information is lost. The VarNet's data consistency does not
  know W. A dB cost then measures the reconstructor's ignorance of W (model mismatch), not lost information, and an
  adaptive sampler has nothing physical to exploit. Information is really lost only with a noise top-up (SNR varies by
  echo) or option B (tissues weighted differently). A W-aware forward operator (M W F S in data consistency) is the
  other half. Open decision 6, settled 2026-12-03 as (a), below.

## Option (a): reconstructor knows W, plus thermal noise (2026-12-03)

- **The scan model** (`EchoTrainSimulator.observe`): y = W k + n. With `echo_train.dc: divide` (default) the sampler,
  the sensitivity estimate and the reconstructor all get y / W. That is the reconstructor's forward operator becoming
  M W F S: its data consistency compares an unweighted estimate with k + n / W. Dividing before the reconstructor,
  rather than putting W into each cascade's DC step, covers both DC modes, the fused path, the zero-filled start and
  the extent projection at once, and avoids a W² step-size blow-up (W reaches 5.5). `dc: blind` keeps the v1
  model-mismatch behaviour for comparison. Run names gain `-dcblind` and `-noise<scale>`.
- **Without noise, divide loses nothing**: a test pins divide-without-noise to the echo-off forward (same masks, same
  output to float precision), and on real slices the full grid comes back at about 155 dB.
- **Noise** (`echo_train.noise_scale`, default 1.0; `ScanNoise`): sigma0 is the source k-space's own per-coil noise,
  a robust (MAD) estimate over the acquired samples beyond 0.8 of the acquired extent in both directions. On knee it
  matches the image-background estimate to within 4%; on FLAIR the background reads about 0.8x, as a third of its
  columns are zero-filled. Every sample is lifted to noise_scale x sigma0, with one standard-normal draw per location
  fixed across steps, and zero where the source acquired nothing (so extent detection still works). A sample with
  W > noise_scale already carries W x sigma0, which added noise cannot remove, so it keeps that.
  - Convention: anchor the k-space centre (W = 1), where nearly all the image energy is, to the source's SNR. The
    other convention, every sample at max(W) x sigma0 (the exact constant-noise scanner), lets the one or two
    brightest echoes set the whole scan's SNR: 4-5.5x the source noise at the centre, and 8.7-30.5 dB instead of
    32.9-51.6 dB on the full-grid check below. It is still available as noise_scale = max(W) (5.49 FLAIR, 3.95 knee).
  - Consequence of noise_scale 1: every sample with W >= 1 comes out of y / W exactly as the source sample, and only
    the dim half of ky changes, gaining noise of std sigma0 sqrt(1/W² - 1): at most about 0.9 sigma0 for FLAIR
    (min W 0.75) and 1.6 sigma0 for knee (min W 0.52). Expect small effects at this setting; bracketing noise_scale
    (1 vs max(W)) is the natural design for the first experiment.
  - The approximation is the extra noise on samples with W > noise_scale. With the designed trains, W > 1.25 holds for
    8% of FLAIR samples, 5% of T2 and 28% of knee (W > 2: 4%, 3%, 10%; W > 4: 2%, 1%, 0%), all at one ky edge. Knee has
    more because the trains hold their plateau for the 1000/100 ms design reference, not for 37 ms cartilage, which
    keeps decaying through the train (W runs 3.95 down to 0.52). So in the y / W domain the bright echoes buy no SNR
    beyond the source's and the dim echoes lose SNR: exact for W <= 1, conservative above.
  - noise_scale is a free assumption about the SPACE scan's SNR relative to fastMRI's 2D TSE, not something the data
    fix.
- **Physics alone, full sampling** (same 16 slices as above, plain inverse FFT RSS vs the unweighted image, inside the
  metric mask): divide without noise about 155 dB; divide with noise_scale 1: FLAIR 46.2-50.9, knee PD 41.5-51.6, knee
  PDFS 32.9-44.5 dB; blind without noise (v1): 27.9-42.0 dB. With noise_scale = max(W) the same slices drop to 8.7-30.5
  dB.
- **Validation and evaluation noise**: training draws fresh noise each forward. Validation seeds each slice's draw from
  `slice_noise_seed(fname, slice_id)`, which the trainer and `eval_multistep_adaptivity.py` both pass, so a slice gets
  the same noise in any batch and at any batch size.
- **Eval script**: sample_trajectory's masks are scored with `echo_weights_for` (the weights depend only on the step
  masks and contrast, so a donor's masks get the weights they would have on this slice) and `echo_noise_for`. The
  sensitivity probes are skipped for echo-train models (`counterfactual_step` does not simulate echo trains), and
  cross-decoding refuses to mix runs with and without echo trains or with different echo settings.
- **Checked on CPU** (2026-12-03): the trainer's own `train_epoch` (one seq_adapt_2d K=2 batch) and `val_epoch`
  (one batch, with the fixed-example and step figures) run with echo trains on; two validation passes from the same
  global seed are identical, so the seeded noise repeats (unseeded passes differ only through validation's fresh mask
  draws). Tests: 23 in `tests/test_echo_train_pipeline.py`; full suite 413 passed, 2 skipped (GPU-only), 2 failing
  only on the broken sigpy install.
- **Not done**: DC gives the noisier low-W samples the same trust as the rest. A noise-weighted DC (step scaled by W²
  over its maximum) would be the next refinement. The GPU path (compiled U-Nets, fused coil ops) has not run with echo
  trains; the weighting happens before the reconstructor, so the risk is low.

## Option B: segmented tissues, each read with its own echoes (2026-12-03)

- **Scan model** (`EchoTrainSimulator`, `echo_train.tissue_model: segmented`; default stays `representative`):
  y = W_A k + sum_t (W_t - W_A) F[p_t x] + n, where p_t are soft tissue maps, W_t = s_t[echo] / s_t[centre] is tissue
  t's own echo weighting and W_A the representative tissue's. The unsegmented rest (background) keeps W_A, and every
  tissue keeps its fastMRI contrast at the centre echo, so the target is unchanged. Normalising each tissue to its own
  centre echo also cancels its TR steady state and the FLAIR inversion (the echoes are exactly linear in the starting
  Mz). Per-tissue T1 still enters through the stimulated echoes, which EPG models.
- **The reconstructor knows the train, not the tissues**: `dc: divide` still divides by W_A. B therefore loses
  information even with `noise_scale: null`. Noise top-up takes the source noise as scaled by W_A; the noise inside
  the tissue terms is reweighted slightly differently, which the top-up ignores.
- **State**: the simulator now carries the echo index of every location (`EchoAcquisition`: echoes, contrasts, noise,
  tissue k-spaces), not W, because W_t cannot be recovered from W_A (the plateau makes it many-to-one). The forward
  returns `echo_acquisition`; `reconstruct_from_mask`, `cross_decode`, `step_panels`, the trainer and
  `eval_multistep_adaptivity.py` take it, and `echo_acquisition_for` rebuilds it from a trajectory's step masks.
  The sensitivity estimate reads the calibration state (`at_calibration`: every location at the centre echo).
- **Segmentation v1** (`activemri/physics/tissue_segmentation.py`): a deterministic batched 1D Gaussian mixture on the
  log coil-RSS image inside the trainer's metric-mask body region, one component per tissue, components ordered by
  mean and matched to the config's tissues darkest first. Pluggable: anything returning maps [B, T, H, W] with
  sum <= 1 can replace it (brain now uses FSL maps, below). Memory: each tissue's k-space is B x C x H x W
  complex, about 200 MB per tissue at batch 16, 16 coils, 320².
- **Tissues** (config comment has the sources): FLAIR [unidentified (skull, nulled CSF) at W_A, WM 1084/69,
  GM 1820/99]; T2 [WM, GM, CSF 4309/1886]; knee PD [muscle 1420/32, cartilage 1240/37, fat 371/50]; knee PDFS [muscle,
  cartilage, fluid 3620/767] (T1/T2 ms, 3 T). Heuristics: PD's bright class is called fat (fat and fluid are both
  bright); PDFS's darkest class holds muscle, bone and suppressed fat. EPG has no J-coupling, so FSE's bright fat is
  not modelled.
- **Gate, physics only** (same 16 slices; full grid as one linear-ky block; reconstructor divides by W_A; no noise;
  plain inverse-FFT RSS vs the unweighted image inside the metric mask): knee PD 58.8-66.2 dB (its tissues evolve
  alike), knee PDFS 32.3-44.3 dB (long-T2 fluid departs from cartilage), FLAIR 51.3-53.4 dB. A first FLAIR run that
  called the darkest class CSF gave 36.3-40.7 dB; the tissue-map figure (`tissue_maps.png`, git-ignored, next to this
  doc) showed that class was mostly skull and scalp, so it became "unidentified". **The numbers depend heavily on
  segmentation quality**, and the intensity mixture is visibly crude on edge slices and on PDFS; any B result carries
  that caveat until a real segmentation replaces it.
- **Checked**: tests pin that zero tissue maps, or tissues all equal to the representative one, give exactly A; that
  the calibration region reads unchanged; that B with divide and no noise is not lossless; that B round-trips through
  `reconstruct_from_mask` and slicing. The trainer's `train_epoch` and `val_epoch` ran on CPU with B on.

### FSL brain tissue maps (2026-12-04; `echo_train.brain_segmentation: fsl`, the default for segmented brain)

The user chose the lab's FSL install (`/export/scratch/bkadota/envs/fsl`: `bet`, `fast`; no `flirt` or FIRST) over
installing SynthSeg. Brain slices now read FSL maps from a per-volume cache; knee keeps the intensity classes.

- **Skull stripping is required.** FAST on a whole fastMRI head spends two of its three classes on background noise and
  puts every tissue in the third (`fsl_skull_strip_check.png`, a T2 and a FLAIR volume). After BET it gives a clean
  WM / GM / CSF split on T2. BET `-f 0.3 -R`: the default 0.5 clipped bright peripheral CSF on the T2 volume.
- **Pipeline** (`activemri/physics/brain_tissue_maps.py`, built by `scripts/preprocess/build_brain_tissue_maps.py`):
  1. stack every slice of the file on the training grid (`FastMRIDataset.slice_kspace`, refactored out of
     `__getitem__` with no change to what it serves), before the per-slice normalisation, so the volume keeps one
     intensity scale; voxel size from the ISMRMRD recon field of view (0.69 x 0.69 x 7.5 mm on FLAIR);
  2. BET, then FAST on the stripped brain. FLAIR gets 4 classes, the two brightest merged into GM: with 3 its weak
     grey/white contrast put cortex and white matter in one class and left GM a few specks. T2 and T1 keep 3;
  3. classes named by mean intensity per contrast (FLAIR CSF < WM < GM, T2 WM < GM < CSF, T1 CSF < GM < WM);
  4. FAST's volume fractions turned into signal shares (fraction x tissue brightness above the coil-RSS noise floor,
     removed in power; `signal_shares`, tested without FSL);
  5. the head outside BET's brain added back as `extracerebral` (scalp, skull, muscle, fat) from the trainer's
     metric-mask body region; it is read at the representative weights (`brain_tissues.extracerebral: [null, null]`).
  The cache holds uint8 maps per training grid and volume (`<cache>/v3/320x320/<file>.npz`); a missing grid raises an
  error that names the builder and the `misc.resolution` override. Building needs FSL and nibabel (the venv's nibabel
  is broken like pytest and sigpy; this build used one installed in a scratch dir, so a rebuild needs
  `uv sync --reinstall` or a durable nibabel). 120 FLAIR volumes, 12 single-threaded workers: about 7 min.
- **Shares across the 120 FLAIR volumes** (signal shares inside the brain): median WM 30%, GM 51%, CSF 20%; seven
  volumes lean further to GM (WM 15-17%, GM 60-62%), where FAST's darker tissue class took the CSF-tissue boundary
  instead of white matter. GM and WM relax alike (T2 99 vs 69 ms), so that error barely moves the simulation.
- **Coverage**: BET finds no brain on 197 of 1,896 FLAIR slices (10.4%, the edge slices of a 7.5 mm stack); those
  slices fall back to option A.
- **Gate with FSL maps** (same slices as above): FLAIR 35.3-39.7 dB (one edge slice without brain: lossless), against
  51.3-53.4 dB with the intensity classes. Ablation: reading CSF at W_A lifts FLAIR to 46.6-51.7 dB, GM at W_A
  changes it by <= 0.4 dB, both together make it lossless. So **CSF carries FLAIR's whole option B cost**: 89% of
  CSF's signal share sits in nearly pure CSF pixels (ventricles, wide sulci), and in these fastMRI FLAIRs CSF still
  reads 41% as bright as WM above the noise floor (10-90%: 33-47%), so the source's CSF null is incomplete and that
  residual signal follows CSF's flat long-T2 echo curve. Switching from volume fractions to signal shares and removing
  the noise floor moved FLAIR by <= 0.7 dB. Whether a SPACE FLAIR would keep this residual CSF is an open decision.
- Figure: `fsl_vs_intensity_maps.png` (git-ignored, next to this doc): intensity classes vs FSL maps on three FLAIR
  slices.

#### Skull stripping replaced by SynthStrip (2026-12-04, cache v5; the current pipeline)

The BET maps above had oddities the user flagged; the tuning tried and what replaced it:
- **BET is unreliable on these thin stacks** (16 slices of 4.5-7.5 mm cover less than a brain's height): its 3D surface
  skips the vertex slices and on some volumes runs far outside the head (34% of the mask outside it on
  file_brain_AXFLAIR_202_6000550, 2-3x the head's area on upper slices). BET -Z, -f up to 0.6 and -g did not stop it;
  -B needs flirt (not installed). It is not even reproducible there: the cached v3 mask was tight (13% of the volume),
  identical reruns of the same code now give 34%, three out of three.
- **Head-clipped 3D BET with a per-slice (2D) BET fallback** (cache v4, trialled on four problem volumes): middle slices
  improved, but 2D BET took nearly the whole head where 3D failed, and the vertex caps it recovered were labelled
  wrongly (a whole cap called CSF).
- **SynthStrip** (Hoopes et al., NeuroImage 2022; Docker `freesurfer/synthstrip:1.8`, CPU, ~15 s per volume) replaced
  BET. It needs the volume's true orientation (`oriented_affine`: rows anterior to posterior, slices inferior to
  superior); with a bare diagonal affine it cut off whole hemispheres. With it, every middle slice gets a tight mask
  inside the skull, the runaway volume included, and the vertex caps get none.
- **FAST: 3 classes, -H 0.3, for every contrast.** FLAIR with 4 classes had matched anatomy on some volumes and let GM
  swallow WM on others (WM 16-18%); 3 classes split plausibly everywhere, GM under-counted but consistently. Classes are
  named by membership-weighted mean intensity, so a class with few confident voxels cannot land in the wrong slot (it
  had once labelled 0% CSF).
- **Per-slice and per-volume rules**: the mask is clipped to a generous head mask (smoothed image above 3x the noise
  floor, which keeps the scalp the trainer's metric mask can miss) shrunk by 4 mm; a slice whose brain covers under 15%
  of its head gets no maps (131 such slices); a volume is excluded (maps zeroed; option B drops it from the dataset,
  `echo_train_excluded_files`, while option A keeps it: user, 2026-12-04) when >2% of its mask lies outside the head, a slice's brain fills >90% of its head, no slice has a brain,
  or a share leaves WM 20-70%, GM 15-60%, CSF 5-35%. Each volume's checks are stored with its maps and in the build summary.
- **Result over the 120 FLAIR volumes** (~15 min, 12 single-threaded workers): 2 excluded, both on tissue shares
  (file_brain_AXFLAIR_201_6002867 GM 12%; file_brain_AXFLAIR_201_6002968 WM 14% / CSF 38%, a volume with large FLAIR
  white-matter hyperintensities). Kept volumes: median WM 50% / GM 33% / CSF 17% (5-95%: 41-57 / 22-46 / 10-26); maps
  on 74% of head slices on average. The four volumes that failed under BET all pass. Figures (git-ignored):
  `synthstrip_review.png` (both excluded volumes and six random kept ones).
- **Gate, FLAIR** (full grid, no noise): 38.1-41.9 dB on segmented slices; CSF at W_A lifts it to 47.7-49.3 dB, GM at
  W_A changes it by <= 0.6 dB, so CSF still carries the cost. **Decision (user, 2026-12-04): keep the residual CSF as
  the source has it** (no extra nulling).
- **Why the two volumes fail** (`excluded_volumes.png`, scratch): SynthStrip's masks are good on both; FAST's three
  classes are taken over by FLAIR hyperintense pathology. 6002867 (atrophy, periventricular hyperintensities): dark
  class 33% (wide sulci and ventricles), middle 56% (cortex and WM together), bright 12% (mostly the hyperintensities,
  so "GM" holds lesions). 6002968 (large WM lesions): class means nearly equal (0.24 / 0.29 / 0.30 of the volume
  maximum), the dark "CSF" class covers 40% of the brain, mostly normal WM.
- Building now needs Docker (the SynthStrip image) as well as FSL and nibabel.

### Knee fluid maps (2026-12-05; `echo_train.knee_segmentation: fluid`, `activemri/physics/knee_tissue_maps.py`)

**Only fluid needs a map.** Ablation on the intensity classes (full grid, no noise, PSNR of the weighted vs unweighted
image): PDFS 35-46 dB with all classes; reading muscle at W_A changes nothing, reading fluid at W_A lifts it to
60-70 dB. PD 58-64 dB; muscle at W_A +1 dB, fat at W_A 67-72 dB. Muscle (T2 32 ms), cartilage (37 ms) and fat (50 ms)
follow nearly the same 40-echo curve, so the maps hold fluid alone (T1/T2 3620/767 ms) and everything else reads
the representative (cartilage) weights.

**The intensity classes mislabel fluid.** On PDFS the bright class covered 23-50% of the knee: coil-bright muscle
near the elements, not joint fluid (`knee_intensity_classes.png`, scratch).

**PDFS**: coil-RSS volume on the training grid, body mask, N4 bias correction (SimpleITK, fitted on a 4x4x1 shrunken
grid), then FSL FAST with 4 classes (`-t 2 -n 4 -H 0.3 -N`, FAST's own bias correction off). The brightest class's
partial-volume fraction is the fluid fraction: 4-8% of the knee on the checked volumes, in the joint space and
recesses (`knee_n4_fast_trial.png`). FAST alone (its own bias correction) left the side-to-side coil shading in.
- Skin rule: joint fluid never reaches the skin, so every region of fraction >= 0.5 within 3 mm of the body edge
  (grown 2 px into its rim) is removed. It catches failed fat suppression at the subcutaneous rim, but a rim a few mm
  inside the skin survives (file1002478: 18% -> 15.6%).
- QC: a volume's fluid fraction of the body must lie in 0.5-20%; failing volumes get zeroed maps and are dropped from
  option B datasets, as for brain. On the 120 local volumes (median 6.2% fluid, range 2.9-33%) one fails:
  file1000983, 33% (23% after the skin rule), fat suppression failed.

**PD**: fluid and fat are both bright, so intensity cannot separate them. A small 2D U-Net (`FluidNet`, 16 channels,
depth 4, plus a learnable output bias starting at -3) maps the N4-corrected PD slice to the fluid fraction. It is
trained on the patients scanned with both PD and PDFS (`scripts/preprocess/train_knee_fluid_net.py`):
- Labels: the PDFS fraction above (skin rule applied), moved onto PD by the pair's median in-plane shift (phase
  correlation of edge maps). The pairs are offset by a steady 0-3 px, mostly along rows; per-slice estimates scatter
  1-1.8 px. Slices more than 3 px from the median or with edge correlation < 0.3 are left out (`aligned_label`).
  Pairs with different slice counts are skipped (one val pair, 36 vs 33 slices).
- Loss: per-pixel BCE inside the body plus the slice's total-fraction error (what drives the simulation).
- Pairs (manifest patients, test excluded): 52 train (50 of them need tier-L volumes, streamed from CoreHPC by
  `build_knee_tissue_maps.py stream`: copy, prepare, delete the raw file), 8 val (7 usable).
- The network runs on every PD volume, paired or not, so all PD maps come from one method. Mixed-split pairs train,
  so a val-split PD volume in such a pair gets an in-sample map (fine for the simulator; FluidNet's own val never
  sees them). The final-epoch checkpoint is kept: 7 val pairs are too few to select on.
- Pass criteria, fixed 2026-12-05 before the first trained run (`scripts/preprocess/eval_knee_fluid_net.py`, medians
  over the val volumes, also per field: val is 5 pairs at 3 T and 2 at 1.5 T, train 27 + 27):
  1. |predicted - label| fluid fraction of the body <= 1.5 percentage points.
  2. Soft Dice against the label above a uniform map at the volume's true fluid fraction (weak by construction:
     the uniform map's Dice equals the mean fraction).
  3. The PD slice simulated (option B, full grid, no noise) with the predicted map vs with the label map: PSNR at
     least 3 dB above the same comparison for the uniform map. The main test; the untrained net is +0.5 dB.
  4. Option B cost (gate PSNR, weighted vs unweighted) with the predicted map within 2 dB of the label map's.
  Untrained (2 pairs, 3 epochs): 1 and 2 pass, 3 and 4 fail (gate 54.5 vs 51.0 dB, the label maps' cost understated).
- **First run, FAIL (2026-12-05; wandb vt7359uj; `nets/c16_s0` in the knee cache).** 46 train pairs (1288 slices; of
  54, 7 have different PD/PDFS slice counts and 1 PDFS fails QC: file1002045, FAST put the marrow in the fluid
  class), 60 epochs, final checkpoint. Val medians: fraction error 1.3 points (pass), Dice 0.40 vs uniform 0.07
  (pass), psnr vs label 51.7 vs uniform 50.3 dB (fail), gate 56.1 vs label 51.0 dB (fail). Same pattern at 3 T (5) and
  1.5 T (2). The maps find the joint line, recesses and suprapatellar fluid but are soft (0.3-0.7 where the label is
  ~1) and miss thin structures; a smooth map's energy sits near the k-space centre, where W ~ 1, so the PD cost comes
  out ~5 dB too low.
- **Criterion 3 is not a valid test with these labels.** The label itself shifted by (1, 1) px (1.4 px diagonally) scores
  psnr vs label 48.4 dB (median), below the uniform map (50.3); (2, 0) px scores 50.1 (an along-row shift costs less
  on these mostly horizontal structures), the label blurred by 1.5 px 52.1. With 1-2 px residual PD/PDFS
  misregistration it rewards blur. The gate (criterion 4) does not change with a shift (51.0 dB at all three),
  so it is the test that counts; a blurred label also raises it (53.5 dB median, +8 dB on two volumes). Scratch:
  `knee_label_ceiling.py`.
- Cause of the blur: the loss, not generalisation. The mean prediction where the label is >= 0.9 is 0.57 on train
  pairs and 0.51 on val: a per-pixel loss on labels misregistered by 1-2 px is minimised by the expected (blurred) map.
- **Revised before run 2 (2026-12-05):** the loss takes, per slice, the least BCE over the label's integer shifts
  within +-2 px (`--shift-tolerance 2`, `knee.shifted_copies`). Criterion 3 becomes shift-tolerant: per slice the label
  is moved by the shift within +-2 px that best matches the candidate map (least L1 in the body) before simulating;
  the uniform control gets the same treatment. Criterion 4 (gate within 2 dB of the label's) stays the primary
  test, and the uniform map's gate is reported as a reference. The 2 dB tolerance is a choice, not derived from the
  downstream experiment. Run c16_s0 is rescored the same way.
- **Run 2, FAIL (2026-12-05; wandb 2xpy71fw; `nets/c16_t2_s0`).** Shift tolerance changed nothing: fraction error 1.2
  points, Dice 0.40, psnr vs label 51.7 vs uniform 50.2 dB, gate 55.9 vs label 51.0 dB (run 1 rescored: 51.7 / 50.2,
  gate 56.1). The uniform map's gate is 56.0 dB: on the gate the net is no better than a flat map at the true
  fraction. Mean prediction where the label is >= 0.9 is still 0.55 (train) / 0.50 (val), so misregistration was
  not the cause.
- **Mechanism: amplitude, not blur.** The label scaled by 0.5 raises the gate by 4.5-5.3 dB (median ~55.5, the net's
  56); x0.75 by 1.7-2.2 dB; a 1.5 px blur by 0-8 dB depending on structure. The tissue term p x carries p of the
  fluid signal, so a map at ~0.5 inside fluid halves the reweighted part. The net outputs a calibrated probability
  (fluid vs fat is ambiguous on PD), which is what BCE + total fraction reward; the simulator needs a plausible hard
  map. Scratch: `knee_label_amplitude.py`.
- PD gate context (full grid, no noise): label maps 51.0 dB, FluidNet 56 dB, uniform map 56 dB, intensity classes
  61-63 dB. Not built into the cache; `knee_segmentation` stays `intensity` until a decision.
- **Run 3 (user, 2026-12-05): soft Dice term** (`--dice-weight 1`, shift tolerance 0, otherwise run 1). Same criteria;
  criterion 4 decides. If it fails, knee PD maps are parked as future work and the work turns to brain (user).
- **Run 3, FAIL -> knee PD PARKED (2026-12-05; wandb s4d3x7nk; `nets/c16_d1_s0`).** Gate 53.8 vs label 51.0 dB
  (2.8 dB short; run 1 5.1), Dice 0.49 (run 1 0.40), fraction error 1.6 points (fails; predictions run 0.1-2.0 points
  low), psnr vs label 51.3 vs uniform 50.2 dB. 1.5 T: gate 52.4 vs 49.2; 3 T: 54.9 vs 51.0. Dice moves the maps
  towards committing but trades total fraction for it. Worst volumes (file1000831, file1001298: gate 57.5 vs 49-51
  dB) are the ones with large recess / suprapatellar fluid.
- **Parked state.** Ready and usable: PDFS fluid maps (prepared for every local and tier-L PDFS; `maps` stage writes
  them), the simulator path (`knee_segmentation: fluid`, knee QC exclusion), FluidNet training and evaluation, 204
  prepared volumes in the knee cache. Not done: PD maps, so `knee_segmentation` stays `intensity` (knee option B
  numbers keep the intensity classes, whose PD cost is ~11-13 dB understated). Ideas if resumed: tune the Dice weight
  against the total-fraction term; recover the 7 slice-count-mismatched train pairs by slice position; option 3
  (paired PD volumes use their aligned PDFS label, the net only the unpaired ones); a larger net. The work turns to
  brain (user, 2026-12-05).

**Both**: the fraction becomes fluid's share of each pixel's signal, fraction x fluid brightness / pixel signal, with
the scan's own intensities, the RSS image with its noise floor removed and N4's bias correction applied
(`fluid_signal_share`), since a half-fluid pixel gives fluid most of its signal
on PDFS (fat suppressed) and much less on PD (fat bright).

**Gate with the real fractions** (full grid, no noise): PDFS 43-46 dB. PD with the paired PDFS fraction converted to
PD's own signal share: 48-51 dB, against 61-63 dB with the intensity classes, so the classes understate the PD cost by
11-13 dB.

Build: `build_knee_tissue_maps.py prepare` (local volumes) and `stream` (tier-L pairs), then
`train_knee_fluid_net.py`, then `build_knee_tissue_maps.py maps --net <checkpoint>`. Needs FSL, nibabel and SimpleITK.

## Literature: is this the state of the art? (2026-12-03)

- **EPG is the standard tool for variable-flip-angle FSE signal**: Busse 2006 and Mugler 2014 design trains with it,
  T2 Shuffling (Tamir 2017) models the echo evolution with it, and Dawood et al. (MRM 2025, 3D FSE at 7T) optimise
  flips end to end through a tissue-wise EPG. Our EPG matches Hargreaves' code and an isochromat Bloch simulation to
  1e-10.
- **The current practice for the image side is tissue-wise, not one tissue per contrast.** Dawood et al. segment a
  BrainWeb phantom into WM / GM / CSF, run EPG per tissue (M0, T1, T2), make a k-space per echo, and assemble one
  k-space from the echo segments the sampling table (linear view order) assigns: our option B, for which
  `multi_tissue_kspace` already exists. Option A is a deliberate coarsening; its known cost is that every tissue in a
  slice gets the same weighting, so contrast-dependent blur (CSF vs WM) is missing.
- **The full simulator is MR-zero / phase distribution graphs** (Loktyushin 2021, Endres 2023): differentiable Bloch
  physics per voxel with T1, T2, T2*, PD, diffusion, B0 and B1, used on BrainWeb maps. For Cartesian spin-echo
  echo-train weighting it adds B1 (flip scaling), T2* during the readout and diffusion over EPG; none of these is the
  first-order effect here.
- **Death by Retrospective Undersampling** (Rajput et al., MICCAI 2024, same Erlangen group): retrospective
  undersampling of transient-state sequences (their example IR-FLASH; TSE and FLAIR named) is not what a prospective
  scan would measure, because shortening the acquisition changes the magnetization dynamics. A VarNet trained on
  retrospective 5x data loses SSIM 0.99 -> 0.94 (RMSE x4) on prospective data; training on correctly simulated data
  fixes it. Their remedies are (i) simulate the prospective data and (ii) use the differentiable Bloch operator in
  the reconstruction. Our causal per-step weighting is (i) and option (a) is a diagonal version of (ii). Their effect
  is much smaller for us: SPACE keeps the ETL fixed and runs fewer trains at R=8, and with spoiling between trains
  every train starts from the same Mz (verified to 1e-12 above), so the history across trains is one global scale.
  What does change with the mask is which echo each location gets, which the per-step ranking models.
- **Parameter maps for option B/C on fastMRI data**: none of these papers uses real k-space with per-pixel maps; all
  simulate phantoms. Routes, in rough order of effort:
  1. Segmentation, then tissue-wise EPG on the real k-space (Dawood's recipe on our data): brain WM / GM / CSF
     (e.g. SynthSeg) and knee cartilage / muscle / fat / fluid, literature T1 / T2 per class.
  2. Maps predicted from the weighted images: self-supervised networks that predict T1 / T2 / PD from conventional
     slices and resynthesise them through a Bloch model (Belousova et al., arXiv 2609.35273, 2026; a 2026 MedIA paper).
  3. SKM-TEA (Desai 2022): 155 3D qDESS knees with raw multi-coil k-space and T2 maps (fit with DOSMA). Real 3D
     k-space gives a true ky-kz plane, but the "fully sampled" data is ARC-synthesised from 2x1 and qDESS is not SPACE.
  4. BrainWeb maps with fastMRI coil maps: exact ground truth, synthetic anatomy.
  5. The in-house 3D SPACE scans, with the real trains.
- **No work found that learns the k-space sampling or its echo assignment under echo-train physics.** AutoSamp learns
  3D sampling and is applied prospectively on CUBE, but without an echo model; Dawood learns flips with a fixed view
  order; joint temporal ESPIRiT / T2 Shuffling randomise the order but don't learn it.

## Next steps

1. First experiment, via the experiment loop: LOUPE+VarNet R=8 with vs without echo weighting (dc divide,
   noise_scale 1), both trained and scored in the weighted world. Questions: what does the weighting cost in dB, and
   does the learned mask move?
2. Option B is built (`tissue_model: segmented`), with FSL maps for brain. Knee fluid maps are parked (see the knee
   subsection): PDFS maps work, PD FluidNet fails its gate test, so `knee_segmentation` stays `intensity`. Brain first. Residual FLAIR CSF stays as the source has it (user, 2026-12-04).
3. Then the multi-step SPACE question: the K-step adaptive sampler vs its data-blind twin, both under stepwise echo weighting.

## Open decisions (for the user)

Decisions 1, 2, 4 and 5 were settled for the v1 wiring on 2026-12-01 (see Pipeline wiring), and 6 (with 4's noise
model) on 2026-12-03 as option (a). Still open: the real SPACE trains (1), TE_eff per contrast (3), noise_scale (free),
and option B.

1. **Refocusing trains**: can we get the actual SPACE protocol trains (ETL, ESP, flip schedule, TR) for the in-house
   brain and knee scans? Without them, regenerate trains by prescribed signal evolution (Busse 2006, Mugler 2014), with a
   short train for knee PD.
2. **Target**: the unweighted image (v1 default) or the weighted fully sampled image.
3. **TE_eff per contrast**: the v1 values above are placeholders. fastMRI's header TEs could set them per volume.
4. **Noise sigma**: settled 2026-12-03, per-coil estimate from the k-space corners; the level (noise_scale) is free.
6. **What the first experiment measures**: settled 2026-12-03 as (a), the reconstructor knows W and thermal noise
   makes the weighting lose information. `dc: blind` keeps the model-mismatch variant.
5. **Echo ordering rule**: (a) centre-out alternating, which rings for c > 0; (b) linear in ky; or (c) radius-monotone
   from c = 0 with the contrast set by the train. See the PSF check. My lean is (b) if we get the real SPACE trains, and
   (c) if we design our own.

## Sources

- T2 Shuffling code + data: https://github.com/utcsilab/t2shuffling-support (Tamir et al., MRM 2017, doi:10.1002/mrm.26102)
- EPG: Weigel, JMRI 2015 review; Hargreaves EPG code http://web.stanford.edu/~bah/software/epg/
- Relaxation times: Stanisz et al., MRM 2005;54:507
- Stanford 3D FSE knees: mridata.org; HF mirror `arjundd/mridata-stanford-knee-3d-fse`
- Rajput et al., Death by Retrospective Undersampling, MICCAI 2024: https://papers.miccai.org/miccai-2024/paper/3200_paper.pdf
- Dawood et al., Controlling sharpness, SNR and SAR for 3D FSE at 7T by end-to-end learning, MRM 2025:
  https://arxiv.org/abs/2409.20251 (code https://github.com/MRsources/hyperSpace)
- Dang et al., MR-zero meets RARE MRI, MRM 2023;90:1345; Loktyushin et al., MRzero, MRM 2021 (arXiv 2002.04265);
  Endres et al., Phase distribution graphs, MRM 2023
- Belousova et al., physics-informed self-supervised digital brain phantoms, arXiv 2609.35273 (2026)
- SKM-TEA: Desai et al., NeurIPS Datasets 2021, arXiv 2203.06823
- AutoSamp: arXiv 2306.02888; joint temporal ESPIRiT 3D FSE: ISMRM 2014 #616
