# Is the cost of support-restricted sensitivity maps caused by the whole-image training loss? (2026-12-18)

| | |
|---|---|
| Code | results produced at `c3d374e` (analysis: run checks from wandb (flat warm-up batches end by epoch 12, training wall time)); branch `exp/sense_mask__loss_region_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 38 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Branch:** `exp/sense_mask__loss_region_r8`. Frozen proposal `3717d36` (`reports/sense_mask__loss_region_r8/proposal.md`);
  training code, launcher and identity check `0270e32` (run state 1, all 6 new runs); analysis scripts `b791b85`,
  `30a395b` (figure display) and `c3d374e` (run checks), which produced every result here; results and this report in the
  commit after `c3d374e`.
- **Status:** merged on 2026-12-18 (user verdict: merge). All 12 runs are valid (checks below).
- **Recommendation:** merge. Both frozen criteria are met in 3 of 3 seeds, so the outcome is **Pass**: training the
  L1 loss only inside the scored region stops the brain leak (energy beyond the acquired extent 66.6% → 0.33%) and
  removes 3.06 dB of the 3.36 dB brain cost of `pre_network` maps. Merging adds only the `loss.loss_region` option
  (default `whole`), so nothing on `main` changes behaviour. **Support viable is not met: −0.301 dB against a bar of
  ≥ −0.300 dB**, a miss of 0.001 dB. The proposal tied the CG-DC follow-up to that gate, so whether to start it is
  the user's call. A separate finding, not part of the question: the region loss alone raises the control by
  +0.38 dB on brain and +0.26 dB on knee PD and lowers knee PDFS by 0.15 dB. Making it the default needs its own branch
  (Next steps).

## Proposal vs outcome

| # | Frozen criterion | Number | Verdict |
|---|---|---|---|
| S1 (mechanism) | brain `pre_region` coil-image energy beyond the acquired extent < 1%, 3 of 3 seeds | 0.13% / 0.83% / 0.04% (s42 / s43 / s44); `pre_whole` was 82.7% / 26.7% / 90.5% | **met** (3 of 3; s43 is 0.17 points under the bar) |
| S2 (cost) | brain interaction (`pre_region − null_region`) − (`pre_whole − null_whole`), trainer-region PSNR, ≥ +2.0 dB, 3 of 3 seeds | **+2.17 / +3.68 / +3.32 dB** (mean +3.06) | **met** (3 of 3) |
| Outcome | Pass = S1 and S2 | S1 met, S2 met | **Pass** |
| Support viable | Pass and brain `pre_region − null_region` (trainer region, mean of 3 seeds) ≥ −0.3 dB | **−0.301 dB** (−0.285 / −0.377 / −0.241) | **not met**, by 0.001 dB |
| Reuse condition | whole-loss code bit-identical to the code before the change | 0 of 482 weight tensors differ, same val loss, old code reproducible (`results/identity.json`) | **met**: the parked runs serve as the whole-loss arms |
| Validity checks (carried over from the parked proposal; not frozen here) | crash; pooled SSIM < 0.80; sampled fraction ≠ 0.125; eval mask not deterministic; flat batches after epoch 12 | all 6 new runs reached epoch 40; pooled SSIM 0.849–0.858; fraction 0.125 (min = max); deterministic; last flat batch in epoch 10–11 | **all valid** |

The support-viable miss (0.001 dB) is about 1% of the brain `null` seed spread (0.09 dB). It is reported as not met
because that is the frozen rule. Also, the bar was set against a `null_whole` control, and the region loss itself
raised `null` by 0.38 dB on brain (below), so `pre_region` is measured against a stronger control than planned.

Expected outcomes from the proposal, checked:
- *"Brain `pre_region`: energy beyond the extent falls from 27–91% to < 1%, like knee (0%)."* **Seen:** 0.04–0.83%.
- *"Brain `pre − null` shrinks from −3.36 dB to about knee PD's kept-region gap (−0.6 dB) or less."* **Seen:** −0.30 dB
  (−0.24 to −0.38); inside the support (kept region) −0.12 dB (−0.06 to −0.20).
- *"Knee changes little."* **Partly not seen.** Knee `pre − null` improves by +0.31 dB on PD (per seed +0.28, +0.09,
  +0.57) and +0.35 dB on PDFS (+0.50, +0.30, +0.26), but stays at −1.26 dB (PD) and −1.32 dB (PDFS). Knee `pre` never leaked (0% beyond the extent in both losses), so this is not the leak.
- *"`null_region − null_whole` within ±0.1 dB."* **Not seen:** brain +0.38 dB (+0.37, +0.46, +0.29), knee PD +0.26 dB
  (+0.25, +0.41, +0.14), knee PDFS −0.15 dB (−0.27, −0.04, −0.16). Brain clears its 0.09 dB seed spread in all
  3 seeds; PD clears its 0.14 dB in 2 seeds and ties it in the third.

## Question

A parked experiment (`reports/sense_mask__support_maps_loupe_r8/report.md`) found that zeroing the VarNet's sensitivity
maps outside the object support (`pre_network`) costs 3.36 dB on brain. The brain `pre` models leaked signal through
unacquired k-space into the background, which the whole-image training loss scores but the zeroed maps cannot reach.
This experiment asks: **if the L1 loss is computed only inside the region every PSNR is scored in, does the brain leak
stop, and does the cost of the support shrink?** The support is the one place a patient-specific constraint (the
object outline from the calibration data) enters the reconstruction, so if the cost is only the loss region, the
support becomes usable.

Conventions: R = 8 of the acquired k-space. PSNR is in dB inside the trainer's apodized metric mask (the "trainer
region"), peak = each slice's target maximum, averaged over slices. "Kept" region = trainer region inside the
`pre_network` support. "Cut" region = trainer region outside the support. `pre − null` < 0 means the
support-restricted arm is worse. "Interaction" = (`pre − null` under the region loss) − (`pre − null` under the
whole-image loss), paired by seed.

## Runs compared

| Run | Plain words | Maps | Loss | wandb | Full-val PSNR (dB) | Full-val SSIM | Train time (min) |
|---|---|---|---|---|---|---|---|
| `null_whole_s42/43/44` | control: maps over the whole FOV, L1 over the whole image (the parked `null_s42/43/44`) | `null` | whole | `o10zrz55`, `bvo2db2s`, `w7rejy97` | 32.98 / 32.87 / 32.89 | 0.852 / 0.852 / 0.853 | 33.3 / 33.0 / 32.2 |
| `pre_whole_s42/43/44` | maps zeroed outside the support, whole-image L1 (the parked `pre_s42/43/44`) | `pre_network` | whole | `fyjxm9ag`, `wb0bhjz4`, `9lcv80n5` | 31.04 / 30.52 / 30.69 | 0.825 / 0.828 / 0.822 | 32.8 / 32.6 / 32.8 |
| `null_region_s42/43/44` | maps over the whole FOV, L1 only inside the metric mask (new) | `null` | metric | `c2x1x32l`, `xr38obg4`, `awb58s2t` | 33.09 / 33.14 / 32.97 | 0.857 / 0.858 / 0.857 | 32.7 / 32.4 / 33.0 |
| `pre_region_s42/43/44` | maps zeroed outside the support, L1 only inside the metric mask (new) | `pre_network` | metric | `jkgk5bbm`, `4rv6nomr`, `n3vkji3v` | 32.10 / 32.07 / 32.10 | 0.849 / 0.849 / 0.849 | 34.0 / 32.7 / 32.5 |

All arms: joint LOUPE-2D + E2E VarNet (6 cascades × 18 channels, Muon + LayerNorm), `fastmri_local_v1_flair_knee`,
R = 8 over the acquired region, 10 × 10 preselected centre, slope 10, uniform start, blue-noise draw, flat-mask
warm-up (0.25 of batches, falling to 0 by epoch 12), sampler lr 1e-3, VarNet lr 1e-3 stepped × 0.1 at epoch 36,
40 epochs, batch 16, 20% of the train volumes (brain FLAIR 16 / knee PD 8 / knee PDFS 8 volumes, 772 slices).
`pre_network` support = RSS of the IFFT of the 10 × 10 k-space centre > 0.1 × its max. The region loss
(`loss.loss_region=metric`) is Σ |output − target| × m / Σ m over the batch, with m the binary metric mask of each
slice, built from its Gaussian-apodized fully sampled k-space (`activemri/utils/metric_mask.py`). The whole-loss arms
were trained at `5f8ff1d` on the parked branch; the region arms at `0270e32` from a clean detached snapshot, on
GPUs 0–1, 3 runs per GPU in sequence. Full-val numbers are the trainer's pooled metric over all 1,938 val slices
(`results/<run>_summary.json`; whole arms from the parked report). Train time is wandb's `_runtime` for all 12 runs
(`results/run_checks.json`); the parked report's times for the whole arms (33.5–34.6 min) use a different measure.

## Methods

1. **Identity check** (`reports/sense_mask__loss_region_r8/analysis/identity.py`): `pre_whole_s42`'s recipe for one
   epoch on 10% of the batches, cuDNN autotuning off, run twice from the old code (`main` 4641714, exported with
   `git archive`), once from the new code with `loss_region=whole`, and once with `loss_region=metric`
   (`scripts/launch/local/sense_mask__loss_region_r8/identity_check.sh`). Compares every weight tensor of
   `last_model.pt` and the validation loss.
2. **Scoring** (`reports/sense_mask__loss_region_r8/analysis/score_region.py`): runs the parked report's `score.py` and
   `leakage.py` unchanged on each new run's `last_model.pt` (epoch 40), over all local v1 val volumes (brain FLAIR
   40 volumes / 605 slices, knee PD 20 / 673, knee PDFS 20 / 660). Per slice: PSNR and SSIM in the trainer, kept and
   cut regions. Leak readouts from each model's own maps S and decode x: the share of the coil images' k-space energy,
   Σ_c |FFT(S_c x)|², outside the acquired extent ("beyond extent"), and background fill = mean output over mean
   target outside the support. The whole-loss arms were scored by the same code in the parked report; their per-slice
   files are read from `reports/sense_mask__support_maps_loupe_r8/results`.
3. **Criteria, 2 × 2 tables, strata and masks** (`reports/sense_mask__loss_region_r8/analysis/compare.py`): per
   protocol, arm and seed the mean over slices of each readout; per seed the paired contrasts and the interaction;
   S1, S2, outcome and support viable as frozen. The cut region holds few pixels per slice, so it is reported as
   pooled NMSE = 10 log10(Σ squared error / Σ target energy) (0 dB = an all-zero output). Brain strata by scanner
   model (`configs/datasets/fastmri_local_v1/manifest.csv`). Masks: p = sigmoid(10 × logit) of each run's learned
   map over the grid minus the 10 × 10 centre; smooth band = p blurred by a normalised 4 px Gaussian; Pearson
   correlation of smooth bands (the parked `masks.py` definitions); share of Σp by ring of distance from DC (px).
4. **Training curves, gradient statistics and run checks** (`reports/sense_mask__loss_region_r8/analysis/curves.py`):
   from wandb, per step the training loss, the gradient norms before clipping (total, reconstructor, sensitivity net,
   sampler) and whether the step was clipped (non-sampler norm > 1.0); per epoch the trainer's val readouts (every
   5 epochs, on its 20% val subset). Run checks: flat warm-up batches per run and the last epoch holding one.
5. **Figures** (`reports/sense_mask__loss_region_r8/analysis/figures.py`).

## Results

### The leak and the 2 × 2 on brain

| Brain FLAIR, mean of 3 seeds | `null_whole` | `pre_whole` | `null_region` | `pre_region` |
|---|---|---|---|---|
| PSNR, trainer region (dB) | 32.20 | 28.84 | 32.57 | 32.27 |
| PSNR, kept region (dB) | 32.19 | 28.90 | 32.57 | 32.45 |
| SSIM, trainer region | 0.874 | 0.816 | 0.881 | 0.878 |
| Cut-region NMSE (dB; 0 = output zero there) | −16.08 | −2.47 | −15.92 | −0.46 |
| Coil-image energy beyond the acquired extent | 0.04% | 66.6% | 0.05% | 0.33% |
| Background fill (output / target outside the support) | 1.09 | 0.47 | 1.12 | 0.02 |
| Map energy beyond the acquired extent | 0.03% | 9.4% | 0.11% | 0.80% |

With the region loss, the `pre` models stop putting energy outside the acquired extent and leave the background
empty, and brain `pre` recovers to within 0.30 dB of `null` (within 0.12 dB inside the support).

| Brain, per seed (dB) | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| `pre − null`, whole loss | −2.45 | −4.05 | −3.56 | −3.36 |
| `pre − null`, region loss | −0.29 | −0.38 | −0.24 | −0.30 |
| `pre − null`, region loss, kept region | −0.10 | −0.20 | −0.06 | −0.12 |
| Interaction (S2) | **+2.17** | **+3.68** | **+3.32** | +3.06 |
| `null`: region − whole loss | +0.37 | +0.46 | +0.29 | +0.38 |
| `pre`: region − whole loss | +2.54 | +4.14 | +3.62 | +3.43 |

The interaction clears the +2.0 dB bar in every seed. The seed spread of `pre − null` falls from 1.6 dB to 0.14 dB.

### Knee

| Per seed (dB) | PD s42 | PD s43 | PD s44 | PD mean | PDFS s42 | PDFS s43 | PDFS s44 | PDFS mean |
|---|---|---|---|---|---|---|---|---|
| `pre − null`, whole loss | −1.60 | −1.51 | −1.61 | −1.57 | −1.80 | −1.66 | −1.55 | −1.67 |
| `pre − null`, region loss | −1.32 | −1.42 | −1.04 | −1.26 | −1.30 | −1.36 | −1.30 | −1.32 |
| `pre − null`, region loss, kept region | −0.25 | −0.39 | +0.04 | −0.20 | −0.62 | −0.67 | −0.63 | −0.64 |
| Interaction | +0.28 | +0.09 | +0.57 | +0.31 | +0.50 | +0.30 | +0.26 | +0.35 |
| `null`: region − whole loss | +0.25 | +0.41 | +0.14 | +0.26 | −0.27 | −0.04 | −0.16 | −0.15 |

Knee `pre` still costs 1.3 dB under either loss. Inside the support only −0.20 dB (PD) and −0.64 dB (PDFS) of it
remain; the rest is cut tissue (the cut-region NMSE of every `pre` knee run is 0.0 dB, i.e. the output there is zero),
as in the parked report. Knee `pre` puts 0% of its energy beyond the
extent under both losses. The `null` control gains on PD and loses on PDFS from the region loss; in the cut region
of PDFS, `null`'s NMSE rises from −10.6 dB (whole) to −7.0 dB (region).

Mean SSIM in the trainer region, `null_whole` / `pre_whole` / `null_region` / `pre_region`: PD 0.906 / 0.890 / 0.911 /
0.899; PDFS 0.777 / 0.766 / 0.781 / 0.771 (`results/protocol_table.csv`).

### Brain by scanner (mean of 3 seeds)

| Scanner | Volumes / slices | `pre − null`, whole (dB) | `pre − null`, region (dB) | `null`: region − whole (dB) | `pre_whole` beyond extent | `pre_region` beyond extent |
|---|---|---|---|---|---|---|
| Aera (1.5 T) | 10 / 154 | −3.34 | **−0.54** | +0.20 | 69.5% | 0.4% |
| Biograph mMR | 2 / 30 | −11.93 | −0.03 | +0.42 | 41.3% | 0.2% |
| Prisma fit | 3 / 47 | −3.32 | −0.36 | +0.51 | 67.9% | 0.2% |
| Skyra | 21 / 316 | −2.99 | −0.22 | +0.42 | 68.8% | 0.3% |
| TrioTim | 4 / 58 | −1.04 | −0.21 | +0.45 | 59.0% | 0.5% |

The leak stops on every scanner. The remaining brain cost is largest on Aera (−0.54 dB, 10 volumes); Biograph
(n = 2 volumes) goes from the worst stratum to the best.

A post-hoc, descriptive comparison: brain `pre_region` (32.27 dB) is +0.08 dB (+0.09 / +0.08 / +0.05) above the current
default `null_whole` (32.20 dB), but 0.30 dB below `null_region`.

### Learned masks

| Smooth-band correlation of p (same seed) | s42 | s43 | s44 |
|---|---|---|---|
| `pre_region` vs `null_region` (maps, under region loss) | 0.997 | 0.998 | 0.997 |
| `pre_whole` vs `null_whole` (maps, under whole loss) | 0.973 | 0.978 | 0.978 |
| `null_region` vs `null_whole` (loss, `null` maps) | 0.970 | 0.967 | 0.975 |
| `pre_region` vs `pre_whole` (loss, `pre` maps) | 0.991 | 0.994 | 0.994 |

Between seeds within an arm: `null_whole` 0.983–0.992, `pre_whole` 0.992–0.994, `null_region` 0.998, `pre_region`
0.997–0.998. Under the region loss the maps no longer change the mask: `pre_region` and `null_region` agree as
closely as two seeds of one arm. The loss region moves `null`'s mask more than the maps did: the share of Σp beyond
128 px from DC falls from 17.5–19.0% (`null_whole`) to 14.4–15.1% (`null_region`), and the 64–96 px ring rises from
21.9–22.3% to 24.6–24.9%. No mask criterion was frozen; this is descriptive.

### Gradients and clipping

| Arm | Steps clipped (s42 / s43 / s44) | Median total grad norm, before clipping |
|---|---|---|
| `null_whole` | 0.05% / 0.90% / 0.11% | 0.122 / 0.160 / 0.121 |
| `null_region` | 0.32% / 0.11% / 0.16% | 0.178 / 0.175 / 0.188 |
| `pre_whole` | 0% / 0% / 0% | 0.065 / 0.073 / 0.056 |
| `pre_region` | 0.16% / 0.11% / 0.11% | 0.080 / 0.096 / 0.070 |

A mean inside the mask scales each pixel's gradient by about 1 / (mask share of the image). The region arms' median
gradient norms are 1.1–1.6 × the whole-loss arms', and clipping (norm > 1.0) touches at most 0.32% of steps, all in
the first epoch (whole-loss `null`: the first 3 epochs; `figures/training_curves.png`). So clipping did not shape the region arms' training.

## Conclusions

- The brain cost of `pre_network` maps under joint training was mostly caused by the whole-image loss. Restricting
  L1 to the metric mask stops the leak (66.6% → 0.33% beyond the extent; S1 met) and recovers +3.06 dB of the
  −3.36 dB (S2 met, +2.17 to +3.68 dB per seed). Outcome: **Pass**.
- The support is still not free on brain: −0.30 dB in the trainer region (−0.24 to −0.38), −0.12 dB inside the
  support. The frozen support-viable bar (≥ −0.3 dB) is missed by 0.001 dB. The −0.54 dB on Aera is the largest
  stratum.
- On knee the support still costs 1.3 dB under either loss, mostly in cut tissue (the support's outline misses tissue
  the metric mask scores), not in a leak.
- The region loss changes the control too: brain +0.38 dB and knee PD +0.26 dB in every seed, knee PDFS −0.15 dB. It
  also moves the learned mask (less sampling beyond 128 px). Hypothesis, untested: the whole-image L1 spends capacity
  on background noise that is never scored; why PDFS loses is open.
- Under the region loss, the maps (`pre` vs `null`) do not change the learned mask at all (correlation 0.997–0.998, at
  the between-seed level). So the support gives no different mask here, as in the parked experiment.

## Caveats

- **Support viable is a 0.001 dB miss** of a bar set before the run, against a control that the region loss itself
  raised by 0.38 dB. Read it as "at the bar", not as evidence either way.
- **The control changed with the loss.** The proposal assumed `null_region ≈ null_whole`; it is not. The interaction
  in S2 removes this, but the support-viable readout does not.
- **What the region loss gives up is not scored here.** It ignores everything outside the metric mask. Background
  fill of `null` on knee PD rises from 1.14 to 1.48 (more output outside the support than the target has), and the
  PDFS cut-region NMSE of `null` rises from −10.6 to −7.0 dB. A reader who cares about the background should not take
  the +0.38 / +0.26 dB at face value.
- **Knee PDFS SSIM is 0.77–0.78 in all four arms**, below the project's 0.80 bug bar, including the reused parked
  controls. It is a property of this protocol and recipe (low SNR; already open on `main`), not of this change.
  Pooled SSIM over all val slices is 0.849–0.858 for the new runs.
- **Reused controls.** The whole-loss arms were trained on the parked branch at `5f8ff1d`. The identity check shows the
  whole-loss path of `0270e32` is bit-identical to the code before the change for one short epoch (0 of 482 tensors
  differ), not for a full 40-epoch run.
- **20% of the training data, 3 seeds, one recipe.** The brain kept-region gap (−0.12 dB) is near the brain seed
  spread (0.09 dB).
- **S1 seed 43 is 0.83%**, 0.17 points under the 1% bar.
- **Training-loss curves are not on one scale** across loss arms (mean per scored pixel vs mean per image pixel).
- **Pre-existing failing test** on `main` 4641714 and on this branch:
  `tests/test_echo_train_pipeline.py::test_option_b_drops_qc_excluded_volumes_and_option_a_keeps_them` (echo-train
  data selection, unrelated). The 10 new tests in `tests/test_loss_region.py` pass.

## Figures

- `figures/criteria.png`: `pre − null` per protocol under each loss and the loss effect on `null` (dots = seeds); S2
  per seed against the +2.0 dB bar; S1 brain leak per arm against the 1% bar.
- `figures/reconstructions.png`: seed 42, a median-interaction brain slice, a Biograph mMR brain slice and a
  median knee PD slice. Top: target and the four outputs on a square-root display (shows background noise and the
  `pre_whole` leak bands along the readout). Bottom: support and metric mask, and |error| inside the metric mask (× 4).
- `figures/masks.png`: learned p (mean of 3 seeds) for each arm, and p(`pre`) − p(`null`) under each loss.
- `figures/training_curves.png`: training loss, val PSNR and SSIM (trainer's val subset), median reconstructor and
  sensitivity-net gradient norms, share of clipped steps; all 12 runs.

## Next steps

1. **Region loss as the default** (new branch): `null_region` vs `null_whole` on full data with 3 seeds, adding a
   background readout, to confirm brain +0.38 / PD +0.26 / PDFS −0.15 dB and see what it costs outside the metric mask.
2. **CG data-consistency VarNet with the support** (the proposal's follow-up; the user decides, since support-viable
   was missed by 0.001 dB): the support enters the solve, not only the maps, with the region loss.
3. **Knee cut tissue:** a dilated or lower-threshold support, to test whether the 1.3 dB knee cost is the support
   outline missing tissue.
4. **PDFS:** why the region loss lowers `null` by 0.15 dB (cut-region NMSE −10.6 → −7.0 dB).

## Reproduce

`bash reports/sense_mask__loss_region_r8/run.sh` from the repo root. Needs the 12 run directories (linked as
`checkpoints/<arm>`; the region arms in `/export/scratch/bkadota/sense_mask__loss_region_r8/runs`, the whole arms in
`/export/scratch/bkadota/sense_mask__support_maps_loupe_r8/runs`), the identity-check runs, the parked report's
results, GPUs 0–1 (about 1 h for scoring), local v1 raw data and wandb access. Check with
`python scripts/report_manifest.py check reports/sense_mask__loss_region_r8`.
