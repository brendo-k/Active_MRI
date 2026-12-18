# Proposal: sense_mask__loss_region_r8

Approved 2026-12-17. Frozen in this commit; the success criteria are not edited after it.

- **Topic / branch:** `sense_mask__loss_region_r8`, branch `exp/sense_mask__loss_region_r8`, report
  `reports/sense_mask__loss_region_r8/`.
- **Question:** Is the cost of `pre_network` sensitivity maps (zeroed outside the support) caused by the whole-image
  training loss, which scores a background those maps cannot reach? If L1 is computed only inside the scored region,
  does the brain leak stop, and does `pre − null` shrink?
- **Why it matters:** the support is the one place a patient-specific constraint (the object outline from the ACS) enters
  the reconstruction. If the cost is only the loss region, the support becomes usable, and a CG data-consistency VarNet
  (where the support does reach the solve) is worth testing next. If not, support maps are parked for good on this VarNet.

## Arms (2 x 2, 3 seeds each)

| Arm | Maps | Training loss | Runs |
|---|---|---|---|
| `null_whole` | `null` (maps over the whole FOV) | L1 over the whole image (current) | reused: `null_s42/43/44` of `exp/sense_mask__support_maps_loupe_r8` |
| `pre_whole` | `pre_network` (maps zeroed outside the support) | L1 over the whole image | reused: `pre_s42/43/44` |
| `null_region` | `null` | L1 inside the trainer metric mask only | new, seeds 42-44 |
| `pre_region` | `pre_network` | L1 inside the trainer metric mask only | new, seeds 42-44 |

- **Recipe (all arms):** joint LOUPE-2D + E2E VarNet (6 cascades x 18 channels), Muon + LayerNorm, R = 8 over the
  acquired region, 10 x 10 preselected centre, blue-noise draw, flat-mask warm-up (0.25 decaying to 0 by epoch 12),
  20% of local v1 train volumes, 40 epochs, all 3 protocols (brain FLAIR, knee PD, knee PDFS). Metric mask: apodized.
- **The single change:** a `loss.loss_region` option (`whole` default, `metric` new). `metric` takes the mean per-pixel
  L1 inside the trainer's metric mask: sum of |output − target| × mask over the sum of the mask. The metric mask is
  binary, built per slice from the Gaussian-apodized fully sampled k-space (`activemri/utils/metric_mask.py`), the
  region every reported PSNR is scored in.
- **Reuse condition:** training code on `main` equals run state `5f8ff1d` (checked: only launcher scripts differ). Before
  reuse, a test shows that with `loss_region=whole` the recipe's first training steps on the same batches give
  bit-identical losses and weights to the code before the change (`train.py` at `main` 4641714 vs the run state, same
  seed; the old code is also run twice to show the step is reproducible). If that fails, the whole-loss arms are
  retrained (12 runs, not 6).

## Readouts (all from the existing scorer and leak scripts of the parked branch)

- PSNR per protocol in the trainer region and the kept region (trainer region inside the support).
- Brain `pre` coil-image energy beyond the acquired extent and background fill (`leakage.py`).
- Learned mask: smooth-band correlation between arms (as C1 of the parked experiment).

## Expected outcomes

- Brain `pre_region`: energy beyond the extent falls from 27-91% (whole loss) to < 1%, like knee (0%).
- Brain `pre − null` (trainer region) shrinks from −3.36 dB (−2.45 / −4.05 / −3.56) to about knee PD's kept-region gap
  (−0.6 dB) or less.
- Knee changes little: knee `pre` never leaked; its cost is mask plus network.
- `null_region − null_whole`: within ±0.1 dB (the loss region alone changes little when the maps can reach the
  background).

## Success criteria (frozen before any run)

- **S1 (mechanism):** brain `pre_region` coil-image energy beyond the extent < 1% in 3 of 3 seeds.
- **S2 (cost):** brain interaction, (`pre_region − null_region`) − (`pre_whole − null_whole`), trainer region, paired by
  seed, ≥ +2.0 dB in 3 of 3 seeds.
- **Pass** = S1 and S2. **Support viable** (go for a CG-DC follow-up) = Pass and brain `pre_region − null_region`
  ≥ −0.3 dB (mean of 3 seeds).
- **Fail:** S1 met, S2 not met: the leak was a symptom; the cost is elsewhere (the network with zeroed maps).
- **Inconclusive:** S1 not met (the restricted loss did not stop the leak).
- Noise floor: `null` seed spread 0.09 / 0.14 / 0.18 dB (brain / PD / PDFS) in the parked runs; `pre`'s brain seed spread
  was 1.6 dB, hence the 2.0 dB bar and the per-seed rule.

## Compute

6 new runs at about 0.55 h each, 3 per GPU on GPUs 0-1, run one after another: about 2 h wall time, plus about 1 h for
scoring. Crashed runs are rerun in full.
