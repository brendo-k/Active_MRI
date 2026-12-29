# Does training on one fixed threshold map, or on a learned one, beat random shifts? (2026-12-28)

| | |
|---|---|
| Code | results produced at `ca18ef0` (multistep_adaptivity__fixed_learned_map_r8: run state 4, analysis only: the better draw against the narrow one, and SeqMRI's lead with each); branch `exp/multistep_adaptivity__fixed_learned_map_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 19 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 172 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-29): park.
Branch: `exp/multistep_adaptivity__fixed_learned_map_r8` @ `b7437cf`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__fixed_learned_map_r8 exp/multistep_adaptivity__fixed_learned_map_r8`

Why: no frozen criterion is met. A more deterministic SeqMRI is not better: training on one fixed map changes nothing (+0.007 dB), and a learned map subtracted
at every step does not help (-0.031 dB against the fixed map). For LOUPE, a fixed map does clear harm (-0.195 dB); a learned one helps a little (+0.052 dB). A better draw at test time,
with nothing retrained, beats both: +0.162 dB for LOUPE, +0.064 dB for SeqMRI.

- **Branch:** `exp/multistep_adaptivity__fixed_learned_map_r8`. Proposal `184638b` (frozen). Run states: 1 `0f00637` (runs with random shifts and with a fixed map), 2 `7bdd5dd` (runs with
  a learned map; all checks), 3 `058a3f2` (tables and figures only), 4 `ca18ef0` (the draw comparison, added after the report had been read).
- **Proposal vs outcome** (PSNR difference in dB on the dev half, [95% interval over volumes]):

  | # | Frozen criterion: >= +0.05 dB, above 0 in every repeat, interval above 0 | Result | Each repeat | Verdict |
  |---|---|---|---|---|
  | 1 | LOUPE, fixed map - random shifts | -0.195 [-0.247, -0.151] | -0.194, -0.210, -0.182 | **not met: harm** |
  | 2 | SeqMRI, fixed map - random shifts | +0.007 [-0.001, +0.013] | +0.034, -0.021 | **not met: no effect** |
  | 3 | SeqMRI, learned map - fixed map | -0.031 [-0.057, -0.009] | -0.006, -0.055 | **not met: harm by the rule**, but within the noise between repeats (0.061 dB) |

  The frozen outcome table reads "none passes" as: keep random shifts in training and use the better draw at test time.
- **Changed after the freeze** (`addendum_2026-12-28_learning_signal.md`, written before any run with a learned map): the training signal of the learned map; three LOUPE runs with a learned
  map were added, and six planned LOUPE runs with a slower map were dropped. The criteria did not change.
- **Recommendation:** park. Keep random shifts in training. The new options default to the old behaviour.

## Question

Every baseline picks its samples by comparing the sampler's probabilities p with a blue-noise threshold map u (an even, dither-like pattern): a location is sampled where s p > u, with s set
so that the count meets the budget. That equals taking the top M locations of log p - log u, the form of Sun et al. (IEEE TCI 2024). In training u is shifted to a random position for
every slice; at test it stays put. The user asked whether a more deterministic SeqMRI is better, and whether subtracting a learned weight map at every step helps, without a hand-made prior.

## Runs compared

All runs fine-tune a finished baseline network for 10 epochs: FLAIR, 80 of the 339 training volumes (the ones on this server), R = 8 of the acquired k-space, 10 x 10 centre, 6 x 18 VarNet,
Muon + LayerNorm, batch 16, last checkpoint. SeqMRI takes 4 steps. The three versions differ only in the threshold map used in training; at test the map is always at zero shift.

| Runs | Map in training | PSNR (dB) | SSIM |
|---|---|---|---|
| `L_blue_s42`, `_s43`, `_s44` | LOUPE starting networks | 33.516, 33.509, 33.486 | 0.893 |
| `L_shifted_s42`, `_s43`, `_s44` | LOUPE, random shift per slice (**control**) | 33.498, 33.493, 33.474 | 0.892-0.893 |
| `L_fixed_s42`, `_s43`, `_s44` | LOUPE, one fixed map | 33.304, 33.283, 33.292 | 0.889-0.890 |
| `L_learned_s42`, `_s43`, `_s44` | LOUPE, the fixed map plus a learned offset per location | 33.558, 33.540, 33.521 | 0.894-0.895 |
| `F_blue_s42` | SeqMRI starting network (the only one) | 33.653 | 0.898 |
| `F_shifted_r1`, `_r2` | SeqMRI, random shift per slice (**control**) | 33.586, 33.647 | 0.898 |
| `F_fixed_r1`, `_r2` | SeqMRI, one fixed map | 33.620, 33.626 | 0.898 |
| `F_learned_r1`, `_r2` | SeqMRI, the fixed map plus a learned offset, the same one at all 4 steps | 33.613, 33.571 | 0.898 |

VarNet lr 1e-4; LOUPE's map 1e-3 (0 in the learned version, where it only sets the density); SeqMRI's U-Net 1e-5; learned offset 1e-3; every rate x 0.1 for epochs 9-10. All 15 runs sample
12.50% of the acquired k-space and nothing outside it, with SSIM within 0.01 of their control. Runs and scores: `/export/scratch/bkadota/multistep_adaptivity__fixed_learned_map_r8`, wandb
project SeqMRI.

## Methods

1. **Start check** (`reports/multistep_adaptivity__fixed_learned_map_r8/analysis/start_check.py`): on this branch's code the four starting networks reproduce their stored PSNR within 0.0002 dB; the fixed and the untrained learned map give exactly
   the evaluation masks.
2. **Scores and criteria** (`scripts/eval/eval_multistep_adaptivity.py score`, `reports/multistep_adaptivity__fixed_learned_map_r8/analysis/summarise.py`): 20 FLAIR validation volumes (dev half, 307 slices) in the trainer's metric mask. A
   difference is taken per slice, averaged over repeats, with a 95% interval from resampling volumes (10,000 draws). That interval does not contain the noise between repeats, which
   `reports/multistep_adaptivity__fixed_learned_map_r8/analysis/parts.py` estimates from the three pairs of SeqMRI repeats, and `reports/multistep_adaptivity__fixed_learned_map_r8/analysis/epochs.py` shows over the ten epochs.
3. **Where a gain comes from** (`eval_multistep_adaptivity.py cross`, `parts.py`): a version's masks decoded by the control's VarNet, and the control's masks by the version's VarNet.
4. **Better test-time draw** (`reports/multistep_adaptivity__fixed_learned_map_r8/analysis/better_draw.py`, `parts.py`): the control networks unchanged, but each step's samples are placed one at a time where they are most needed, then moved by up to
   4 px to even out the spacing. The spacing kernel was measured on the other 20 validation volumes.
5. **Masks** (`reports/multistep_adaptivity__fixed_learned_map_r8/analysis/masks.py`): share of samples outside the centre that the starting network does not take, and g1, how often two neighbouring locations are both sampled relative to
   independent draws at the same local density (1 = independent, 0 = never).
6. **Is the training signal right?** (`reports/multistep_adaptivity__fixed_learned_map_r8/analysis/value_by_state.py`, `reports/multistep_adaptivity__fixed_learned_map_r8/analysis/gradient_check.py`): training volumes only, networks frozen. First, the loss change the straight-through gradient predicts for
   removing 3% of the samples, or adding as many, against the measured one. Second, only the map is trained for 150 steps on 64 volumes, and the masks are scored on the other 16.
7. **Draw comparison** (`reports/multistep_adaptivity__fixed_learned_map_r8/analysis/draw_comparison.py`, added after the report had been read): the five control networks with blue noise, with the better draw,
   and with the narrow draw of `main`'s one-shot LOUPE baseline (one sample at a time, spaced by a Gaussian of sigma 0.87 px). The narrow draw's scores are copied from
   `exp/multistep_adaptivity__greedy_draw_seqmri_r8` @ `cbcda97`.
8. **Figures** (`reports/multistep_adaptivity__fixed_learned_map_r8/analysis/figures.py`).

## Results

**1. Training on a fixed map hurts LOUPE and does nothing for SeqMRI** (`contrasts_dev.md`, `figures/contrasts.png`).

| Difference | PSNR (dB) | Each repeat | Volumes above 0 | 1.5 T (6 volumes) | 3 T (14 volumes) |
|---|---|---|---|---|---|
| LOUPE, fixed - shifted | -0.195 [-0.247, -0.151] | -0.194, -0.210, -0.182 | 0/20 | -0.145 | -0.217 |
| LOUPE, learned - shifted | +0.052 [+0.034, +0.068] | +0.060, +0.047, +0.048 | 17/20 | +0.002 | +0.073 |
| SeqMRI, fixed - shifted | +0.007 [-0.001, +0.013] | +0.034, -0.021 | 15/20 | -0.004 | +0.011 |
| SeqMRI, learned - shifted | -0.024 [-0.047, -0.007] | +0.028, -0.076 | 5/20 | +0.002 | -0.035 |

LOUPE's learned map reaches the bar and gains in every epoch of all three networks (`epochs.md`), but only on 3 T scans. It was added by the addendum, so it is not a frozen criterion.

**2. SeqMRI's repeats differ by as much as anything tested.** The two repeats of the same control are 0.061 dB apart, an SD of 0.030 dB per run over the three versions. Seeing 0.05 dB would take
about 6 paired repeats, not 2 (`parts.md`). From epoch to epoch a SeqMRI run's validation PSNR scatters by 0.013-0.031 dB at full rates, a LOUPE control's by 0.005-0.008 dB (`epochs.md`).

**3. Why the fixed map hurts LOUPE: the training signal misjudges points in a mask that does not change** (`figures/learning_signal.png`).

| Loss change per point (1e-7; above 0 = worse image) | Predicted by the signal | Measured |
|---|---|---|
| LOUPE, remove a sample | -1.1 [-1.8, -0.4] | +5.4 [+4.6, +6.4] |
| LOUPE, add a free point | -4.6 [-5.7, -3.7] | +1.5 [+0.8, +2.1] |
| SeqMRI, remove a sample | +2.1 [+1.5, +2.7] | +6.9 [+6.2, +7.7] |
| SeqMRI, add a free point | -4.4 [-5.3, -3.6] | +1.0 [+0.4, +1.6] |

For LOUPE the signal says that removing samples helps; it hurts. Training LOUPE's map alone on one fixed threshold map lowers PSNR on held-out training volumes by 0.079 dB [0.058, 0.105] in 150
steps; with random shifts it stays level (-0.004 dB). Under random shifts every location is missing in some slices, which hides the error. A map judged only while a location is missing, and only
against its neighbours, gains instead: +0.038 dB [+0.030, +0.046] for LOUPE and +0.015 dB [+0.009, +0.021] for SeqMRI. The learned runs use this rule.

**4. The masks change as the signal says** (`masks.json`, `figures/masks.png`, `figures/learned_maps.png`).

| | Samples moved | g1 (start) | g1 (after) |
|---|---|---|---|
| LOUPE: shifted / fixed / learned | 5% / 40-45% / 11% | 0.57-0.59 | 0.57-0.59 / 0.75-0.76 / 0.42-0.44 |
| SeqMRI: shifted / fixed / learned | 7-9% / 9-10% / 14% | 0.53 | 0.54-0.56 / 0.55-0.56 / 0.45-0.46 |

On a fixed map LOUPE's samples clump. The learned map spreads them out, for SeqMRI too, but there it does not raise PSNR.

**5. Gains come from the masks, and the free draw gives more** (`parts.md`).

| Difference from the control | LOUPE (dB) | SeqMRI (dB) |
|---|---|---|
| Fixed map: its masks / its VarNet | -0.253 / -0.030 | +0.010 / -0.017 |
| Learned map: its masks / its VarNet | +0.057 / -0.018 | -0.042 / -0.019 |
| **Control with the better test-time draw** | **+0.162 [+0.130, +0.196]** | **+0.064 [+0.051, +0.077]** |

The better draw needs no training, helps on all 20 volumes for both samplers, and beats the learned map by +0.111 dB [+0.086, +0.137] for LOUPE and +0.088 dB [+0.062, +0.119] for SeqMRI. It
compares the same network with itself, so the noise between training repeats does not enter.

**6. The better draw also beats the narrow one, and SeqMRI's lead over LOUPE nearly vanishes with it** (`draw_comparison.md`, added after the report had been read).

| Same networks, two draws | PSNR (dB) | Each run (dB) | Volumes above 0 |
|---|---|---|---|
| LOUPE: better draw - narrow draw | +0.042 [+0.030, +0.054] | +0.040, +0.041, +0.044 | 20/20 |
| SeqMRI: better draw - narrow draw | +0.018 [+0.012, +0.026] | +0.018, +0.019 | 18/20 |

| SeqMRI - LOUPE (dB) | All scans (20 volumes, 307 slices) | 198-line protocol (3 volumes, 48 slices) | Other scans (17 volumes, 259 slices) |
|---|---|---|---|
| blue noise | +0.128 [-0.022, +0.316] | +0.945 [+0.580, +1.283] | -0.023 [-0.065, +0.028] |
| narrow draw | +0.053 [-0.106, +0.252] | +0.921 [+0.570, +1.260] | -0.108 [-0.153, -0.058] |
| better draw | +0.030 [-0.131, +0.232] | +0.906 [+0.565, +1.249] | -0.133 [-0.180, -0.079] |

The better the draw, the smaller the lead, because LOUPE gains more from it than SeqMRI. What is left comes from the 198-line protocol, where the strong half of k-space is on the other side and
LOUPE's single map cannot follow. On the other 17 volumes LOUPE is ahead.

## Conclusions

- Determinism by itself does not help: a fixed threshold map leaves SeqMRI unchanged and costs LOUPE 0.2 dB.
- The random shifts are not just noise. They let the straight-through signal see every location both sampled and missing; without them it swaps good samples for worse ones.
- Subtracting a learned map at every SeqMRI step does not help, although the map does spread the samples. Hypothesis, untested: SeqMRI's U-Net already spaces its samples from step to step, so an
  extra fixed pattern has little left to add.
- What pays is where the samples are placed relative to each other. The one-at-a-time draw does that better than a trained map, at no training cost. `main`'s one-shot LOUPE baseline
  already trains with such a draw (+0.146 dB over blue noise, `reports/sense_mask__sharp_greedy_draw_r8/`), so LOUPE does not need the learned map.
- SeqMRI and LOUPE should be compared with the same good draw. With blue noise SeqMRI's average lead looks like +0.128 dB; with the better draw it is +0.030 dB, all of it from one protocol.

## Caveats

- SeqMRI has one starting network and two repeats, and the noise between repeats is as large as the bar. A gain or loss below about 0.06 dB cannot be excluded for criteria 2 and 3.
- Fine-tuning uses 80 of the 339 training volumes, and SeqMRI's sampler rate goes back up from 1e-6 to 1e-5. All SeqMRI versions end 0.006-0.082 dB below the starting network, so
  differences are read against `shifted` only.
- Criterion 3 compares two changes at once: the learned map, and 10% of the locations left out of the final training mask.
- The better draw was chosen in the pilot on the same dev half with these starting networks, so its size may be slightly optimistic. Its kernel comes from the other 20 validation volumes, which are therefore
  not an untouched set for it. Those volumes were not scored here, because no criterion passed.
- `epochs.py`, `parts.py` and the noise estimate were added after the first scores were read, and `draw_comparison.py` after the report had been read.
- The lead rests on two fine-tuned copies of one SeqMRI network, on 20 volumes of which 3 have the 198-line protocol. What the measured kernel and the swaps each add over the narrow draw was not
  separated.

## Figures

- `figures/contrasts.png`: every difference with its interval and single repeats.
- `figures/curves.png`: validation PSNR and training loss of the 15 runs.
- `figures/learning_signal.png`: predicted against measured value of a sample, and the map trained alone.
- `figures/masks.png`, `figures/learned_maps.png`: masks of one slice for every version (SeqMRI by step), and the learned maps.
- `figures/recon_0.png`, `figures/recon_1.png`: reconstructions and error maps of two slices (25th and 50th percentile by PSNR).

## Next steps

1. Done since: SeqMRI trained with the narrow draw, against these five `shifted` runs (`exp/multistep_adaptivity__greedy_draw_seqmri_r8`). It gains +0.066 dB, nothing measurable beyond what the same
   draw gives at test only.
2. Decide whether SeqMRI and LOUPE should both be scored with the better draw from now on (no retraining). It would move from `analysis/better_draw.py` into the sampler.
3. Settle SeqMRI's training first: learning rates, schedules and length are being tested in `exp/multistep_adaptivity__seqmri_lr_schedule_r8`. With 0.03 dB of noise per run, small effects need
   about 6 repeats or a comparison within one network.

## Reproduce

`bash reports/multistep_adaptivity__fixed_learned_map_r8/run.sh` (one 48 GB GPU, about 1.5 h, the 15 fine-tuned and 4 starting networks). Check:
`python scripts/report_manifest.py check reports/multistep_adaptivity__fixed_learned_map_r8`.
