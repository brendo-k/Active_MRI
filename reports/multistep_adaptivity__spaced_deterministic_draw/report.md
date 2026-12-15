# How should a sampler turn its scores into a mask? Spaced, deterministic and coupled selection (2026-12-14)

| | |
|---|---|
| Code | results produced at `f87ec16` (stage 1 seeds 43-44 (LOUPE white / blue): CoreHPC scores; per-stratum tables over seeds 42-44); branch `exp/multistep_adaptivity__spaced_deterministic_draw` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 10 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 96 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Branch:** `exp/multistep_adaptivity__spaced_deterministic_draw`. Training code `e47b7a7` (run state 2), scorer fix
  `3ed462c`, results and figures `1d952f3`, per-stratum tables `1aedc9d` / `8e3c90e`. Seeds 43–44 of `L_white` / `L_blue` launched from `0f4bea0` (run state 4);
  their scores and the 3-seed strata tables `f87ec16`, per-seed table and manifest `3aad176`.
- **Status:** complete; awaiting the verdict. Criterion 1 has 3 seeds (42–44, met in each); every other criterion has
  seed 42 only.
- **Recommendation:** keep blue noise as the draw for LOUPE and F (criteria 1 and 2 met, deterministic at no cost); park
  `capped` and `capped_pair` as evaluation rules. Merge: criterion 1 is met in all 3 seeds (+0.134 to +0.175 dB).

## Proposal vs outcome

Readouts are PSNR differences, dB, on the dev half of FLAIR val (307 slices, 20 volumes), paired per slice, 95% CI from
a volume-cluster bootstrap (10,000 draws). "White" = coin flips, scored as the mean of 8 random draws (seeds 1–8).
New arms are scored on their deterministic mask (draw seed 0) unless marked "random".

| # | Frozen criterion | Number, dB [95% CI] | Verdict |
|---|---|---|---|
| 1 (primary) | `L_blue − L_white` ≥ +0.10, CI > 0 | **+0.175 [+0.135, +0.220]** (s42); s43 +0.134 [+0.098, +0.174]; s44 +0.160 [+0.120, +0.205]; 3-seed mean +0.156 [+0.119, +0.198] | **met** (each of 3 seeds) |
| 2 | `F_blue − F_white` ≥ +0.10, CI > 0 | **+0.117 [+0.083, +0.151]** | **met** (seed 42) |
| 3 | F's lead is "mostly spacing" if `F_blue − L_blue` ≤ ½ (`F_white − L_white`) | +0.137 vs ½ × +0.195 = +0.098 | **not mostly spacing** (blue closes ~30% of the gap) |
| 4 | Determinism free if `L_capped − L_white` within ±0.05 | −0.224 [−0.334, −0.127] | **costly** by the frozen readout; see the split below |
| 5 | `L_pair − L_white` ≥ +0.10, CI > 0 | −1.373 [−1.712, −1.032] | **failure** |
| 6 | Deterministic within ±0.02 of 8 random draws, each new arm | blue L +0.001, blue F +0.001; capped −0.201; pair −1.367 | **free for blue noise**; not for top-k |

Split of criterion 4 (not a frozen readout; added after seeing the data): the same `L_capped` checkpoint drawn with coin
flips from its own capped p, as it was trained, scores `L_capped_random − L_white` = **−0.023 [−0.047, +0.001]**.
Dropping the multiply-down normalization costs nothing in training; the 0.2 dB cost is the top-k at evaluation, a mask the
reconstructor never trained on.

Implementation checks: sampled fraction of acquired k-space 0.1250 in every readout (the ±2% check passes); pooled SSIM ≥
0.8745 everywhere (> 0.80). The frozen check "blue `g1` ≤ 0.25 outside the 10 × 10 centre" is ill-posed: whole-mask g1
is dominated by dense regions, where neighbouring samples are unavoidable at any spacing (Stage 0 blue 0.49–0.53).
The sparse-part g1 (local density < 1/4) is reported instead.

## Question

LOUPE and SeqMRI turn a score map into a mask by multiplying every probability down to the budget (so no location
reaches p = 1) and flipping an independent coin per location (so samples clump and the mask changes per draw). Does a
spaced draw (blue noise), a deterministic draw without the multiply-down step (capped: a sigmoid shifted to the budget,
top-k at evaluation), or a learned coupling between neighbouring locations (capped + a pair kernel) reconstruct better at
R = 8, and how much of F's (4-step SeqMRI) lead over LOUPE is spacing? Mask axes: columns are phase encode.

## Runs compared

All: FLAIR tier F (`fastmri_local_v1_flair`), R = 8, E2E VarNet 6 cascades × 18 channels, Muon + LayerNorm, 100 epochs,
lr 1e-3 stepped × 0.1 at epoch 90, batch 16, seed 42, trained on CoreHPC (RTX PRO 6000) at `e47b7a7`. Scored at
`last_model.pt`. Trainer validation = the trainer's own evaluation draw (white: coin flip; blue: fixed map; capped / pair:
top-k).

| Run | Plain words | `sampler.selection` | Trainer val PSNR / SSIM, epoch 100 | Wall time |
|---|---|---|---|---|
| `L_white_s42` | LOUPE (1 step), coin flips (control) | `bernoulli` | 34.61 dB / 0.9664 | 4.2 h |
| `L_blue_s42` | LOUPE, blue-noise threshold map (random wrapped shift per slice in training, zero shift at evaluation) | `blue_noise` | 34.78 / 0.9673 | 4.3 h |
| `L_capped_s42` | LOUPE, capped p = sigmoid((logit − λ)/τ), τ 1 → 0.05 over 50 epochs; coin flips in training, top-k at evaluation | `capped` | 34.42 / 0.9660 | 4.3 h |
| `L_pair_s42` | capped in 4 rounds of budget/4, each after subtracting a learned 9 × 9 kernel convolved with the mask so far | `capped_pair` | 33.39 / 0.9607 | 4.3 h |
| `F_white_s42` | F: 4-step SeqMRI, sampler lr 1e-5, coin flips (control) | `bernoulli` | 34.93 / 0.9686 | 19.0 h |
| `F_blue_s42` | F with the blue-noise map, nested across steps, exact count per step | `blue_noise` | 35.02 / 0.9689 | 19.1 h |

Stage 0 (evaluation-only swaps, no training) used three existing seed-42 checkpoints: `L_1_s42_fscr1_tF_r150` (LOUPE),
`F_4_s42_lrs_tF` (F, sampler lr 1e-4) and `F_4_s42_fscr1_tF_r150` (F, shared lr).

## Methods

1. **Stage 0 swap** (`analysis/stage0_score.sh`, `stage0_contrasts.sh`): rescored the three existing checkpoints with
   each rule at evaluation only (`eval_multistep_adaptivity.py score --selection`): coin flips (seeds 1–8), blue noise
   (fixed seed 0 and seeds 1–8), top-k on the raw scores (seed 0). Gate: blue − coin ≥ +0.03 dB on any checkpoint.
2. **Stage 1 training** (`scripts/launch/hpc/.../train.sbatch`): the six arms above, each scored on its primary draw
   (with gradients) and on 8 random draws.
3. **Scorer fix and pair rescore** (`analysis/stage1_rescore_pair.sh`): random-draw scoring of `capped_pair` reused one
   U(0, 1) map in all 4 rounds, so later rounds only met noise that had already lost in round 1, and draws took 6.1% of
   acquired k-space instead of 12.5%. Training was unaffected (each round draws fresh noise). `3ed462c` gives each round
   its own map (regression test `test_capped_pair_random_draws_take_the_budget_with_a_fresh_map_per_round`); the
   pair's 8 draws were rescored locally (GPU 1). The CoreHPC files are kept in `stage1/superseded_shared_round_map/`.
   Plain `capped` runs one round and was not affected. A local rescore of `L_capped_s42` reproduced its CoreHPC score
   (33.318 dB; at most 0.012 dB per slice).
4. **Contrasts** (`analysis/selection_contrasts.py` via `stage1_contrasts.sh`): per readout, mean PSNR / SSIM with a
   volume-cluster bootstrap CI; per contrast, the paired per-slice difference with the same CI.
5. **Masks and spacing** (`analysis/stage1_figures.py`): dev slice 150, each arm's deterministic and seed-1 masks.
   g1 = adjacent sampled pairs (1 px, both axes) divided by those expected from independent draws of the mask's own local
   density (Gaussian σ 3 px), outside the 10 × 10 centre; 1 = independent, < 1 = spaced. "Sparse g1" restricts this to
   local density < 1/4. Training curves are parsed from the slurm logs.

## Results

### Stage 0: swapping the rule at evaluation only (`stage0/contrasts.md`)

| Checkpoint | Blue (fixed) − coin, dB [95% CI] | Blue fixed − blue random | Top-k on raw scores − coin |
|---|---|---|---|
| LOUPE `L_fscr1` | +0.065 [+0.045, +0.089] | −0.001 | −0.98 |
| F `F_lrs` (sampler lr 1e-4) | +0.002 [−0.009, +0.013] | +0.004 | −0.66 |
| F `F_fscr1` (shared lr) | +0.028 [+0.016, +0.040] | +0.006 | −1.71 |

Blue noise passed the gate on LOUPE; top-k of a map trained for coin flips loses 0.7–1.7 dB. A first pass (moved to
`stage0/superseded_overbudget/`) over-sampled F by 12% (14.0% vs 12.5% of acquired k-space) because F's later-step p
sits where the fixed map's next-lowest thresholds lie; every blue-noise step now takes exactly its budget.

### Stage 1: readouts (`stage1/contrasts.md`)

| Readout | Score (draws) | PSNR, dB [95% CI] | SSIM | Sampled fraction |
|---|---|---|---|---|
| `L_white` | 8 coin draws | 33.341 [32.647, 34.008] | 0.8904 | 0.1250 |
| `L_blue` | fixed | 33.516 [32.813, 34.207] | 0.8934 | 0.1250 |
| `L_blue` random | 8 shifts | 33.516 | 0.8934 | 0.1250 |
| `L_capped` | top-k | 33.118 [32.456, 33.754] | 0.8901 | 0.1250 |
| `L_capped` random | 8 coin draws from capped p | 33.318 | 0.8906 | 0.1250 |
| `L_pair` | top-k | 31.969 [31.426, 32.504] | 0.8745 | 0.1250 |
| `L_pair` random | 8 coin draws (per-round maps) | 33.336 | 0.8907 | 0.1250 |
| `F_white` | 8 coin draws | 33.536 [32.912, 34.152] | 0.8971 | 0.1250 |
| `F_blue` | fixed | 33.653 [33.008, 34.297] | 0.8982 | 0.1250 |
| `F_blue` random | 8 shifts | 33.652 | 0.8982 | 0.1250 |

Trained with blue noise, LOUPE gains +0.175 dB and F +0.117 dB over coin flips, nearly 3× the Stage 0 swap for LOUPE
(+0.065): the reconstructor adapts to spaced masks. Random draws spread by 0.002 dB SD across seeds in every arm.

### Stage 1: contrasts

| Contrast | PSNR, dB [95% CI] | SSIM [95% CI] |
|---|---|---|
| `L_blue − L_white` | +0.175 [+0.135, +0.220] | +0.0029 [+0.0022, +0.0037] |
| `F_blue − F_white` | +0.117 [+0.083, +0.151] | +0.0011 [+0.0007, +0.0016] |
| `F_white − L_white` | +0.195 [+0.051, +0.380] | +0.0066 [+0.0026, +0.0115] |
| `F_blue − L_blue` | +0.137 [+0.003, +0.304] | +0.0049 [+0.0013, +0.0091] |
| `L_capped − L_white` (top-k) | −0.224 [−0.334, −0.127] | −0.0004 [−0.0015, +0.0008] |
| `L_capped` random − `L_white` | −0.023 [−0.047, +0.001] | +0.0002 [−0.0001, +0.0005] |
| `L_pair − L_white` (top-k) | −1.373 [−1.712, −1.032] | −0.0159 [−0.0213, −0.0105] |
| `L_pair` random − `L_white` | −0.006 [−0.026, +0.016] | +0.0003 [−0.0001, +0.0006] |
| `L_blue` fixed − random | +0.001 [−0.006, +0.008] | 0.0000 |
| `F_blue` fixed − random | +0.001 [−0.005, +0.007] | 0.0000 |

The F − LOUPE gap shrinks from +0.195 to +0.137 dB when both use blue noise; most of F's lead is not spacing. Capped and
pair are as good as the control when drawn the way they trained and lose 0.2 and 1.4 dB with top-k.

### Stage 1 by acquisition stratum (`stage1/strata.md`, `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_strata.py`)

Per volume from its own header: encoded phase-encode FOV, scanner, field and coil count. The loader zero-pads a narrow
phase-encode axis onto the 320 grid, so a reduced-FOV scan keeps its own k-space step (1 / FOV). Strata of 2–4 volumes
give wide or degenerate CIs, so read their direction, not their width.

**Criterion 1 per seed.** Seeds 43–44 (jobs 3656895–98, run state 4 `0f4bea0`) trained `L_white` and `L_blue` only.
F, capped and pair stay seed 42, so criterion 2 (`F_blue − F_white`) has one seed.

| `L_blue − L_white`, PSNR dB [95% volume CI] | pooled (20) | standard FOV (12) | reduced FOV 181 mm (4) | 4-coil TrioTim (2) | mid FOV (2) |
|---|---|---|---|---|---|
| seed 42 | +0.175 [+0.135, +0.220] | +0.144 [+0.097, +0.210] | +0.172 [+0.135, +0.209] | +0.321 | +0.229 |
| seed 43 | +0.134 [+0.098, +0.174] | +0.109 [+0.069, +0.166] | +0.117 [+0.077, +0.154] | +0.248 | +0.211 |
| seed 44 | +0.160 [+0.120, +0.205] | +0.125 [+0.085, +0.175] | +0.130 [+0.102, +0.151] | +0.314 | +0.294 |
| mean of the three seeds' per-slice differences | **+0.156 [+0.119, +0.198]** | +0.126 [+0.085, +0.183] | +0.140 [+0.109, +0.171] | +0.294 | +0.245 |

- Criterion 1 (≥ +0.10 dB, CI above 0) is met in each seed.
- `L_white` itself spreads over seeds by 0.05 dB pooled (33.326–33.375 dB).

The seed-42 stratum table:

| Contrast, PSNR dB [95% volume CI] (volumes) | standard FOV ≥ 215 mm (12) | reduced FOV 181 mm, 16–20 coils (4) | reduced FOV 183 mm, 4 coils (2) | mid FOV 202 mm (2) |
|---|---|---|---|---|
| `L_blue − L_white` | +0.144 [+0.097, +0.210] | +0.172 [+0.135, +0.209] | +0.321 [+0.316, +0.326] | +0.229 [+0.228, +0.231] |
| `F_blue − F_white` | +0.126 [+0.091, +0.166] | +0.073 [+0.009, +0.177] | +0.187 [+0.164, +0.210] | +0.083 [+0.003, +0.157] |
| `F_white − L_white` | −0.006 [−0.032, +0.025] | **+0.814 [+0.467, +1.161]** | +0.198 [+0.172, +0.225] | +0.100 [+0.051, +0.153] |
| `F_blue − L_blue` | −0.024 [−0.069, +0.034] | **+0.715 [+0.421, +1.009]** | +0.064 [+0.010, +0.118] | −0.047 [−0.075, −0.020] |

- **Blue noise helps in every stratum**, most on the two 4-coil TrioTim volumes (+0.32 dB; by coil group 4 / 12–16 /
  18–20 coils: +0.37 / +0.16 / +0.13 dB). TrioTim is also one site with a 512 readout and a reduced FOV, so coil count is
  a hypothesis, not a finding.
- **F's lead over LOUPE sits in the reduced-FOV stratum, but that stratum stands in for one protocol.** On the 12
  standard-FOV volumes F ties LOUPE (−0.006 dB); on the four 181 mm volumes it is +0.81 dB (per volume: three Aera
  AXFLAIR_202 +0.61, +1.01, +1.31; one Skyra +0.32). By field the same split reads 1.5 T +0.53 / 3 T +0.05.
- **Correction (added after E1, `reports/multistep_adaptivity__phase_fov_geometry/report.md` on branch
  `exp/multistep_adaptivity__phase_fov_geometry`).** Over all 40 val volumes, neither phase FOV nor field predicts the
  lead. It is carried by the six 1.5 T Aera site-202 AXFLAIR scans with 198 acquired lines and a 640 readout: +0.62 to
  +1.38 dB, with F's mask 71% right of centre. The 181 mm Skyra and the 183 mm Aera volume behave like standard scans
  (+0.31 and +0.11 dB, F 9–10% right of centre). Those six are the only val volumes whose coil k-space holds more
  energy right of centre (22 of 22 such files on local disk), so LOUPE's left-sided map samples their weaker side.
  Warping LOUPE's map to the scan's frequency or extent frame does not help (−0.08 to −0.16 dB).
- Blue noise narrows F − L on the reduced-FOV stratum only from +0.81 to +0.72 dB: F's lead there is not spacing.
- Full tables (by scanner, field, coils; per-seed rows for seeds 42–44; capped and pair contrasts; every non-standard
  volume): `stage1/strata.md`.

### Mask spacing (`stage1/mask_spacing.json`, dev slice 150)

| Mask | g1 (whole, outside centre) | Sparse-part g1 |
|---|---|---|
| `L_white`, coin | 0.56 | 0.25 |
| `L_blue`, fixed / random | 0.60 / 0.60 | 0.32 / 0.28 |
| `L_capped`, top-k / random | 0.38 / 0.48 | 0.08 / 0.27 |
| `L_pair`, top-k / random | 0.78 / 0.57 | 0.65 / 0.37 |
| `F_white`, coin | 0.56 | 0.61 |
| `F_blue`, fixed / random | 0.63 / 0.62 | 0.04 / 0.04 |

On this slice blue noise spaces F's samples strongly (sparse g1 0.61 → 0.04) but not LOUPE's: LOUPE's learned logits
are already a checkerboard (0.25 under coin flips). The pair's top-k mask is the most clumped: it packs the budget into a
dense block near the centre and leaves the outer band almost empty (`stage1/figures/stage1_masks.png`).

### Learned pair kernel (`L_pair_s42`, 9 × 9, centre fixed at 0)

It repels the 4 nearest neighbours: +0.14 above and below (rows), +0.07 / +0.08 left and right (columns, the
partial-Fourier axis), about +0.01–0.02 on the diagonals, and about −0.01 (weak attraction) elsewhere. In logit units, at τ = 0.05
these shifts are ×20 when they reach the sigmoid.

### Training curves (`stage1/figures/training_curves.png`)

Train L1 loss is the same for all four LOUPE arms (0.0229–0.0231 at epoch 100); the arms differ only in validation,
which uses each rule's evaluation draw. Capped and pair validation is noisy throughout and worsens after the lr drop at
epoch 90 (trainer val PSNR, epoch 90 → 100: capped 34.63 → 34.42 dB, pair 34.29 → 33.39 dB) while white and blue
stay flat or improve. Hypothesis, untested: the low-lr phase fits the reconstructor more tightly to coin-flip masks,
widening the gap to the top-k mask.

## Conclusions

- Blue noise is the deterministic draw that works: +0.175 dB on LOUPE and +0.117 dB on F at seed 42, with the fixed mask
  within 0.001 dB of random shifts. Criteria 1, 2 and 6 (blue) met; criterion 1 holds in 3 of 3 seeds (+0.134 to +0.175 dB), criteria 2 and 6 rest on
  seed 42.
- Removing the multiply-down normalization is free when the rule still draws at random (`L_capped` random −0.023 dB,
  `L_pair` random −0.006 dB, both CIs include 0) but buys nothing either.
- Top-k is not a usable deterministic evaluation for maps trained with coin flips: −0.20 dB (capped), −1.37 dB (pair),
  −0.66 to −1.71 dB (Stage 0). Annealing τ to 0.05 did not make the coin flips match the top-k.
- The learned pair kernel learned nearest-neighbour repulsion, but it did not improve the random-draw score over
  coin flips (−0.006 dB) and its top-k mask clumps. Criterion 5 fails.
- About 30% of F's lead over LOUPE is spacing (+0.195 → +0.137 dB under blue noise); the rest is not explained here.

## Caveats

- Seeds: criterion 1 has seeds 42–44 (`L_white` pooled PSNR spreads 33.326–33.375 dB over them). F, capped and pair
  have seed 42 only, so criteria 2–6 are one seed against a ~0.05 dB seed-spread floor.
- Criterion 4's split (`L_capped` random), the `L_pair` random readout and the sparse-part g1 were added after seeing
  the data. The frozen verdicts above use the frozen readouts.
- The `L_pair` random readout comes from the fixed scorer (`3ed462c`). The CoreHPC random-draw scores of `L_pair` were
  invalid (6.1% sampled) and are superseded.
- Mask spacing (g1) is from one slice. LOUPE's probability map is the same on every slice; F's is not.
- The local copies of the run configs (`/export/scratch/bkadota/sdd_sync/runs/*/.hydra/config.yaml`) were repointed to
  local data and `train_tier: S` for rescoring (originals kept as `config.yaml.corehpc`). `train_tier` changes only the
  training rows, not the val split; the `config_sha256` in the manifest is of the edited copy.
- Results were produced at several commits: Stage 0 scores at run state 2 (`e47b7a7`) era code, Stage 1 primary scores on
  CoreHPC at `e47b7a7`, the pair rescore at `3ed462c`, figures at `7661cd0`. The manifest records `1d952f3`, where all
  these scripts are unchanged.
- Stage 0 checkpoints are not linked under `checkpoints/`; they are in `/export/scratch/bkadota/lrb_r8_sync/runs`.
- wandb runs are offline on CoreHPC and not yet synced.

## Figures

- `stage1/figures/training_curves.png`: trainer val PSNR, train and val L1 per epoch, six arms; dotted line = lr drop.
- `stage1/figures/stage1_masks.png`: dev slice 150, each arm's deterministic and seed-1 masks, a 64 × 64 crop and F's
  new samples per step.
- `stage1/figures/recon_<arm>.png`: the median-PSNR dev slice of each arm (`file_brain_AXFLAIR_202_6000450`, slice 8):
  probability map, loss gradient, new samples and mask per step, zero-filled image, reconstruction and |error| map.
- `stage0/figures/stage0_masks.png`, `stage0/figures/blue_noise_map.png`: Stage 0 masks per rule; the void-and-cluster
  map (σ 1.5 px) and its flat-density threshold.

## Next steps

1. Seeds 43–44 of `F_white` / `F_blue` to put criterion 2 on 3 seeds.
2. The rest of F's lead is an extent → side rule on one protocol (`reports/multistep_adaptivity__phase_fov_geometry/report.md`):
   a protocol-routed LOUPE with a free k-space side (E2) should recover it.
3. Train a deterministic rule end to end without a coin flip in training: blue noise already is one. For capped, train
   with top-k straight through (no coin) so the evaluation mask is the training mask.
4. Whether the F twin with blue noise ties F once the side rule is routed in LOUPE.

## Reproduce

`bash reports/multistep_adaptivity__spaced_deterministic_draw/run.sh` from the repo root. Needs the Stage 0 checkpoints
in `/export/scratch/bkadota/lrb_r8_sync/runs`, the Stage 1 runs and scores synced to `/export/scratch/bkadota/sdd_sync`
(linked under `checkpoints/`), and GPU 1. Scripts, in run order:

- `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_score.sh` (calls
  `scripts/eval/eval_multistep_adaptivity.py score --selection`)
- `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_contrasts.sh` (calls
  `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/selection_contrasts.py`)
- `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage0_masks_figure.py`
- `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_rescore_pair.sh`
- `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_contrasts.sh`
- `reports/multistep_adaptivity__spaced_deterministic_draw/analysis/stage1_figures.py`

Check with
`python scripts/report_manifest.py check reports/multistep_adaptivity__spaced_deterministic_draw`.
