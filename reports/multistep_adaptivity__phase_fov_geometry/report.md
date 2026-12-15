# Is F's lead over LOUPE on reduced-phase-FOV FLAIR the k-space frame or the k-space side? (2026-12-14)

| | |
|---|---|
| Code | results produced at `70fd93d` (analysis: side-probe summary by protocol group); branch `exp/multistep_adaptivity__phase_fov_geometry` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 4 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 89 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Branch:** `exp/multistep_adaptivity__phase_fov_geometry`. Proposal `78aacec` (frozen); scoring code, run state 1
  `808f05f`; analysis `4603162`; post-hoc probes `105c0b3`, `670b272`, `f803cb3`–`70fd93d`. Evaluation only: no training.
- **Proposal vs outcome:** criterion 1 (gate) **PASS**; criterion 2 (side) **PASS**; criterion 3 (frame warps) **FAIL**,
  lower bound; criterion 4 (mirrored map through LOUPE) **FAIL**, lower bound. Every implementation check passes. Post
  hoc, the `reduced_fov` stratum turned out to stand in for one scanner protocol (below), so the frame hypothesis the
  proposal was built on is not what the data support. The frozen rule for "1 and 2 pass" called for a symmetrised E2
  arm; it is replaced by a side each protocol sets freely, because mirroring costs about 1.5 dB on standard scans.
- **Post hoc, F's side choice is a learned extent → side rule, not content adaptivity:** reversing the k-space energy
  leaves F's side unchanged; cropping any 640-readout scan to the 198-line support sends F to the right side.
- **Recommendation:** run E2 (support-aware LOUPE), with two changes:
  - route by protocol (acquired lines + readout) and let the route choose the k-space side;
  - drop the FOV-normalised warp arm (`L_norm`).

  First, run the k-space side census on the CoreHPC-only tier F train files (259 of 339 are not on local disk).

## Question

On the spaced_deterministic_draw Stage 1 dev half (seed 42), F led LOUPE on the 181 mm phase-FOV scans by +0.81 dB
and tied it on standard scans. There were two candidate explanations:

- **Frame:** one map in grid coordinates is wrong for scans whose k-space step (1 / FOV) or acquired extent differs.
- **Side:** F fills the other side of k-space, where LOUPE's map is one-sided.

E1 asks whether the lead replicates on the held-out half of val, and which explanation fits. The test warps or mirrors
LOUPE's trained map at evaluation and measures which side each final mask fills.

Conventions:
- Grid columns are the phase-encode axis; the centre column is 160.
- "Right" means column > 160.
- PSNR in dB inside the trainer's metric mask.
- Δ is a paired per-slice difference: slice-weighted mean, with a 95% volume bootstrap CI (10,000 resamples) and the
  volume count.

## Runs compared

All four runs come from `exp/multistep_adaptivity__spaced_deterministic_draw` Stage 1 at `e47b7a7`. Shared settings:

- trained on CoreHPC, FLAIR tier F, R = 8 (12.5% of acquired k-space);
- 6 × 18 VarNet, 100 epochs, lr 1e-3 dropped × 0.1 at epoch 90;
- seed 42 for every run;
- `budget_over=acquired`, a 10 × 10 calibration centre.

| Run | Plain words | Sampler | Selection rule | Trainer val PSNR, epoch 100 (dev half) | E1 PSNR, all 40 volumes / SSIM |
|---|---|---|---|---|---|
| `L_white_s42` | LOUPE, coin-flip draw | static map (`loupe_2d`) | independent coin flip per location (`bernoulli`) | 34.61 dB | 33.363 dB / 0.889 |
| `L_blue_s42` | LOUPE, blue-noise draw | static map | spaced, deterministic at evaluation (`blue_noise`) | 34.78 dB | 33.516 dB / 0.892 |
| `F_white_s42` | F = 4-step SeqMRI, coin flip | `seqmri_2d`, 4 steps, sampler lr 1e-5 | `bernoulli` | 34.93 dB | 33.535 dB / 0.896 |
| `F_blue_s42` | F, blue-noise draw | `seqmri_2d`, 4 steps | `blue_noise` | 35.02 dB | 33.639 dB / 0.897 |

Evaluation arms (`map`):
- `none`: as trained.
- `phys`: LOUPE's map resampled per slice so a map location keeps its spatial frequency in cycles per mm, at
  scale 220 mm / the scan's FOV per axis (1.21 along phase-encode on 181 mm scans).
- `extent`: the scan's acquired edge lands on the standard scan's edge (112 phase-encode, 160 readout half-lines;
  ×1.13 on 198-line scans).
- `mirror`: (p(k) + p(−k)) / 2 about the grid centre.

The warps and the mirror apply to the L runs only.

Strata, from each volume's ISMRMRD header (`analysis/geometry.csv`):
- `reduced_fov`: encoded phase FOV under 190 mm with more than 6 coils (8 volumes: 4 dev, 4 holdout).
- `reduced_fov_4ch`: under 190 mm with 4 coils (2 TrioTim, dev).
- `mid_fov`: 190–215 mm (3 volumes).
- `standard_fov`: 215 mm or more (27 volumes).

## Methods

1. **Scoring.** `reports/multistep_adaptivity__phase_fov_geometry/analysis/score_geometry.py` runs the Stage 1 scorer (`scripts/eval/eval_multistep_adaptivity.py
   score` at `3ed462c`, a detached worktree) on all 40 FLAIR val volumes (605 slices), with three hooks:
   - LOUPE's `mask_net` output is warped or mirrored per slice before the sampler's budget rescale and draw;
   - each slice's acquired extent is checked against `geometry.csv`;
   - the side share of every final mask is recorded: the share of samples outside the 10 × 10 centre and inside the
     acquired region that lie right of the centre column.

   Per-volume geometry and strata come from `reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry_table.py` (`geometry.csv`). Draw seeds are 1–4 for coin flips and 0 (the fixed mask) for blue noise; there are no swaps or sensitivity probes.
   `reports/multistep_adaptivity__phase_fov_geometry/analysis/run_e1.sh` runs the 12 passes on GPU 0.
2. **Criteria and checks.** `reports/multistep_adaptivity__phase_fov_geometry/analysis/analyze_geometry.py` computes per-stratum readouts and contrasts, the four frozen
   criteria and the implementation checks. Results are in `results/geometry_results.{md,json}`.
3. **Post hoc, decided after seeing step 2.** Three probes, all exploratory:
   - `reports/multistep_adaptivity__phase_fov_geometry/analysis/realness_probe.py`, per val volume (middle 3 slices): the coil-summed k-space energy right minus left
     of the centre column, as (E_right − E_left) / (E_right + E_left) outside the 10 × 10 centre; the sub-sample
     position of the k-space peak; and the non-real energy fraction of the coil-combined image.
   - `reports/multistep_adaptivity__phase_fov_geometry/analysis/kspace_side_census.py`: the same asymmetry on every FLAIR file on local disk (160 files: train tier S
     80, val 40, test 40), from raw h5, grouped by protocol.
   - `reports/multistep_adaptivity__phase_fov_geometry/analysis/conj_flip_probe.py` (draw seed 1, F_white): coil k-space
     replaced by conj(X(−k)) (energy sides swap, extent kept), or zeroed outside columns 61–258 (every scan gets the
     198-line support); summarised by `reports/multistep_adaptivity__phase_fov_geometry/analysis/side_probe_summary.py`.
   - `reports/multistep_adaptivity__phase_fov_geometry/analysis/warp_edge_share.py`: the share of warped-arm samples whose source map column lies outside the standard
     acquired span (columns 48–271).
4. **Figures.** `reports/multistep_adaptivity__phase_fov_geometry/analysis/geometry_figures.py` produces maps, masks and recons on the median-PSNR holdout `reduced_fov`
   slice. It skips 202_6000521, whose target has a zipper line that dominated every error map. It also plots the
   training curves (from the runs' logs), per-volume bars and the k-space side scatter.

## Results

### Frozen criteria (`results/geometry_results.md`)

| # | Readout | Value | Verdict |
|---|---|---|---|
| 1 (gate for E2) | F_white − L_white, holdout `reduced_fov` | **+0.833 dB [+0.372, +1.331]** (4 volumes); > 0 in 4 of 4 | **PASS** |
| 2 | F_white side share, `reduced_fov` vs `standard_fov` | **0.553** vs 0.095 | **PASS** |
| 3 | `phys` − `none`, `reduced_fov` | L_white −0.156 [−0.203, −0.111]; L_blue −0.090 [−0.140, −0.037] | FAIL (lower bound) |
| 3 | `extent` − `none`, `reduced_fov` | L_white −0.150 [−0.204, −0.104]; L_blue −0.084 [−0.128, −0.041] | FAIL (lower bound) |
| 4 | `mirror` − `none`, `reduced_fov` | L_white −0.390 [−0.878, +0.009]; L_blue −0.223 [−0.645, +0.127] | FAIL (lower bound) |

The lead replicates: the holdout half gives +0.83 dB, the dev half +0.81 dB [+0.465, +1.156]. But three of the four
holdout `reduced_fov` volumes are AXFLAIR_202 Aera 198-line scans (+1.38, +1.28, +0.65 dB). The fourth, 202_6000571
(Aera, 183 mm, 160 lines, 512 readout), gives +0.11 dB.

Implementation checks, all passed:
- realised sampled fraction 0.1250–0.1250 in every arm;
- identity-warp slices exactly equal to `none` (max |Δ| 0 dB);
- 0 extent mismatches;
- pooled SSIM 0.865 at the lowest (L_white mirror);
- dev-half `none` within 0.001 dB of the Stage 1 CoreHPC scores for all four runs.

### Contrasts by stratum (PSNR Δ, dB)

| Contrast | all 40 | `reduced_fov` (8) | `reduced_fov_4ch` (2) | `mid_fov` (3) | `standard_fov` (27) | standard, holdout (15) |
|---|---|---|---|---|---|---|
| F_white − L_white | +0.171 [+0.059, +0.302] | +0.821 [+0.512, +1.129] | +0.202 [+0.162, +0.243] | +0.051 [−0.041, +0.167] | −0.018 [−0.036, +0.000] | −0.027 [−0.051, −0.003] |
| F_blue − L_blue | +0.123 [+0.023, +0.242] | +0.688 [+0.391, +0.976] | +0.062 [+0.003, +0.120] | −0.034 [−0.055, −0.024] | −0.029 [−0.057, +0.004] | −0.033 [−0.067, −0.001] |
| L_blue − L_white | +0.152 [+0.126, +0.182] | +0.175 [+0.150, +0.201] | +0.322 [+0.318, +0.327] | +0.171 [+0.048, +0.245] | +0.131 [+0.100, +0.167] | +0.122 [+0.086, +0.166] |
| L_white `mirror` − `none` | −1.265 [−1.451, −1.059] | −0.390 [−0.878, +0.009] | −1.653 [−1.733, −1.572] | −1.107 [−1.385, −0.769] | −1.524 [−1.662, −1.388] | −1.498 [−1.683, −1.326] |
| L_blue `mirror` − `none` | −0.928 [−1.083, −0.758] | −0.223 [−0.645, +0.127] | −1.358 [−1.395, −1.321] | −0.834 [−1.089, −0.542] | −1.123 [−1.244, −1.013] | −1.101 [−1.256, −0.966] |

- On standard-FOV scans F trails LOUPE slightly: −0.018 dB overall, and −0.027 [−0.051, −0.003] on the holdout half.
- Blue noise beats coin flips in every stratum.
- Mirroring LOUPE's map costs about 1.5 dB on standard scans and much less on `reduced_fov`.

### Per volume: the effect is one protocol, not phase FOV (`results/realness.json`, `figures/kspace_side.png`)

| Group | Volumes | F_white − L_white, dB | F_white side share | L_white `mirror` − `none`, dB | k-space energy, right − left |
|---|---|---|---|---|---|
| AXFLAIR_202 Aera, 1.5 T, 181 mm, 198 lines, 640 readout | 6 (3 dev, 3 holdout) | +1.04 (+0.62 to +1.38) | 0.71 (0.66 to 0.73) | −0.01 (−0.18 to +0.08) | +0.075 (+0.057 to +0.096) |
| all other val volumes | 34 | +0.01 (−0.13 to +0.31) | 0.10 (0.08 to 0.12) | −1.49 (−2.44 to −0.77) | −0.138 (−0.274 to −0.061) |

The other reduced-FOV volumes behave like standard scans:
- Skyra 201_6002968 (181 mm, 184 lines): F side share 0.09, F − L +0.31 dB, mirror −1.65 dB.
- Aera 202_6000571 (183 mm, 160 lines): F side share 0.10, F − L +0.11 dB, mirror −1.31 dB.

The six volumes are the only val volumes whose coil k-space holds more energy right of centre than left. On them:
- F's final mask is mostly right of centre (`figures/masks.png`). Its first step samples the left side, like a
  data-blind map, and steps 2–4 move right.
- Spreading LOUPE's samples to both sides costs nothing.

Over 40 volumes the asymmetry correlates with F − L at Pearson 0.74, but Spearman is −0.05: the relation is the 6-vs-34
split, not a trend. The two groups are not separated by:
- the sub-sample position of the k-space peak (−0.15 vs −0.12 columns);
- image realness: non-real fraction 0.021 vs 0.013, and 0.039 on one standard volume.

### Which protocols are right-heavy (`results/kspace_side_census.json`, 160 local FLAIR files)

| Protocol | Files (train / val / test) | Right-heavy | Asymmetry, mean [min, max] |
|---|---|---|---|
| Aera, site 202, 198 lines, 640 readout, 1.5 T | 22 (10 / 6 / 6) | **22 of 22** | +0.062 [+0.006, +0.091] |
| Aera, site 202, 234 lines, 640 readout | 1 (1 / 0 / 0) | 1 of 1 | +0.028 |
| Aera, sites 202 / 206, 160–256 lines, 512 readout | 13 | 0 of 13 | −0.152 to −0.007 |
| Aera, site 205, 224 lines, 640 readout | 4 | 0 of 4 | −0.069 [−0.091, −0.052] |
| Skyra, Prisma, TrioTim, Biograph (all protocols) | 120 | 0 of 120 | −0.262 to −0.021 |

On these 160 files every site-202 Aera file with a 640 readout is right-heavy (23 of 23) and every other file
left-heavy (0 of 137): the header predicts the side without error. On the same val files
this raw-h5 asymmetry agrees with the loader-grid value (Pearson 0.987; sign 40 of 40).

### Does F read the data? (`results/side_probes.md`, F_white, post hoc)

| Group | Volumes | Side share as scored | k-space conjugate flip | 198-line crop |
|---|---|---|---|---|
| AXFLAIR_202 Aera, 198 lines, 640 readout | 6 | 0.711 | 0.669 | 0.711 |
| 224 lines, 640 readout (Aera, Prisma, Skyra) | 24 | 0.097 | 0.153 | **0.699** |
| 256 lines, 640 readout (Biograph) | 2 | 0.091 | 0.141 | **0.703** |
| 221 lines, 512 readout (TrioTim) | 2 | 0.079 | 0.124 | 0.205 |
| narrower than 198 lines (crop changes nothing) | 6 | 0.095 | 0.142 | 0.096 |

Swapping the energy sides barely moves F; giving a 640-readout scan the 198-line support sends it right. F keys on the
acquired extent. Both transforms put the data out of distribution for the VarNet, so only the side share is read.

### Warp edge check (`results/warp_edge_share.json`)

On `reduced_fov`:
- `phys` takes 5.2% (L_white) and 4.8% (L_blue) of its non-centre samples from map columns outside the standard
  acquired span 48–271.
- `extent` takes 0%, yet costs about as much (−0.150 and −0.084 dB).

So the warp cost is not the untrained edge.

## Conclusions

- **F's lead on these scans replicates on held-out volumes** (criterion 1: +0.83 dB, 4 of 4 > 0). It is carried by one
  protocol: the 1.5 T Aera site-202 AXFLAIR scans with 198 of 264 phase-encode lines and a 640-point readout. The 181 mm
  Skyra and 183 mm Aera volumes do not show it. Phase FOV was a proxy for that protocol in Stage 1's 20 volumes.
- **F picks the k-space side per scan** (criterion 2). On those six volumes 71% of its non-centre samples lie right of
  centre; on the other 34, 10%. LOUPE's single map puts 15–21% there on every scan. Each F step's input is the k-space
  measured so far plus its mask, with no header. But the side follows the acquired extent, not the energy (the
  conjugate-flip and crop probes): F has learned "198-line, 640-readout support → sample right". This is implicit
  protocol routing, not content-driven adaptivity.
- **Warping LOUPE's map into the scan's frequency or extent frame does not help through its co-adapted VarNet**
  (criterion 3: −0.08 to −0.16 dB). This is a lower bound for a map trained in that frame, but nothing here supports
  the frame hypothesis.
- **Mirroring LOUPE's map costs about 1.5 dB on standard scans and about 0 on the six right-heavy volumes**
  (criterion 4 fails on the `reduced_fov` mean). The one-sided map is worth about 1.5 dB where the energy sits on its
  side and nothing where it does not.
- Hypothesis, untested: on the right-heavy protocol, LOUPE's left-sided map samples the weaker side, and F's extent rule
  picks the stronger one. Because the rule is a header rule, a protocol-routed LOUPE with a free side should recover
  most of F's lead. The cause of the
  asymmetry (for example the coil array's phase, or protocol-specific reconstruction on site 202) is unknown.

## Caveats

- **One training seed (42) per run.** The joint LOUPE + VarNet seed spread is about 0.05 dB pooled
  (`reports/loupe_training__seed_spread_r8/report.md`). Per-stratum spread on 2–8 volumes is unknown and larger.
- **One cluster.** The protocol finding rests on 6 val volumes from one site (plus 16 more local train and test files
  for the census). Protocol, site, field (1.5 T), matrix and readout are all confounded.
- **Post-hoc analyses.** The grouping, the probes and the census were chosen after seeing the per-volume table. The
  frozen criteria were scored as written.
- **Unchecked training files.** The census covers the 80 local train tier S files. The 259 other tier F train files
  (CoreHPC only) were not checked, including about 40 further Aera 198-line files.
- **Warps and mirror are lower bounds.** They are scored through VarNets trained on the unwarped, one-sided map.
- **Non-real fraction measures the network.** It uses the run's own sensitivity maps, whose common phase is free
  under the RSS loss, so it measures the network as much as the data. It is reported, not relied on.
- **Zipper artifacts in figures.** Two AXFLAIR_202 targets inspected show a horizontal zipper line; the figure slice
  (202_6000476 slice 1) has a faint one. No arm reconstructs it.
- **Snapshot scorer.** The scorer is the snapshot at `3ed462c` (a detached worktree), not this branch's
  `scripts/eval/`. `run.sh` says how to recreate it. Checkpoints are untracked copies of the CoreHPC runs.

## Figures

- `figures/training_curves.png`: the four runs' trainer validation PSNR (dev half, own draw) and train/val L1 loss
  per epoch.
- `figures/maps.png`: LOUPE probability maps (white, blue) under `none` / `phys` / `extent` / `mirror` on 202_6000476
  slice 1 (holdout), with the acquired region boxed. The maps are one-sided (left).
- `figures/masks.png`: every arm's final mask on that slice, F's samples coloured by step (blue 1, orange 2, green 3,
  red 4), with the right-of-centre share in each title. F moves right after step 1.
- `figures/recons.png`: target, recon and |error| × 5 per arm on that slice (L_white 33.24, F_white 34.79 dB).
- `figures/per_volume.png`: per non-standard-FOV volume, F − L and each warp/mirror − none; side share by stratum.
- `figures/kspace_side.png`: per val volume, k-space right − left energy against F − L, F's side share and the
  mirror cost. The two groups separate cleanly.

## Next steps

1. **Tier F census.** Run `kspace_side_census.py` on the CoreHPC tier F train files, as a CPU sbatch job. If every
   site-202 640-readout file is right-heavy, protocol routing can capture the side.
2. **E2, revised.** LOUPE with a shared map plus an offset routed by acquired lines + readout that is free to take the other side. Add a
   shuffled-route twin; warm-start from `L_blue_s42`. Drop the FOV-normalised arm. Gate: protocol-routed LOUPE closes
   at least half of F − L on the 198-line volumes.
3. **Seeds 43–44** (jobs 3656895–98, LOUPE only) give the per-stratum seed spread for L_blue − L_white. An F seed would
   test whether the side choice is stable across training seeds.
4. Look for the source of the site-202 asymmetry (raw coil phase, reconstruction header fields) before claiming it is
   physical.

## Reproduce

`bash reports/multistep_adaptivity__phase_fov_geometry/run.sh` from the worktree root. It needs:
- the four run directories under `checkpoints/`;
- the scorer snapshot (`git worktree add --detach ../phase_fov_geometry__run-3ed462c 3ed462c`);
- the Stage 1 CoreHPC score files (for the platform check);
- the raw FLAIR files in `/export/scratch/bkadota/fastmri_raw/brain`;
- one GPU: about 25 min of scoring, plus about 10 min of probes and figures.

Check: `python scripts/report_manifest.py check reports/multistep_adaptivity__phase_fov_geometry`.
