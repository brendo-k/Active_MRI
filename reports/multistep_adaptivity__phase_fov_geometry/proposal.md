# Is SeqMRI's lead over LOUPE on reduced-phase-FOV FLAIR a coordinate frame, a k-space side, or neither? (proposal, 2026-12-14)

| | |
|---|---|
| Status | **Frozen 2026-12-14** as the first commit on `exp/multistep_adaptivity__phase_fov_geometry`. Step E1 of the plan the user approved on 2026-12-14 ("commit the census files, then start E0 and E1"); the numeric criteria below were filled in from that plan by the agent and are fixed from this commit on. |
| `main` | `060c693` (contrast_dataset_census), one commit ahead of `origin/main` (not pushed; push awaits the user). |
| Type | Evaluation only: no training. Scores four existing seed-42 checkpoints. |

- **Topic / branch / report:** `multistep_adaptivity__phase_fov_geometry` · `exp/multistep_adaptivity__phase_fov_geometry` ·
  `reports/multistep_adaptivity__phase_fov_geometry/`
- **Line:** multistep_adaptivity, roadmap item 2 ("Header-routed LOUPE against F on the 1.5 T scans"); AGENTS.md roadmap
  step 1 (header routing; "bounds of support").

Run names: **L** = LOUPE (`loupe_2d`, one learned probability per k-space location, the same for every scan). **F** = 4-step
SeqMRI (`seqmri_2d`, each step's sampler sees the k-space acquired so far). **white** = independent coin flip per location.
**blue** = fixed blue-noise threshold map (samples avoid neighbours, exact budget, a fixed mask at evaluation).

## Question

In the Stage 1 runs of `exp/multistep_adaptivity__spaced_deterministic_draw` (seed 42, FLAIR dev half, 20 volumes, paired
per volume, coin flips), F's lead over L sits on the scans with a reduced phase-encode field of view:

| Volumes (dev half) | Encoded phase FOV | PE lines / matrix | F − L, dB |
|---|---|---|---|
| Aera AXFLAIR_202 × 3 (1.5 T) | 181 mm | 198 / 264 | +0.61, +1.01, +1.31 |
| Skyra 201_6002968 (3 T) | 181 mm | 184 / 262 | +0.32 |
| TrioTim 203 × 2 (3 T, 4 coils) | 183 mm | 170 / 213 | +0.17, +0.23 |
| Aera 206 × 2 (1.5 T, 512 readout) | 202 mm | 176 / 234 | +0.05, +0.15 |
| Aera 205 (1.5 T) | 220 mm | 224 / 320 | −0.02 |
| standard 3 T scans | 220 mm | 224 / 320 | about 0 |

The loader zero-pads a narrow phase-encode axis onto the 320 grid without resampling, so dk = 1 / FOV is kept: on a 181 mm
scan one map column is a 1.21× larger spatial frequency step than on a 220 mm scan, and its acquired edge sits at ±99
instead of ±112 columns. L applies one map in grid coordinates to every scan. Separately, in the earlier full-data run
(fscr1), F's final mask on an Aera 202 slice took 64% of its samples right of the centre column, while L takes about
16% there (L_white_s42's map: 15.5% of its mass inside the acquired PE range lies right of centre; L_blue_s42: 17.4%).

This experiment asks, without training anything:

1. **Replication.** Does F − L on reduced-FOV scans hold on the val volumes not used so far (the holdout half)?
2. **Side.** Do F's masks use both sides of k-space on reduced-FOV scans, where L stays one-sided?
3. **Coordinates.** Does L's own map, warped per scan to the scan's frequency frame, or mirrored to both sides, score
   better on reduced-FOV scans through L's own VarNet?

The answers set E2's arms (support-aware LOUPE: a header-routed offset, and a coordinate-normalised map).

## Runs scored (no training)

Stage 1 seed-42 checkpoints (`last_model.pt`, epoch 99), training code `e47b7a7`, copied from CoreHPC
`~/scratch/multistep_adaptivity__spaced_deterministic_draw/runs/` to
`/export/scratch/bkadota/multistep_adaptivity__phase_fov_geometry/runs/`: `L_white_s42`, `L_blue_s42`, `F_white_s42`,
`F_blue_s42`. Scorer: `scripts/eval/eval_multistep_adaptivity.py score` at `3ed462c` (the spaced_deterministic_draw
branch, read from the detached snapshot `SeqMRI-worktrees/phase_fov_geometry__run-3ed462c`), driven by this branch's
`analysis/score_geometry.py`, which only adds the warps and the side readout as hooks around the snapshot's code.

## Data and strata

All 40 FLAIR val volumes (`--val-half all`: the 20-volume dev half Stage 1 used, plus the 20-volume holdout half), local
copies of the same files (`datasets.roots.hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}`; the train tier is set to S
only so that the loader builds without the CoreHPC-only tier-F train files; val is unaffected and the dev-half slice hash
must match Stage 1's). Per-volume geometry from each header and k-space: `analysis/geometry.csv`
(`analysis/geometry_table.py`). Strata, by encoded phase FOV:

| Stratum | Rule | Dev volumes | Holdout volumes |
|---|---|---|---|
| `reduced_fov` | phase FOV < 190 mm, > 6 coils | 4 (Aera 202 × 3, Skyra 6002968) | 4 (Aera 202 × 3 at 264 columns, Aera 202_6000571 at 214 columns / 512 readout) |
| `reduced_fov_4ch` | phase FOV < 190 mm, 4 coils | 2 (TrioTim 213 columns) | 0 |
| `mid_fov` | 190–215 mm | 2 (Aera 206) | 1 (Skyra, 200 mm) |
| `standard_fov` | ≥ 215 mm | 12 | 15 |

Every reduced-FOV volume of the val split is Aera except one Skyra, and the Aera ones come from one site (AXFLAIR_202):
any result here is per site and per scanner, and field strength is not separable from it.

## Arms (each scored by `score`, no swap or sensitivity probes)

| Arm | Runs | Map | Draws |
|---|---|---|---|
| `none` | L_white, L_blue, F_white, F_blue | as trained | white: draw seeds 1–4; blue: the fixed mask (seed 0) |
| `phys` | L_white, L_blue | warped per volume: map coordinate = scan coordinate × (220 mm / encoded FOV) on each axis (readout FOV = encoded x FOV / 2) | as `none` |
| `extent` | L_white, L_blue | warped per volume: map coordinate = scan coordinate × (112 / acquired PE half-extent) along PE and (160 / acquired readout half-extent) along readout | as `none` |
| `mirror` | L_white, L_blue | point-symmetrised: p'(k) = (p(k) + p(−k)) / 2 about the grid centre | as `none` |

The warps resample L's probability map (bilinear, zero outside the grid) per slice before the sampler's own normalization
and draw, so the budget (12.5% of acquired k-space), the 10 × 10 centre and the selection rule are unchanged. On scans
whose warp factors are 1 (all `standard_fov` 320-column scans with 224 lines and a 440 mm readout FOV) `phys` and
`extent` are the identity.

## Readouts

- PSNR / SSIM / NMSE inside the trainer's apodized metric mask, per slice, paired across arms on the same slices and draw
  seeds; per-stratum means with a 95% volume bootstrap CI (10,000 resamples); per volume for the reduced-FOV volumes.
- **Side share:** for each final mask, the fraction of its samples outside the 10 × 10 centre and inside the acquired
  region that lie right of the centre phase-encode column (column > 160), per arm and stratum.

## Noise floor

Evaluation only: there is no training-seed replicate here. Joint LOUPE + VarNet seed spread is about 0.05 dB pooled
(`reports/loupe_training__seed_spread_r8/`); per-stratum spread on 4–8 volumes is not known and is larger. Coin-flip draw
noise is averaged over 4 draw seeds. The warps are scored through a VarNet trained on the unwarped map, so a warp that
does not help is a lower bound on what a map trained in that frame would do; a warp that helps is evidence for the frame.

## Expected outcomes

- Replication: F_white − L_white on holdout `reduced_fov` about +0.5 dB (dev half +0.32 to +1.31), standard ≈ 0.
- Side: F's right share on `reduced_fov` 0.4–0.65, on `standard_fov` 0.1–0.2; L about 0.16 everywhere.
- Coordinates: `phys` and `extent` within ±0.1 dB of `none` on `reduced_fov` (the VarNet is co-adapted to the unwarped
  map); `mirror` costs on `standard_fov` (L's one-sided map is what its VarNet expects) and is unclear on `reduced_fov`.

## Success criteria (decided now)

| # | Readout | Pass | Inconclusive | Fail |
|---|---|---|---|---|
| 1 (gate for E2) | Replication: F_white − L_white, holdout `reduced_fov` (4 volumes) | mean ≥ +0.30 dB and > 0 in ≥ 3 of 4 volumes | +0.10 to +0.30 dB, or fewer than 3 volumes > 0 | < +0.10 dB |
| 2 | Side: F_white right share on `reduced_fov` (8 volumes) | ≥ 0.35 and ≥ 0.15 above F_white's share on `standard_fov` | — | otherwise ("F is one-sided like L") |
| 3 | Coordinates: `phys` − `none` and `extent` − `none`, `reduced_fov` (8 volumes), for L_white and L_blue | ≥ +0.20 dB with CI above 0 for both L runs ("the frame matters") | +0.05 to +0.20 dB, or the two L runs disagree | < +0.05 dB (a lower bound only; it does not stop E2) |
| 4 | Side through L: `mirror` − `none`, `reduced_fov` and `standard_fov`, both L runs | ≥ +0.20 dB on `reduced_fov` with CI above 0 for both L runs | +0.05 to +0.20 dB | < +0.05 dB (lower bound) |

Implementation checks (they block the analysis, not results): realised fraction within ±0.002 of 0.125 for every arm;
`phys` / `extent` identical to `none` on identity-warp slices (max |ΔPSNR| < 1e-6 dB); the dev-half `none` scores of the
four runs within 0.02 dB pooled of their Stage 1 CoreHPC scores (platform check; per-slice files are never paired across
platforms); pooled SSIM ≥ 0.80; per-slice warp factors from `geometry.csv` agree with the acquired extent the model
computes from each slice's k-space.

**What the outcomes mean for E2.** 1 fails: the reduced-FOV lead was a dev-half fluke; recommend not running E2 as
designed. 1 passes and 3 passes: E2's coordinate-normalised arm uses the winning warp. 1 passes, 2 or 4 passes: the
lead is (partly) the k-space side, so E2's header-routed offset must be free to fill the other side (it is), and a
symmetrised arm is worth adding. 1 passes and 2–4 fail: E2 as planned; the warps were lower bounds.

## Compute

Local lab server, GPU 0 only (GPUs 0–1 are the default; another session is on GPU 1). 12 scoring passes over ~600 val
slices (L with 4 draw seeds or one fixed mask; F with 4 steps). Estimate 2–4 GPU-hours.
