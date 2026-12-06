# When the maps stop making the image real, does LOUPE stop learning partial Fourier on knee? (2026-12-06)

| | |
|---|---|
| Code | results produced at `e735d86` (loss_domain__loupe_sense_phase_knee_r8: analysis scripts (map layout, image realness, summarise)); branch `exp/loss_domain__loupe_sense_phase_knee_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 66 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked** (owner's verdict, 2026-12-06: "park it"). The verdict under the frozen criteria is *partly*: on knee the maps explain why partial Fourier pays, not why LOUPE keeps a one-sided layout, and nothing changes on `main`.

- **Branch**: `exp/loss_domain__loupe_sense_phase_knee_r8` @ `c36b7751261769d4df66a3eba3ed2785a97d0902`.
  Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-loss_domain__loupe_sense_phase_knee_r8 exp/loss_domain__loupe_sense_phase_knee_r8`.
  Proposal frozen at `6d712ee`; all 12 runs trained and scored at
  run state 1, `8f19381`, with no dirty files; analysis at `e735d86`.
- **Proposal vs outcome** (knee; both seeds must agree):

  | Frozen criterion | Seed 42 | Seed 43 | Met? |
  |---|---|---|---|
  | Validity: imaginary share ≥ 10% with virtual-coil maps, ≤ 5% with old maps | 19.5% / 0.5% | 19.8% / 0.5% | met |
  | Validity: SSIM ≥ 0.80; realised fraction 0.125 ± 0.002; no arm > 1 dB below a neighbour | SSIM 0.842–0.845, fraction 0.1250, largest gap 0.12 dB | SSIM 0.842–0.845, fraction 0.1250, largest gap 0.09 dB | met |
  | **Maps cause it**: `Kc_free` share ≤ 0.20, `Kcvc_free` ≥ 0.40, interaction ≥ +0.10 dB with CI above 0 | 0.304, 0.367, +0.106 dB [+0.054, +0.161] | 0.314, 0.372, +0.051 dB [+0.016, +0.093] | not met |
  | **Not the maps**: `Kcvc_free` share within 0.08 of `Kc_free`, interaction CI includes 0 | gap +0.063, CI excludes 0 | gap +0.058, CI excludes 0 | not met |
  | **Partly**: anything else | partly | partly | **verdict: partly** |

- **Recommendation**: park. The maps explain why partial Fourier pays on knee, but not why LOUPE keeps a one-sided layout. Nothing
  here changes a default on `main`.

## Question

Every learned multicoil mask in this project samples one side of k-space along phase-encode more than the other ("partial
Fourier"). On knee the k-space energy is balanced (0.497 right of DC over 1,333 val slices), so two causes were left: the
sensitivity maps make the combined image about 99% real, so its k-space mirrors itself (k and −k carry the same
information) and one half is redundant; or the sampler and VarNet lock each other into a one-sided layout during training.
LOUPE has a free logit per k-space location and no sampler network, so it isolates the first cause. A 2 × 2 crosses the maps
(old against virtual-coil phase reference) with the LOUPE map (free against point-symmetric). Conventions: columns are
phase-encode, DC is column 160 of 320, and "right of DC" means column > 160. A share of 0.5 is symmetric.

## Runs compared

All arms: LOUPE (`loupe_2d`) + E2E VarNet 6 cascades × 18 channels (checkpointed), one step, R = 8 over acquired k-space,
10 × 10 pre-selected centre, 100 epochs, lr 1e-3 with ×0.1 at epoch 90, batch 16, Muon + LayerNorm, no anatomy
conditioning, loss L1 on each uncombined coil image (`loss.loss_type=coil_l1`). Data `fastmri_local_v1_knee` / `_t2`, tier S
(80 train volumes each), scored on the dev half of val. Checkpoints at
`/export/scratch/bkadota/loss_domain__loupe_sense_phase_knee_r8/runs/<run>/last_model.pt`. Lab server, A6000 GPUs 0–3,
12-04 14:51 → 12-05 09:54.

Plain-words names: `K` = knee PD + PDFS, `T` = brain T2; `c` = old maps (`sampler.sens_phase_reference=none`, RSS-normalised
U-Net maps); `cvc` = virtual-coil maps (`virtual_coil`: every map rotated by exp(−iψ), ψ = angle(Σ<sub>c</sub> conj(w<sub>c</sub>) S<sub>c</sub>),
w the top eigenvector of the coil covariance); `free` = free LOUPE map; `sym` = point-symmetric map
(`sampler.loupe_point_symmetric=true`: logit(k) = (w(k) + w(−k)) / 2, partner index (N − i) % N); `s42` / `s43` = seed.

| Run | Contrast, maps, mask | Seed | PSNR (dB) | Knee PD / PDFS PSNR (dB) | SSIM | Train time (h) |
|---|---|---|---|---|---|---|
| `Kc_free_s42` | knee, old maps, free map | 42 | 31.51 | 34.90 / 28.07 | 0.844 | 5.8 |
| `Kc_sym_s42` | knee, old maps, point-symmetric map | 42 | 31.39 | 34.68 / 28.05 | 0.842 | 5.8 |
| `Kcvc_free_s42` | knee, virtual-coil maps, free map | 42 | 31.48 | 34.79 / 28.13 | 0.844 | 5.9 |
| `Kcvc_sym_s42` | knee, virtual-coil maps, point-symmetric map | 42 | 31.47 | 34.76 / 28.12 | 0.844 | 8.6 |
| `Kc_free_s43` | knee, old maps, free map | 43 | 31.52 | 34.92 / 28.07 | 0.844 | 8.5 |
| `Kc_sym_s43` | knee, old maps, point-symmetric map | 43 | 31.43 | 34.73 / 28.08 | 0.842 | 5.9 |
| `Kcvc_free_s43` | knee, virtual-coil maps, free map | 43 | 31.56 | 34.92 / 28.15 | 0.845 | 5.9 |
| `Kcvc_sym_s43` | knee, virtual-coil maps, point-symmetric map | 43 | 31.52 | 34.84 / 28.14 | 0.844 | 5.8 |
| `Tc_free_s42` | T2, old maps, free map | 42 | 34.92 | — | 0.949 | 2.8 |
| `Tc_sym_s42` | T2, old maps, point-symmetric map | 42 | 34.68 | — | 0.945 | 4.5 |
| `Tcvc_free_s42` | T2, virtual-coil maps, free map | 42 | 35.04 | — | 0.949 | 4.5 |
| `Tcvc_sym_s42` | T2, virtual-coil maps, point-symmetric map | 42 | 34.77 | — | 0.945 | 2.8 |

PSNR and SSIM are from the multistep scorer, averaged over draw seeds 1234 and 4321, on 669 knee slices (20 volumes: 337 PD,
332 PDFS) and 304 T2 slices (20 volumes). Every scorer guard passed: realised fraction 0.1250 ± 0.0001 and SSIM ≥ 0.80 in
all 12 runs. Fourteen knee PDFS slices reconstruct below 20 dB in every knee arm; they are the same slices each time. Train
time is wall-clock and depends on how many runs shared the server at once (2.8–8.6 h).

## Methods

All analysis below is in `reports/loss_domain__loupe_sense_phase_knee_r8/analysis/summarise.py` unless a script is named.

1. **Scores** (`scripts/eval/eval_multistep_adaptivity.py score`, run by the launcher queue after each run trained):
   per-slice PSNR, SSIM and NMSE inside the apodized metric mask, against the RSS target, for draw seeds 1234 and 4321.
   Output in `scores/`.
2. **Layout** (`analysis/summarise.py maps tables`, `scripts/diagnostics/loupe_map_asymmetry.py`): the learned probability
   map p(k) = sigmoid(10 · w), tied for point-symmetric runs, before the budget rescale. The **right-of-DC share** is
   Σ p over columns > 160 divided by Σ p over all columns ≠ 160, on the whole 320 × 320 map minus the 10 × 10 centre (the
   frozen readout). Banded shares are taken inside the box |column − 160| ≤ 98, |row − 160| ≤ 127, over bands of distance
   from DC. **Conjugate overlap** = Σ p(k) p(−k) / Σ p(k)²: 1 for a point-symmetric map, 0 for complementary halves.
3. **Image realness** (`scripts/diagnostics/sense_map_realness.py`, 32 evenly spaced val slices per run, GPU 0): inside the
   metric mask, after the single global phase that makes it most real, the share of energy in the imaginary part of
   x = Σ<sub>c</sub> conj(S<sub>c</sub>) y<sub>c</sub>, with the run's own maps and the fully sampled data (target), and of the
   VarNet output (draw seed 1234). 0 = real.
4. **Paired differences** (`analysis/summarise.py tables`): per slice, PSNR of one arm minus another, averaged over both draw
   seeds; mean over slices, and a 95% CI from resampling the 20 volumes with replacement (10,000 draws, seed 0). The
   **interaction** = (free − sym | old maps) − (free − sym | virtual-coil maps), per slice: how much of the free map's
   advantage the virtual-coil maps remove.
5. **Curves** (`analysis/summarise.py curves`): trainer validation PSNR and train/val loss per epoch, parsed from
   `logs/<run>.train.log`. The trainer's PSNR uses a different peak and reads about 1.7 dB below the scorer on knee.
6. **Reconstructions** (`analysis/summarise.py recons figures`, GPU 0): seed-42 arms on the median slice of each condition,
   ranked by the old-maps free-map arm's PSNR, draw seed 1234.

## Results

**Validity.** Median imaginary share over 32 slices:

| Maps | Knee target (all 4 runs per map) | Knee VarNet output | T2 target | T2 VarNet output |
|---|---|---|---|---|
| old maps | 0.5% | 0.2% | 0.4% | 0.3% |
| virtual-coil maps | 19.2–19.8% (10th percentile 6.6–8.9%) | 19.1–19.6% | 12.6–12.9% | 12.5–12.8% |

The virtual-coil arms really do reconstruct complex images, and the VarNet keeps the target's phase rather than collapsing it.

**Layout.** Right-of-DC share of the learned map (0.5 = symmetric; point-symmetric runs are 0.500 by construction):

| Run | Whole map | 6–15 columns | 16–31 | 32–63 | 64–98 | Conjugate overlap |
|---|---|---|---|---|---|---|
| `Kc_free_s42` | **0.304** | 0.492 | 0.452 | 0.277 | 0.160 | 0.514 |
| `Kcvc_free_s42` | **0.367** | 0.497 | 0.490 | 0.353 | 0.257 | 0.612 |
| `Kc_free_s43` | **0.314** | 0.496 | 0.464 | 0.280 | 0.177 | 0.521 |
| `Kcvc_free_s43` | **0.372** | 0.500 | 0.485 | 0.353 | 0.252 | 0.611 |
| `Tc_free_s42` | **0.184** | 0.425 | 0.334 | 0.198 | 0.021 | 0.376 |
| `Tcvc_free_s42` | **0.264** | 0.455 | 0.408 | 0.309 | 0.123 | 0.428 |

Virtual-coil maps move the knee free map from 0.30–0.31 to 0.37 right of DC, the same in both seeds. Most of the move is
beyond 32 columns from DC. Within 16 columns every map is near 0.5. The column profiles (`figures/column_profiles.png`)
show the free knee maps falling off sharply about 40 columns right of DC; virtual-coil maps raise the level past that edge
but keep the edge.

**Paired PSNR differences** (dB, mean [95% CI], 20 volumes):

| Difference | Knee, seed 42 | Knee, seed 43 | T2, seed 42 |
|---|---|---|---|
| Free − sym, old maps | +0.120 [+0.059, +0.184] | +0.094 [+0.040, +0.153] | +0.244 [+0.044, +0.440] |
| Free − sym, virtual-coil maps | +0.014 [−0.003, +0.030] | +0.042 [+0.021, +0.066] | +0.260 [+0.142, +0.384] |
| **Interaction** | **+0.106 [+0.054, +0.161]** | **+0.051 [+0.016, +0.093]** | −0.017 [−0.100, +0.062] |
| Virtual-coil − old maps, free map | −0.026 [−0.078, +0.023] | +0.037 [+0.004, +0.068] | +0.113 [+0.000, +0.238] |
| Virtual-coil − old maps, point-symmetric map | +0.080 [+0.052, +0.110] | +0.088 [+0.062, +0.116] | +0.096 [+0.057, +0.140] |
| PD only: free − sym, old maps | +0.224 [+0.149, +0.302] | +0.190 [+0.123, +0.266] | — |
| PD only: free − sym, virtual-coil maps | +0.025 [−0.006, +0.055] | +0.077 [+0.046, +0.108] | — |
| PD only: interaction | +0.199 [+0.137, +0.257] | +0.113 [+0.068, +0.169] | — |
| PDFS only: free − sym, old maps | +0.013 [−0.007, +0.037] | −0.005 [−0.020, +0.013] | — |
| PDFS only: free − sym, virtual-coil maps | +0.002 [−0.003, +0.006] | +0.007 [+0.002, +0.011] | — |
| PDFS only: interaction | +0.012 [−0.011, +0.039] | −0.011 [−0.025, +0.003] | — |

On knee with old maps, forcing a symmetric map costs 0.09–0.12 dB. With virtual-coil maps it costs only 0.01–0.04 dB.
That gives an interaction of +0.05 to +0.11 dB, with CIs above 0 in both seeds. Knee PD carries all of it; PDFS
differences stay within ±0.02 dB. Virtual-coil maps lift the point-symmetric arms by +0.08 to +0.09 dB and leave the
free arms within ±0.04 dB. On T2 the free map keeps a +0.24 to +0.26 dB advantage under both maps.

**Noise floor.** Proposal B (`reports/loss_domain__loupe_loss_partial_fourier/report.md`, FLAIR tier F) saw seed 42 against
43 move the right share by 0.005–0.03 and paired PSNR by 0.02–0.07 dB. Here, seeds 42 and 43 differ by 0.005–0.010 in
layout and by up to 0.055 dB in the interaction.

## Conclusions

- **Verdict under the frozen criteria: partly, in both seeds.** Validity holds. The knee free-map share under old maps
  (0.30–0.31) is above the ≤ 0.20 the "maps cause it" row assumed, and under virtual-coil maps (0.37) it is below the ≥ 0.40
  that row required.
- **On knee, the maps decide whether partial Fourier is worth anything.** When the image is 99.5% real, forcing symmetry costs
  0.09–0.12 dB (0.19–0.22 dB on PD). When the image keeps its phase (19% imaginary), the cost drops to 0.01–0.04 dB.
- **The layout follows only part of the way.** The free map moves from 0.30–0.31 to 0.37 right of DC and stays one-sided.
  The two halves are now worth nearly the same (within 0.01–0.04 dB), so the measured gradient gives LOUPE little reason to
  undo the layout. Whether the remaining asymmetry is a one-sided state that is never left, or a small real preference, is
  *Hypothesis, untested*.
- **Virtual-coil maps cost nothing on knee and help symmetric maps.** Point-symmetric runs gain +0.08 to +0.09 dB, and free
  runs tie (−0.03 to +0.04 dB). On T2 they add about +0.1 dB with either map (one seed).
- **On T2 the one-sided layout keeps its value under either map** (+0.24 to +0.26 dB, interaction −0.02 dB [−0.10, +0.06], one
  seed). This is consistent with T2's raw k-space being mildly one-sided (energy share 0.48 right of DC, measured in
  `loss_domain__sense_phase_reference_r8`). That this asymmetry is the cause is *Hypothesis, untested*.
- **PDFS is unaffected.** Why PD and not PDFS (PDFS is fat-suppressed, lower SNR, 28 dB against 35 dB) is *Hypothesis, untested*.

## Caveats

- Tier S (80 train volumes per contrast), 4× less data than proposal B's tier F, and 100 epochs. The maps may not have settled.
- Two seeds on knee and one on T2. The T2 rows are descriptive, as the proposal said.
- The frozen layout thresholds (≤ 0.20 and ≥ 0.40) were set before any knee LOUPE map had been measured. The knee map under old
  maps turned out less one-sided than the thresholds assumed, which is why neither decisive row could be met.
- The PD/PDFS split was not in the proposal; it is post hoc and descriptive.
- Every arm uses the coil-image loss. Absolute PSNR against the RSS target carries the RSS noise-floor bias described in
  `loss_domain__sense_phase_reference_r8`, about equally in every arm. Only within-experiment differences are read here.
- The banded shares use a box sized for FLAIR (rows ±127, columns ±98). The whole-map share is the frozen readout.
- The proposal's compute plan said GPUs 0–1. The owner then authorised GPUs 2 and 3, and the runs ran on all four.
- Checkpoints are untracked; the manifest records each run's overrides and config hash.

## Figures

- `figures/loupe_maps.png`: learned maps p(k) for all 12 runs, scale 0–1, with each one's right-of-DC share.
- `figures/column_profiles.png`: Σ p over readout per phase-encode column (10 × 10 centre excluded), knee seed 42, knee seed 43
  and T2.
- `figures/curves.png`: trainer validation PSNR per epoch for each 2 × 2.
- `figures/recons_knee_PD.png`, `figures/recons_knee_PDFS.png`, `figures/recons_T2.png`: target, the four seed-42
  reconstructions with PSNR, |error| (0–20% of the target peak) and the drawn mask, on each condition's median slice.

## Next steps

- If symmetric masks are wanted (for robustness to phase errors the training data lacks), use `loupe_point_symmetric` with
  virtual-coil maps. That costs 0.01–0.04 dB on knee here.
- To tell a stuck layout from a real preference: start a virtual-coil free LOUPE map from a symmetric or uniform map
  (`init_mask_checkpoint` from a `Kcvc_sym` run). If it stays symmetric, the one-sided layout was path dependence.
- T2 seed 43, to check whether the +0.25 dB free-map advantage under virtual-coil maps holds.
- Whether a learned sampler (SeqMRI, conv) behaves like LOUPE under virtual-coil maps on knee: the FLAIR SeqMRI runs kept
  partial Fourier, but FLAIR's raw k-space is itself one-sided.

## Reproduce

`bash reports/loss_domain__loupe_sense_phase_knee_r8/run.sh` from the repo root with `.venv/bin` on PATH. That rebuilds
`summary.json`, `curves.json` and `figures/` from `scores/`, `logs/` and `analysis/`. `WITH_CHECKPOINTS=1` also recomputes
the layout, the realness check, the maps and the reconstructions. It needs the checkpoints in
`/export/scratch/bkadota/loss_domain__loupe_sense_phase_knee_r8/runs` (or `RUNS_DIR`), one GPU, and the raw data under
`/export/scratch/bkadota/fastmri_raw`. Check with
`python scripts/report_manifest.py check reports/loss_domain__loupe_sense_phase_knee_r8`.
