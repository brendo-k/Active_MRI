# Does a learned echo ordering with a mask gradient beat a fixed ordering on echo-train FLAIR? (brain, R=8, 2026-12-08)

| | |
|---|---|
| Code | results produced at `baf203b` (echo_train_sim__loupe_learned_ordering_r8: plain tick labels on the loss and W_A axes, shorter centre-echo label); branch `exp/echo_train_sim__loupe_learned_ordering_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 12 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 71 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-30): park, closed together with the other experiments still waiting for a verdict.
Branch: `exp/echo_train_sim__loupe_learned_ordering_r8` @ `34cfcfc`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-echo_train_sim__loupe_learned_ordering_r8 exp/echo_train_sim__loupe_learned_ordering_r8`

Why: inconclusive by the frozen rule. The learned ordering G beats the fixed linear ordering by +0.093 dB (bar +0.10), above 0 in every seed. With each volume's
centre echo set from its header TE, the linear ordering already reads ky = 0 within 0-2 echoes of the matched echo, so little was left for G to fix.
`echo_train.ordering=learned`, `echo_train.mask_gradient` and the scripts this report cites stay on the branch, so `scripts/report_manifest.py check` conforms
in a checkout of the branch, not on `main`.

- **Branch**: `exp/echo_train_sim__loupe_learned_ordering_r8`. Proposal ec79da2, amendment 1 066e4e0 (before any run).
  Trained at run state 1 (86eb03b); scored and cross-decoded at 79c59f9 (the scorer is unchanged since 86eb03b);
  analysis and figures from the scripts at baf203b.
- **Proposal vs outcome** (frozen criteria, `proposal.md` with amendment 1; readout = paired PSNR difference on each
  arm's own echo-train acquisition, mean over the 589 val slices, dB):

  | Criterion | Threshold | Outcome | Met |
  |---|---|---|---|
  | Pass: mean G − E_lin over 3 seeds | ≥ 0.10 dB | **+0.093 dB** (sd 0.064) | **not met** |
  | Pass: G − E_lin > 0 in every seed | 3 / 3 | +0.161, +0.033, +0.083 dB | met |
  | Pass: G's ky = 0 echo − matched echo, median over slices | within ±16 echoes, every seed | +2, +2, +1 echoes | met |
  | Strong pass: mean G − E_pin, > 0 every seed | ≥ 0.10 dB | +0.204 dB (+0.243, +0.154, +0.216) | met, but needs pass |
  | Fail: mean G − E_lin | ≤ 0 dB | +0.093 dB | not triggered |
  | Bug guard: every SSIM | ≥ 0.80 | lowest 0.865 (U_s44 in E_lin's acquisition) | met |

  Verdict by the frozen rule: **inconclusive** ("anything else": not pass, not fail).
- **Recommendation**: park, as a recommendation only. G is ahead of the fixed linear ordering in every seed, but by
  less than the frozen 0.10 dB, and amendment 1 removed the handicap G was built to fix: with each volume's centre
  echo set from its header TE, the fixed linear ordering already reads ky = 0 within 0-2 echoes of the matched echo,
  so the centre-echo condition no longer separates G from E_lin. The learned-ordering code (`echo_train.ordering=learned`,
  `echo_train.mask_gradient`) and the per-volume header-TE centre echo work and are tested; a later echo-train
  experiment could take them from this branch.

## Question

A 3D FSE (SPACE-like) scan reads each k-space sample at one echo of a 128-echo variable-flip-angle train (echo spacing
5 ms), and option B weights each tissue (WM / GM / CSF / extracerebral) by its own echo signal. The parent experiment
(`reports/echo_train_sim__loupe_echo_aware_r8/report.md`) found that echo-aware training gains +2.50 dB, all of it in
the VarNet, because the fixed ordering passes no gradient to the mask. Here the sampler also learns which echo reads
which sample (a per-location ordering key) and the mask gets a gradient through the echo weights. Does that beat a
fixed ordering, and does the learned ordering read the k-space centre at the echo whose contrast matches the target?

Conventions: PSNR / SSIM / NMSE inside the trainer's apodized metric mask; ky = mask columns (phase encode); echo 0 =
first echo; the **matched echo** of a volume = the echo whose WM-GM equivalent TE (Busse 2006) is closest to the
volume's header TE (echo 88 for the 64 volumes at TE 81 ms; range 84-120 over the 120 run volumes).

## Runs compared

Recipe (all arms): one-step LOUPE + VarNet (6 cascades x 18 channels), R=8 over the acquired extent, local tier S FLAIR,
100 epochs, lr step at 90, batch 16, Muon + LayerNorm defaults, echo train on (option B, noise scale 1, `dc: divide`,
centre echo per volume from the header TE). Seeds 42, 43, 44.

| Label | Plain words | Ordering | Mask gets an echo gradient | Checkpoints | Trainer val PSNR (dB) / SSIM, dev half, epoch 100 |
|---|---|---|---|---|---|
| E_lin | echo-aware, fixed linear ordering (control) | `linear_ky`: new samples ranked by column, then row | no | `checkpoints/etlo_E_lin_s4{2,3,4}` | 33.72 / 33.83 / 33.83; 0.959-0.960 |
| E_pin | echo-aware, centre-out ordering pinned at the matched echo (control) | `centre_out`: ranked by k-space radius from the matched echo | no | `checkpoints/etlo_E_pin_s4{2,3,4}` | 33.59 / 33.68 / 33.65; 0.957-0.958 |
| G | echo-aware, learned ordering + mask gradient route (experiment) | learned key per location, started at `linear_ky`'s key; hard rank forward, soft rank backward | yes | `checkpoints/etlo_G_s4{2,3,4}` | 33.80 / 33.76 / 33.83; 0.959 |
| U | echo-unaware: the parent experiment's run trained without the echo train (reference only) | — | — | `checkpoints/etla_U_s4{2,3,4}` | (parent report) |

Every ordering gives each echo an equal share of the samples, so each is a valid scan. The 10x10 calibration block is
read at the matched echo in every arm.

## Methods

1. **Scores** (`scripts/eval/eval_multistep_adaptivity.py score`, run by `scripts/launch/local/echo_train_sim__loupe_learned_ordering_r8.sh score`): every val slice (39 volumes / 589 slices),
   2 seeded mask draws per slice, seeded noise; each arm in its own acquisition (its mask and ordering), and U in each
   arm's acquisition (`--echo-world`, which copies the arm's echo config and learned key).
2. **Criteria and secondary readouts** (`scripts/eval/echo_train_sim__loupe_learned_ordering_r8_summary.py`): paired per-slice
   PSNR differences averaged over slices, then mean and sample sd over seeds.
3. **Centre-echo readout** (`scripts/eval/echo_train_sim__loupe_learned_ordering_r8_centre_echo.py`): on every val slice, the
   median echo of the ky = 0 samples outside the calibration block (first draw seed, 1234) minus that slice's matched
   echo; the median over slices per run.
4. **Cross-decode** (`scripts/eval/eval_multistep_adaptivity.py cross --no-swap`, via the launcher's `cross`): in G_s's acquisition (G's learned key), G's,
   E_lin's and E_pin's masks are each decoded by G's VarNet. The diagonal (G's mask) is checked against G's own score.
5. **Figures**: training curves (`scripts/plots/echo_train_sim__loupe_learned_ordering_r8_curves.py`), reconstructions at the 25th / 50th / 75th percentile of G's
   per-slice PSNR with error maps and echo-coloured masks (`scripts/plots/echo_train_sim__loupe_learned_ordering_r8_recons.py`, all seeds), the ordering of each arm on
   one TE-81 slice (`scripts/plots/echo_train_sim__loupe_learned_ordering_r8_ordering.py`), and the mean LOUPE probability and learned-key change (the summary script).

## Results

**Primary** (PSNR dB on each arm's own echo-train acquisition, mean over 589 slices):

| Seed | G | E_lin | E_pin | G − E_lin | G − E_pin | E_pin − E_lin |
|---|---|---|---|---|---|---|
| 42 | 32.437 | 32.276 | 32.194 | +0.161 | +0.243 | −0.082 |
| 43 | 32.430 | 32.397 | 32.276 | +0.033 | +0.154 | −0.121 |
| 44 | 32.475 | 32.391 | 32.258 | +0.083 | +0.216 | −0.133 |
| mean (sd) | 32.447 | 32.355 | 32.243 | **+0.093 (0.064)** | **+0.204 (0.046)** | −0.112 (0.026) |

G leads E_lin in every seed by 0.03-0.16 dB, below the frozen 0.10 dB on average. The seed spread of the difference
(sd 0.064 dB) matches the ~0.05-0.06 dB noise floor. Pinning the centre echo (E_pin) costs 0.11 dB against linear
ordering, the opposite of the proposal's prediction (+0.1 to +0.5 dB after amendment 1). SSIM: G 0.875-0.876,
E_lin 0.873-0.876, E_pin 0.870-0.872.

**Where each ordering reads ky = 0** (echoes, median over slices; within ±16 = share of slices):

| Run | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| G | +2 (99.3% within ±16) | +2 (98.8%) | +1 (97.1%) |
| E_lin | +1 (100%) | 0 (99.7%) | +2 (100%) |
| E_pin | −1 (100%) | −1 (100%) | −1 (100%) |

All three orderings read the k-space centre at the matched echo. E_lin does so without any learning: the learned
masks put ~70% of their samples left of DC, so linear ranking lands ky = 0 near 0.7 x 128 ≈ echo 89, close to echo 88.

**Echo-aware gain over U** (secondary; PSNR dB, arm minus U, both in the arm's acquisition):

| Arm | Seed 42 | Seed 43 | Seed 44 | Mean | U's PSNR in that acquisition (seeds) |
|---|---|---|---|---|---|
| G | +0.291 | +0.179 | +0.268 | +0.246 | 32.15 / 32.25 / 32.21 |
| E_lin | +0.908 | +1.125 | +1.222 | +1.085 | 31.37 / 31.27 / 31.17 |
| E_pin | −0.159 | −0.059 | −0.114 | −0.111 | 32.35 / 32.34 / 32.37 |

U (trained without the echo train, with its own mask) scores 31.2-31.4 dB in E_lin's acquisition, 32.2 dB in G's and
32.3-32.4 dB in E_pin's, where it beats E_pin's own VarNet. U brings its own mask, so this mixes mask and VarNet effects.

**Cross-decode in G's acquisition** (secondary; PSNR dB, each mask decoded by G's VarNet with G's learned key):

| Seed | G's mask | E_lin's mask | E_pin's mask | G mask − E_lin mask | G mask − E_pin mask | Diagonal check |
|---|---|---|---|---|---|---|
| 42 | 32.437 | 32.142 | 32.248 | +0.294 | +0.189 | 0.000 dB |
| 43 | 32.430 | 31.940 | 32.317 | +0.490 | +0.113 | 0.000 dB |
| 44 | 32.475 | 32.091 | 32.306 | +0.384 | +0.168 | 0.000 dB |
| mean (sd) | | | | +0.389 (0.098) | +0.157 (0.039) | |

G's mask beats the others under G's VarNet and key. This is not a clean mask effect (see Caveats): G's VarNet and key
are co-adapted to G's mask, and the foreign masks are re-ordered by G's key. Read it as an upper bound on what G's
acquisition is worth to G's own decoder. The parent's comparable number (E's mask vs U's mask under E's VarNet, fixed
ordering) was +0.004 dB.

**Learned key** (G, change from the linear start, key in [0, 1]): mean |change| 0.064-0.075, max 0.51-0.60, 79.9% of
locations changed (the rest lie outside the acquired extent, where no sample is ever drawn). The change is consistent
over seeds (`figures/masks_and_key.png`): locations at high |kz| are read earlier, and the low-ky region left of DC
later; on the slice in `figures/ordering_s42.png` this gives a ring around DC read at echoes ~40-60, ky = 0 at echo
~90, and the region right of DC at echoes ~110-127.

## Conclusions

- **Inconclusive on the frozen rule**: G − E_lin = +0.093 dB (+0.03 to +0.16 by seed), positive in every seed but
  below 0.10 dB, about one noise-floor sd.
- **The centre-echo condition does not discriminate**: after amendment 1, the fixed linear ordering already reads
  ky = 0 within 0-2 echoes of the matched echo (median over slices), so G had no TE misplacement to correct. The
  proposal's premise (E_lin's centre at ~echo 105) held only for the old fixed centre echo 64.
- **Pinning the centre echo hurts here**: E_pin trails E_lin by 0.11 dB in all seeds, and G beats E_pin by 0.20 dB in
  all seeds. Ordering matters beyond where ky = 0 lands. Hypothesis, untested: centre_out reads the high-|kz| edge of
  the dense centre at the train's extreme echoes, where CSF's relative weight moves most.
- **The learned ordering moved consistently** over seeds (same key-change pattern), and G's acquisition is worth
  +0.39 dB over E_lin's mask to G's own decoder (an upper bound, confounded by co-adaptation).
- **An echo-unaware decoder copes far better with G's acquisition than with E_lin's**: U scores ~0.9 dB higher in G's
  acquisition (32.2 vs 31.3 dB), and the aware gain shrinks from +1.09 dB (E_lin) to +0.25 dB (G). Hypothesis,
  untested: the learned key reduces the echo-weight variation the VarNet must undo.

## Caveats

- G bundles two changes, the learned ordering and the mask-gradient route; the +0.09 dB cannot be split between them.
- Two readouts with different absolute PSNR: the trainer's validation (dev half, 291 slices, ~33.8 dB, in the curves)
  and the scorer (all 589 slices, 2 draws, ~32.4 dB, in the tables). On trainer val G − E_lin is +0.08, −0.07, 0.00 dB
  by seed; the criteria use the scorer.
- The cross-decode is one-directional (G's VarNet only) and the foreign masks are re-ordered by G's learned key, so
  "G mask − E_lin mask" mixes the mask, the key's fit to that mask, and decoder co-adaptation.
- The U comparison uses U's own mask (the parent's echo-off run), so "aware gain" mixes mask and VarNet.
- The grey bands (p ≈ 0.5) in the LOUPE probability maps at |ky| > 128 lie outside the FLAIR acquired extent: no
  sample is drawn there, so p stays at its start; they are not learned.
- Simulation only: option B tissue maps, no TR / inversion modelled (each tissue normalised at its centre echo),
  WM representative curve for the `dc: divide` step.
- The matched echo comes from header TEs of the 320 local brain volumes; the equivalent-TE matching (WM-GM ratio) is a
  modelling choice made in amendment 1 before any run.
- Checkpoints are untracked (`checkpoints/` links to `/export/scratch/bkadota/...`).

## Figures

- `figures/ordering_s42.png`: per arm (seed 42, one TE-81 slice, matched echo 88): mask, echo per sample, W_A per
  sample, samples and mean echo per ky column; bottom: each tissue's EPG echo amplitude (0-1) with the matched echo.
- `figures/recons_s42.png`, `recons_s43.png`, `recons_s44.png`: target, E_lin / E_pin / G reconstructions with PSNR,
  error maps on one scale per slice, and each arm's mask coloured by echo; slices at G's 25th / 50th / 75th PSNR
  percentile, anterior at the top.
- `figures/curves.png`: train loss and trainer val PSNR / SSIM over 100 epochs, 3 seeds per arm.
- `figures/masks_and_key.png`: mean LOUPE probability per arm, column profiles, G's learned-key change per seed, and
  where each run reads ky = 0.

## Next steps

1. Park this branch; carry the learned-ordering and header-TE code into later echo-train work if needed.
2. Split G: a learned ordering without the mask route (and the route with a fixed ordering) would say which part
   carries the +0.09 dB.
3. Test the E_pin deficit: centre_out with a ky-only radius (no kz term) vs linear, to see whether the extreme-echo
   reads at high |kz| explain it.
4. Post-hoc extension, not planned by the proposal: more seeds would narrow the +0.09 dB estimate, but would not
   change this verdict.

## Reproduce

`bash reports/echo_train_sim__loupe_learned_ordering_r8/run.sh` from the repo root. Needs the nine runs in
`/export/scratch/bkadota/echo_train_sim__loupe_learned_ordering_r8/runs`, the parent's U runs, and one GPU (~3 h
scoring + cross-decode, ~1 h CPU centre-echo readout). Check with
`.venv/bin/python scripts/report_manifest.py check reports/echo_train_sim__loupe_learned_ordering_r8`.
