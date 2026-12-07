# Does training LOUPE + VarNet with the echo train simulated help on echo-train data? (brain FLAIR, R=8, 2026-12-07)

| | |
|---|---|
| Code | results produced at `39733e0` (echo_train_sim__loupe_echo_aware_r8: cross-decode summary script (mask vs VarNet share)); branch `exp/echo_train_sim__loupe_echo_aware_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 6 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 56 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |

- **Branch**: `exp/echo_train_sim__loupe_echo_aware_r8`. Trained at run state 1 (a4c8da7); scored at run state 2
  (8c79d0f, the fix to `reconstruct_from_mask` below); cross-decoded at run state 3 (3c3d094); results and figures from the scripts at 39733e0.
- **Proposal vs outcome** (frozen criteria, `proposal.md`; Δ_s = PSNR(E_s) − PSNR(U_s), both scored on the same
  echo-train data, mean over 589 val slices):

  | Criterion | Threshold | Outcome | Met |
  |---|---|---|---|
  | Pass: mean Δ over 3 seeds | ≥ 0.10 dB | **+2.50 dB** | met |
  | Pass: Δ_s > 0 in every seed | 3 / 3 | +2.32, +2.53, +2.65 dB | met |
  | Fail: mean Δ | ≤ 0 dB | +2.50 dB | not triggered |
  | Bug guard: every echo-world SSIM | ≥ 0.80 | lowest 0.847 (U_s44 on echo data) | met |

  Verdict by the frozen rule: **pass**. The gain is 2.5-8x the predicted +0.3 to +1.0 dB.
- **Recommendation**: merge (squash) as a recommendation only. Echo-train-aware training is worth +2.5 dB on option B
  echo-train data, so later echo-train experiments should train in the echo world. The fix to `reconstruct_from_mask`
  is needed by every echo-train eval. The gain sits on slices with brain tissue maps (post hoc: −0.15 dB on the 130
  no-brain slices, +3.25 dB on the rest), so it is mostly about option B's tissue contrast; an option A run would
  confirm that. A cross-decode puts all of it in the VarNet (+2.49 dB on U's mask; E's mask adds +0.004 dB). Note
  the base: this branch grew from `feat/echo-train-sim` @ 24aca57, which is not on `main`, so a
  squash merge also brings the simulator, the FSL brain maps and the parked knee work (a06aa92) onto `main`. Parking
  instead leaves the `reconstruct_from_mask` fix (8c79d0f) only on this branch, so it would need porting to
  `feat/echo-train-sim`.

## Question

A 3D FSE (SPACE) scan reads each k-space sample at one echo of a long variable-flip-angle train; the echo weights the
sample, and with option B (FSL WM / GM / CSF maps, each tissue read with its own echo signal) tissues are weighted
differently. Does LOUPE + VarNet trained with this echo train simulated ("aware", E) reconstruct echo-train data
better than the usual LOUPE + VarNet trained without it ("unaware", U), and does the learned mask move?
Conventions: PSNR / SSIM / NMSE inside the trainer's apodized metric mask; ky = the mask's columns (phase encode);
with `linear_ky` ordering the echoes are handed out by column rank inside the mask, first echo leftmost.

## Runs compared

Shared recipe: `train.py --model loupe --recon varnet --dataset fastmri_local_v1_flair --acceleration 8
--batch-size 16 'misc.resolution=[320,320]' sampler.budget_over=acquired training.num_step=1 training.num_epochs=100
training.lr_step_size=90 recon.num_cascades=6 recon.chans=18 recon.checkpoint_cascades=true sampler.preselect_num=10
sampler.anatomy_conditioning=false datasets.val_half=dev echo_train.tissue_model=segmented` (Muon + LayerNorm
defaults), local tier S FLAIR: 79 train volumes (1,196 slices), 39 val volumes (589 slices); the two volumes whose
tissue maps fail QC are dropped from both arms. Checkpoints in
`/export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs/<arm>/last_model.pt` (epoch 100).

| Arm | Difference | Seeds | Trainer val, epoch 100 (dev half, 291 slices, own world): PSNR dB / SSIM |
|---|---|---|---|
| U_s42-44, unaware | `echo_train.enabled=false` | 42, 43, 44 | 34.11 / 0.961, 34.05 / 0.961, 34.12 / 0.961 (echo off) |
| E_s42-44, aware | `echo_train.enabled=true` (option B, `noise_scale` 1, `linear_ky`, `dc: divide`, 128-echo FLAIR train, ESP 5 ms) | 42, 43, 44 | 33.13 / 0.958, 33.24 / 0.959, 33.27 / 0.959 (echo on) |

Both arms train healthily (`figures/curves.png`). The trainer's val (dev half only, batch-max PSNR range) sits about
1.3 dB above the scorer's numbers below (all 589 slices, each slice's own target maximum); compare arms within one
scorer only.

## Methods

1. **Scoring** (`scripts/eval/eval_multistep_adaptivity.py score`, via
   `scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh score`): every val slice (`--val-half all`, 589
   slices), two mask draws per slice (draw seeds 1234, 4321, shared by all runs), metrics averaged over draws. Per
   seed three scores: E_s as trained (echo world), U_s in E_s's echo world (`--echo-world E_s`: same echo settings,
   same per-slice seeded noise), and U_s echo off (its own world).
2. **Criteria and secondary readouts** (`scripts/eval/echo_train_sim__loupe_echo_aware_r8_summary.py` →
   `summary.json`, `figures/masks.png`): Δ_s, echo-train cost = PSNR(U_s echo off) − PSNR(E_s), ignoring cost =
   PSNR(U_s echo off) − PSNR(U_s echo world). Mask readouts use p = sigmoid(slope · logits) over the **trained
   locations** only: a location whose logit is bit-identical in U_s and E_s of every seed pair never got a gradient
   (same seeded start); these are the 64 edge columns (20% of the grid) no FLAIR slice acquires, at p ≈ 0.5 in both
   arms. ky centre of mass = p-weighted mean column offset from the centre (negative = left, early echoes).
3. **Training curves** (`scripts/plots/echo_train_sim__loupe_echo_aware_r8_curves.py` → `curves.json`,
   `figures/curves.png`): parsed from each run's `train_sequential.log` (val every epoch).
4. **Reconstructions** (`scripts/plots/echo_train_sim__loupe_echo_aware_r8_recons.py` → `recons_s42.json`,
   `figures/recons_s42.png`): seed 42, the slices at the 25th / 50th / 75th percentile of E_s42's per-slice PSNR,
   decoded exactly as the scorer does (first draw seed); error maps share one scale per slice.
5. **Tissue share (post hoc)** (`scripts/eval/echo_train_sim__loupe_echo_aware_r8_tissue.py` → `tissue.json`,
   `tissue.npz`): per slice, the share of the metric mask each soft FSL map covers, against the per-slice Δ (mean
   over draws and seeds); Spearman ρ = Pearson correlation of the ranks. Chosen after seeing that Δ is bimodal.
6. **Cross-decode** (proposal secondary 4; `eval_multistep_adaptivity.py cross --echo-world E_s` via the launcher's
   `cross`, run state 3c3d094 → `cross/`; `scripts/eval/echo_train_sim__loupe_echo_aware_r8_cross_summary.py` →
   `cross.json`): per seed, E_s's and U_s's masks (same draws as the scores) each decoded by E_s's and U_s's
   sensitivity net + VarNet, all in E_s's echo world. PSNR[mask, VarNet]; VarNet effect = swap the VarNet, keep the
   mask; mask effect = swap the mask, keep the VarNet. Each run decoding its own masks reproduces its score exactly
   (0.000 dB, every slice).
7. **Mask and echo ordering figure** (`scripts/plots/echo_train_sim__loupe_echo_aware_r8_ordering.py` →
   `figures/ordering_s42.png`): seed 42, val index 23 (E_s42's median-PSNR slice), first draw seed; the echo index
   and W_A of every sample as the simulator assigns them.

## Results

**Criteria.** Echo-world scores per seed (589 slices, mean of 2 draws):

| Seed | E echo world: PSNR dB / SSIM | U echo world: PSNR dB / SSIM | Δ PSNR (dB) | slices with Δ > 0 | U echo off: PSNR dB / SSIM |
|---|---|---|---|---|---|
| 42 | 31.68 / 0.870 | 29.36 / 0.850 | +2.32 | 78% | 32.77 / 0.881 |
| 43 | 31.77 / 0.872 | 29.24 / 0.849 | +2.53 | 84% | 32.75 / 0.880 |
| 44 | 31.79 / 0.873 | 29.14 / 0.847 | +2.65 | 85% | 32.79 / 0.881 |
| mean (sd over seeds) | 31.75 / 0.872 | 29.25 / 0.849 | **+2.50 (0.17)** | 82% | 32.77 / 0.880 |

Training in the echo world gains +2.32 to +2.65 dB on echo-train data; the seed spread of Δ (sd 0.17 dB) and of
each arm (E 31.68-31.79, U echo off 32.75-32.79 dB) is an order of magnitude smaller. SSIM moves the same way
(+0.020 to +0.025).

**Costs** (secondary 2 and 3, dB, mean (sd) over seeds):

| Readout | Value |
|---|---|
| Echo-train cost, aware: U echo off − E echo world | 1.02 (0.06) dB |
| Ignoring cost: U echo off − U echo world | 3.52 (0.12) dB |

Option B echo trains at noise 1 cost 1.0 dB even when the model trains for them; ignoring them costs 3.5 dB.

**Where the gain is (post hoc).** Per-slice Δ (mean over draws and seeds) by brain share = the share of the metric
mask the WM + GM + CSF maps cover (the rest is the extracerebral map, read at the representative weights W_A):

| Brain share (WM + GM + CSF) | Slices | Mean Δ (dB) | Slices with Δ > 1 dB |
|---|---|---|---|
| < 0.01 (no brain map: option A weights) | 130 | −0.15 | 0% |
| 0.01-0.20 | 14 | +0.94 | 43% |
| 0.20-0.40 | 68 | +2.15 | 75% |
| 0.40-0.60 | 133 | +2.91 | 79% |
| ≥ 0.60 | 244 | +3.87 | 98% |

The gain grows with the brain in view: Spearman ρ of Δ with the WM, GM and CSF shares is 0.68, 0.71 and 0.49 (extracerebral share: −0.72). The 130 slices without a brain map (the stack's edge slices, in all 39 volumes) read only W_A plus noise, option A's physics, and there E is not better than U in any seed (Δ −0.23, −0.12, −0.09 dB); on the other 459 slices Δ is +3.04, +3.28, +3.43 dB.

**Mask movement** (secondary 1, trained locations; U seed sd is the noise floor):

| Readout | U mean (sd) | E mean (sd) | E_s − U_s per seed |
|---|---|---|---|
| ky centre of mass (columns from centre) | −44.1 (2.3) | −40.4 (0.2) | +4.9, +0.8, +5.2 |
| share of p left of the centre column | 0.843 (0.013) | 0.871 (0.003) | +0.029, +0.037, +0.018 |
| mean p over trained locations | 0.140 (0.005) | 0.144 (0.006) | |
| p correlation, same seed U_s ~ E_s | | | 0.874, 0.888, 0.891 |
| p correlation, across seeds (U ~ U / E ~ E) | 0.605-0.621 | 0.655-0.667 | |

The aware mask moves a little, with the same sign in all three seeds: it takes probability out of the band just right
of the centre (columns 0 to +50, read late in the train) and puts it just left of the centre (early echoes), so more
mass is left of centre but its centre of mass sits closer to the middle (`figures/masks.png`, difference panel and
column profiles). Same-seed U and E masks still correlate 0.87-0.89, more than any two seeds of one arm (0.61-0.67).

**Mask or VarNet? Cross-decode** (secondary 4; PSNR dB on echo-train data, mean (sd) over 3 seeds, 589 slices):

| Mask \ VarNet | E's VarNet (trained with echo trains) | U's VarNet (trained without) |
|---|---|---|
| E's mask | 31.75 (0.06) | 28.84 (0.07) |
| U's mask | 31.74 (0.03) | 29.25 (0.11) |

| Effect (dB) | Mean (sd) | Per seed 42 / 43 / 44 |
|---|---|---|
| Total Δ = [E, E] − [U, U] | +2.50 (0.17) | +2.32 / +2.53 / +2.65 |
| VarNet, on U's mask: [U, E] − [U, U] | **+2.49 (0.14)** | +2.35 / +2.50 / +2.63 |
| VarNet, on E's mask: [E, E] − [E, U] | +2.91 (0.03) | +2.92 / +2.87 / +2.93 |
| Mask, with E's VarNet: [E, E] − [U, E] | **+0.004 (0.027)** | −0.03 / +0.02 / +0.02 |
| Mask, with U's VarNet: [E, U] − [U, U] | −0.41 (0.17) | −0.60 / −0.34 / −0.28 |
| Interaction (co-adaptation) | +0.41 (0.15) | +0.58 / +0.36 / +0.29 |

The whole gain is the reconstructor: E's VarNet adds +2.49 dB even on U's mask, while E's mask adds nothing for E's
VarNet (+0.004 dB, within ±0.03 dB over seeds). E's mask only looks worse under U's VarNet (−0.41 dB), which is U's
VarNet being co-adapted to its own mask, not a property of the echo world.

## Conclusions

- **Pass**: training LOUPE + VarNet with the echo train simulated gains +2.50 dB (range +2.32 to +2.65, 3 / 3 seeds)
  over the unaware model on option B, noise-1 echo-train FLAIR data at R=8; the frozen bar was 0.10 dB.
- The unaware model loses 3.5 dB when its data come from the echo train; the aware model recovers 2.5 dB of that and
  still pays 1.0 dB against echo-off data.
- The gain follows the tissue maps (post hoc, table above): the edge slices with no brain map, which see only the
  representative weights plus noise (option A physics), gain nothing; slices with most of the head in WM / GM / CSF
  gain about 4 dB. The recon error of U on echo data traces tissue boundaries (`figures/recons_s42.png`, middle and
  bottom rows). This points to the VarNet learning option B's per-tissue contrast change (each tissue read at its own
  echoes) rather than the dim echoes' extra noise. Not proven: the no-brain slices are edge slices with different
  content, so they are not a clean option A control; a run with option A would be.
- The gain is the reconstructor, not the mask (cross-decode): E's VarNet on U's mask keeps +2.49 of the +2.50 dB;
  E's mask with E's VarNet is worth +0.004 dB. The mask moves consistently but slightly (left share +0.02 to +0.04,
  all seeds) and that movement buys nothing measurable. Echo-train awareness in the sampler alone would not help here;
  the echo assignment passes no gradient to the mask, so this is expected under `linear_ky`.

## Caveats

- **First scoring was invalid and was redone.** At run state 1 `reconstruct_from_mask` found the acquired region in
  the echo-observed k-space. Option B's tissue term F[p_t x] fills the whole grid, so on slices with tissue maps the
  output was not projected onto FLAIR's acquired extent: echo-world scores were 24-28 dB with SSIM 0.61-0.76 (below
  the 0.80 bug guard) while the trainer's val was 33 dB. Run state 2 takes the region from the source k-space, as
  `forward` does; on 48 dev slices of E_s42 the scorer then equals `forward` bit for bit (31.90 dB both). Training is
  unaffected (the trainer's `forward` was right). The invalid scores are kept outside the repo
  (`.../scores_extent_bug/`) and are not used. The same flaw remains in `_sample_steps`'s `_step_header` for
  context-reading samplers (seq_adapt); LOUPE does not use it.
- One world: option B maps, `noise_scale` 1, `linear_ky`, `dc: divide`, FLAIR only, tier S (79 train volumes). The
  size of the gain depends on how strong option B's tissue mismatch is (its full-grid gate is 38.1-41.9 dB on FLAIR).
- U never saw echo-train data, so "U echo world" is out of distribution by design; that is the question, not a flaw,
  but it means Δ measures adaptation to a shifted input, which a fine-tuned U might also close. Untested.
- Mask readouts were restricted to trained locations after looking at the maps (the untrained edge columns are
  identical in both arms, so the restriction cannot favour either). The tissue-share readout is post hoc.
- `linear_ky` assigns echoes by sample rank, so the learned one-sided masks move the k-space centre to echo ~101-108
  of 128 (`figures/ordering_s42.png`): the effective TE, and with it the CSF contrast the reconstructor must undo, is
  set by the mask rather than prescribed as on a scanner. A centre-at-centre-echo ordering may change the size of the
  gain.
- Each score uses 2 mask draws per slice; per-seed Δ differences between draws were not examined.
- Checkpoints are untracked; `run_info.json` records commit a4c8da7 for every run.

## Figures

- `figures/curves.png`: train loss and trainer val PSNR / SSIM per epoch, 3 seeds per arm, each arm in its own world.
- `figures/recons_s42.png`: seed 42, three slices (E PSNR percentiles 25 / 50 / 75): target, E echo on, U echo on,
  U echo off, their error maps on one scale per slice, and the drawn E and U masks.
- `figures/masks.png`: learned p for every run, arm means, E − U mean difference, and column profiles.
- `figures/ordering_s42.png`: seed 42, median slice: E's and U's drawn masks, the echo each sample is read at under the
  fixed `linear_ky` rule (not learned; same rule in both arms), W_A per sample, samples and mean echo per ky column,
  and the FLAIR echo signals per tissue. The one-sided masks put the k-space centre at echo ~101-108 of 128, not the
  centre echo 64 (effective TE ~520 ms instead of 320 ms).

## Next steps

1. Option A control (representative tissue only, noise 1, same 6-run design): the no-brain slices predict about 0 dB,
   which would put the whole gain on the tissue mismatch.
2. Done (cross-decode): the mask carries none of the gain. To make the mask matter, give it a route to the echo
   train: an ordering the sampler controls (or a differentiable echo assignment), or a k-space-centre-at-centre-echo
   rule so the learned one-sidedness stops moving the effective TE.
3. Fix `_step_header` the same way before any echo-train run with a context-reading sampler, then the multi-step
   SPACE question (roadmap step 3).

## Reproduce

`bash reports/echo_train_sim__loupe_echo_aware_r8/run.sh` with the six checkpoints in
`/export/scratch/bkadota/echo_train_sim__loupe_echo_aware_r8/runs` (train them with
`scripts/launch/local/echo_train_sim__loupe_echo_aware_r8.sh train <GPU> <ARM>...`, about 2.9 h each on an A6000) and
one GPU. Check with `.venv/bin/python scripts/report_manifest.py check reports/echo_train_sim__loupe_echo_aware_r8`.
