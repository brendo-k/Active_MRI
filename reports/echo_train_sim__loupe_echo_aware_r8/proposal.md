# Proposal: echo-train-aware vs echo-train-unaware LOUPE (brain FLAIR, R=8)

Status: frozen (approved by the user 2026-12-06: option B + noise 1, branch off `feat/echo-train-sim`, joint runs only).

- **Topic / branch**: `echo_train_sim__loupe_echo_aware_r8`, branch `exp/echo_train_sim__loupe_echo_aware_r8` (from
  `feat/echo-train-sim` @ 24aca57, which holds the simulator; see `docs/experiments/echo_train_sim/design.md`), report
  folder `reports/echo_train_sim__loupe_echo_aware_r8/`.

## Question

A 3D FSE (SPACE) scan reads each k-space sample at one echo of a long variable-flip-angle train, so the echo it lands
on weights its signal, and tissues with different T2 are weighted differently. Does a LOUPE + VarNet trained with the
echo train simulated ("aware") reconstruct echo-train data better than the usual LOUPE + VarNet trained without it
("unaware"), and does the learned mask move? This is the first experiment on the echo-train simulator: it measures
whether the physics changes what the system learns, before the multi-step SPACE question (roadmap step 3, blocked on
echo-train modelling; memory `no_multistep_space`).

## Scored world (both arms)

The echo-train acquisition of `configs/config.yaml` on the branch, with:
- `echo_train.enabled=true`, `ordering: linear_ky`, designed train (128 echoes for FLAIR, ESP 5 ms), `dc: divide`
  (the reconstructor gets y / W_A, W_A = the representative tissue's echo weights);
- **option B**: `tissue_model: segmented`, `brain_segmentation: fsl` (SynthStrip + FAST maps; WM, GM and CSF each read
  with their own echoes, the rest at W_A). This loses information even without noise (full-grid gate 38.1-41.9 dB on
  FLAIR, CSF carries the cost);
- `noise_scale: 1.0` (thermal noise lifted to the source's own level; the dim echoes gain noise after y / W_A);
- validation noise seeded per slice (`slice_noise_seed`), so both arms are scored on identical noisy data.

## Arms (one difference: whether training simulates the echo train)

Shared recipe (the fscr1 one-step LOUPE arm `L_1_s42_fscr1_tF`, on the local tier S because the FSL maps cover only the
local FLAIR volumes):

```
train.py --model loupe --recon varnet --dataset fastmri_local_v1_flair --acceleration 8 --batch-size 16 \
  'misc.resolution=[320,320]' sampler.budget_over=acquired --seed <s> training.num_step=1 training.num_epochs=100 \
  training.lr_step_size=90 recon.num_cascades=6 recon.chans=18 recon.checkpoint_cascades=true sampler.preselect_num=10 \
  sampler.anatomy_conditioning=false datasets.val_half=dev echo_train.tissue_model=segmented
```

- **Control U_s<s> (unaware)**: `echo_train.enabled=false`.
- **Experiment E_s<s> (aware)**: `echo_train.enabled=true` (the scored world above, also during training).
- Same data in both arms: the two FLAIR volumes whose tissue maps fail QC (file_brain_AXFLAIR_201_6002867, train;
  file_brain_AXFLAIR_201_6002968, val) are dropped from both, because the exclusion now follows `tissue_model`, not
  `enabled` (`echo_train_excluded_files`). Train: 79 FLAIR volumes; val: 39.
- Seeds 42, 43, 44 for both arms (paired by seed).

## Scoring

`scripts/eval/eval_multistep_adaptivity.py score` on every val volume (`--val-half all`, 39 volumes), `last_model.pt`,
PSNR / SSIM / NMSE inside the trainer's apodized metric mask. The aware run is scored as trained; the unaware run is
scored in the aware run's acquisition with `--echo-world <E run>` (same echo settings, same seeded noise, same slices).

## Noise floor

Joint LOUPE + VarNet seed spread is 0.3-0.5 dB (AGENTS.md). Three seed pairs; the per-seed difference E_s - U_s is the
unit.

## Expected outcomes

- **PSNR, echo world**: E above U. The unaware VarNet has never seen the dim echoes' extra noise or option B's
  CSF mismatch, so most of the gain should come from the reconstructor; predicted +0.3 to +1.0 dB. SSIM moves the same
  way. A gain below 0.1 dB would mean the echo train (at noise_scale 1, option B) barely matters to this pipeline.
- **Mask**: the echo assignment passes no gradient (rank is piecewise constant), so the mask feels the train only
  through the sampled values. Predicted small movement: fewer samples on the dim-echo side of ky in E. Learned
  multicoil masks here are one-sided (partial Fourier, memory `partial_fourier_loupe_asymmetry`), so the side LOUPE
  leaves empty, relative to the bright / dim echo edge, is the first thing to look at.

## Success criteria (decided now)

Readout: Δ_s = PSNR(E_s) - PSNR(U_s), both scored in the echo world, mean over val slices, in dB.
- **Pass**: mean Δ over the 3 seeds ≥ 0.10 dB and Δ_s > 0 for all 3 seeds.
- **Fail**: mean Δ ≤ 0 dB.
- **Inconclusive**: anything else.
- Any run with echo-world SSIM < 0.80 is a bug to debug before reporting.

Caveat stated now: this joint comparison does not separate the mask from the reconstructor. A pass says "training in
the echo world matters"; whether the mask contributes is read from the secondary readouts.

Secondary (reported, not criteria):
1. Mask movement: ky centre of mass and the share of samples on each half of ky, E vs U, against the seed spread of U.
2. Cost of the echo train: U scored echo-off (its own world) minus E scored echo-on.
3. Cost of ignoring it: U echo-off minus U echo-on.
4. Mask share, if the cross-decode path accepts it: E's VarNet decoding U's mask vs its own (co-adaptation caveat).

## Compute plan

6 training runs (2 arms x 3 seeds), 100 epochs each, on GPUs 0-1 of this server (several runs per card if memory
allows), then 9 scoring passes (E x3, U in the echo world x3, U echo-off x3). Before the launch: a GPU smoke run of
each arm (one short epoch) on GPU 0, since the compiled / fused GPU path has not run with echo trains, and a smoke
score of an unaware run with `--echo-world`. Wall time measured in the smoke run; crashed runs are rerun in full.
