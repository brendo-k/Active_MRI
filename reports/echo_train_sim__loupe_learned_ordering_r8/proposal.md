# Proposal: learned echo ordering and a mask gradient route (brain FLAIR, R=8)

Status: frozen (approved by the user 2026-12-07, as written; E_lin retrained, not reused). **Amended 2026-12-07 before
any run, with the user's approval: see Amendment 1 at the end; it replaces the centre echo 64 below.**

- **Topic / branch**: `echo_train_sim__loupe_learned_ordering_r8`, branch `exp/echo_train_sim__loupe_learned_ordering_r8`
  from `main` @ ed98117, report folder `reports/echo_train_sim__loupe_learned_ordering_r8/`.
- **Follows**: `reports/echo_train_sim__loupe_echo_aware_r8/report.md`: echo-aware training gains +2.50 dB on
  echo-train FLAIR, all of it in the VarNet (the mask adds +0.004 dB), because the fixed `linear_ky` ordering passes no
  gradient to the mask; that ordering ranks samples by column, so the learned one-sided masks put the k-space centre
  at echo ~101-108 of 128 (effective TE ~520 ms instead of the centre echo's 320 ms).

## Question

When the sampler can choose which echo reads which sample, and the mask gets a gradient through the echo weights, does
LOUPE + VarNet do better on echo-train data than with a fixed ordering? And does the learned ordering put the k-space
centre at the echo whose contrast matches the target (echo 64)?

The desired contrast is the training target: the simulator normalises every tissue's echo signal to 1 at the centre
echo (64), so the fastMRI target image is the contrast of every tissue read at echo 64 (FLAIR at TE_eff 320 ms, echo
spacing 5 ms).

## Physics (unchanged from the parent experiment)

Option B FSL tissue maps (`tissue_model: segmented`), `noise_scale` 1, `dc: divide`, 128-echo FLAIR train, ESP 5 ms,
validation noise seeded per slice. Every ordering keeps each echo reading an equal share of the samples (one sample per
echo per train), so any ordering is a valid scan. The 10x10 calibration block stays at the centre echo.

## Arms (all echo-aware; seeds 42, 43, 44; recipe of the parent experiment)

```
train.py --model loupe --recon varnet --dataset fastmri_local_v1_flair --acceleration 8 --batch-size 16 \
  'misc.resolution=[320,320]' sampler.budget_over=acquired --seed <s> training.num_step=1 training.num_epochs=100 \
  training.lr_step_size=90 recon.num_cascades=6 recon.chans=18 recon.checkpoint_cascades=true sampler.preselect_num=10 \
  sampler.anatomy_conditioning=false datasets.val_half=dev echo_train.tissue_model=segmented echo_train.enabled=true
```

| Arm | Ordering | Mask gets an echo gradient |
|---|---|---|
| E_lin (control) | fixed `linear_ky` (centre lands where the mask's rank puts it, ~echo 105) | no |
| E_pin (control) | fixed `centre_out`, centre echo 64 (samples ranked by k-space radius: 64, 65, 63, 66, ... outward) | no |
| G (experiment) | learned: a per-location ordering key, initialised to `linear_ky`'s key; each sample's echo = rank of its key among the sampled locations | yes |

G's build: the forward keeps the exact hard rank (exact physics, equal occupancy); the backward uses a soft rank and
each tissue's echo signal interpolated at the fractional echo, so the loss reaches the ordering key and LOUPE's
probabilities (straight-through, as LOUPE's mask). Unit tests: forward echoes equal the hard rank, equal occupancy,
gradients reach the key and the mask.

## Scoring

`scripts/eval/eval_multistep_adaptivity.py score`, every val slice (`--val-half all`, 39 volumes / 589 slices), 2 draws
per slice, PSNR / SSIM / NMSE inside the trainer's apodized metric mask. Each arm is scored in its own acquisition (its
mask and ordering), with the same seeded noise and draws. The parent experiment's U runs (trained echo-off, so
independent of the ordering) are scored in each arm's world for the echo-aware gain. Cross-decodes swap acquisitions
between the aware VarNets.

## Noise floor

The parent experiment's E arm: seed sd 0.06 dB PSNR; joint LOUPE + VarNet seed spread ~0.05 dB
(`reports/loupe_training__seed_spread_r8/`). The unit is the paired per-seed difference.

## Expected outcomes

- E_pin - E_lin: +0.3 to +1.0 dB. At echo 64 every tissue's relative signal is 1, so option B's information loss
  vanishes at the k-space centre; E_lin sits 1.0 dB below echo-off.
- G's learned centre echo moves from ~105 toward 64. If it stays near 105, the route is too weak: inconclusive on the
  idea, not negative.
- G - E_pin: 0 to +0.2 dB.
- G's acquisition effect (cross-decode) above the parent's +0.004 dB: predicted +0.05 to +0.2 dB.

## Success criteria (decided now)

Readouts: PSNR difference of paired seeds on each arm's own echo-train acquisition, mean over the 589 val slices, dB;
learned centre echo = the echo G's ordering assigns to the samples in the centre column (ky = 0) outside the
calibration block, median over val slices.
- **Pass**: mean G - E_lin >= 0.10 dB and > 0 in every seed, **and** G's learned centre echo within 64 +/- 16 in every
  seed.
- **Strong pass**: additionally mean G - E_pin >= 0.10 dB and > 0 in every seed.
- **Fail**: mean G - E_lin <= 0 dB.
- **Inconclusive**: anything else.
- Any run with SSIM < 0.80 is a bug to debug before reporting.

Secondary (reported, not criteria): E_pin - E_lin (the value of pinning TE); echo-aware gain over U in each world;
G's acquisition effect by cross-decode; the learned ordering (centre echo, echo by column, key map).

## Compute plan

Build and unit tests; a GPU smoke run of each arm (one short epoch; check the key moves). 9 training runs x ~2.9 h on
GPUs 0-1 (one run per GPU at a time), ~14 h; G may be slower (soft rank). Scoring and cross-decodes ~2 h. Crashed runs
are rerun in full.

## Amendment 1 (2026-12-07, before any training run; approved by the user)

**Why.** The frozen text takes echo 64 (TE 325 ms) as the echo whose contrast is the target's. It is not: from the
designed train's EPG signals, echo 64's equivalent TE (the TE of a conventional all-180 deg TSE with the same WM-GM
signal ratio, Busse 2006) is 63 ms, while the 120 FLAIR volumes of these runs are 2D TSE scans at header TE 78-126 ms
(64 volumes at 81 ms; TR 9000 ms, TI 2500 ms). The echo matching TE 81 ms is echo 88 (TE 445 ms, TE_eq 81.4 ms). The
simulator normalises every tissue to weight 1 at its centre echo, so with echo 64 it labelled the TE-81 target as the
contrast of a TE_eq-63 echo, and it penalised reading the k-space centre at the physically matching echo.

**Changes** (`echo_train.centre_echo_from_header_te=true`, table `configs/datasets/fastmri_local_v1/header_te.csv`
from `scripts/preprocess/build_header_te_table.py`):
1. **Every arm**: each volume's centre echo is the echo whose WM-GM equivalent TE is closest to its header TE (over
   the 120 run volumes: echo 84 x17 volumes, 88 x64, 93 x17, 94 x2, 95 x1, 97 x7, 102 x9, 120 x3). Weights, tissue
   curves and the noise level are normalised there, and the calibration block is read there.
2. **E_pin**: `centre_out` starts at each volume's matched echo instead of echo 64.
3. **Criterion**: G's learned centre echo is compared with each slice's matched echo: the pass condition becomes
   "median over val slices of (learned centre echo - the slice's matched echo) within +/-16 echoes in every seed".
   All other criteria, arms, seeds and scoring are unchanged.

**Expected outcomes, revised**: E_lin's centre (~echo 105) now sits ~17 echoes after the matched echo (~88), not ~41
after the old centre 64, so E_pin - E_lin shrinks to +0.1 to +0.5 dB; G's learned centre echo should move from ~105
toward the matched echo (~88). G - E_pin: 0 to +0.2 dB, unchanged.
