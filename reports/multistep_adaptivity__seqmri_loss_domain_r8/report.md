# Does the training loss domain change how SeqMRI's 4-step sampler and VarNet train? (FLAIR tier F, R=8, seed 42, 2026-11-27)

| | |
|---|---|
| Code | results produced at `19b2a63` (run state 3: six arms (RSS, complex through U-Net maps, uncombined coils) x (L1, SSIM)); branch `exp/multistep_adaptivity__seqmri_loss_domain_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 6 runs on CoreHPC, `~/scratch/multistep_adaptivity__seqmri_loss_domain_r8/runs/Fm_4_s42_<arm>_tF` (jobs in `jobs.txt`; validation 3255420, training 3255421-26) |
| Results | `scores/` (the scorer's per-run `.json` and per-slice `.npz`, copied from CoreHPC on 2026-12-30), `paired.{json,md}` from `analysis/paired.py` |
| Reproduce | `python analysis/paired.py paired scores/Fm_4_s42_l1rss_tF.npz scores/Fm_4_s42_{ssimrss,l1cplx,ssimcplx,l1coil,ssimcoil}_tF.npz` in this folder |

**Status: parked.** Verdict (user, 2026-12-30): park, closed together with the other experiments still waiting for a verdict. This report was written
at parking time from the score files. The secondary readouts and the per-step mask comparison were never made, and there is no manifest.
Branch: `exp/multistep_adaptivity__seqmri_loss_domain_r8` @ `5369322`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-multistep_adaptivity__seqmri_loss_domain_r8 exp/multistep_adaptivity__seqmri_loss_domain_r8`

- **Branch:** `exp/multistep_adaptivity__seqmri_loss_domain_r8`. Proposal frozen at `386da1d`; run state 1 `40f5b8e` (flat-mask batches on
  `seqmri_2d`, complex losses), run state 2 `6ace4a0` (coil-image losses; never trained, its jobs were cancelled), run state 3 `19b2a63` (all six arms).
  `addendum_2026-11-23_readouts.md` and `addendum_2026-11-24_coil_losses.md` record the changes after the freeze.
- **Proposal vs outcome** (each arm against `l1rss`, paired over the 307 FLAIR dev-half slices, 95% interval from a bootstrap over the 20 volumes;
  Pass = PSNR ≥ +0.10 dB or SSIM ≥ +0.005, interval above 0; Fail = gain ≤ +0.05 dB / +0.0025 SSIM or interval including 0):

  | Arm | PSNR − `l1rss` (dB) | SSIM − `l1rss` | Verdict |
  |---|---|---|---|
  | `ssimrss` (SSIM on the RSS image) | −0.489 [−0.607, −0.383] | **+0.0057** [+0.0044, +0.0072] | **pass on SSIM**, fail on PSNR |
  | `l1cplx` (L1 on the complex image through the U-Net maps) | −2.120 [−2.804, −1.486] | −0.0089 [−0.0136, −0.0046] | fail |
  | `ssimcplx` | −2.466 [−2.926, −2.057] | −0.0222 [−0.0251, −0.0194] | fail |
  | `l1coil` (L1 on the uncombined coil images) | −1.907 [−2.592, −1.281] | −0.0102 [−0.0152, −0.0057] | fail |
  | `ssimcoil` | −3.192 [−3.637, −2.765] | −0.0289 [−0.0337, −0.0243] | fail |
  | Guard: SSIM ≥ 0.80 in every arm | lowest 0.868 (`ssimcoil`) | | met |

  The five comparisons are each read on their own interval, with no correction for multiplicity (as the 11-24 addendum says). By the proposal,
  the `ssimrss` pass earns a seed-43 pair; it was not run. The pass is the expected one: the arm trained on SSIM scores higher SSIM and lower PSNR.
  Secondary, not a criterion: `l1rss` 33.554 dB against A's `F_4_s42_lrs_tF` 33.518 dB (`reports/multistep_adaptivity__seqmri_lr_bias_r8/`),
  +0.036 dB for the 30% flat-mask warm start, unpaired and one seed.

## Question

With a 30% flat-mask warm start (decaying to 0 over 30 epochs), does the loss domain change how well SeqMRI's 4-step sampler (`seqmri_2d`, sampler
lr 1e-4) and its VarNet train? Losses: L1 or SSIM, each on the RSS image, on the complex image combined through the model's own U-Net
sensitivity maps, or on the uncombined coil images (S_c x against y_c inside the extent). There are no data-blind twins, so nothing here bears on
adaptivity. One seed, at the user's request, so every row is exploratory.

## Results

Raw RSS scorer (`scripts/eval/eval_multistep_adaptivity.py score`, `last_model.pt` at epoch 100, 307 FLAIR dev-half slices, two mask draws per slice,
realised fraction 0.1250 in every arm). The swap cost is the own mask's PSNR minus the PSNR with a mask drawn on another volume's slice with the same
protocol, mask and coil count (245 slices with a donor).

| Arm | PSNR (dB) | SSIM | Own-mask swap cost (dB) [95% CI] |
|---|---|---|---|
| `l1rss` | 33.554 | 0.8971 | +0.160 [+0.113, +0.209] |
| `ssimrss` | 33.065 | 0.9028 | +0.234 [+0.139, +0.329] |
| `l1cplx` | 31.434 | 0.8882 | +0.086 [+0.044, +0.128] |
| `ssimcplx` | 31.088 | 0.8749 | +0.115 [+0.083, +0.149] |
| `l1coil` | 31.647 | 0.8869 | +0.129 [+0.086, +0.180] |
| `ssimcoil` | 30.361 | 0.8682 | +0.112 [+0.071, +0.161] |

The RSS image is the best training target, and L1 the best loss on it for PSNR. The complex arms lose about 2 dB, as the proposal expected from
proposal B's LOUPE runs. The coil arms lose 1.9-3.2 dB, more than the "a little below" the 11-24 addendum expected, and `ssimrss` loses 0.49 dB,
beyond the expected −0.1 to −0.3 dB. Every arm's own mask beats a donor's, the RSS arms by the most.

Noted at the time, from probes whose scripts and outputs were not kept (not reproducible from this folder):
- The trained U-Net maps match BART ecalib (coherence 0.98-0.997, combination efficiency 0.955-0.970 against ecalib's 0.973), so map
  brightness explains at most about 0.1 dB of the complex arms' deficit. The 11-24 addendum's Cauchy-Schwarz explanation held only for the
  untrained smoke maps; this corrects it.
- All six arms learn one-sided (partial-Fourier) masks along phase encode: 12% (`l1rss`) to 28% (`ssimcoil`) of the mean sampling probability lies
  right of DC. The complex and coil losses soften the one-sidedness but do not remove it, so losing it is not the −2 dB.

From `scores/`: the only slices below 20 dB are AXFLAIR_202_6000450 slices 12 and 14 in `l1cplx` (19.9, 19.4 dB) and slice 14 in `l1coil` (19.7 dB).

## Not done

- The oracle gain + offset PSNR and the complex-domain score (secondary readouts of the proposal).
- The per-step mask comparison between the RSS and coil losses, which the 11-24 addendum made the main readout.
- Curves, per-step mask figures and reconstructions. The scorer's figures are on CoreHPC in `scores/figures/` (56 MB), not copied.
- The seed-43 pair that the `ssimrss` SSIM pass would earn.

## Conclusions

Keep the RSS L1 loss for SeqMRI. The other image domains cost 1.9-3.2 dB with one seed. The follow-up, `loss_domain__sense_phase_reference_r8`, asked
whether the partial-Fourier masks come from the coil maps' phase convention, and was parked too.
