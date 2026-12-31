# Addendum 2026-11-23: the secondary readouts, fixed before any result

Written after run state 1 (40f5b8e) was submitted and before validation 3216667 ran. The success criteria do not change.

**Complex-domain score.** Each arm's own U-Net maps give each arm a different complex target, so per-arm targets would make
the four rows incomparable. Instead, every arm's complex output is scored against one shared reference:
- the output is combined through BART ecalib maps (the repo's gold-standard maps, version-2 cache), inside the acquired
  extent;
- the reference is the fully sampled coil k-space combined the same way;
- the score is PSNR and SSIM of the magnitudes inside the apodized metric mask.

**Gain + offset.** Per slice, a least-squares gain and offset of the RSS output to the RSS target is fitted inside the
metric mask, and PSNR is recomputed, as in `reports/loss_domain/diag/intensity_fit.py`. It is an oracle bound, not a
score.

**Checks made after submission (no change to the runs):**
- Flat draws put no probability on already-sampled locations (`select_locations` rescales only over available ones).
  Realised counts per slice, flat vs learned, mean of 8 draws on the test model: 1018 vs 1016 and 788 vs 786.
- SSIM over the real and imaginary channels depends on the maps' common phase, which no loss trains. In the trained
  fscr1 runs that phase is smooth: through the U-Net maps on 24 dev slices, the median adjacent-pixel phase jump of t is
  0.070 rad (F_4_s42_fscr1_tF) and 0.176 rad (L_1_s42_fscr1_tF), with 6–7% of pixels above 0.5 rad. Random phase would
  give a mean of 1.571. So `complex_ssim` compares structured real and imaginary images, but which split it sees is not
  under any loss's control; this is a caveat on the `ssimcplx` arm.
