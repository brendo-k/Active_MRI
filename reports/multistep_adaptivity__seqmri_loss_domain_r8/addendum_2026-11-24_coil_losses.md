# Addendum 2026-11-24: the complex arms become coil-image arms

Written after validation 3216667 failed and before any training run. Nothing was trained at run state 1 (40f5b8e).

**What changed, and why.** Validation failed on the smoke guard (scorer SSIM ≥ 0.5): `ssimcplx` scored 0.34. On the
three smoke checkpoints (48 dev slices), the complex arms' RSS output was 0.70× (`l1cplx`) and 0.55× (`ssimcplx`) as
bright as the RSS target, against 1.07× for `l1rss`. A per-slice gain + offset fit lifted them from 18.9 dB to 23.5 dB
(PSNR) and from 15.3 dB to 20.5 dB. The cause is the target, not the code: |Σ conj(S_c) y_c| ≤ RSS(y), with equality only
when the estimated maps match the coil profiles, so a target combined through imperfect U-Net maps is darker than the
RSS target, and no loss pushes the maps toward a combination that keeps all the signal. B's complex LOUPE arms
(−2.0 dB on the RSS scorer, both seeds) probably have the same cause.

At the user's request (2026-11-24) the two complex arms are replaced by losses on the uncombined coil images, so no
estimated map enters the target:
- `Fm_4_s42_l1coil_tF`, `loss.loss_type=coil_l1`: mean |S_c x − y_c| over coils and pixels, where
  S_c x = IFFT(FFT(S_c x)·E) and y_c = IFFT(y_c·E), with E the acquired k-space extent (as the RSS output takes it).
- `Fm_4_s42_ssimcoil_tF`, `loss.loss_type=coil_ssim`: mean SSIM of S_c x against y_c over every coil's real and
  imaginary channel. Each slice's data range is max |y_c| over its coils, shared by all its coils and both channels.
- The maps are not detached: the target no longer uses them, so the U-Net maps train through S_c x as part of the
  forward model. The scorer's RSS output is the RSS of exactly these coil images.

The two RSS arms, the control (`l1rss`), the flat-mask schedule, the success criteria and the primary readout (the raw
RSS scorer) are unchanged. The criteria now read with `l1coil`/`ssimcoil` in place of `l1cplx`/`ssimcplx`.

**Expectation.** The coil losses weigh every coil equally, including weak, noise-dominated ones (SSIM especially, since
it is close to scale-invariant), so they may score a little below the RSS arms. The question of interest is how the
learned per-step sampling masks change between the RSS and coil losses.

**Readouts.** The complex-domain score in the 11-23 addendum was written for the complex arms. It stays as a secondary
readout for all four arms, and a coil-domain score (the coil L1 and coil SSIM, against y_c) is added.

**Smoke guard.** Lowered from 0.5 to 0.3. It is a bug catcher after 10% of one epoch, not a quality bar; the 0.5 value
was not in the proposal.

## Later the same day: the complex arms come back (run state 3)

A map probe on 32 FLAIR val slices showed the darkening explanation above was wrong for trained runs:
- **Trained U-Net maps match BART ecalib.** Coherence is 0.98–0.997 (0–1 scale; 1 means the coil profiles agree up to a common phase). Combination efficiency, Σ|Σ conj(S_c) y_c| / Σ RSS(y), is 0.955–0.970 against ecalib's 0.973. This holds for B's complex-loss runs as well.
- **The smoke maps were simply untrained** after 10% of one epoch: efficiency 0.50–0.76, the RSS smoke included.

So the map-combined target costs at most about 0.1 dB of brightness after training, and B's −2.0 dB has another cause.

At the user's request, `Fm_4_s42_l1cplx_tF` and `Fm_4_s42_ssimcplx_tF` run again, unchanged from run state 1, beside the two coil arms. All six arms launch from one commit.

The criteria apply to every non-control arm against `l1rss`. With five comparisons instead of three, each is still read on its own CI, with no correction; say so in the report.
