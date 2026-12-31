# Proposal: multistep_adaptivity__seqmri_loss_domain_r8

Frozen 2026-11-23, approved by the user as written. Branch `exp/multistep_adaptivity__seqmri_loss_domain_r8`.

## Question

With a 30% decaying flat-mask warm start, does the loss domain change how well SeqMRI's sampler and VarNet train?
The four losses are L1 or SSIM, each on the RSS image or on the complex image. The complex arms combine through the
model's own U-Net sensitivity maps (`sensetivity_net`).

## Recipe shared by all arms

Each arm is A's `F_4_s42_lrs_tF` (`reports/multistep_adaptivity__seqmri_lr_bias_r8/`):
- `seqmri_2d` with the signed-log input, 4 steps, `sampler.lr=1e-4`;
- 6x18 VarNet, 10x10 centre, R=8 over the acquired region;
- FLAIR tier F, 100 epochs, lr step at 90, seed 42;
- scored on the FLAIR dev half, CoreHPC RTX PRO 6000.

On top of that, every arm adds `sampler.flat_mask_fraction=0.3` and `sampler.flat_mask_decay_epochs=30`. In a flat
batch, all 4 steps draw from a flat map at the same budget, and only the VarNet and the sensitivity net update. This
option is ported from `loupe_2d` to `seqmri_2d`.

| Arm | `loss.loss_type` |
|---|---|
| `Fm_4_s42_l1rss_tF` (control) | `l1`, the current loss |
| `Fm_4_s42_ssimrss_tF` | `ssim` on the RSS image |
| `Fm_4_s42_l1cplx_tF` | `complex_l1` (from proposal B, 9dfb8c3): mean \|x_o - t\| after combining through the detached U-Net maps, inside the acquired extent |
| `Fm_4_s42_ssimcplx_tF` | `complex_ssim`: the same combination, then SSIM averaged over the real and imaginary channels, data_range = max\|t\| per example |

## Readouts

- **Primary:** the multistep scorer (`scripts/eval/eval_multistep_adaptivity.py score`) on each arm's RSS output
  against the RSS target, inside the apodized metric mask. Pooled PSNR and SSIM, with a bootstrap over volumes.
- **Secondary, for all arms:**
  - PSNR after an oracle per-slice gain + offset fit (as in `reports/loss_domain/diag/intensity_fit.py`);
  - scores of \|complex output\| against \|SENSE-combined target\| through the same maps.
- Curves, per-step masks, and recon/error images.

Why the scoring matters: proposal B's finished LOUPE runs score `Lcplx` 31.36/31.43 against `Lrss` 33.37/33.35 on the
RSS scorer. loss_domain round 2's `kspace_gt` had the same pattern (−2.4 dB) and tied after a gain + offset fit.

## Noise floor

One seed, at the user's request. At tier F, B's LOUPE seed pairs agree within 0.02–0.07 dB. That is LOUPE, not
SeqMRI, and joint training is usually 0.3–0.5 dB. Every row is exploratory.

## Success criteria (each arm against `l1rss`, paired over volumes)

- **Pass:** primary PSNR ≥ +0.10 dB with the 95% CI above 0, or primary SSIM ≥ +0.005 with the CI above 0. A pass
  earns a seed-43 pair; it does not settle a claim.
- **Fail:** the gain is ≤ +0.05 dB (or ≤ +0.0025 SSIM), or the CI includes 0.
- Anything in between is inconclusive.
- **Secondary, not a criterion:** `l1rss` minus A's `F_4_s42_lrs_tF` (33.518), a one-seed read of the warm start.
- **Guard:** SSIM below 0.80 on any arm means a bug, to be debugged before reporting.

## Expected outcomes

| Arm | PSNR vs `l1rss` | SSIM vs `l1rss` | How to read it |
|---|---|---|---|
| `ssimrss` | −0.1 to −0.3 dB | +0.003 to +0.01 | — |
| `l1cplx` | about −2 dB raw (B's pattern) | — | if the gain + offset fit closes most of the gap, the deficit is domain mismatch, not quality |
| `ssimcplx` | similar to or worse than `l1cplx` | — | — |
| warm start (secondary) | 0 to +0.1 dB | — | — |

These arms have no data-blind twins, so none of the results says anything about adaptivity.

## Checks before launch

1. On a flat batch, the sampler parameters stay bit-identical through an optimizer step, including Muon/Adam with
   existing moments.
2. Every step of a flat batch draws flat.
3. `complex_ssim` is 1 on identical inputs.
4. A launch test shows each arm differs from `l1rss` only in `loss.loss_type`, and from A's `F_4_s42_lrs_tF` only in
   the flat-mask keys.
5. The validation sbatch runs first, as in A.

## Compute

4 jobs of about 19–25 GPU-h each, in parallel on CoreHPC (RTX PRO 6000), so roughly 1–1.5 days of wall time. Crashed
runs are rerun in full.
