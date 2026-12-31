# Proposal: loss_domain__sense_phase_reference_r8

Frozen 2026-11-30, before any run. Branch `exp/loss_domain__sense_phase_reference_r8`, report folder
`reports/loss_domain__sense_phase_reference_r8/`.

## Question

Every learned multi-coil mask in this repo is one-sided along phase-encode (partial Fourier). The share of sampling
probability right of the DC column is 0.14–0.39 across all 244 saved LOUPE maps, and 0.12–0.28 in the six
`multistep_adaptivity__seqmri_loss_domain_r8` arms. That includes the arms trained on uncombined coil images.

The suspected cause is our sensitivity maps: coil images divided by their RSS. That puts the object's low-resolution
phase into the maps, so x, the image the VarNet reconstructs, is nearly real. The share of energy in the imaginary part
of x = Σ conj(S) y, after one global phase, is 0.8–1.4% with each loss_domain_r8 arm's own trained maps. BART ecalib
gives 14.7%. A real image's k-space mirrors itself (Hermitian), so half of it carries all the information.

**Does putting the object phase back into x, with the learned maps kept, make the learned masks symmetric?**
- If yes, the partial Fourier came from the map normalisation.
- If no, the VarNet still finds the homodyne-style redundancy from the fully sampled centre, because brain phase is
  smooth. The partial Fourier is then a physical gain, not an artefact of the maps.

Zhang et al. 2020 (arXiv 2007.14450) learn non-partial-Fourier masks with fixed ESPIRiT maps and a complex target. This
experiment keeps our learned maps and changes only their phase convention.

**Roadmap:** the main goal is separating adaptive from non-adaptive masks. A partial-Fourier layout that is free only
because of the map convention fills the budget with a data-blind half-plane choice, so it matters what produces it.

## Change: `sampler.sens_phase_reference=virtual_coil`

After the sensitivity net's RSS normalisation, every coil's map is multiplied by exp(−iψ), the same ψ for all coils:
- ψ(r) is the phase of a virtual coil, Σ_c conj(w_c) S_c(r);
- w is the top eigenvector of the slice's C × C coil covariance Σ_r S(r) S(r)^H, the fixed combination with the most
  energy, as a virtual body coil;
- ψ is detached.

What this keeps and moves:
- Map magnitudes, the phases between coils, and Σ_c |S_c|² = 1 are unchanged.
- The smooth common phase leaves the maps, so the VarNet's data consistency, FFT(S_c x) against y_c, makes x carry it.
- The RSS output RSS_c(S_c x) is unchanged for any given product S_c x.

Default `none` is the current code, bit for bit.

Offline check on the trained `Fm_4_s42_l1rss_tF` maps, 32 FLAIR val slices, applied after the fact: the imaginary share
of Σ conj(S) y goes from 1.3% to 16.1% (median; p10 3.6%, p90 23.9%). BART ecalib gives 14.7%.

## Runs (CoreHPC, tier F FLAIR, seed 42, R=8)

All runs use the `multistep_adaptivity__seqmri_loss_domain_r8` recipe: F_4_s42_lrs_tF (SeqMRI seqmri_2d, 4 steps,
VarNet 6×18, Muon + LayerNorm), flat-mask batches at 0.3 decaying to 0 by epoch 30, and 100 epochs.

| Arm | Plain words | Loss | Maps |
|---|---|---|---|
| `Fm_4_s42_l1rss_tF` (control, reused) | L1, combined RSS image | `l1` | divided by RSS (current) |
| `Fm_4_s42_l1coil_tF` (control, reused) | L1, uncombined coil images | `coil_l1` | divided by RSS (current) |
| `Fm_4_s42_l1rssvc_tF` (new) | L1, combined RSS image, virtual-coil phase | `l1` | + `virtual_coil` |
| `Fm_4_s42_l1coilvc_tF` (new) | L1, coil images, virtual-coil phase | `coil_l1` | + `virtual_coil` |

- The controls trained at `exp/multistep_adaptivity__seqmri_loss_domain_r8` @ 19b2a63. This branch carries that
  commit's code plus the new option. A test checks that `none` leaves the maps unchanged, so the controls stand for the
  new code's default.
- Each new arm differs from its control in one key only. The launcher test checks that.

## Readouts

1. **Manipulation check:** imaginary energy share of the fully sampled Σ conj(S) y, with each run's own maps, and of the
   VarNet's own complex x on its own mask. 32 FLAIR val slices, inside the metric mask, after one global phase
   (`realness_trained.py`).
2. **Mask layout (primary):** share of the mean rescaled sampling probability right of the DC column, summed over the 4
   steps. The mean is over all 307 FLAIR val slices, at draw seed 1234, on locations whose point reflection is also
   acquirable, centre excluded (`pf_probe.py`). It is also reported by distance from DC (1–10, 11–20, 21–40, 41–112
   columns), and per step.
3. **Score:** PSNR in dB and SSIM, raw RSS scorer (`eval_multistep_adaptivity.py score`, 307 slices). Also each arm's
   own-mask swap cost.
4. Curves, per-step mask figures, and reconstructions with error maps.

## Expected outcomes

- **Manipulation:** the target imaginary share is ≥ 10% in both new arms; controls are ~1%.
- **Layout:**
  - If the maps cause it, the right share rises from 0.12 (`l1rss`) / 0.20 (`l1coil`) to ≥ 0.40.
  - If brain phase smoothness causes it, the share stays within 0.08 of the control.
  - Between the two, the maps cause part of it.
- **Score:**
  - If the masks become symmetric, expect −0.1 to −0.5 dB against the control. B measured +0.32–0.36 dB for free
    partial Fourier under the RSS loss.
  - If not, expect within ±0.3 dB, the seed noise.

## Success criteria (decided now)

The experiment is **valid** only if the manipulation works: the median imaginary share of Σ conj(S) y with the run's own
maps is ≥ 10% in both new arms. Otherwise it is **inconclusive**, and the map convention did not take hold.

Primary, per pair (`l1rssvc` vs `l1rss`, `l1coilvc` vs `l1coil`), on the overall right-of-DC share:

| Verdict | Condition |
|---|---|
| **Maps cause the partial Fourier** | ≥ 0.40 in the new arm |
| **Not the maps** | within 0.08 of its control (0.12 → ≤ 0.20; 0.20 → ≤ 0.28) |
| **Partly** | anything between |

The conclusion holds only if both pairs give the same verdict; split pairs are reported as such.

The score is not a pass/fail criterion with one seed (seed spread 0.3–0.5 dB). A new arm more than 1 dB below its
control, or with SSIM < 0.80, is treated as a possible training failure and debugged before the layout is read.

**Noise floor for the layout:** B's two seeds gave right shares of 0.046 and 0.041 in its 32–98-column band, and the six
loss arms span 0.12–0.28. A shift to ≥ 0.40 is well outside both.

## Compute

- One validation job: commit check, the test suite on the node, a 10%-of-an-epoch smoke of both new arms with the
  score guards, and a run_info commit check.
- Then 2 training jobs with `afterok`, RTX PRO 6000, about 19 h each (the loss_domain_r8 arms took 18.6–19.1 h).
- Crashed runs are rerun in full.
