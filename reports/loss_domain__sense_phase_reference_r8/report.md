# Does putting the object phase back into the image make SeqMRI's learned masks symmetric? (FLAIR tier F, R=8, seed 42, 2026-12-03)

| | |
|---|---|
| Code | results produced at `a061006` (run state 1, virtual-coil phase reference for the sensitivity maps); branch `exp/loss_domain__sense_phase_reference_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 2 runs on CoreHPC, `~/scratch/loss_domain__sense_phase_reference_r8/runs/Fm_4_s42_{l1rssvc,l1coilvc}_tF` (jobs in `jobs.txt`); controls `Fm_4_s42_{l1rss,l1coil}_tF` from `multistep_adaptivity__seqmri_loss_domain_r8` @ `19b2a63` |
| Results | `scores/` (the scorer's `.json` and per-slice `.npz` for both arms, copied from CoreHPC on 2026-12-30), `control_scores/` (the two controls' files), `paired_{rss,coil}.{json,md}` from `analysis/paired.py` |
| Reproduce | `python analysis/paired.py paired_rss control_scores/Fm_4_s42_l1rss_tF.npz scores/Fm_4_s42_l1rssvc_tF.npz`, and the same with `paired_coil` and `l1coil` / `l1coilvc`, in this folder |

**Status: parked.** Verdict (user, 2026-12-30): park, closed together with the other experiments still waiting for a verdict. This report was written
at parking time. The primary readout (mask layout) and the validity check come from probe scripts that were never committed, and their outputs were
not kept: those numbers are quoted from notes made at the time and cannot be rerun from this folder. There is no manifest.
Branch: `exp/loss_domain__sense_phase_reference_r8` @ `f3f724f`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-loss_domain__sense_phase_reference_r8 exp/loss_domain__sense_phase_reference_r8`

- **Branch:** `exp/loss_domain__sense_phase_reference_r8`. Proposal frozen at `b0e7ef8`; run state 1 `a061006` (`sampler.sens_phase_reference=virtual_coil`).
- **Proposal vs outcome:**

  | Frozen criterion | Threshold | Outcome | Met |
  |---|---|---|---|
  | Validity: median imaginary share of Σ conj(S) y with each new arm's own maps | ≥ 10% | 14% (notes; offline check before the runs: 1.3% → 16.1%) | met |
  | Layout, `l1rssvc` vs `l1rss`: right-of-DC share of the sampling probability | ≥ 0.40 maps cause it; within 0.08 of control: not the maps | within 0.08 of the control (notes) | **not the maps** |
  | Layout, `l1coilvc` vs `l1coil` | same | within 0.08 of the control (notes) | **not the maps** |
  | Debug guard: new arm more than 1 dB below its control, or SSIM < 0.80 | | `l1rssvc` −1.092 dB: **tripped**; SSIM lowest 0.881 | see below |

  Both pairs give the same verdict: the partial-Fourier masks do not come from the maps' phase convention. `l1rssvc` tripped the 1 dB guard, so by
  the proposal its layout should have been read only after debugging. The check made (notes, 12-03): of its gap, 0.91 dB lies on bright tissue and
  only 0.18 dB on the darkest 20% of metric-mask pixels, so it is not a missing RSS noise floor. No training fault was found, and none was ruled out.

## Question

Every learned multi-coil mask here is one-sided along phase encode. The suspected cause was our sensitivity maps: dividing coil images by their RSS
puts the object's phase into the maps, so the image x the VarNet reconstructs is nearly real, and half of a real image's k-space carries all of it.
The new option rotates all maps by exp(−iψ), ψ the phase of the top-eigenvector virtual coil (detached), so x carries the object phase while map
magnitudes, inter-coil phases and the RSS output stay unchanged. If the masks became symmetric, the partial Fourier came from the map convention; if
not, the VarNet still exploits the smooth brain phase.

## Results

Raw RSS scorer (`scripts/eval/eval_multistep_adaptivity.py score`, `last_model.pt` at epoch 100, 307 FLAIR dev-half slices, two mask draws, realised
fraction 0.1250). Paired over slices, 95% interval from a bootstrap over the 20 volumes:

| Pair | PSNR new arm (dB) | − control (dB) [95% CI] | volumes > 0 | SSIM − control [95% CI] | Own-mask swap cost, new arm (dB) |
|---|---|---|---|---|---|
| `l1rssvc` − `l1rss` | 32.462 | −1.092 [−1.260, −0.931] | 0/20 | −0.0158 [−0.0182, −0.0136] | +0.065 [+0.050, +0.080] |
| `l1coilvc` − `l1coil` | 31.271 | −0.375 [−0.465, −0.295] | 0/20 | −0.0050 [−0.0064, −0.0037] | +0.088 [+0.061, +0.118] |

The virtual-coil phase reference costs PSNR in every volume and leaves the masks one-sided. The proposal expected −0.1 to −0.5 dB if the masks
became symmetric and within ±0.3 dB if not; the RSS pair is worse than either.

Noted at the time from a final hard data-consistency step at inference (scratch probe, not kept): it costs `l1rss` −1.84 dB (coil-image phase error
0.24 rad) and `l1rssvc` −1.08 dB (0.07 rad), and gains `l1coil` +0.43 dB and `l1coilvc` +0.53 dB. The coil-loss arms miss the RSS image's noise floor
(dark pixels biased low in 94% of slices), which accounts for about 1.0 dB of `l1coil`'s −1.9 dB against `l1rss`. The best arm is still `l1rss` without DC.

## Conclusions

The phase convention of the maps does not cause SeqMRI's partial-Fourier masks: with the object phase back in x, both pairs stay within 0.08 of their
control's right-of-DC share. The layout is more likely a physical gain from smooth brain phase. The same question on knee with LOUPE
(`loss_domain__loupe_sense_phase_knee_r8`, parked) found virtual-coil maps remove part of partial Fourier's value on PD without making the map symmetric.
`sampler.sens_phase_reference` stays on the branch.
