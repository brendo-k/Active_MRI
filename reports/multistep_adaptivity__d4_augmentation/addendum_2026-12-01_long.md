# Addendum 2026-12-01: F and Fb D4 arms at half the lr over twice the schedule

**Why.** The interim report (`report.md`, readout a) found the 100-epoch F_aug and Fb_aug runs not converged:
- Fb_aug's validation PSNR rose +0.39 dB per 10 epochs up to the lr step at epoch 90;
- F_aug's training loss stalled near 0.026 from epoch 25 to 85, with spikes, and its validation PSNR swung by up to
  1 dB between epochs.

So F_aug − Fb_aug compared two unfinished runs. The owner chose a lower lr and a longer schedule (2026-12-01).

**Arms added** (`scripts/launch/hpc/multistep_adaptivity__d4_augmentation/common.sh`):

| Arm | What it is |
|---|---|
| F_4_s42_d4long_tF | F_4_s42_d4_tF (4-step SeqMRI sampler + D4), with `training.lr=5e-4`, `training.num_epochs=200` and `training.lr_step_size=180` |
| Fb_4_s42_d4long_tF | Fb_4_s42_d4_tF (its data-blind twin + D4), with the same three changes |

- Muon's lr follows `training.lr`.
- The sampler lr stays at 1e-4 (1e-5 after the step).
- Everything else is the D4 arms' recipe: seed 42, tier F, 6 × 18 VarNet, batch 16, the same RTX PRO 6000 card type.

**Controls.** For criterion 2, the comparison is F_4_s42_d4long_tF − Fb_4_s42_d4long_tF, against the controls' gap
F − Fb. The controls stay the 100-epoch runs at lr 1e-3, which had converged.
- So the difference-in-differences mixes augmentation with the schedule change.
- The report states that confound.
- L_aug is not rerun: it had flattened (+0.04 dB per 10 epochs before the step).

**Convergence check.** Same rule as the interim report: the validation-PSNR slope over the 30 epochs before the step,
the gain at the step, and the slope after the step.

**Readouts.** The same upright score (`train.sbatch`) and the 8-element score (`eval_d4.sbatch` loop) apply. Criteria
are unchanged.

**Outcome (2026-12-03): stashed, not analysed.** Both runs completed (Fb_4_s42_d4long_tF job 3344896 on 2026-12-02,
F_4_s42_d4long_tF job 3344895 on 2026-12-03; checkpoints in `~/scratch/multistep_adaptivity__d4_augmentation/runs/` on
CoreHPC). The owner set them aside: D4's 90° turns and flips do not occur in the data (`scripts/diagnostics/head_orientation.py`
on branch `exp/multistep_adaptivity__seqmri_rotation15`), so a converged D4 comparison is of little use. The follow-up is
`exp/multistep_adaptivity__seqmri_rotation15` (fixed ±15° tilts, as in the original SeqMRI).
