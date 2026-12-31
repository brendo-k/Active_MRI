# Proposal: competence-gated flat masks for joint LOUPE + VarNet (R=8)

**Status: approved 2026-11-24.** Branch `exp/loupe_training__loupe_competence_gate_r8`, report
`reports/loupe_competence_gate_r8/`. The question is the open one in
`docs/experiments/loupe_training/design.md`: a young VarNet sends poor gradients to the mask early, and a fixed flat-mask
rate is only a rough way to withhold those gradients.

## Question

Does setting the flat-mask batch rate from whether the current VarNet can tell the learned LOUPE mask from a random one
beat a linear clock (`mixdecay`) at the same epochs? The sampler stays straight-through LOUPE. The rate is an exploration
schedule: high while the reconstructor cannot rank masks, low once it can, with a floor so a few flat batches remain.

## Why this signal

`reports/loupe_mask_commitment_r8/report.md`: constant mix (25% of batches) keeps the right k-space band and, at 150 epochs,
stops the control's overfit, but it taxes the reconstructor for the whole run. `mixdecay` (0.25 falling to 0 over epochs
0–30) keeps the band in 3/3 seeds and gains +0.030 to +0.097 dB (mean +0.064), under the +0.10 bar. The clock does not
know when the reconstructor's ranking is trustworthy, and once it hits zero it stays there.

The rate used here is `eps_min + (eps_max - eps_min) * (1 - trust)`, with
`trust = sigmoid((ema_gap - margin) / temperature)`. `gap = (L_flat - L_policy) / L_flat` on the training L1 loss, from a
no-gradient probe of 2 training batches at the start of each epoch (one forward under the flat map, one under LOUPE, same
k-space). The EMA keeps 0.8 of its previous value and starts at 0, so the first probe cannot flip the run into
exploitation. `margin` is 0.10 because `sigmoid(0) = 0.5` would sit at the midpoint of the two rates when the two masks
score the same; a relative gap of 0 is the case where the reconstructor has no ranking, and that case should stay near
`eps_max`.

Knobs, frozen with this proposal: `eps_max = 0.5`, `eps_min = 0.05`, `temperature = 0.05`, `margin = 0.10`, EMA momentum
0.8, 2 probe batches. They are not retuned after looking at validation PSNR.

## Control

`mixdecay` at the current default reconstructor size. One difference from the treatment: the flat-batch rate is the linear
clock.

- Dataset: full local v1 FLAIR + knee (160 training volumes)
- Acceleration: R=8, `sampler.budget_over=acquired`
- Reconstructor: E2E VarNet, 6 cascades × 18 channels, Muon + LayerNorm
- Sampler: LOUPE `loupe_2d`, uniform-noise start, slope 10, `mask_train_mode=straight_through`
- Optim: batch 16, 100 epochs, recon lr 1e-3, mask lr 1e-3, step ×0.1 at epoch 90
- `sampler.flat_mask_fraction=0.25`, `sampler.flat_mask_decay_epochs=30`, `sampler.flat_mask_schedule=linear`
- Seeds 42, 43, 44, one platform
- Metric: trainer apodized mask; paired PSNR / NMSE / SSIM on full val, `last_model.pt`

The 12-cascade `mixdecay` checkpoints are a different reconstructor, so both arms are new runs. The band failure those
runs measured was at 12 cascades; 6-cascade runs in `reports/varnet_loupe_lr_schedule_r8/` kept more of the band. Band
count is still scored. PSNR is the endpoint either way.

## Experiment

`gated`. Same setup, with `sampler.flat_mask_schedule=competence` and the frozen knobs above. `flat_mask_fraction` stays
0; the probe sets the rate. Flat batches still update the reconstructor only, because the mask parameters never enter
the graph (`sampler.flat_draw`).

## Noise floor

Three seeds. Seed-to-seed swings inside a `mixdecay` arm were 0.03–0.07 dB at 12 cascades
(`reports/loupe_mask_commitment_r8/report.md`). A one-seed comparison cannot succeed. Each arm is differenced against the
`mixdecay` run of the same seed.

## Expected outcomes

- The logged fraction starts above 0.3 and falls below 0.2, and gated PSNR is at least `mixdecay`. That would mean the
  reconstructor's ranking is a usable switch from exploration to exploitation.
- The fraction stays above 0.3 for the whole run. The probe never trusted the mask, and the arm was a high constant mix.
  Inconclusive on the gate, whatever the PSNR.
- Gated PSNR loses to `mixdecay` while the fraction falls quickly. The gate exploited a reconstructor that had already
  co-adapted to its mask. That result points at recon pretraining (roadmap item 2), which is a separate experiment.

## Success criteria (frozen)

Scored on full local v1 val, `last_model.pt`, paired per slice against `mixdecay` of the same seed, same two seeded mask
draws for every run. Band count is the right-band expected sample count from
`scripts/plots/loupe_mask_commitment_r8_masks.py` (rows within 12 of centre, columns more than 72 right of centre).

- **Gain**: mean paired PSNR ≥ +0.05 dB, positive in all 3 seeds, no anatomy condition below −0.05 dB, SSIM not below
  −0.002.
- **Band**: right-band count ≥ 200 in every seed.
- **Schedule moved**: epoch-0 `train/flat_mask_fraction` > 0.3 and the last epoch's fraction < 0.2, in every seed.

Failure: mean PSNR below `mixdecay`, or band count < 200 in any seed.

Inconclusive: the schedule moved and the mean gain is in [0, +0.05) dB, or the fraction never leaves the high range.
The second case means the probe was not a signal.

## Compute

6 runs, one GPU each. The 12-cascade mask-commitment runs took about 3.7 h; these are 6 cascades, so each should finish
in less time than that. Crashed runs are rerun in full. Launch waits on a run-state commit that contains this code.
