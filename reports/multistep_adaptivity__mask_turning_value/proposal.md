# Proposal: is turning the k-space mask with the slice's tilt worth anything to a model trained for it?

Approved by the user 2026-12-26 ("Yes, run on corehpc"). Follows the parked
`reports/multistep_adaptivity__seqmri_paper_replication/report.md` (branch tip 32523e2).
Branch `exp/multistep_adaptivity__mask_turning_value`; report folder `reports/multistep_adaptivity__mask_turning_value/`.

## Question

SeqMRI's 4-step sampler (F) beats its data-blind twin (Fb) on ±15° tilted knee slices, but its masks do not turn with
the tilt. Turning an upright-trained LOUPE map the right way rather than the wrong way was worth +0.28 dB, but any turn
cost 0.93 dB against that model's own unturned map. Two open explanations:

- **A.** F's and Fb's one-sided masks gain little from turning.
- **B.** The turn is worth it only to a reconstructor trained with turned masks.

This decides whether tilt-following is a goal worth pursuing in this setup (roadmap step 3).

## Shared setting

Emulated single-coil knee, 128 x 128, R = 8, 16 x 16 centre preselected, U-Net, SSIM loss, every slice tilted by its
paper angle θ (uniform ±15°). Test: 49 volumes, 1,851 slices. Metrics: the paper's per-slice full-image PSNR (dB) and
SSIM x100. Intervals: 95% volume-cluster bootstrap, 10,000 draws, paired by slice. "Turned by +θ" = the map is turned
as the slice's k-space is; −θ = the same size of turn and blur, the wrong way.

## A: turn the existing masks (scoring only)

- **Models:** Fb, F and L trained on tilted slices, seeds 42-44, best-on-val checkpoints, no retraining.
- **Experiment:** each step's density is turned by +θ before the draw; the reconstructions and later steps follow from
  the turned draws. **Control:** the same with −θ. Same unturned draw thresholds in both. The unturned density is also scored.
- The density is taken before the sampler's (1 − already sampled) factor, turned, then multiplied by it, so the holes at
  sampled points do not turn. The preselected centre square is set to 0 before the turn.
- **Primary:** Fb, +θ minus −θ, PSNR. Fb's density ignores the data, so nothing is already following the tilt.
- **Success ("there is value to capture in these masks"):** mean of seeds >= +0.10 dB and the interval above 0 in all 3 seeds.
- **Expected:** under +0.10 dB.

## B: train with turned masks

- **Experiment (T):** LOUPE whose learned map is turned by the slice's known +θ, in training and testing.
- **Controls:** existing L runs (one unturned map; same seeds, data, budget, lr 1e-3, 50 epochs), and new **An** runs,
  identical to T but turned by −θ.
- **Runs:** T and An, seeds 42-44, 6 trainings.
- **Kept equal to L:** as in L, one uniform threshold field is drawn per batch and shared by its slices, redrawn until
  the batch's sampled fraction is within 0.001 of the target. L meets that per draw; in T and An single slices may
  differ slightly in training. At test all arms draw per slice with the same per-slice budget check.
- **Remaining difference:** bilinear turning blurs the map in T and An but not in L, which works against T. An shares it.
- **Primary:** T − L, PSNR, paired by seed.
- **Success ("a trained reconstructor captures the turn"):** mean of seeds >= +0.10 dB and the interval above 0 in all 3 seeds.
- **Expected:** +0.1 to +0.2 dB. Secondary: T − An, SSIM, and strata.

Noise floor: the three L seeds span 0.08 dB, so 0.10 dB is only just above it.

## Reading the outcomes

| A | B | Reading |
|---|---|---|
| not met | met | A trained model can use the turn; F's mask shape is the likely limit |
| met | met | Value exists in F's masks too; what fails is learning to turn |
| any | not met | Following the tilt is not worth pursuing in this setup |

A criterion is inconclusive, not failed, if the mean clears 0.10 dB but a seed's interval includes 0.
Healthy check: L's rescored SSIM must match the parked report (94.77-94.79) within 0.05.
Strata: acquisition (PD, PDFS), scanner, |tilt| bin.

## Compute

CoreHPC `gpu` partition, one GPU per job; 4-5 h per LOUPE run on the lab server. Crashed runs are rerun in full.
wandb offline on the nodes, synced afterwards.
