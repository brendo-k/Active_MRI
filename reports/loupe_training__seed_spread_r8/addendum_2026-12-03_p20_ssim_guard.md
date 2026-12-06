# Addendum 2026-12-03: the SSIM validity guard at 20% data

**Status: proposed and accepted by the user on 2026-12-03, before any run of this experiment started (validation job
3385072 was still queued, every training job waiting on it). The 0.75 floor applies to the `_p20` runs; the proposal's
0.80 floor stays at full data.**

## What changes

The proposal's validity guard "pooled SSIM is at least 0.80 in every run" stays at full data. At the 20% / 40-epoch
operating point (`_p20` runs) the floor becomes **0.75**. No gate threshold changes.

## Why

The 0.80 floor in AGENTS.md ("SSIM < 0.80 means a bug") was set on full-data runs; full local v1 runs score about 0.86
pooled (`reports/loupe_mask_commitment_r8/report.md`). Healthy runs in the 20% / 40-epoch setup sit around the floor
(`reports/varnet_train_speed/eval.json`, pooled SSIM_Masked):

| Run (20% data, 40 epochs) | Pooled SSIM | knee-PDFS SSIM |
|---|---|---|
| control (12 cascades, Adam, instance norm), seeds 42 / 43 / 44 | 0.797 / 0.795 / 0.807 | 0.72 / 0.71 / 0.72 |
| Muon + LayerNorm (today's default recipe), seeds 42 / 43 | 0.812 / 0.813 | 0.73 / 0.73 |

So the 20% runs here (6 cascades, scored on full val) can land at 0.79 to 0.82 with nothing wrong. The CAIPI arm has no
earlier 20% measurement. A broken pipeline scores far lower: the 10%-of-an-epoch smokes of this experiment scored 0.49 to
0.51. A 0.75 floor still catches that.
