# Addendum 2026-12-03: the 20% replicate runs on the lab server

**Status: approved by the user on 2026-12-03, before any run of this experiment started.**

## What changes

The 16 `_p20` runs (J ×3, C ×3, C_s42_rep, F 3×3) and their scoring move from CoreHPC's RTX PRO 6000 to the lab server
(yippee): two RTX A6000 cards (GPUs 0 and 1), one run per card at a time. Their CoreHPC jobs, 3385089–3385104, are
cancelled. The full-data runs stay on CoreHPC.

Nothing else changes:
- **Training code and arguments:** training runs from a clean clone of run state 6b6d27a, through the same `train.sbatch`
  and `common.sh` arm arguments. `LAB_SERVER_TEST=1` only points the knee data root at the lab server's copy of the same
  files.
- **Data:** the files were checked on the lab server on 2026-12-03, all on local disk and all readable:
  - the 20% train set is 32 volumes and 772 slices;
  - the scoring val set is full local v1 val, 80 volumes and 1,938 slices.
- **Everything else:** the seeds, the recipe, the scoring and the gate criteria are as in the proposal and the SSIM
  addendum.

`run_local_queue.sh` runs the arms back to back on each card and reruns a crashed arm once, in full. Once all 16 have
finished, it scores the 20% runs.

## Why

At 2026-12-03 23:05 the estimated start of the CoreHPC validation job had moved to 2026-12-06 07:04, from 2026-12-04
02:31. All 14 RTX PRO 6000 cards were allocated, and no training job can start before validation ends.

On two A6000s the 20% replicate takes roughly 8 to 10 hours. Its Gate 1 readout therefore arrives days earlier, and the
CoreHPC queue holds only the full-data runs.

## What it means for the analysis

Each operating point still runs on one card type, so each scale's Gate 1 readout is unaffected.

Comparisons across the two scales, such as the seed spread at 20% versus full data, now also cross hardware: A6000 versus
RTX PRO 6000. The report says so.

Run-to-run nondeterminism (C_s42_rep vs C_s42) is measured on each platform separately.
