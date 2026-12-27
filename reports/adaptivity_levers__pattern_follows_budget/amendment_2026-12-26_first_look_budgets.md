# Amendment, 2026-12-26: First look sets the scans' budgets, not the ring profile

- **Decided by the user in chat, 2026-12-26:** "Sure", to switching `T2_follow_s42`'s budgets and early stop from the ring profile to
  First look, then opening its scores and running the early stop. This commit comes before the scores are opened.
- **Before** (`proposal.md`): both arms get the budgets of the `rings` predictor. The early stop reads the average gain over the five
  budgets from 20% to 25%, where `rings` puts most scans, and the loss at 12.5%.
- **Now:**
  - **Budgets, for both arms:** the T2 plan's First look (image SNR and three hold-out readouts, scan mean and worst slice), read from
    the control with the same seed. On the 227 test scans that is the T2 plan's frozen fit (`frozen_predictors.json` at `4738379`),
    unchanged. On the 200 predictor scans it is the same rule, fitted with one scan left out at a time.
  - **Early stop:** `T2_follow_s42` must gain at least 0.10 dB PSNR over `T2_range_s42`, averaged over the 200 predictor scans at the
    scans' own First look budgets, and lose no more than 0.05 dB at 12.5%.
  - The early stop as first frozen (average over 20% to 25%) is reported beside it and decides nothing.
- **Unchanged:** the arms, the success criteria on the test scans, both extra controls, the noise floor, and what a failed early stop
  means (seeds 43 and 44 are not trained, the test scans are not scored).

## What was known when this was decided

- **`T2_follow_s42`:** trained, and scored on the 200 predictor scans. Those scores have not been read, nor has anything the training
  run logged about quality after epoch 3 of 60. Its learned patterns have been looked at (last section).
- **The control:** all its results are known, on the predictor and on the test scans. The switch was first proposed on 2026-12-25,
  before the control was scored on the test scans.

## Why

The ring profile hardly follows what a T2 scan needs. On the 200 predictor scans its budgets correlate with the needed budget at 0.30 /
0.50 / 0.50 (seeds 42 / 43 / 44), against 0.81 / 0.81 / 0.84 for First look. With seed 42 it gives 80% of the scans between 20% and 25% of
k-space, where First look puts 24%. With `rings`, the two arms would have been compared at almost one budget, which does not answer the
question: does a pattern that follows the budget help when each scan gets its own?

## What it can cost

First look gives the scans less k-space, 17.6% on average against 21.2% (seed 42). That is closer to the middle of the range, where the
two learned patterns are blended and the gain is expected to be smaller. So the early stop is more likely to end the experiment here
than with `rings`.

## A caveat found since the proposal, without any score

The control's one learned pattern asks for 16.7% of k-space on average. Above that, its masks are filled up with samples in areas it had
learned to skip: at 25%, 34% of its samples lie right of the k-space centre, against 24% for `T2_follow_s42`. So part of any gain at large
budgets may come from avoiding that filler and not from following the budget. The gain at each of the 16 budgets is reported so that this
can be seen.
