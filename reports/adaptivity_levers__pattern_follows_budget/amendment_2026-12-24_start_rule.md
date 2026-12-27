# Amendment, 2026-12-24: when this experiment may start

- **Decided by the user in chat, 2026-12-24.** The T2 plan's results were still unopened on CoreHPC, with no connection to it since that
  morning.
- **Before** (`proposal.md`, "Start"): only if the T2 plan's go/no-go passes.
- **Now:** `T2_follow_s42` may also start if the T2 plan's *First look* misses its 2-point bar (criterion 1b) and *SNR only* or `rings`
  reaches it. Both are measured the way criterion 1b is: `T2_range_s42`, the 200 predictor scans, one scan left out at a time, at least 2
  points of k-space saved against the fixed budget, pass rate at most 2 points lower.
- **Still needs a new decision by the user:** none of the three reaches the bar, or the perfect rule saves less than 5 points (criterion 1a).

**Why:** both arms get the same budgets whichever predictor would be good enough for a scanner, so the T2 plan's choice of predictor does
not touch the comparison made here. Three chances make the bar easier to pass by luck, so passing it says nothing about any predictor; what
this experiment claims rests on its own criteria on the 227 test scans.

**What it can cost:** if the T2 plan stops at its go/no-go, it does not train its seeds 43 and 44. This experiment would then need them as
its control, so four runs of about 5.6 hours would follow a passed early stop instead of two.

Nothing else in the proposal changes: the arms, the budgets (still from `rings`), the success criteria and the early stop.
