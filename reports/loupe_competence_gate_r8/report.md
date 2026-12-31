# Does a competence-gated flat-mask rate beat a linear clock for joint LOUPE + VarNet? (R=8, never run)

| | |
|---|---|
| Code | run state `043d5ba` (loupe_competence_gate_r8: set the flat-mask rate from a no-gradient ranking probe); branch `exp/loupe_training__loupe_competence_gate_r8` |
| Runs | none: no run was launched |
| Results | none |

**Status: parked, never run.** Verdict (user, 2026-12-30): park, closed together with the other experiments still waiting for a verdict.
Branch: `exp/loupe_training__loupe_competence_gate_r8` @ `9035c71`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-loupe_training__loupe_competence_gate_r8 exp/loupe_training__loupe_competence_gate_r8`

## Question

`proposal.md` (approved 2026-11-24, frozen at `9824d98`): does setting the flat-mask batch rate from whether the current VarNet can tell the learned LOUPE
mask from a random one beat the linear clock `mixdecay` (0.25 falling to 0 over epochs 0-30) at the same epochs? Full local v1 FLAIR + knee, R=8,
6 x 18 VarNet, 100 epochs, seeds 42-44, 6 runs.

## What exists

Run state `043d5ba` adds `sampler.flat_mask_schedule` (`constant` | `linear` | `competence`) and the gate's knobs (`flat_mask_eps_max`, `flat_mask_eps_min`,
`flat_mask_gap_temperature`, `flat_mask_gap_margin`, `flat_mask_gap_ema`, `flat_mask_probe_batches`) to `configs/config.yaml` and the trainer, with
10 tests in `tests/test_flat_mask_schedule.py`. None of the 6 runs was launched, so there are no results and no manifest.

## Conclusions

Nothing was measured. The LOUPE baseline has changed since the proposal: blue-noise draws (2026-12-15), then the one-shot `kernel_halftone`
draw (2026-12-28), and `mixdecay` is not a default. A rerun therefore needs a new proposal against the current baseline, not this frozen one.
