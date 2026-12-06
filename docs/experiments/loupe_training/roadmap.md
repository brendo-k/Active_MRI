# LOUPE + VarNet training — Roadmap

Generated from [design.md](design.md) on 2026-11-20. Edit freely; the loop runs the first unchecked item whose dependencies are done.

## Awaiting verdict

(none)

## Next

- [ ] **5. Sampler parameterization × conditioning, then optimizer fixes** (week 2 of the plan) — proposal after item 4's
  Gate 1, which decides whether it runs and which arms it needs. Gate 1 read inconclusive at full data and B + C at 20%
  (`reports/loupe_training__seed_spread_r8/report.md`); which reading the proposal follows is the user's call
  - Screen at 20% data, 40 epochs, 3 seeds: free logits (LOUPE); a U-Net sampler with a constant input; the conv sampler
    with ACS input; a low-dimensional density family with a Poisson-disc draw. Fixes on the best parameterization: greedy
    initialization, exact-budget Plackett-Luce REINFORCE, slope/temperature annealing then a frozen-mask recon
    fine-tune, and the seed-averaged mask.
  - Code needed: slope annealing (parked on `exp/loupe_training__loupe_mask_commitment_r8`), the constant-input sampler,
    the density family, greedy initialization at 320×320, mask averaging.
  - Depends on: 4

- [ ] **2. Recon pretraining before joint LOUPE training** (user's hypothesis, 2026-11-23): does a VarNet pretrained on
  random masks, then trained jointly with LOUPE, beat `mixdecay` and the control at the same total epochs? 6 cascades,
  3 seeds, one platform.
- [ ] **3. Band vs regularisation**: `mixdecay` / `mix` against an early-stopped (or step-at-70) control, to split the band
  effect from the overfitting `mix` prevents.

## Later / unscheduled

- A larger recon lr grid (8e-3, 1e-2 and beyond) on more data (`reports/varnet_loupe_lr_schedule_r8/report.md`, Next steps 1).

## Done

- [x] **4. Seed-spread decomposition** (week 1 of the user's 2026-12-03 plan) — verdict: merged (2026-12-06)
  - Report: `reports/loupe_training__seed_spread_r8/`
  - Branch: `exp/loupe_training__seed_spread_r8` @ 8bc2d50
  - Result: joint seed range 0.055 dB at full data, 0.053 dB at 20%. Gate 1 inconclusive at full data (mask rows 0.064 dB
    apart in 3/3 VarNet seeds, F 5.19 < 6.94; VarNet share 0.52), B + C at 20%. A same-seed CAIPI repeat scored 0.26 dB
    above its twin at full data (cause untested). The `caipi_2d` trainer fix and the seed-spread scorer are on `main`.
  - Design change: none

- [x] **1. Mask commitment** — verdict: merged, options only (2026-11-23)
  - Report: `reports/loupe_mask_commitment_r8/`
  - Branch: `exp/loupe_training__loupe_mask_commitment_r8` @ b25a8d1
  - Result: clamp does not keep the band; `mixdecay` keeps it in 3/3 seeds, +0.064 dB (bar +0.10); control overfits at 150
    epochs and `mix` does not. `mix` and `mixdecay` are options on `main`; clamp and anneal parked on the branch.
  - Design change: decision 2

- [x] **0. Recon lr × schedule** — verdict: parked (2026-11-17)
  - Report: `reports/varnet_loupe_lr_schedule_r8/`
  - Branch: `exp/varnet_loupe_lr_schedule_r8` @ 2e6e37f (parked; report on main f550c15)
  - Design change: decision 1
