# Does a LOUPE map routed by the acquired k-space extent capture SeqMRI's lead on the Aera 198-line FLAIR protocol? (proposal, 2026-12-15)

| | |
|---|---|
| Status | **Frozen 2026-12-15** as the first commit on `exp/multistep_adaptivity__extent_routed_loupe`. Step E2 of the plan the user approved on 2026-12-14, revised by E1's result. The user's go-ahead on 2026-12-15 was "Yes try E2". The agent filled in the numeric criteria below; they are fixed from this commit on. |
| `main` | `184d019` (E1 squash). It is two commits ahead of `origin/main` and not pushed: the push waits on the user's SSH agent. |
| Type | Training: 6 runs on CoreHPC, then scoring. |

- **Topic:** `multistep_adaptivity__extent_routed_loupe`
- **Branch:** `exp/multistep_adaptivity__extent_routed_loupe`
- **Report:** `reports/multistep_adaptivity__extent_routed_loupe/`
- **Line:** multistep_adaptivity, roadmap item 2 ("Header-routed LOUPE against F on the 1.5 T scans"). This is also AGENTS.md
  roadmap step 1 (header routing; "bounds of support").

## Run names

| Name | What it is |
|---|---|
| `L_shared_s<seed>` | The control. LOUPE (`loupe_2d`) with one learned probability map for every scan: the Stage 1 `L_white` recipe, retrained at this branch's run state. |
| `L_route_s<seed>` | The experiment. LOUPE with two independent maps. Each slice picks one from its acquired k-space extent (rule below). |
| `F_white_s42` | Reference only, not retrained. 4-step SeqMRI (`seqmri_2d`): each step's sampler sees the k-space acquired so far. From Stage 1 of `exp/multistep_adaptivity__spaced_deterministic_draw`. |
| `L_white_s42..44` | Reference only. Stage 1 LOUPE, seeds 42–44, same branch. |

"white" means an independent coin flip per k-space location (`selection=bernoulli`). Both new arms use it.

## Question

E1 (`reports/multistep_adaptivity__phase_fov_geometry/report.md`) found the following.

- **Where the lead is.** F's lead over LOUPE is one acquisition protocol: 1.5 T Aera, site 202, AXFLAIR, 198 of 264
  phase-encode lines, 640 readout. On all 40 val volumes (seed 42, 4 coin-flip draws), `F_white_s42 − L_white_s42` is:

  | Volumes | F − L, dB |
  |---|---|
  | each of the six Aera 198-line val volumes | +0.62, +0.65, +1.01, +1.28, +1.31, +1.38 |
  | the six together (93 slices) | **+1.03** |
  | the other 34 volumes | +0.015 |

- **Why that protocol.** It is the only one whose coil k-space carries more energy right of the centre column (23 of 23
  local site-202 Aera 640-readout files; 0 of 137 other files). LOUPE's single map puts 85% of its samples on the left.
- **What F keys on.** F keys on the acquired extent, not the data:
  - a conjugate flip of the data (sides swapped, extent kept) leaves F's right share at 0.67;
  - cropping any 640-readout scan to 198 columns sends F right (0.10 → 0.70).

  So F has learned a protocol rule, not per-scan content adaptivity.

The question: **if a static LOUPE gets one map for this protocol, chosen from the same extent F reads, does it recover
F's lead?** If it does, F's advantage on this data is routing, which a scanner can do from the header. If it does not,
part of F's lead is something a fixed per-protocol map cannot express.

## Design

**Route rule.** It is frozen here, read from the slice's own k-space, and needs no header or label.

- The acquired region is the per-pixel mask `valid = Σ_coils |k| > 0`, from the model's `_valid_kspace_mask`, which the
  sampler already receives.
- **Route 1:** the acquired columns span exactly 198 phase-encode columns AND the acquired rows span exactly 320
  readout rows. The span is (last − first + 1) of the columns or rows that hold any acquired point. A 640 readout fills
  320 rows after the loader drops the 2× oversampling; a 512 readout fills 256.
- **Route 0:** everything else.
- In the local manifest only the Aera 198-line 640-readout protocol has 198 lines. Tier F train holds 51 such volumes
  (814 of 5,376 slices, 15%); val and test hold 6 each.
- The route does not use `condition_name` or the dataset's labels. The val dev/holdout halves, the scorer's bootstrap
  strata and Stage 1's dev-half slice hash therefore stay unchanged.

**Model.**
- `L_route` uses LOUPE's existing per-class maps (`ProbMask(num_conditioning_classes=2)`): two independent logit maps,
  both started from uniform noise, the user's default for LOUPE.
- The route index replaces the class label inside the sampler. Nothing else changes:
  - the VarNet is shared;
  - same budget (12.5% of acquired k-space);
  - same 10 × 10 centre;
  - same coin-flip draw.
- There is no shared map plus offset: a shared map would commit left early on the 85% left-heavy majority, and the route
  offset would have to fight it.

**Arms.**
- `L_shared_s{42,43,44}` and `L_route_s{42,43,44}`: 6 runs, both arms trained fresh at the same run state.
- Recipe: Stage 1's `L_1_s<seed>_fscr1_tF`:
  - tier F (339 train volumes);
  - 6 × 18 VarNet, Muon + LayerNorm;
  - 100 epochs, lr 1e-3 dropped × 0.1 at epoch 90;
  - R = 8 of the acquired extent;
  - `datasets.val_half=dev` for training-time validation.
- A shuffled-route twin is not run. Criterion 2 below tests the "two maps are just more parameters" reading directly:
  route 0 holds 85% of the data, so it should score like `L_shared`.

## Data and scoring

Each run is scored by `scripts/eval/eval_multistep_adaptivity.py score` on its last checkpoint (epoch 99):

- draw seeds 1–8;
- no swap or sensitivity probes;
- inside the trainer's apodized metric mask;
- on the **val split**: all 40 FLAIR val volumes (`--val-half all`, 605 scored slices, 93 of them Aera 198-line);
- on the **test split**: the 40 FLAIR test volumes of the local manifest, never scored by any model before
  (`--val-split test`, a new scorer option; 6 Aera 198-line volumes).

The references `F_white_s42` and `L_white_s42..44` are rescored by the same scorer on both splits.

Strata:

| Stratum | Rule | Val volumes | Test volumes |
|---|---|---|---|
| `route1` | 198-line, 640-readout (route 1) | 6 | 6 |
| `other` | everything else | 34 | 34 |

Per-scanner tables (scanner, field, coils, readout) are reported beside the pooled numbers.

## Readouts

- **PSNR / SSIM / NMSE.** Per slice, paired across arms on the same slices and draw seeds. Per-stratum means use a 95%
  bootstrap CI over volumes (10,000 resamples); the seed mean averages the three seeds' paired differences.
- **Right share.** For each final mask, the fraction of samples right of the centre phase-encode column (column > 160),
  counting only samples outside the 10 × 10 centre and inside the acquired region. Reported per arm and stratum. For
  `L_route`, the share of each route's own map is also given.
- **Training curves:** train loss and val PSNR per epoch, for all 6 runs.

## Noise floor

- **Seed spread.** Stage 1 `L_white` on the 3 dev Aera 198-line volumes spans 0.10 dB over seeds 42–44 (31.16–31.26 dB),
  and `L_blue` spans 0.13 dB. Pooled over the 20 dev volumes, `L_white` spans 0.05 dB (33.33–33.38 dB).
- **Paired contrast.** A paired `L_route − L_shared` contrast with 3 seeds per arm should be resolved to roughly ±0.1 dB
  on `route1`.
- **Coin-flip draw noise** is averaged over 8 draw seeds.

## Expected outcomes

- **Route 1 map.** It moves right: right share 0.5–0.75 (F_white: 0.71 on these volumes).
- **`route1` contrast.** `L_route − L_shared` is +0.4 to +1.0 dB on `route1` (F − L is +1.03). It could be smaller,
  because:
  - route 1's map trains on 15% of the slices;
  - the shared VarNet must serve masks on both sides.
- **`other` contrast.** Within ±0.05 dB on `other`.
- **Test split.** Same direction and similar size on `route1`.

## Success criteria (decided now)

| # | Readout | Pass | Inconclusive | Fail |
|---|---|---|---|---|
| 1 (primary) | `L_route − L_shared`, val `route1` (6 volumes), seed mean | ≥ +0.40 dB, CI above 0, and > 0 in 3 of 3 seeds | +0.15 to +0.40 dB, or CI includes 0, or < 3 seeds > 0 | < +0.15 dB |
| 2 (no harm) | `L_route − L_shared`, val `other` (34 volumes), seed mean | ≥ −0.05 dB | −0.10 to −0.05 dB | < −0.10 dB |
| 3 (mechanism) | Right share of `L_route` masks on val `route1` | ≥ 0.5 in 3 of 3 seeds | 0.3–0.5 | < 0.3 (routing did not move the side) |
| 4 (confirmation) | `L_route − L_shared`, test `route1` (6 volumes), seed mean | ≥ +0.25 dB and > 0 in 3 of 3 seeds | +0.10 to +0.25 dB | < +0.10 dB |

Also reported, without criteria:
- the fraction of F's lead recovered on `route1`: (`L_route − L_shared`) against (`F_white_s42 − L_white_s42`).
  F has one seed and was trained at another run state, so this is descriptive.
- `L_route − F_white_s42` on `route1`.
- pooled contrasts on all 40 volumes of each split.

Implementation checks block the analysis, not the results:
- **Route census.** The route rule, run on one slice of every local FLAIR file (160: train S, val, test), agrees with the
  manifest's `acq_lines` / `readout` with 0 mismatches. The same check runs on CoreHPC over all tier F train files.
- **Realised fraction** within ±0.002 of 0.125 for every scored run.
- **Pooled SSIM** ≥ 0.80.
- **Platform check.** The E2 scorer reproduces Stage 1's CoreHPC dev-half score of `L_white_s42` within 0.02 dB pooled.

**What the outcomes mean.**
- **1 and 3 pass:** F's advantage on this data is protocol routing that a static per-protocol map captures. The next
  steps are header-routed LOUPE for anatomy and coil count (roadmap step 1), and seeking content adaptivity on data
  without this confound.
- **3 passes and 1 fails:** the map moved right but the gain did not follow. Then the shared VarNet, or route 1's small
  share of training data, limits a routed static mask. A follow-up would give route 1 its own VarNet, or balance routes
  per batch.
- **3 fails:** route 1's map did not learn the right side from 15% of the data. That is a training problem, not evidence
  against routing.
- **2 fails:** two maps cost the majority. Read this against criterion 1 before recommending routing.

## Compute

- **Training:** CoreHPC, 6 × one RTX PRO 6000 at about 4.2 h each (Stage 1 L runs took 4.2 h), submitted in parallel.
  Each job scores its own run after training, on the val and test splits.
- **References:** one scoring job per reference run on CoreHPC (`F_white_s42`, `L_white_s42..44`) on both splits.
- **Local:** smoke tests on GPU 0 only.
- **CPU census:** one job on CoreHPC (sbatch).
