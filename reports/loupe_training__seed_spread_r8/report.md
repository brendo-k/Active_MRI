# Where does the seed spread of joint LOUPE + VarNet come from? (R=8, 2026-12-04)

| | |
|---|---|
| Code | results produced at `9cedfb8` (loupe_training__seed_spread_r8: run state 2, lab-server queue for the 20% replicate, scoring and Gate 1 summary); branch `exp/loupe_training__seed_spread_r8` |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 32 checkpoint directories under `checkpoints/` (untracked; names, overrides, wandb ids in `manifest.json`) |
| Results | 16 files next to this report, hashed in `manifest.json` |
| Reproduce | `bash run.sh` from the repo root |
| Code drift | changed after the results were produced: `scripts/diagnostics/seed_spread_r8_scorer_crosscheck.py` |

- **Branch**: `exp/loupe_training__seed_spread_r8`.
  - Proposal frozen at `d34784a`.
  - Training at run state `6b6d27a`; all 32 runs record it, with a clean tree.
  - Scoring at run state `9cedfb8`.
  - Run state `a23ea04` adds only `scripts/diagnostics/seed_spread_r8_scorer_crosscheck.py`. The two check files, `scorer_crosscheck_p20.json` and `same_draws_p20.txt`, were produced there on 2026-12-05. That is why the provenance block lists the script under Code drift.
  - `main` cites the branch tip after the results commit.
- **Status: merged 2026-12-06** (human verdict). `main` gains the `caipi_2d` trainer fix and this experiment's scripts; no defaults change.
- **Addenda**, both accepted before any run started:
  - `addendum_2026-12-03_p20_ssim_guard.md`: a pooled-SSIM floor of 0.75 for the 20% runs, 0.80 at full data.
  - `addendum_2026-12-03_p20_lab_server.md`: the 20% runs and their scoring moved from CoreHPC to the lab server's RTX A6000s.
- **Jobs:** job IDs, timings and the lab-server queue are in `jobs.txt`. All 32 runs reached their last epoch on the first attempt.

### Proposal vs outcome (Gate 1, frozen in `proposal.md`)

| Criterion | Full data (100 epochs, CoreHPC RTX PRO 6000) | 20% data (40 epochs, lab-server RTX A6000) |
|---|---|---|
| Validity guards: SSIM floor, frozen p, same draws, CAIPI fraction, recorded commit | all met | all met |
| A1: best minus worst mask row ≥ 0.05 dB | **met**: 0.064 (CI 0.047–0.080) | not met: 0.013 (0.006–0.028) |
| A2: best row beats worst under 3/3 VarNet seeds | **met** (mask 42 > mask 44 under v42, v43, v44) | not met |
| A3: mask F(2, 4) ≥ 6.94 | not met: 5.19 (p 0.077) | not met: 0.12 (p 0.89) |
| **A, mask quality differs** | not met | not met |
| B1: mean pixel-band correlation < 0.8 | met: 0.134 | met: 0.057 |
| B2: mean smooth-band correlation ≥ 0.9 | met: 0.977 | met: 0.989 |
| C: VarNet-seed + residual share ≥ 2/3 | not met: 0.52 (0.38–0.71) | met: 1.00 |
| Too small: J range < 0.05 dB | no: 0.055 (0.037–0.071) | no: 0.053 (0.027–0.101) |
| Inconclusive: A1 met, A2 or A3 not | **yes** (A3) | no |
| Inconclusive: CIs cover both A and B/C | **yes**: the gap CI straddles 0.05 and the share CI straddles 2/3 | no |
| **Reading by the frozen rule** | **Inconclusive**: B's criteria hold, C is not met | **B + C** |

### Verdict and recommendation

The human verdict (2026-12-06): merge. The agent's recommendation follows as it was written before the verdict.

The measurement is complete and every validity guard passed. What is open is the story at full data.

By the loop's convention an inconclusive gate parks the branch. Parking would leave the one-line `caipi_2d` trainer fix in run
state `6b6d27a` off `main`, where every `caipi_2d` run still crashes at start. The two options:

- **Merge** (the agent's recommendation). One commit on `main` carries:
  - the scorer with swap scoring and the Gate 1 summary;
  - the launch scripts;
  - the `caipi_2d` fix;
  - this report.

  Week 2 needs the scorer and these noise-floor numbers whichever reading is taken.
- **Park.** The report goes to `main` with the branch hash, and the `caipi_2d` fix goes through its own small branch.

## Question

Rerunning joint LOUPE + VarNet training with a new seed changes PSNR. This experiment splits that change into three parts:
- **mask quality:** a different mask that is better or worse;
- **VarNet training noise;**
- **run-to-run nondeterminism.**

It also asks whether masks from different seeds sample the same k-space locations. Every mask comparison in this repo is judged against this spread (AGENTS.md).

Conventions:
- Units are pooled PSNR in dB on full local v1 val, unless stated otherwise.
- "Mask m" is the final probability map of joint run `J_s<m>`.
- CIs are bootstrap 95% intervals over val volumes.

## Runs compared

Common recipe:
- E2E VarNet, 6 cascades × 18 channels, Muon + LayerNorm, batch 16, recon lr 1e-3 with a ×0.1 step.
- R=8 with `sampler.budget_over=acquired`, 320×320, 10×10 pre-selected centre.
- Seeds 42 / 43 / 44.
- Learned masks: `loupe_2d`, uniform-noise start (`loupe_vd_init_power=0`), slope 10, mask lr 1e-3, one shared mask.
- CAIPI: `caipi_2d` 2×4 lattice, cut to each slice's acquired region.
- F runs copy `J_s<m>`'s logits into all three condition slots (`fixed_mask_checkpoints`, `anatomy_conditioning=true`), freeze them, and train a fresh VarNet with seed v. Their config differs from the J run only in those two settings, the unused mask lr and the seed.

Checkpoints: `checkpoints/ssr8_<run>` links to `/export/scratch/bkadota/loupe_training__seed_spread_r8/runs/<run>` on the lab
server. The full-data originals are in `~/scratch/loupe_training__seed_spread_r8/runs` on CoreHPC.

| Group | Runs | Data, epochs | Platform | Pooled PSNR, own mask (dB) | Pooled SSIM |
|---|---|---|---|---|---|
| J, joint | `J_s42`, `J_s43`, `J_s44` | 160 volumes, 100 epochs (step 90) | CoreHPC RTX PRO 6000 | 33.796–33.851 | 0.8621–0.8627 |
| C, CAIPI | `C_s42`, `C_s43`, `C_s44` | same | same | 30.984–31.036 | 0.8216–0.8224 |
| C repeat | `C_s42_rep` (identical to `C_s42`) | same | same | 31.244 | 0.8257 |
| F, frozen mask × fresh VarNet | `F_m<m>_v<v>`, 9 runs | same | same | 33.749–33.883 | 0.8615–0.8633 |
| J, 20% | `J_s4*_p20` | 32 volumes, 40 epochs (step 36) | lab-server RTX A6000 | 32.726–32.779 | 0.8473–0.8490 |
| C, 20% | `C_s4*_p20` | same | same | 29.070–29.204 | 0.7874–0.7902 |
| C repeat, 20% | `C_s42_rep_p20` | same | same | 29.108 | 0.7871 |
| F, 20% | `F_m*_v*_p20`, 9 runs | same | same | 32.476–32.646 | 0.8450–0.8461 |

Knee-PDFS SSIM of the J runs is 0.784 at full data and 0.774–0.776 at 20% (the known open issue).

## Methods

1. **Training.** Each operating point has 16 runs: J ×3, C ×3, `C_s42_rep`, and F 3×3. They ran through
   `scripts/launch/hpc/loupe_training__seed_spread_r8/train.sbatch` at `6b6d27a`:
   - full data as CoreHPC jobs 3385073–3385088, after validation job 3385072;
   - the 20% runs back to back on lab-server GPUs 0 and 1 (`run_local_queue.sh`).

   Each F run started only after its J run had reached its last epoch.
2. **Scores** (`scripts/eval/seed_spread_r8_score.py`). Each run is scored from `last_model.pt` on full local v1 val (80 volumes, 1,938 slices):
   - inside the apodized metric mask, with data range = slice max;
   - averaged over the same two seeded mask draws (1234, 4321);
   - pooled and per condition.

   Each J and F network is also scored on the two J masks it did not train on (the swap): 16 own-mask and 24 swap scores per operating point. The per-slice computation is that of `varnet_train_speed_eval.score`, the scorer the proposal names. Full data was scored on CoreHPC (job 3403949) and the 20% runs on the lab server.
3. **Mask agreement** (`scripts/plots/seed_spread_r8_masks.py`). The three J masks are compared on p = sigmoid(slope × logit),
   inside the acquired extent and outside the pre-selected centre:
   - Pearson correlation of p, unsmoothed, in the smooth band (normalized 4 px Gaussian blur) and in the pixel band (the rest);
   - Dice of the top-k binarized masks, with k = each map's expected sample count;
   - for comparison, the Dice of two independent draws from one map, and chance (the sampling density);
   - the radial profile;
   - the right-band count (expected samples in the right k-space band; `reports/loupe_mask_commitment_r8/report.md`).
4. **Decomposition and gate** (`scripts/eval/seed_spread_r8_summary.py`).
   - **Ranges and SDs** over the J and C seeds.
   - **Nondeterminism** = |`C_s42_rep` − `C_s42`|.
   - **The F grid** as a two-way layout (3 masks × 3 VarNet seeds, one run per cell). It gives the mask, VarNet-seed and residual variance components; negative estimates are set to 0.
   - **VarNet share** = (VarNet-seed + residual) / total.
   - **Co-adaptation** = `J_s<m>` minus the mean of F row m.
   - **Swap** for a mask pair (a, b) = score on a minus score on b, averaged over the 4 networks trained on the third mask (`J_s<c>` and `F_m<c>_v*`).

   CIs come from a bootstrap over val volumes.
5. **Guards** (`scripts/diagnostics/seed_spread_r8_checks.py`; `guards_<scale>.txt`).
   - **frozen:** each F run's three slots are bit-identical to its J run's mask.
   - **caipi-fraction:** on 32 val slices, the realised fraction of the acquired region is within 1/8 ± 0.01, with no samples outside it.
   - **run-info:** commit `6b6d27a` with a clean tree.

   The SSIM floor is applied in the summary.
6. **CAIPI training curves.** `TrainLoss` (every epoch) and `ValLoss` (L1 on full val, every 5 epochs) come from each run's
   `checkpoints/ssr8_<run>/train_sequential.log`, written by `train.py`.

## Results

### 1. Validity

| Guard | Full data | 20% |
|---|---|---|
| Pooled SSIM ≥ floor (0.80 full, 0.75 at 20%) | 16/16 (0.822–0.863) | 16/16 (0.787–0.849) |
| F p bit-identical to its J mask, 3 slots | 9/9 | 9/9 |
| Same mask, same draws on every network | validation job 3385072 (smoke checkpoints) | same, plus a J and an F network sharing one mask (Caveats) |
| CAIPI fraction 1/8 ± 0.01, none outside | 4/4 (0.1259–0.1266) | 4/4 (0.1259–0.1266) |
| Recorded commit `6b6d27a`, clean tree | 16/16 | 16/16 |

### 2. Spread

| Readout (dB) | Full data | 20% |
|---|---|---|
| J range, 3 seeds | 0.055 (0.037–0.071) | 0.053 (0.027–0.101) |
| J SD | 0.028 (0.020–0.037) | 0.029 (0.014–0.053) |
| C range, 3 seeds | 0.052 (0.037–0.071) | 0.134 (0.104–0.164) |
| C SD | 0.027 (0.020–0.036) | 0.067 (0.053–0.083) |
| Nondeterminism, \|`C_s42_rep` − `C_s42`\| | **0.260** (0.230–0.290) | 0.027 (0.015–0.039) |
| VarNet SD within F rows | 0.030 (0.025–0.037) | 0.059 (0.040–0.082) |

Across seeds, the joint spread is about 0.05 dB at both operating points. At full data the one same-seed repeat differs by
five times that.

### 3. The frozen-mask grid (pooled PSNR, dB)

| Mask \ VarNet seed | v42 | v43 | v44 | Row mean |
|---|---|---|---|---|
| m42, full | 33.858 | 33.857 | 33.883 | **33.866** |
| m43, full | 33.828 | 33.828 | 33.841 | 33.833 |
| m44, full | 33.749 | 33.812 | 33.845 | 33.802 |
| m42, 20% | 32.629 | 32.476 | 32.572 | 32.559 |
| m43, 20% | 32.579 | 32.542 | 32.554 | 32.558 |
| m44, 20% | 32.646 | 32.530 | 32.538 | **32.571** |

| Variance components (dB²) | Full data | 20% |
|---|---|---|
| Mask | 0.0008 (0.0004–0.0014) | 0 (0–0) |
| VarNet seed | 0.0003 (0.0001–0.0007) | 0.0022 (0.0008–0.0043) |
| Residual | 0.0006 (0.0004–0.0008) | 0.0013 (0.0005–0.0028) |
| VarNet share | 0.52 (0.38–0.71) | 1.00 (1.00–1.00) |
| Mask F(2, 4), p | 5.19 (CI 2.92–8.18), 0.077 | 0.12 (CI 0.02–0.64), 0.89 |

- **Full data:** the row means rank m42 > m43 > m44, and m42 beats m44 under every VarNet seed (under v44, m43 and m44 swap places: 33.841 vs 33.845). The mask term is the largest variance component, but its F misses 6.94 with 4 residual degrees of freedom.
- **20%:** the rows are flat. The mask component is estimated at zero, and the share of 1.00 comes from that truncation, not from a measured 100%.

### 4. Mask agreement

| | Full data | 20% |
|---|---|---|
| Correlation of p, unsmoothed | 0.567 | 0.628 |
| Smooth band | 0.977 | 0.989 |
| Pixel band | 0.134 | 0.057 |
| Top-k Dice between seeds | 0.536 | 0.537 |
| Dice of two draws from one mask (m42 / m43 / m44) | 0.628 / 0.629 / 0.649 | 0.525 / 0.519 / 0.520 |
| Chance = density (m42 / m43 / m44) | 0.128 / 0.129 / 0.129 | 0.138 / 0.136 / 0.136 |
| Radial profile, max \|difference\| | 0.029 | 0.027 |
| Expected samples inside 48 px (m42 / m43 / m44) | 3,662 / 3,744 / 3,766 | 4,439 / 4,399 / 4,413 |
| Right-band count (m42 / m43 / m44) | 417 / 467 / **20** | 356 / 354 / 349 |

The seeds' masks agree in density and radial profile and are nearly uncorrelated in pixel detail at both operating points.

- **Full data:** two seeds' masks overlap less than two draws from one mask (0.536 vs 0.63–0.65). Mask 44 has lost the right band, and it is the worst F row.
- **20%:** the two overlaps are about equal, and all three masks keep the band.

### 5. Swap: two masks on the networks trained on the third

| Pair (a − b) | Networks | Full data | 20% |
|---|---|---|---|
| m42 − m43 | 4 trained on m44 | +0.040 (0.032–0.048); 4/4 > 0 | −0.013 (−0.036 to +0.010); 1/4 > 0 |
| m42 − m44 | 4 trained on m43 | +0.076 (0.059–0.092); 4/4 > 0 | −0.045 (−0.051 to −0.039); 0/4 > 0 |
| m43 − m44 | 4 trained on m42 | +0.052 (0.035–0.069); 4/4 > 0 | −0.070 (−0.094 to −0.046); 0/4 > 0 |

- **Full data:** the swap ranks the masks as the F grid does (42 > 43 > 44), free of VarNet-seed noise.
- **20%:** networks trained on another mask handle m44 best. Networks trained on each mask erase that difference (Results 3), so at 20% the masks differ in how a foreign network copes with them, not in quality once trained on.

### 6. Joint vs frozen: co-adaptation

| Co-adaptation, J_s<m> − mean of F row m (dB) | Full data | 20% |
|---|---|---|
| m42 | −0.015 (−0.026 to −0.003) | +0.220 (0.179–0.266) |
| m43 | −0.021 (−0.028 to −0.015) | +0.168 (0.137–0.204) |
| m44 | −0.006 (−0.017 to +0.006) | +0.161 (0.130–0.191) |

| J network on mask (pooled PSNR, dB) | m42 | m43 | m44 |
|---|---|---|---|
| `J_s42`, full | **33.851** | 33.813 | 33.767 |
| `J_s43`, full | 33.830 | **33.811** | 33.755 |
| `J_s44`, full | 33.694 | 33.649 | **33.796** |
| `J_s42_p20` | **32.779** | 32.632 | 32.716 |
| `J_s43_p20` | 32.643 | **32.726** | 32.688 |
| `J_s44_p20` | 32.695 | 32.714 | **32.732** |

- **20%:** a jointly trained VarNet beats fresh VarNets trained on its frozen final mask by 0.16–0.22 dB. Even on a mask it never saw, it scores 32.632–32.716, above every F row mean (32.558–32.571).
- **Full data:** that advantage is gone. Co-adaptation is −0.02 to +0.01 dB, and all six foreign-mask J scores are below the F row of the same mask.

### 7. By condition (exploratory; the gate reads pooled)

| Condition | Mask gap (dB), best / worst | 3/3 | Mask F (p) | VarNet share | Nondeterminism (dB) |
|---|---|---|---|---|---|
| brain, full | 0.027, 42 / 44 | no | 0.66 (0.57) | 1.00 | 0.220 |
| knee-PD, full | 0.094, 42 / 44 | yes | 7.46 (0.045) | 0.37 | 0.377 |
| knee-PDFS, full | 0.068, 42 / 44 | yes | 15.6 (0.013) | 0.27 | 0.178 |
| brain, 20% | 0.039, 44 / 43 | yes | 3.80 (0.12) | 0.83 | 0.045 |
| knee-PD, 20% | 0.027, 43 / 42 | no | 0.10 (0.90) | 1.00 | 0.033 |
| knee-PDFS, 20% | 0.013, 44 / 43 | no | 0.08 (0.92) | 1.00 | 0.005 |

At full data the mask ranking comes from the knee conditions, and the CAIPI repeat scores above its twin in every condition.
At 20% it scores slightly below its twin in every condition.

### 8. The CAIPI repeat (full data, training logs)

| | `C_s42` | `C_s42_rep` | `C_s43` | `C_s44` |
|---|---|---|---|---|
| TrainLoss, epoch 1 | 0.06065 | 0.06063 | 0.05917 | 0.05995 |
| ValLoss, epoch 5 | 0.03635 | 0.03554 | 0.03558 | 0.03600 |
| ValLoss, epoch 10 | 0.03445 | 0.03350 | 0.03359 | 0.03370 |
| ValLoss, epoch 25 | 0.03307 | 0.03222 | 0.03257 | 0.03284 |
| ValLoss, epoch 50 | 0.03257 | 0.03175 | 0.03246 | 0.03267 |
| ValLoss, epoch 75 | 0.03284 | 0.03187 | 0.03255 | 0.03266 |
| ValLoss, epoch 100 | 0.03292 | 0.03212 | 0.03268 | 0.03287 |
| TrainLoss, epoch 100 | 0.02259 | 0.02248 | 0.02250 | 0.02265 |
| Score, pooled PSNR (dB) | 30.984 | **31.244** | 31.036 | 31.022 |

`C_s42` and `C_s42_rep` ran with the same resolved config, seed and code on the same node. Their Slurm logs differ only in the
logged metrics. Their epoch-1 train losses differ by 0.00002, while different seeds differ by 0.0007–0.0015.

At every validation from epoch 5 to epoch 100, the repeat's validation loss is lower than its twin's and lower than every
other CAIPI run's. The full log has a `ValLoss` line every 5 epochs.

### 9. Expected vs observed

| Proposal expectation | Observed |
|---|---|
| J pooled PSNR 33.8–33.9 dB at full data | 33.796–33.851 |
| SSIM about 0.86 pooled, 0.78 on knee-PDFS | 0.862–0.863 pooled; 0.784 knee-PDFS |
| CAIPI below LOUPE | 31.0–31.2 vs 33.8 dB (full); 29.1–29.2 vs 32.7 dB (20%) |
| J range 0.03–0.10 dB at full data | 0.055 |
| Mask factor not significant at full data | not significant (F 5.19, p 0.077), but the gap and sign conditions are met |
| Pixel band 0.5–0.6, smooth band ≥ 0.9 | pixel band 0.134 / 0.057, below the prediction (it carried over the earlier unsmoothed correlations; the unsmoothed values here are 0.567 / 0.628); smooth band 0.977 / 0.989 |
| B and C at full data | B's criteria hold; C not met (0.52); reading inconclusive |
| A large spread at 20% data (from earlier small-data runs) | not seen: 0.053 dB |
| Nondeterminism about 0.03 dB (earlier same-seed rerun) | 0.027 at 20%; 0.260 at full data |

## Conclusions

- **The seed spread of joint training is small at this operating point.** The J range is 0.055 dB at full data and 0.053 dB at 20% / 40 epochs, with an SD of about 0.03 dB at both (Results 2). That is an order of magnitude below the 0.3–0.5 dB in AGENTS.md.
- **Full data: inconclusive, leaning toward small real mask differences.** The rows rank m42 > m43 > m44:
  - the best-worst gap is 0.064 dB, with the sign holding under all three VarNet seeds;
  - the neutral-network swap confirms the order (+0.040 / +0.076 / +0.052 dB, 4/4 networks each);
  - but the mask F (5.19, p 0.077) misses the frozen 6.94, and the CIs straddle both thresholds (Results 3, 5).
- **20%: B + C.** The masks score the same once a VarNet trains on them (gap 0.013 dB, mask variance 0). The VarNet seed carries the spread (Results 3).
- **Masks of different seeds share their density and differ in pixel detail at both operating points** (smooth band 0.977 / 0.989, pixel band 0.134 / 0.057; Results 4). B's agreement criteria hold at both.
- **Mask 44, the worst full-data row, lost the right k-space band** (20 vs 417 / 467 expected samples), and the full-data mask effect sits in the knee conditions (Results 4, 7). Hypothesis, untested: band loss accounts for the full-data mask ranking.
- **The joint-vs-frozen advantage seen at 20% (0.16–0.22 dB) is absent at full data** (−0.02 to +0.01 dB; Results 6). Hypothesis, untested: it is a small-data effect, such as the evolving mask regularizing the VarNet. The two operating points also differ in card and software, so a platform effect is not excluded.
- **Same-seed nondeterminism reached 0.260 dB at full data** in the one pair measured, against a CAIPI seed range of 0.052 dB (Results 2, 8). The two runs had identical setups and split within the first 5 epochs.
  - Hypothesis, untested: non-deterministic GPU kernels are the cause (cuDNN autotuning, compiled U-Nets, bf16 sensitivity and U-Net precision are all on).
  - None of the 12 LOUPE runs at full data shows a comparable outlier (all within 33.749–33.883 dB), so the gate quantities are not visibly affected.

## Caveats

- **Deviation in run state `6b6d27a`:** a one-line trainer fix. `_param_groups` read `sampler.mask_net`, which `caipi_2d` lacks, so every `caipi_2d` run on `main` crashes at start. The proposal had said "no training code changes".
- **The two scales differ in card and software, not only in data:**
  - 20%: RTX A6000, Python 3.13, torch 2.6;
  - full data: RTX PRO 6000, Python 3.14, torch 2.12.

  Each operating point uses one card type throughout, as the proposal requires. Comparisons across scales also cross platform, and nondeterminism is measured once on each.
- **Training-time validation at 20%:** `datasets.limit_volumes` also cuts validation, so the 20% runs validated on 16 volumes / 390 slices. Every score uses full val; `best_model.pt` is unused.
- **The CIs leave out seed uncertainty.** Every CI here is a bootstrap over val volumes, so it covers the choice of val volumes for these fixed runs, not the 3-seed sample.
  - An SD from 3 seeds has 2 degrees of freedom. Under normality, its 95% interval runs from about 0.52× to 6.3× the estimate.
  - For a seed SD of 0.03 dB that is 0.016–0.19 dB. This matters most for week 2's seed count.
- **One nondeterminism pair per operating point.** The size of the same-seed tail is not known.
- **Low power:** the 3×3 grid leaves 4 residual degrees of freedom for the mask F test.
- **Post hoc:** the per-condition gate quantities (Results 7) are exploratory, across 3 conditions.
- **Two checks on real 20% networks**, run on lab-server GPU 0. They ran first on 2026-12-04, then again on 2026-12-05 at `a23ea04` with the committed scripts, with the same results:
  - Same draws (`same_draws_p20.txt`): J_s42_p20 and F_m42_v43_p20, which share mask 42, drew identical masks (0 differing entries over 32 slices).
  - Scorer cross-check (`scorer_crosscheck_p20.json`): `varnet_train_speed_eval.score` reproduced the cached per-slice PSNR and SSIM of J_s42_p20 exactly (largest difference 0 over 1,938 slices; pooled 32.779 dB and SSIM 0.847).
  - Neither check was repeated at full data. The scorer code is the same, and validation job 3385072 checked same draws on CoreHPC.
- **Operations:** time limits were lowered after submission (`scontrol`), with no effect on any run.
- **Checkpoint copies:** the full-data checkpoints were copied from CoreHPC to the lab server, and the originals stay on CoreHPC scratch. Neither set is in `~/data/seqmri_checkpoints`.
- **wandb:** all runs logged to wandb offline and were synced on 2026-12-04 (project `SeqMRI`, run names `seed_spread_<run>`).

## Figures

None. The tables above carry the results; the masks' probability maps are in each J run's `visualizations/` and on wandb.

## Next steps

1. **Week 2's reading (the user's decision).**
   - Taking the 20% reading (B + C): a 3-seed screen at 20% has a noise floor of SD 0.03 dB (joint), 0.06 dB (fresh VarNet on a fixed mask) and 0.07 dB (CAIPI). Each comes from 3 seeds, with the wide uncertainty noted in Caveats.
   - Taking the full-data lean toward A: start from the band-keeping fix (`mixdecay`, `reports/loupe_mask_commitment_r8/report.md`).
2. **Nondeterminism, on a new branch:**
   - three or more same-seed repeats of `C_s42` and `J_s42` at full data on CoreHPC;
   - plus one arm with deterministic kernels (cuDNN autotuning off, no compile, fp32).

   This sets how many seeds week 2 needs.
3. **The band lead.** Score the full-data networks on mask 44 with its right band restored (no training), or train seed 44 with `mixdecay`. Then check whether the row gap closes.
4. **Settling A vs B at full data.** A fourth VarNet seed per F row (3 runs) raises the residual degrees of freedom from 4 to 6, so the critical F drops from 6.94 to 5.14.

## Reproduce

- **20% data:** `bash reports/loupe_training__seed_spread_r8/run.sh p20` on the lab server, with one RTX A6000.
- **Full data:** `bash reports/loupe_training__seed_spread_r8/run.sh full` on CoreHPC, with one RTX PRO 6000 and the `dl` env.

Each needs that scale's 16 run directories (`RUNS`; defaults in `run.sh`) and the repo's `.venv`. The scripts it calls are:
- `scripts/diagnostics/seed_spread_r8_checks.py`
- `scripts/eval/seed_spread_r8_score.py`
- `scripts/plots/seed_spread_r8_masks.py`
- `scripts/eval/seed_spread_r8_summary.py`
- `scripts/diagnostics/seed_spread_r8_scorer_crosscheck.py`

With `<scale>.per_slice.npz` present, the score step only re-reads it; delete the file to rescore.

Check the report folder with `python scripts/report_manifest.py check reports/loupe_training__seed_spread_r8`.
