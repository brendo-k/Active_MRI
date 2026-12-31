# Does a brain-only VarNet gain from learning its own mask instead of the frozen shared one? (R=8, 2026-11-10)

| | |
|---|---|
| Code | main results produced at `373530d` (criteria summary); swap eval `2e1804d`, swap summary `93da0d2`, diagnostics `67b3ad3`, follow-up scoring `ce709e7`; long schedule scored with the swap eval and `scripts/eval/brain_static_vs_loupe_longschedule_summary.py` (committed with the parked results). Branch `exp/brain_own_learned_mask__brain_static_vs_loupe` (renamed from `exp/brain_static_vs_loupe` on 2026-11-20) |
| Metric mask | **apodized**: k-space-apodized per-anatomy mask (activemri/utils/metric_mask.py), the trainer metric since 2026-10-20 |
| Runs | 19 runs in `~/data/seqmri_checkpoints/brain_static_vs_loupe/` (linked from `checkpoints/bsl_*`, untracked) |
| Results | `manifest.json` (written 2026-11-11) hashes only the main experiment's files; the swap, diagnostics, follow-up and long-schedule files were added later and are not hashed, so `scripts/report_manifest.py check` lists them, and the rewritten `run.sh` |
| Reproduce | `bash run.sh` from the repo root |

**Status: parked.** Verdict (user, 2026-12-30): park, as recommended, closed together with the other experiments still waiting for a verdict.
Branch: `exp/brain_own_learned_mask__brain_static_vs_loupe` @ `3f354ed`. Return to the code with: `git worktree add ../SeqMRI-worktrees/exp-brain_own_learned_mask__brain_static_vs_loupe exp/brain_own_learned_mask__brain_static_vs_loupe`

Why: a brain-only VarNet does not gain from learning its own mask instead of the frozen shared mask S. The main contrast loupe_shared − static is
−0.120 dB (inconclusive, leaning static). A fresh VarNet on the learned mask, frozen, ties S (−0.037 dB, "no effect"). At 130 epochs both arms overfit
(long_uniform − long_static −0.275 dB, inconclusive). The mask swap shows why the arms tie: loupe_shared's mask is better (+0.230 dB averaged over
VarNets) but its jointly trained VarNet is worse (−0.350 dB). `_load_fixed_masks` reading one anatomy's row of a per-anatomy checkpoint (`4009a72`,
with tests) stays on the branch.

- **Amendments**:
  - Amended on 2026-11-10 with three additions: a mask-swap eval, convergence diagnostics, and a pre-registered follow-up
    that trains a fresh VarNet on the learned mask, frozen.
  - Amended again on 2026-11-12 with a pre-registered long schedule (`longschedule_proposal.md`): 130-epoch static and
    loupe_uniform, 3 seeds. It overfit, so it does not answer its question (see Caveats).
- **Figures**: `interim_report.md` (training curves, masks, reference reconstructions, mask swap; 2026-11-12).
- **Branch**: `exp/brain_static_vs_loupe`.
  - Main runs trained at `f218677` (detached snapshot `../SeqMRI-worktrees/run-bsl-f218677`).
  - Long-schedule runs trained at `657c5dc` (snapshot `../SeqMRI-worktrees/run-bsl-657c5dc`), scored with the swap
    eval and `scripts/eval/brain_static_vs_loupe_longschedule_summary.py`.
  - Follow-up runs trained at `4009a72` (snapshot `../SeqMRI-worktrees/run-bsl-4009a72`). Its training code differs only
    in `_load_fixed_masks`, which now also reads one anatomy's row of a per-anatomy checkpoint.
  - Frozen proposals: `proposal.md` (`8d6b778`) and `followup_proposal.md` (`84368d4`, committed before the follow-up
    launched).
  - Result producers:
    - main eval script unchanged since `fa42786`, criteria summary since `373530d`;
    - swap files from the swap eval at `2e1804d`. Later commits only added `--arms`, whose default reproduces them:
      rescoring static_s42's train swap at `ce709e7` gave the saved per-slice scores bit for bit;
    - swap summary at `93da0d2`, diagnostics at `67b3ad3`;
    - follow-up swap files and summary at `ce709e7`.
- **Proposal vs outcome**, main experiment (primary contrast loupe_shared − static, PSNR on the full brain val set):

| Frozen criterion | Number | Met? |
|---|---|---|
| 1. Validity: brain SSIM ≥ 0.80 in all 9 runs, all finished | min SSIM 0.949; 9/9 finished | met |
| 2. loupe_shared relocated ≥ 10% of the budget in every seed | 13.3%, 15.9%, 13.0% | met |
| 3. Loupe wins: mean ≥ +0.10 dB, 3/3 positive, > static seed spread | mean −0.120 dB | not met |
| 4. No effect: \|mean\| < 0.05 dB | 0.120 dB | not met |
| 5. Static wins: mean ≤ −0.10 dB, 3/3 negative | mean −0.120 dB, but 2/3 negative (s42 +0.009) | not met |
| 6. Otherwise inconclusive | | **outcome: inconclusive, leaning static** |
| Secondary: loupe_uniform − static (same thresholds) | −0.047, −0.035, −0.409; mean −0.164, 3/3 negative | static wins (driven by s44) |
| Start effect: loupe_shared − loupe_uniform | +0.057, −0.192, +0.266; mean +0.044 | rule says "no effect", but per-seed effects are large and opposite |

- **Follow-up vs its frozen criteria** (`followup_proposal.md`; frozen_learned = a fresh VarNet on loupe_shared's learned
  brain mask M, frozen):

| Frozen criterion | Number | Met? |
|---|---|---|
| Validity: 4 runs finished, brain SSIM ≥ 0.80, frozen brain slots bit-identical to their sources | 4/4 finished; min SSIM 0.950; all identical | met |
| Primary frozen_learned − static, learned mask wins: mean ≥ +0.10 dB, 3/3 positive, paired t ≥ 2.92 | −0.011, −0.058, −0.041; mean −0.037, t −2.66 | not met |
| Primary, no effect: \|mean\| < 0.05 dB | 0.037 dB | **met: outcome "no effect"** |
| Primary, S wins: mean ≤ −0.10 dB, 3/3 negative | mean −0.037 dB | not met |
| Secondary frozen_learned − loupe_shared (same thresholds) | −0.020, +0.168, +0.101; mean +0.083, t +1.51 | inconclusive |
| Mechanism: G in s43 and s44 (both < 0.15: moving mask; both > 0.30: the mask) | +0.17, +0.26 | unresolved |
| Reported: mask effect of the (frozen_learned, static) pair | +0.21, +0.26, +0.23 | (no threshold) |
| Reported: repeat-run noise, static_repeat_s42 − static_s42 | −0.030 dB on S, −0.019 on M | (no threshold) |

- **Long schedule vs its frozen criteria** (`longschedule_proposal.md`; 130 epochs, `last_model.pt`, full brain val):

| Frozen criterion | Number | Met? |
|---|---|---|
| Validity: 6/6 runs finish 130 epochs, brain SSIM ≥ 0.80 | 6/6; min SSIM 0.936 | met |
| Primary long_uniform − long_static, uniform wins: mean ≥ +0.10, 3/3 positive, t ≥ 2.92 | +0.026, −0.430, −0.421; mean −0.275, t −1.83 | not met |
| Primary, no effect: \|mean\| < 0.05 dB | 0.275 dB | not met |
| Primary, static wins: mean ≤ −0.10, 3/3 negative | mean −0.275, but 2/3 negative (s42 +0.026) | not met → **inconclusive** |
| Secondary catch-up (same thresholds) | +0.073, −0.395, −0.012; mean −0.111, t −0.77 | inconclusive |
| Reported: trainer-val peak, long_uniform − long_static | +0.12, +0.02, −0.14; mean 0.00 | (no threshold) |

  Every 130-epoch model is overfit: 0.58–1.08 dB below its 65-epoch run on full val, with a train − val gap of 4.3–6.7 dB
  (static at 65 epochs: 1.2–1.45). The criteria compare two overfit end points, so read them with the overfitting
  caveat.

- **Recommendation**: park.
  - Neither a learned brain mask nor a fresh VarNet trained on it beat the frozen shared mask. The main contrast is
    inconclusive (−0.12 dB), and the follow-up primary is "no effect" (−0.04 dB).
  - One piece of code is worth keeping: `_load_fixed_masks` now reads one anatomy's row of a per-anatomy checkpoint
    (`4009a72`, with tests). `docs/experiments/brain_own_learned_mask/roadmap.md` lists it as a prerequisite, so a
    later experiment can take it from this branch.

## Question
A mask per condition barely beats one shared mask on local v1 (+0.07 / +0.12 dB brain, `reports/local_v1_flair_knee/`).
Two explanations:
- the mask shape barely matters for brain;
- a single jointly trained VarNet holds back the per-condition masks.

This experiment removes joint training. A VarNet is trained on brain only, with the shared mask either frozen
(static) or still learning (LOUPE). If a brain-specific mask were worth something once the VarNet is brain-only, LOUPE
should beat static.

Three follow-up questions came after the main result:
- Are there several equally good masks?
- Were the VarNets fine-tuned or trained from scratch?
- Did training converge?

A mask-swap eval and diagnostics, both post hoc, answer them. They showed that the tie hides a better mask paired with
a worse VarNet. A pre-registered follow-up then asked whether the learned brain mask beats S once a fresh VarNet trains
on it, frozen.

R=8 counts each slice's acquired k-space (`budget_over=acquired`). PSNR is in dB. Mask columns are the phase-encode
axis (kx). S is the shared mask, M a seed's learned loupe_shared brain mask, U a seed's loupe_uniform mask.

## Runs compared
Common to all runs:
- Data: brain FLAIR only (`datasets.train_anatomies=[brain]`), a quarter of local v1 (`limit_volumes=0.25`: 20 volumes,
  301 slices). The quarter is the same for every seed, because `limit_volumes` picks volumes with a fixed seed (1234).
- Model and optimisation: 12-cascade VarNet, main defaults (Muon + LayerNorm, `sense_mask_method=null`); batch 16, lr
  1e-3; 65 epochs, lr step (×0.1) after epoch 58, no warmup.
- Sampler: `loupe_2d` straight-through, slope 10, `anatomy_conditioning=true` (3 condition classes; only the brain slot sees data).
- Validation every 5 epochs; seeds 42, 43 and 44.
- Every VarNet trains from random initialisation; nothing is fine-tuned. `init_mask_checkpoint` copies only S's mask
  logits (trainer `_init_mask_from`). The mask logits train with Adam at the base lr; Muon skips the sampler.

Each run is scored at its last epoch (`last_model.pt`) on all 40 brain val volumes (605 slices). The best-val-loss
checkpoint is not used, because that val loss includes knee slices, which these models never train on.

S, the shared mask, comes from `loss_domain_rss_r8_flair_knee_100ep_seed42/best_model.pt`:
- one loupe_2d mask learned jointly on full local v1 (FLAIR + knee PD/PDFS), 100 epochs, from a VD p=4 start;
- trained at commit 676675b, which includes the brain-flip fix.
- Its own joint VarNet is the reference for how far these runs are from a converged one (Results, Convergence).

| Arm | Mask | Mean PSNR (min–max over seeds) | Mean SSIM | Mean NMSE |
|---|---|---|---|---|
| static | S frozen (`fixed_mask_checkpoints`), Bernoulli-sampled each step | 36.21 (35.99–36.43) | 0.9507 | 0.0064 |
| loupe_shared | starts at S, trainable (`init_mask_checkpoint`) | 36.09 (35.76–36.44) | 0.9503 | 0.0065 |
| loupe_uniform | starts from uniform noise (`loupe_vd_init_power=0`), trainable | 36.04 (35.79–36.39) | 0.9504 | 0.0065 |
| frozen_learned (follow-up) | M of the same seed, frozen; knee slots S | 36.17 (35.93–36.42) | 0.9507 | 0.0064 |
| static_repeat (follow-up, s42 only) | S frozen: static_s42's job line again | 36.40 | 0.9513 | 0.0060 |

The realised sampling fraction is 0.081 of the 320² grid in every main run (R=8 of FLAIR's acquired extent). The
follow-up masks are bit-identical to their sources (checked), so their fractions are the same. Every SSIM is ≥ 0.949,
so all runs are healthy.

wandb group `brain_static_vs_loupe`:

| Seed | static | loupe_shared | loupe_uniform | frozen_learned | static_repeat |
|---|---|---|---|---|---|
| s42 | `0k3d7vgy` | `7unl5kqb` | `5qdljg10` | `amt84h8p` | `3uc77hs7` |
| s43 | `t1a4cwld` | `q8z1q76v` | `a0i0oydt` | `l938w5xt` | |
| s44 | `fq1fd31m` | `ssnhiwe8` | `v5l42w0j` | `zeg2eyxg` | |

## Methods
1. **Training.** Queue `scripts/launch/queue_brain_static_vs_loupe.sh`, one worker per GPU (GPUs 0–1), seed-major order.
   - The worker is `scripts/launch/brain_static_vs_loupe_worker.sh`.
   - Before launch, the frozen arm's brain-slot logits were checked bit-identical to S after a 2-epoch smoke test.
   - Seeds give the same VarNet initialisation across arms, because parameter shapes are identical.
   - The follow-up queue `scripts/launch/queue_brain_static_vs_loupe_followup.sh` appended its 4 runs to the same
     `jobs.txt`. A 2-epoch smoke test checked that each frozen brain slot is bit-identical to its source.
2. **Scoring** (`scripts/eval/brain_static_vs_loupe_eval.py`).
   - Each run's own mean brain probability map is thresholded with common per-slice Bernoulli draws: two draws per slice, seeds 1234 and 4321, averaged.
   - Metrics use the trainer's apodized metric mask.
   - Paired difference = per-slice metric of arm A minus arm B, same seed. CI = 95% bootstrap over the 40 volumes.
   - Budget relocated = ½ Σ|p_arm − p_static| / Σ p_static over the mean brain map. The static map equals S.
3. **Criteria** (`scripts/eval/brain_static_vs_loupe_summary.py`) applies the thresholds frozen in `proposal.md`. Two noise measures:
   - Seed spread = max − min of an arm's mean PSNR over seeds.
   - Seed swap = arm A at seed i minus arm B at seed j (i ≠ j): what an unpaired comparison would see.
4. **Mask swap** (`scripts/eval/brain_static_vs_loupe_swap.py`, tables by `scripts/eval/brain_static_vs_loupe_swap_summary.py`).
   - P[r, d] = per-slice PSNR of run r's VarNet with run d's brain map, thresholded with the same draws as in step 2.
     So P[r, r] reproduces eval.json.
   - Val: each VarNet with its seed's three masks and all three U masks. Train: the 301 training slices, each VarNet
     with its seed's three masks.
   - For two runs r and d, the paired gap P[r, r] − P[d, d] splits exactly into two parts:
     - mask effect = ½[(P[r, r] − P[r, d]) + (P[d, r] − P[d, d])], r's mask minus d's, averaged over both VarNets;
     - VarNet effect = ½[(P[r, r] − P[d, r]) + (P[r, d] − P[d, d])], r's VarNet minus d's, averaged over both masks.
   - Co-adaptation = ½[(P[r, r] − P[r, d]) + (P[d, d] − P[d, r])], how much each VarNet prefers its own mask.
5. **Diagnostics** (`scripts/eval/brain_static_vs_loupe_diagnostics.py`).
   - Train loss, and the trainer's brain val PSNR, late in training.
   - The reference: S's own joint VarNet scored as in step 2.
   - Within the acquired extent (where any U map is > 0), every mask quantity uses w, with p = sigmoid(10·w):
     - S's dead region, where p < 1e-3;
     - Adam's reach: 19 steps per epoch times the mask lr, summed over the schedule. It bounds how far any w can move;
     - each mask's change from its start. The uniform start is rebuilt from the seed as train.py builds it, and the
       untouched knee rows match exactly;
     - mean per-pixel entropy of each mean brain map, in bits;
     - pairwise budget relocated, radial density, and seed-to-seed map correlation after Gaussian blurs.
   - Mask snapshots at the start, at `best_model.pt` (an earlier epoch) and at `last_model.pt`, on 64 val slices.
   - Mask-logit gradients of the training loss (batch-mean L1, straight-through masks) on 6 batches of 4 training
     slices. They are taken at the end of loupe_shared_s42 and at its start (the seed-42 random VarNet with mask S).
     These run on CPU, in eager mode.
6. **Follow-up** (`scripts/eval/brain_static_vs_loupe_followup_summary.py`).
   - The swap eval scores the 4 new VarNets with their seed's masks, on val and on train.
   - The summary applies the criteria frozen in `followup_proposal.md`.

## Results
### Main contrasts (pre-registered)
Paired PSNR difference (dB) per seed, with 95% CI over volumes:

| Contrast | s42 | s43 | s44 | Mean | Seed-swap range |
|---|---|---|---|---|---|
| loupe_shared − static | +0.009 [−0.02, +0.04] | −0.227 [−0.31, −0.14] | −0.142 [−0.18, −0.10] | −0.120 | −0.67 to +0.45 |
| loupe_uniform − static | −0.047 [−0.10, +0.00] | −0.035 [−0.13, +0.07] | −0.409 [−0.49, −0.34] | −0.164 | −0.64 to +0.39 |
| loupe_shared − loupe_uniform | +0.057 [+0.00, +0.11] | −0.192 [−0.29, −0.10] | +0.266 [+0.20, +0.34] | +0.044 | −0.62 to +0.65 |

- **Reading:** letting the mask learn on brain never beat the frozen shared mask by more than its noise. It was worse
  in 5 of 6 paired comparisons.
- **Noise:**
  - Seed spread is 0.44 dB (static), 0.68 (loupe_shared) and 0.59 (loupe_uniform), several times every mean effect.
  - Over seeds, paired t = mean / (SD/√3) is −1.74 (loupe_shared − static), −1.34 (loupe_uniform − static) and +0.33
    (start effect), on 2 df. None is significant.

SSIM and NMSE follow PSNR. Paired SSIM differences are within ±0.002 everywhere (loupe_shared − static: +0.0005,
−0.0006, −0.0011).

Budget relocated from S:

| Run | s42 | s43 | s44 |
|---|---|---|---|
| loupe_shared | 13.3% | 15.9% | 13.0% |
| loupe_uniform | 44.3% | 47.6% | 44.1% |

The figure shows loupe_shared's move as a re-weighting inside S's support. It adds weight near the centre and along
the horizontal band, and takes it from the outer lobes.

### Mask swap: a better mask and a worse VarNet
Val PSNR (dB) of each VarNet (row) with its seed's masks (columns). Bold = own mask, as in eval.json.

| VarNet | S | M | U |
|---|---|---|---|
| static_s42 | **36.43** | 36.53 | 35.31 |
| loupe_shared_s42 | 36.10 | **36.44** | 35.00 |
| loupe_uniform_s42 | 36.25 | 36.39 | **36.39** |
| static_s43 | **35.99** | 36.04 | 35.01 |
| loupe_shared_s43 | 35.30 | **35.76** | 34.53 |
| loupe_uniform_s43 | 35.91 | 36.04 | **35.96** |
| static_s44 | **36.20** | 36.31 | 34.64 |
| loupe_shared_s44 | 35.74 | **36.06** | 34.16 |
| loupe_uniform_s44 | 35.81 | 35.91 | **35.79** |

- **M beats S for all 9 VarNets.** The six never trained on M gain +0.10, +0.05, +0.11 (static) and +0.13, +0.12,
  +0.10 (loupe_uniform). loupe_shared's own VarNets gain +0.35, +0.46, +0.32. For comparison, the mask-to-mask noise
  floor (the uniform-pair mask effects below) is 0.02–0.11 dB.
- **loupe_shared's VarNet is worse.** On M, the static VarNet beats it by +0.09, +0.27 and +0.25 dB.
- **VarNets trained on S's support are specialists.**
  - On their seed's U they lose 0.98–1.56 dB (static) and 1.23–1.90 dB (loupe_shared), and 0.72–2.39 dB over all
    three U masks.
  - loupe_uniform's VarNets are generalists: −0.13, −0.04 and +0.01 dB on S, and −0.14 to +0.09 dB on the other
    seeds' U masks.

Decomposition of loupe_shared − static (val, dB, 95% CI over volumes):

| Seed | Paired gap | Mask effect | VarNet effect | Co-adaptation |
|---|---|---|---|---|
| s42 | +0.009 [−0.02, +0.04] | +0.222 [+0.17, +0.28] | −0.213 [−0.26, −0.17] | +0.123 [+0.11, +0.14] |
| s43 | −0.227 [−0.32, −0.14] | +0.254 [+0.20, +0.32] | −0.481 [−0.59, −0.39] | +0.206 [+0.18, +0.23] |
| s44 | −0.142 [−0.19, −0.10] | +0.214 [+0.17, +0.27] | −0.356 [−0.42, −0.30] | +0.107 [+0.09, +0.12] |
| Mean (t over seeds, 2 df) | −0.120 (−1.7) | +0.230 (+18.8) | −0.350 (−4.5) | +0.145 (+4.7) |

The mask effect averages over both VarNets, so it includes loupe_shared's preference for its own mask. M's value to a
VarNet not trained on it is the smaller +0.05 to +0.13 dB above.

The loupe_uniform runs of different seeds share a smooth density and differ in leftover start noise. Swapping them
gives a mask effect of +0.10, +0.11 and +0.02 dB and a co-adaptation of +0.04, +0.02 and +0.05 dB. Their VarNet effect
is +0.33, +0.49 and +0.15 dB (pairs s42–s43, s42–s44, s43–s44). So the pixel noise costs little, and their seed spread
comes from the VarNets.

### Train split: loupe_shared's VarNet generalises worse
PSNR (dB) on the 301 training slices and on val:

| Quantity | s42 | s43 | s44 |
|---|---|---|---|
| loupe_shared VarNet − static VarNet, both on M: train | −0.015 | +0.271 | +0.278 |
| the same on val | −0.090 | −0.274 | −0.250 |
| own-mask train − val gap: static | 1.19 | 1.45 | 1.44 |
| loupe_shared | 1.20 | 1.90 | 1.91 |
| loupe_uniform | 1.21 | 1.73 | 1.75 |
| M − S for the static VarNet: train | +0.03 | −0.05 | +0.04 |
| the same on val | +0.10 | +0.05 | +0.11 |

- In s43 and s44, loupe_shared's VarNet fits the training slices better than the static VarNet and does worse on val.
  Its train − val gap is 0.45–0.46 dB larger than static's. s42 shows no gap.
- M's gain over S is no larger on the training slices than on val, so the mask did not overfit; the VarNet trained with
  it did.

### Convergence
- **Reference.** S's joint full-data VarNet (100 epochs, Adam) scores 37.31 dB, SSIM 0.957 and NMSE 0.0050 on the same
  slices and draws, at the same sampling fraction (0.081). That is 0.87–1.55 dB above these runs (35.76–36.44).
- **Train loss** was still falling. It dropped 1.2–3.6% over epochs 50–58 at the full lr and 3.7–5.0% over epochs
  58–65 after the lr step. From epoch 60 to 65 the trainer's brain val PSNR changed by −0.02 to +0.07 dB and rose in 7
  of 9 runs (150 slices, so a trend only).
- **Uniform-start masks still carry their start.**
  - Final w correlates 0.60, 0.61 and 0.60 with the rebuilt start over the extent, and 0.93–0.95 within 4–16 px.
  - Their density at 4–16 px rose from 0.12 to 0.54–0.59 and was still rising (s44: 0.45 at epoch 30, 0.54 at 65).
    S has 0.65 there and M 0.83–0.87.
  - They still spend 1.3–2.0% density beyond 160 px, where S and M have none.
- **Uniform seeds differ pixel by pixel but share one smooth density.**
  - Their maps correlate 0.67–0.69, and 36–37% of the budget sits in different places between seeds.
  - After a 2 px blur the correlation is 0.95–0.98.
  - loupe_shared seeds differ by 7–9% of the budget.
- **Mask entropy** (mean per-pixel entropy of the mean brain map): S 0.218 bits, M 0.184–0.195, U 0.302–0.307.

### Why loupe_shared stayed inside S's support
| Quantity | Value |
|---|---|
| S's dead share of the acquired extent (p < 1e-3) | 66.7% |
| S's logit 10·w there: min / median / max | −11.1 / −10.5 / −6.9 |
| Adam's reach in w (19 steps × lr, summed over 65 epochs) | 1.12 (11 in 10·w) |
| loupe_shared's median change of w there (s42 / s43 / s44) | −0.009 / −0.007 / −0.010 |
| loupe_shared's largest p there | 0.003 / 0.009 / 0.001 |
| Median \|gradient\| of w, dead region vs the rest (end of loupe_shared_s42) | 7.6e-11 vs 6.1e-7 |
| Dead pixels with \|gradient\| above Adam's eps (1e-8): start / end | 0.09% / 0.005% |
| Dead pixels whose mean gradient would raise p: start / end | 85.5% / 2.7% |

Start = the seed-42 random VarNet with mask S; end = loupe_shared_s42 after training. Gradients are averaged over 6
batches of 4 training slices.
- **Adam's reach is not the limit.** At the median dead logit (−10.5), w must rise about 1.05 to reach p = 0.5, and
  Adam could move it 1.12.
- **The gradient is the limit.** It sits about 130× below Adam's eps, so each step moves w by about lr·g/eps, under 1%
  of a full step. Over the run that is about 0.009, the measured change.
- **The VarNet adapts to the support.** With a random VarNet, 85.5% of dead pixels have a gradient that would raise p.
  After training, 2.7% do, and their sign is the same in every batch (median consistency 1.0, against 0.84 at the
  start).

### Follow-up: M frozen, fresh VarNet
Val PSNR (dB) of the follow-up VarNets with their seed's masks. Bold = own mask.

| VarNet | S | M | U |
|---|---|---|---|
| frozen_learned_s42 | 36.10 | **36.42** | 35.01 |
| frozen_learned_s43 | 35.46 | **35.93** | 34.58 |
| frozen_learned_s44 | 35.81 | **36.16** | 34.19 |
| static_repeat_s42 | **36.40** | 36.51 | 35.31 |

Contrasts on val, each VarNet with its own mask (dB, 95% CI over volumes):

| Contrast | s42 | s43 | s44 | Mean (t, 2 df) | Verdict |
|---|---|---|---|---|---|
| frozen_learned − static (primary) | −0.011 [−0.03, +0.01] | −0.058 [−0.13, +0.02] | −0.041 [−0.07, −0.01] | −0.037 (−2.7) | no effect |
| frozen_learned − loupe_shared (secondary) | −0.020 [−0.04, −0.00] | +0.168 [+0.12, +0.23] | +0.101 [+0.06, +0.14] | +0.083 (+1.5) | inconclusive |
| static_repeat − static (repeat noise) | −0.030 [−0.05, −0.01] | | | | |

- **A fresh VarNet trained on M does not beat static.** It ends 0.01–0.06 dB below the static VarNet on S, inside the
  no-effect band. All three seeds are slightly negative, against a repeat-run noise of 0.03 dB.
- **The new VarNets are specialists on M.** They lose 0.32–0.47 dB on S and 1.35–1.97 dB on U. The static VarNets
  instead gain 0.05–0.11 dB on M.
- **Freezing M recovers part of loupe_shared's VarNet deficit**, in s43 and s44 (+0.17, +0.10) but not s42 (−0.02).
  The rule calls this inconclusive.

The decomposition of the (frozen_learned, static) pair repeats loupe_shared's pattern without any joint training:

| Seed | Paired gap | Mask effect | VarNet effect | Co-adaptation |
|---|---|---|---|---|
| s42 | −0.011 | +0.209 [+0.16, +0.27] | −0.220 [−0.28, −0.17] | +0.110 [+0.10, +0.13] |
| s43 | −0.058 | +0.259 [+0.20, +0.33] | −0.318 [−0.39, −0.25] | +0.212 [+0.19, +0.24] |
| s44 | −0.041 | +0.229 [+0.18, +0.29] | −0.270 [−0.33, −0.22] | +0.122 [+0.10, +0.14] |
| Mean (t, 2 df) | −0.037 (−2.7) | +0.232 (+15.8) | −0.269 (−9.5) | +0.148 (+4.6) |

Train split against val (dB):

| Quantity | s42 | s43 | s44 |
|---|---|---|---|
| frozen_learned − static, own masks: train | +0.055 | +0.114 | +0.218 |
| the same on val | −0.011 | −0.058 | −0.041 |
| G: own-mask train − val gap minus static's, frozen_learned | +0.07 | +0.17 | +0.26 |
| the same for loupe_shared | +0.01 | +0.45 | +0.46 |
| the same for static_repeat | −0.02 | | |

- **On the training slices, the VarNet trained on M beats the static VarNet** by +0.05 to +0.22 dB. On val it loses
  0.01–0.06 dB.
- **Mechanism unresolved.** Its excess gap G (0.17 and 0.26 in s43 and s44) lies between the pre-registered
  thresholds. Frozen M alone carries about half of loupe_shared's excess gap (0.45, 0.46), so the rule cannot say
  whether the mask or the moving mask causes the worse generalisation.

### Long schedule: 130 epochs overfit both arms
Full brain val, `last_model.pt` (dB). The 65-epoch columns are the main runs.

| Seed | static 65 ep | long_static | loupe_uniform 65 ep | long_uniform | long_uniform − long_static (95% CI) | Catch-up (95% CI) |
|---|---|---|---|---|---|---|
| s42 | 36.43 | 35.50 | 36.39 | 35.52 | +0.026 [−0.05, +0.11] | +0.073 [+0.01, +0.14] |
| s43 | 35.99 | 35.42 | 35.96 | 34.99 | −0.430 [−0.55, −0.29] | −0.395 [−0.45, −0.34] |
| s44 | 36.20 | 35.14 | 35.79 | 34.72 | −0.421 [−0.51, −0.32] | −0.012 [−0.06, +0.04] |

The trainer's brain val (150 slices, every 5 epochs) shows where each run peaked:

| Seed | long_static peak (epoch) | long_uniform peak (epoch) | Peak difference | Drop to epoch 130 (static / uniform) | Train − val gap, full val (static / uniform) |
|---|---|---|---|---|---|
| s42 | 41.34 (60) | 41.46 (65) | +0.12 | −0.88 / −0.74 | 4.72 / 4.34 |
| s43 | 41.02 (75) | 41.04 (75) | +0.02 | −0.65 / −0.84 | 4.26 / 5.51 |
| s44 | 40.98 (55) | 40.84 (55) | −0.14 | −0.93 / −0.97 | 5.90 / 6.66 |

- **Both arms peak at epochs 55–75 and then overfit.** By epoch 130 they have lost 0.6–1.1 dB on full val, and the train
  − val gap has grown three- to fourfold.
- **At their peaks the arms tie** (mean difference 0.00 dB on the trainer's val), as they did at 65 epochs. The
  −0.28 dB end-point gap comes from the overfitting phase: in s43, long_uniform lost 0.84 dB after its peak against
  long_static's 0.65.
- **The longer schedule gave the learned mask no extra gain before overfitting.** Its peak is no higher than its
  65-epoch score, and it comes before the sigmoids would have had time to flip.
- **The swap.** The 130-epoch uniform-start masks score below S with both VarNets of their seed (mask effect −0.23,
  −0.26, −0.32 dB). The VarNet effect is mixed (+0.25, −0.17, −0.10). These masks are also taken at an overfit end
  point.

## Conclusions
- **The tie is not mask equivalence.**
  - LOUPE started from S learned a mask M that scores higher than S with every VarNet trained on S or on a uniform
    mask (+0.05 to +0.13 dB).
  - A VarNet trained on M nevertheless ends no better on M than the static VarNet does on S. Trained jointly
    (loupe_shared) it is −0.12 dB; trained fresh on frozen M (follow-up, pre-registered "no effect") it is −0.04 dB.
  - So M's swap gain helps VarNets trained on other masks at test time. It is not a gain a brain VarNet trains into at
    this budget, and joint training is not what withholds it.
- **The VarNet trained on M generalises worse.**
  - On the training slices it beats the static VarNet (fresh: +0.05 to +0.22 dB; jointly trained, in s43 and s44:
    +0.27 and +0.28 on M), and on val it loses.
  - Its train − val gap exceeds static's by 0.07–0.26 dB when M is frozen, and by up to 0.46 dB when M moves.
  - The pre-registered rule leaves open whether M itself or the moving mask causes this.
- **Mask shape matters for a fixed VarNet.**
  - VarNets trained on S's support lose 0.7–2.4 dB on uniform-start masks, and VarNets trained on M lose 0.3–0.5 dB on
    S.
  - This withdraws the earlier conclusion that mask shape matters little for brain. What tied is the end-to-end score
    of each mask with a VarNet trained on it.
- **Several masks are equally good pixel by pixel, but not at the density level.**
  - The three uniform-start masks are interchangeable (mask effects ≤ 0.11 dB) and share one smooth density.
  - S, M and the uniform density are not interchangeable for a VarNet trained on one of them.
- **Nothing converged.**
  - S's own joint VarNet scores 0.87–1.55 dB higher on the same slices, and train loss was still falling.
  - The uniform-start masks still correlate 0.60 with their random start.
  - Every effect here is measured far from a converged model.
- **S's support is closed to LOUPE.**
  - In its dead region, two thirds of the extent, gradients are about 130× below Adam's eps.
  - After training they point away from sampling in 97% of those pixels.
  - "LOUPE from S" can therefore only re-weight S; it cannot test brain masks outside S's support.
- **Training longer does not help the learned mask; it overfits.**
  - At 130 epochs both arms are 0.6–1.1 dB below their 65-epoch scores, with train − val gaps of 4.3–6.7 dB.
  - Before overfitting the arms tie. The pre-registered end-point comparison is inconclusive and confounded by
    overfitting.
  - A brain-only 12-cascade VarNet on 20 volumes is past its useful schedule at about 65 epochs. Whether a learned mask
    helps a model that isn't overfitting is what `exp/brain_varnet_scaling` sets up.
- **Hypothesis, untested:** per-anatomy masks in joint training may hit the same limit. A mask can look better at test
  time without giving a VarNet trained on it a better val score when training data are scarce. That could explain why
  per-anatomy masks only tie the shared mask. Full data might change this; the reference shows the headroom.

## Caveats
- **The long schedule overfit, so it does not test its hypothesis.**
  - The proposal asked whether loupe_uniform catches static given twice the steps. Both arms peaked at epochs 55–75 on
    the trainer's val and then lost 0.6–1.1 dB on full val by epoch 130. Train − val gaps grew to 4.3–6.7 dB.
  - The frozen criteria score `last_model.pt`, so they compare two overfit models. The −0.28 dB primary and the
    −0.11 dB catch-up measure which arm overfits harder (a learned mask adds freedom to fit 20 volumes), not which mask
    is better.
  - At the peaks the arms tie (+0.12, +0.02, −0.14 dB; 150 noisy slices).
  - The runs' `best_model.pt` files were picked by a val loss that includes knee, so they are not clean brain peaks
    and were not scored.
  - The swap's 130-epoch masks are overfit end points too. Their −0.23 to −0.32 dB mask effect against S is not clean
    evidence against learned masks.
  - The clean test is static vs learned masks at a model and data size that does not overfit, scored at the brain-val
    peak. `exp/brain_varnet_scaling` picks that size, with a brain-only val set.
- **Post hoc.**
  - The swap eval, the train-split scores and the diagnostics were chosen after the main result was known. Only the
    follow-up is pre-registered (`followup_proposal.md`).
  - The decomposition is additive. For pairs of a specialist and a generalist VarNet (any pair with loupe_uniform),
    co-adaptation is 0.5–0.9 dB, so read the swap matrix there rather than the split.
- **Small budget.**
  - Each run got 1,235 steps, about 1/13 of a full-data run, and the reference shows 0.87–1.55 dB of headroom.
  - Every effect here is measured at that under-trained point. A brain-only run on full data might rank the masks
    differently.
- **The shared mask came from a VD p=4 start and full data,** while the brain-only VarNets trained on a quarter of the
  data. The static arm thus carries extra information (full data, both anatomies) in its mask. This favours static,
  and is inherent to the question.
- **Three seeds.** The verdict for loupe_uniform − static rests on s44 (−0.41 dB); s42 and s43 are within ±0.05. The
  train-split VarNet effect is seen in two of three seeds.
- **Training is not bit-deterministic.**
  - The first-epoch train loss of static_s42's configuration was 0.09934 in the run, 0.09897 in static_repeat_s42, and
    0.09945 and 0.09949 in two smoke tests.
  - At the end, static_repeat_s42 scores 0.030 dB below static_s42 on S (CI −0.05 to −0.01). That is about the size of
    the follow-up's per-seed primary values (−0.01 to −0.06).
- **Diagnostics are narrow.**
  - The gradient diagnostics use one seed (s42) and 6 batches of 4 slices, on CPU in eager mode; the runs trained
    compiled on GPU.
  - The trainer's val PSNR uses 150 slices and the last batch's data range.
  - Mask entropy of the mean map is only a proxy for how random each step's mask is.
- **Fixed scoring checkpoint.** `last_model.pt` was fixed in advance (val loss includes knee). Other checkpoints were not scored.
- **Interrupted first attempts.** The first attempts of static_s42 ran out of memory while another session's jobs
  were on GPU 0. It was rerun in full from scratch, and no partial run is used. Logs are in the queue's `failed_oom/`.
- **Untracked inputs.** Checkpoints and S are untracked (see `manifest.json`).

## Figures
- `figures/mean_brain_maps.png`: mean brain sampling probability (after budget rescaling) on the full brain val set.
  - Per seed: static (= S), loupe_shared, loupe_uniform, and loupe_shared − static.
  - The black square is the always-acquired centre.

## Next steps
0. **Model × data size first** (`exp/brain_varnet_scaling`, running since 2026-11-13). Rerun static vs learned masks
   (S, M, U) at the size it picks, scored at the brain-val peak checkpoint.
1. **Full data.** Run static vs frozen M brain-only on full data (80 volumes, 1,211 slices), pre-registered as here.
   It tests whether more data turns M's training-slice advantage (+0.05 to +0.22 dB) into a val gain.
2. **Mask randomness.** Train on M with its probabilities flattened to S's entropy at the same budget, or on S sharpened
   to M's entropy. If entropy drives the generalisation gap, the flattened M should keep its swap gain on val.
3. **Open S's dead region.** Start loupe_shared from S with its logits clipped to the uniform start's range (p in
   [0.01, 0.99]), or with `sampler.ste_grad_floor` > 0, so gradients reach the dead pixels.
4. **Joint-VarNet test from the proposal**: frozen per-condition masks × {blind, FiLM} recon, 2×2. It now needs the
   per-anatomy loader of `4009a72`.

## Reproduce
`bash reports/brain_static_vs_loupe/run.sh` from the repo root.
- Needs the 19 runs in `~/data/seqmri_checkpoints/brain_static_vs_loupe/` (linked from `checkpoints/bsl_*`) and S's run
  (`checkpoints/loss_domain_rss_r8_flair_knee_100ep_seed42`).
- Needs one idle GPU. With every GPU step recomputed it takes about 2.5 h; the summaries take seconds and the CPU
  diagnostics about 25 min.
- Check: `python scripts/report_manifest.py check reports/brain_static_vs_loupe`.
