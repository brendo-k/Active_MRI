#!/usr/bin/env bash
# Regenerates every result file in reports/brain_static_vs_loupe/ from the finished runs in
# ~/data/seqmri_checkpoints/brain_static_vs_loupe (untracked; names, overrides and wandb ids in manifest.json).
# The main runs came from scripts/launch/queue_brain_static_vs_loupe.sh, the follow-up runs from
# scripts/launch/queue_brain_static_vs_loupe_followup.sh (job lines in that folder's jobs.txt).
# GPU steps need one idle GPU: the main eval ~45 min, the main swap ~50 min (val) + ~15 min (train), the follow-up swap
# ~25 min. The diagnostics run on CPU in eager mode (torch.compile finds no C++ compiler on this server).
# Delete a result file (eval.json, swap/swap_<split>_<run>.pt, followup/swap_<split>_<run>.pt) to force its recompute;
# the summaries and diagnostics are rewritten every time.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=reports/brain_static_vs_loupe
QUEUE=~/data/seqmri_checkpoints/brain_static_vs_loupe
S_RUN=~/data/seqmri_checkpoints/loss_domain/runs_v2/loss_domain_rss_r8_flair_knee_100ep_seed42
MAIN_RUNS="static_s42 loupe_shared_s42 loupe_uniform_s42 static_s43 loupe_shared_s43 loupe_uniform_s43 static_s44 loupe_shared_s44 loupe_uniform_s44"
FOLLOWUP_RUNS="frozen_learned_s42 frozen_learned_s43 frozen_learned_s44 static_repeat_s42"
FOLLOWUP_ARMS="static loupe_shared loupe_uniform frozen_learned static_repeat"

# Main experiment: last_model.pt of all 9 runs on the full brain val set, paired contrasts, budget relocated
[[ -e $OUT/eval.json ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_eval.py --queue $QUEUE --seeds 42 43 44 --out $OUT
# Frozen criteria, seed spread, seed swap, paired t, S support check, mean-map figure
python scripts/eval/brain_static_vs_loupe_summary.py --report $OUT --queue $QUEUE --shared $S_RUN/best_model.pt

# Mask swap: each main VarNet with its seed's three masks and every loupe_uniform mask (val), with its seed's masks (train)
[[ -e $OUT/swap/swap_val_static_s42.pt ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_swap.py --queue $QUEUE --recipients $MAIN_RUNS --donors same_seed_and_uniform --split val --out $OUT/swap
[[ -e $OUT/swap/swap_train_static_s42.pt ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_swap.py --queue $QUEUE --recipients $MAIN_RUNS --donors same_seed --split train --out $OUT/swap
# Swap matrices; mask effect, VarNet effect and co-adaptation for pairs of runs; own-mask PSNR, train minus val
python scripts/eval/brain_static_vs_loupe_swap_summary.py --swap $OUT/swap

# Diagnostics: convergence, S's support and its gradients (CPU), and the joint VarNet S came from as a reference (GPU)
TORCHDYNAMO_DISABLE=1 CUDA_VISIBLE_DEVICES= python scripts/eval/brain_static_vs_loupe_diagnostics.py --report $OUT --queue $QUEUE --shared-run $S_RUN --sections train_loss masks trajectory dead_gradient --device cpu --threads 64
CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_diagnostics.py --report $OUT --queue $QUEUE --shared-run $S_RUN --sections reference --device cuda

# Follow-up (followup_proposal.md): the new VarNets with their seed's masks, val and train, then its frozen criteria
[[ -e $OUT/followup/swap_val_frozen_learned_s42.pt ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_swap.py --queue $QUEUE --recipients $FOLLOWUP_RUNS --arms $FOLLOWUP_ARMS --donors same_seed --split val --out $OUT/followup
[[ -e $OUT/followup/swap_train_frozen_learned_s42.pt ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_swap.py --queue $QUEUE --recipients $FOLLOWUP_RUNS --arms $FOLLOWUP_ARMS --donors same_seed --split train --out $OUT/followup
python scripts/eval/brain_static_vs_loupe_followup_summary.py --swap $OUT/swap --followup $OUT/followup --queue $QUEUE --shared $S_RUN/best_model.pt

# Long schedule (longschedule_proposal.md): the 130-epoch VarNets with their seed's long masks, val and train, then its
# frozen criteria and each run's trainer-val peak
LONG_RUNS="long_static_s42 long_static_s43 long_static_s44 long_uniform_s42 long_uniform_s43 long_uniform_s44"
[[ -e $OUT/longschedule/swap_val_long_static_s42.pt ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_swap.py --queue $QUEUE --recipients $LONG_RUNS --arms long_static long_uniform --donors same_seed --split val --out $OUT/longschedule
[[ -e $OUT/longschedule/swap_train_long_static_s42.pt ]] || CUDA_VISIBLE_DEVICES=0 python scripts/eval/brain_static_vs_loupe_swap.py --queue $QUEUE --recipients $LONG_RUNS --arms long_static long_uniform --donors same_seed --split train --out $OUT/longschedule
python scripts/eval/brain_static_vs_loupe_longschedule_summary.py --queue $QUEUE
