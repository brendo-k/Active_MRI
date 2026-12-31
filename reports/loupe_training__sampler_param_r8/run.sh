#!/usr/bin/env bash
# Regenerates the result files of reports/loupe_training__sampler_param_r8/:
#   bash reports/loupe_training__sampler_param_r8/run.sh scores    guards, scores, swap and Poisson readouts, masks, summary
#   bash reports/loupe_training__sampler_param_r8/run.sh figures   figures/*.png
# RUNS holds the 21 run directories, trained on CoreHPC RTX PRO 6000s through
# scripts/launch/hpc/loupe_training__sampler_param_r8/train.sbatch at run state 459b554 (~/scratch/loupe_training__sampler_param_r8/runs
# there; copied to /export/scratch/bkadota/loupe_training__sampler_param_r8/runs on the lab server, linked as checkpoints/spr8_*).
# FROZEN_RUNS holds week 1's runs (reports/loupe_training__seed_spread_r8/): its F_m*_v* networks and J_s* masks.
# The scores were produced on CoreHPC by score.sbatch at 7e2f147 (3 h 31 min on an RTX PRO 6000), the figures on the lab
# server (RTX A6000) at f8fbb67; the scoring code is the same at both commits. Pick the GPU with CUDA_VISIBLE_DEVICES.
# The score step reuses scores.per_slice.npz: delete it to force a rescore.
set -euo pipefail
cd "$(dirname "$0")/../.."
STAGE=${1:?usage: run.sh scores|figures}
REPORT=reports/loupe_training__sampler_param_r8
RUNS=${RUNS:-/export/scratch/bkadota/loupe_training__sampler_param_r8/runs}
FROZEN_RUNS=${FROZEN_RUNS:-/export/scratch/bkadota/loupe_training__seed_spread_r8/runs}

if [[ "$STAGE" == scores ]]; then
    mapfile -t ALL_RUNS < <(find "$RUNS" -mindepth 1 -maxdepth 1 -type d -regextype posix-extended \
        -regex '.*/(L|U0|UA|D|L_r[0-9]+)_s[0-9]+' | sort)
    {
        python scripts/diagnostics/sampler_param_r8_checks.py fraction --runs "${ALL_RUNS[@]}"
        python scripts/diagnostics/seed_spread_r8_checks.py run-info --commit 459b554a3f757250623b0e2ef5097c8e0ba982d6 --runs "${ALL_RUNS[@]}"
    } 2>&1 | tee "$REPORT/guards.txt"
    python scripts/eval/sampler_param_r8_score.py --runs-dir "$RUNS" --frozen-runs-dir "$FROZEN_RUNS" --out "$REPORT/scores.json"
    python scripts/plots/sampler_param_r8_masks.py --runs-dir "$RUNS" --out "$REPORT/masks.json"
    python scripts/eval/sampler_param_r8_summary.py --scores "$REPORT/scores.json" --out "$REPORT/summary.json" --week1-scores reports/loupe_training__seed_spread_r8/full.json
else
    python scripts/plots/sampler_param_r8_figures.py --runs-dir "$RUNS" --scores "$REPORT/scores.json" --out "$REPORT/figures" --data-root 'hpc=/export/scratch/bkadota/fastmri_raw/{anatomy}' local_batch2=/export/scratch/bkadota/fastmri_raw/knee
fi
