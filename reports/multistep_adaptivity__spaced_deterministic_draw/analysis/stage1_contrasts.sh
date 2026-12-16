#!/usr/bin/env bash
# Stage 1 readouts and the frozen-criteria contrasts from train.sbatch's scores (ARM.npz = primary draw, ARM__draws.npz = draw seeds 1-8).
set -euo pipefail
cd "$(dirname "$0")/../../.."
R=reports/multistep_adaptivity__spaced_deterministic_draw
args=(--readout L_white=L_white_s42__draws --readout F_white=F_white_s42__draws)
for arm in L_blue L_capped L_pair F_blue; do
  args+=(--readout "${arm}=${arm}_s42:fixed" --readout "${arm}_random=${arm}_s42__draws"
         --contrast "${arm}-${arm}_random")
done
args+=(--contrast L_blue-L_white --contrast F_blue-F_white --contrast L_capped-L_white --contrast L_pair-L_white
       --contrast L_pair-L_blue --contrast L_capped_random-L_white --contrast L_pair_random-L_white --contrast F_white-L_white --contrast F_blue-L_blue)
.venv/bin/python $R/analysis/selection_contrasts.py --scores $R/stage1/scores "${args[@]}" --out $R/stage1/contrasts.json
