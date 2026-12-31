#!/bin/bash
# Regenerates the upright readout (readout a), the training curves and the convergence table from the score files and
# training logs in this folder. No GPU.
#
# scores/*_d4_tF.{json,npz}: train.sbatch scored each D4 run on CoreHPC (RTX PRO 6000) right after training:
#   python scripts/eval/eval_multistep_adaptivity.py score --run <run dir> --name <run> --out <scores> --gradients
# scores/{F,Fb}_4_s42_lrs_tF.* are copies of reports/multistep_adaptivity__seqmri_lr_bias_r8/scores/ and
# scores/L_1_s42_fscr1_tF.* of reports/multistep_adaptivity/fscr1/scores/ (rescore check: control_rescore/).
# logs/<run>.train.log are the runs' train_sequential.log files.
# figures/scorer/*.png need the scorer's figure folders of all six runs (CoreHPC scores/figures/<run>/), passed as
# SCORER_FIGURES; without it they are kept as they are.
# scores_d4/<run>__g<element>.{json,npz} (readout b): eval_d4.sbatch scored every dev slice under each of the 8 D4
# elements on CoreHPC (RTX PRO 6000, job 3330810):
#   python scripts/eval/eval_multistep_adaptivity.py score --run <run dir> --name <run>__g<e> --out <scores_d4> --d4-element <e>
# Every command overwrites its outputs; delete upright.*, curves.json, convergence.*, transformed.* and figures/ to force
# a recompute.
set -euo pipefail
cd "$(dirname "$0")/../.."

python reports/multistep_adaptivity__d4_augmentation/analysis/upright.py all ${SCORER_FIGURES:+--scorer-figures "$SCORER_FIGURES"}
python reports/multistep_adaptivity__d4_augmentation/analysis/transformed.py
