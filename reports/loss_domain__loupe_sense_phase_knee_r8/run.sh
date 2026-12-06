#!/bin/bash
# Regenerates every result file in this folder. Stages that need checkpoints or a GPU run only with WITH_CHECKPOINTS=1.
#
# scores/*.{json,npz} are the scorer's output: each run was scored by queue.sh on the lab server right after training,
# on the same GPU, at run state 1 (8f19381):
#   python scripts/eval/eval_multistep_adaptivity.py score --run <run dir> --name <run> --out <scores>
# logs/ holds the training, scoring and queue logs copied from /export/scratch/bkadota/loss_domain__loupe_sense_phase_knee_r8.
# Checkpoints: /export/scratch/bkadota/loss_domain__loupe_sense_phase_knee_r8/runs/<run>/last_model.pt (untracked).
# Delete summary.json, curves.json, analysis/{maps.npz,recons.npz,layout.json,realness.json} and figures/*.png to
# force a recompute; every command below overwrites its outputs anyway.
set -euo pipefail
cd "$(dirname "$0")/../.."

RUNS_DIR=${RUNS_DIR:-/export/scratch/bkadota/loss_domain__loupe_sense_phase_knee_r8/runs}
ARMS="Kc_free_s42 Kc_sym_s42 Kcvc_free_s42 Kcvc_sym_s42 Kc_free_s43 Kc_sym_s43 Kcvc_free_s43 Kcvc_sym_s43 Tc_free_s42 Tc_sym_s42 Tcvc_free_s42 Tcvc_sym_s42"
RUN_PATHS=$(for a in $ARMS; do printf '%s ' "$RUNS_DIR/$a"; done)

if [[ "${WITH_CHECKPOINTS:-0}" == 1 ]]; then
  python scripts/diagnostics/loupe_map_asymmetry.py $RUN_PATHS --out reports/loss_domain__loupe_sense_phase_knee_r8/analysis/layout.json
  python scripts/diagnostics/sense_map_realness.py $RUN_PATHS --slices 32 --out reports/loss_domain__loupe_sense_phase_knee_r8/analysis/realness.json
  python reports/loss_domain__loupe_sense_phase_knee_r8/analysis/summarise.py maps recons --runs-dir $RUNS_DIR
fi
python reports/loss_domain__loupe_sense_phase_knee_r8/analysis/summarise.py tables curves figures
