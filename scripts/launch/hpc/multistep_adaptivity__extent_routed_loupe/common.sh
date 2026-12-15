# Settings for the multistep_adaptivity__extent_routed_loupe CoreHPC jobs
# (reports/multistep_adaptivity__extent_routed_loupe/proposal.md). Sourced by the sbatch scripts, never run on the
# login node. Both arms are Stage 1's LOUPE recipe (multistep_adaptivity's flair_arm_args for L_1_s<seed>_fscr1_tF:
# tier F, 6 x 18 VarNet, 100 epochs, uniform-noise start) with coin-flip draws:
#   L_shared_s<seed>   one LOUPE map for every slice (the control)
#   L_route_s<seed>    one map for slices whose acquired k-space spans 198 columns x 320 rows (the Aera 198-line,
#                      640-readout FLAIR protocol), one more for every other slice
# <seed>: 42, 43 or 44. The references are Stage 1 runs of multistep_adaptivity__spaced_deterministic_draw, rescored here.

EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__extent_routed_loupe}"
source "$(dirname "${BASH_SOURCE[0]}")/../multistep_adaptivity/common.sh"

ROUTES='sampler.extent_routes=[[198,320]]'
REFERENCE_RUNS="${REFERENCE_RUNS:-$HOME/scratch/multistep_adaptivity__spaced_deterministic_draw/runs}"
REFERENCES=(F_white_s42 L_white_s42 L_white_s43 L_white_s44)
DRAW_SEEDS=(1 2 3 4 5 6 7 8)

set_arg() {
    local pair="$1" key="${1%%=*}" i
    for i in "${!ARM_ARGS[@]}"; do
        if [[ "${ARM_ARGS[$i]}" == "$key="* ]]; then
            ARM_ARGS[i]="$pair"
            return
        fi
    done
    ARM_ARGS+=("$pair")
}

routed_arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^L_(shared|route)_s(42|43|44)$ ]]; then
        echo "unknown multistep_adaptivity__extent_routed_loupe arm '$arm'" >&2
        exit 1
    fi
    local kind="${BASH_REMATCH[1]}" seed="${BASH_REMATCH[2]}"
    arm_args "L_1_s${seed}_fscr1_tF"
    set_arg sampler.selection=bernoulli
    set_arg "output.run_name=$arm"
    if [[ "$kind" == route ]]; then
        set_arg "$ROUTES"
    fi
}

# One run's scores on all 40 FLAIR val volumes and on all 40 test volumes, 8 coin-flip draws each; FIGURES step-grid
# figures per condition on val.
score_splits() {
    local run="$1" name="$2" figures="$3"
    python scripts/eval/eval_multistep_adaptivity.py score --run "$run" --name "${name}__val" --out "$SCORES_DIR" \
        --val-half all --draw-seeds "${DRAW_SEEDS[@]}" --no-swap --no-sensitivity --figures "$figures"
    python scripts/eval/eval_multistep_adaptivity.py score --run "$run" --name "${name}__test" --out "$SCORES_DIR" \
        --val-split test --val-half all --draw-seeds "${DRAW_SEEDS[@]}" --no-swap --no-sensitivity --figures 0
}
