# Settings for the adaptivity_levers__variable_budget_stopping CoreHPC jobs
# (reports/adaptivity_levers__variable_budget_stopping/proposal.md). Sourced by the sbatch scripts, never run on the login
# node. Every arm is the blue-noise LOUPE baseline L_blue_s<seed> (selection_arm_args) with its training budget changed:
#   L_range_s<seed>   each training slice draws its own R log-uniformly from 4 to 16
#   L_R4_s<seed>      trained at R=4
# The control, L_blue_s<seed> trained at R=8, is reused from multistep_adaptivity__spaced_deterministic_draw.

EXP_DIR="${EXP_DIR:-$HOME/scratch/adaptivity_levers__variable_budget_stopping}"
source "$(dirname "${BASH_SOURCE[0]}")/../multistep_adaptivity__spaced_deterministic_draw/common.sh"

budget_arm_args() {
    local arm="$1" i
    if [[ ! "$arm" =~ ^L_(range|R4)_s(42|43|44)$ ]]; then
        echo "unknown adaptivity_levers__variable_budget_stopping arm '$arm'" >&2
        exit 1
    fi
    local budget="${BASH_REMATCH[1]}" seed="${BASH_REMATCH[2]}"
    selection_arm_args "L_blue_s$seed"
    set_arg "output.run_name=$arm"
    if [[ "$budget" == range ]]; then
        ARM_ARGS+=('sampler.acceleration_range=[4,16]')
        return
    fi
    for i in "${!RECIPE[@]}"; do
        if [[ "${RECIPE[$i]}" == --acceleration ]]; then
            RECIPE[i+1]=4
        fi
    done
}
