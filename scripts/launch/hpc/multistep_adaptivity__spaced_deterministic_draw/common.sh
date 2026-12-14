# Settings for the multistep_adaptivity__spaced_deterministic_draw CoreHPC jobs
# (reports/multistep_adaptivity__spaced_deterministic_draw/proposal.md). Sourced by the sbatch scripts, never run on the
# login node. Every arm is the fscr1 tier-F recipe (multistep_adaptivity's flair_arm_args) with its selection rule set:
#   L_<rule>_s<seed>   LOUPE (loupe_2d), mask in Adam at training.lr = 1e-3, as fscr1's L_1_s<seed>_fscr1_tF
#   F_<rule>_s<seed>   4-step SeqMRI sampler (seqmri_2d, signed-log input), its U-Net at sampler.lr = 1e-5
# <seed>: 42 (Stage 1), 43 or 44 (the seeds a provisional pass needs, proposal "Noise floor").
# <rule>: white = bernoulli (the control), blue = blue_noise, capped = capped, pair = capped_pair.

EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__spaced_deterministic_draw}"
source "$(dirname "${BASH_SOURCE[0]}")/../multistep_adaptivity/common.sh"

declare -A SELECTION=([white]=bernoulli [blue]=blue_noise [capped]=capped [pair]=capped_pair)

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

selection_arm_args() {
    local arm="$1"
    if [[ ! "$arm" =~ ^(L|F)_(white|blue|capped|pair)_s(42|43|44)$ ]]; then
        echo "unknown multistep_adaptivity__spaced_deterministic_draw arm '$arm'" >&2
        exit 1
    fi
    local kind="${BASH_REMATCH[1]}" rule="${BASH_REMATCH[2]}" seed="${BASH_REMATCH[3]}"
    if [[ "$kind" == F && "$rule" != white && "$rule" != blue ]]; then
        echo "$arm: F runs only white and blue in this branch (proposal, Stage 1)" >&2
        exit 1
    fi
    if [[ "$kind" == L ]]; then
        arm_args "L_1_s${seed}_fscr1_tF"
    else
        arm_args "F_4_s${seed}_fscr1_tF"
        set_arg sampler.lr=1e-5
    fi
    set_arg "sampler.selection=${SELECTION[$rule]}"
    set_arg "output.run_name=$arm"
}

# Draw seeds of the scores: the deterministic mask (0) for the new rules, the first coin flip for white; then 8 random
# draws of every arm (scored without the swap and sensitivity probes).
primary_draw_seed() { [[ "$1" == *_white_* ]] && echo 1 || echo 0; }
RANDOM_DRAW_SEEDS=(1 2 3 4 5 6 7 8)
