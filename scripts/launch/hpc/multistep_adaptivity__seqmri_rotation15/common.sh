# Settings for the multistep_adaptivity__seqmri_rotation15 CoreHPC jobs (reports/multistep_adaptivity__seqmri_rotation15/
# proposal.md). Sourced by the sbatch scripts, never run on the login node. Each arm is its upright control's recipe
# trained and validated on FLAIR slices turned by a fixed per-slice angle in ±15° (datasets.rotation_max_deg=15), so the
# recipes are not retyped:
#   F_4_s42_rot15_tF   F_4_s42_lrs_tF (seqmri_2d, sampler.lr=1e-4) on rotated slices
#   Fb_4_s42_rot15_tF  Fb_4_s42_lrs_tF (its data-blind twin) on rotated slices
#   L_1_s42_rot15_tF   L_1_s42_fscr1_tF (one-step LOUPE) on rotated slices
#   F_4_s42_rot15_lrs1e5  exploratory, not in the frozen proposal: F_4_s42_rot15_tF with sampler.lr=1e-5 (1e-6 after
#                         the step at 90), no twin
# Rotation costs about 0.4 s of CPU per slice (Fourier shears of every coil image), so the loader gets 14 of the job's 16
# CPUs.

EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__seqmri_rotation15}"
source "$(dirname "${BASH_SOURCE[0]}")/../multistep_adaptivity__seqmri_lr_bias_r8/common.sh"

rotation_arm_args() {
    local arm="$1"
    case "$arm" in
        F_4_s42_rot15_tF | Fb_4_s42_rot15_tF) lr_bias_arm_args "${arm/_rot15_/_lrs_}" ;;
        L_1_s42_rot15_tF) arm_args L_1_s42_fscr1_tF ;;
        F_4_s42_rot15_lrs1e5) lr_bias_arm_args F_4_s42_lrs_tF
                              set_arg sampler.lr=1e-5 ;;
        *) echo "unknown multistep_adaptivity__seqmri_rotation15 arm '$arm'" >&2
           exit 1 ;;
    esac
    set_arg datasets.rotation_max_deg=15
    set_arg datasets.num_workers=14
    set_arg "output.run_name=$arm"
}
