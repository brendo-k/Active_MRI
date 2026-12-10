# Settings for the multistep_adaptivity__seqmri_rotation15 CoreHPC jobs (reports/multistep_adaptivity__seqmri_rotation15/
# proposal.md). Sourced by the sbatch scripts, never run on the login node. Each arm is its upright control's recipe
# trained and validated on FLAIR slices turned by a fixed per-slice angle in ±15° (datasets.rotation_max_deg=15), so the
# recipes are not retyped:
#   F_4_s42_rot15_tF   F_4_s42_lrs_tF (seqmri_2d, sampler.lr=1e-4) on rotated slices
#   Fb_4_s42_rot15_tF  Fb_4_s42_lrs_tF (its data-blind twin) on rotated slices
#   L_1_s42_rot15_tF   L_1_s42_fscr1_tF (one-step LOUPE) on rotated slices
#   F_4_s42_rot15_lrs1e<N>  exploratory, not in the frozen proposal: F_4_s42_rot15_tF with sampler.lr=1e-N (10x lower
#                           after the step at 90), no twin (1e5 on 12-07, 1e6 on 12-09)
#   L_1_s42_rot15_lrs1e<N>  exploratory: L_1_s42_rot15_tF with LOUPE's logits in their own Adam group at 1e-N
#   F_4_s42_rot15_lrs1e5_mixdecay  exploratory (12-10): F_4_s42_rot15_lrs1e5 with random-mask warm-up: 25% of training
#                                  batches draw every step from a flat map over the unsampled acquired k-space and train
#                                  only the reconstructor, falling linearly to 0 by epoch 30 (loupe_mask_commitment_r8's mixdecay)
#   L_1_s42_rot15_mixdecay         its control: L_1_s42_rot15_tF with the same warm-up
# Rotation costs about 0.4 s of CPU per slice (Fourier shears of every coil image), so the loader gets 14 of the job's 16
# CPUs.

EXP_DIR="${EXP_DIR:-$HOME/scratch/multistep_adaptivity__seqmri_rotation15}"
source "$(dirname "${BASH_SOURCE[0]}")/../multistep_adaptivity__seqmri_lr_bias_r8/common.sh"

set_mixdecay() {
    set_arg sampler.flat_mask_fraction=0.25
    set_arg sampler.flat_mask_decay_epochs=30
}

rotation_arm_args() {
    local arm="$1"
    case "$arm" in
        F_4_s42_rot15_tF | Fb_4_s42_rot15_tF) lr_bias_arm_args "${arm/_rot15_/_lrs_}" ;;
        L_1_s42_rot15_tF) arm_args L_1_s42_fscr1_tF ;;
        F_4_s42_rot15_lrs1e[0-9]) lr_bias_arm_args F_4_s42_lrs_tF
                                  set_arg "sampler.lr=1e-${arm##*lrs1e}" ;;
        L_1_s42_rot15_lrs1e[0-9]) arm_args L_1_s42_fscr1_tF
                                  set_arg "sampler.lr=1e-${arm##*lrs1e}" ;;
        F_4_s42_rot15_lrs1e5_mixdecay) lr_bias_arm_args F_4_s42_lrs_tF
                                       set_arg sampler.lr=1e-5
                                       set_mixdecay ;;
        L_1_s42_rot15_mixdecay) arm_args L_1_s42_fscr1_tF
                                set_mixdecay ;;
        *) echo "unknown multistep_adaptivity__seqmri_rotation15 arm '$arm'" >&2
           exit 1 ;;
    esac
    set_arg datasets.rotation_max_deg=15
    set_arg datasets.num_workers=14
    set_arg "output.run_name=$arm"
}
