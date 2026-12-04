#!/bin/bash
# The multistep_adaptivity__seqmri_rotation15 validation job (reports/multistep_adaptivity__seqmri_rotation15/proposal.md).
# Training jobs are submitted with --dependency=afterok on it, so they start only if every check passes:
# - the shipped commit, clean, and the test suite on this CUDA node;
# - each arm trains for 10% of one epoch exactly as train.sbatch does;
# - its train and val loaders rotate (several angles in one batch, all within ±15°), the same slice pinned to several
#   angles keeps one k-space support (the fixed region depends on the volume's acquired box, not on the angle; volumes
#   differ in width, so a mixed batch holds several supports), and the train loader's time per batch with 14 workers;
# - each smoke run is scored with --limit 120 on the rotated dev half: realised fraction, no draw outside the acquired
#   region, the twin's swap null, F reading its data, and the scores record the rotation;
# - every run recorded the shipped commit.
# Smoke-run SSIM is not checked: 10% of an epoch is far from trained.
# Submit from $EXP_DIR (~/scratch/multistep_adaptivity__seqmri_rotation15):
#
#   sbatch --gres=gpu:nvidia_rtx_pro_6000:1 --export=ALL,GPU_NAME='RTX PRO 6000',EXPECTED_COMMIT=<shipped hash> \
#       code/scripts/launch/hpc/multistep_adaptivity__seqmri_rotation15/validate.sbatch
#
#SBATCH --job-name=seqmri_rot15_validate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=06:00:00
#SBATCH --output=slurm_log/%x-%j.log

set -uo pipefail
TOPIC=multistep_adaptivity__seqmri_rotation15
source "${EXP_DIR:-$HOME/scratch/$TOPIC}/code/scripts/launch/hpc/$TOPIC/common.sh"
: "${EXPECTED_COMMIT:?submit with --export=ALL,GPU_NAME=<card>,EXPECTED_COMMIT=<hash>}"
start_job
OUT="$EXP_DIR/validate/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
read -r -a SMOKE_ARMS <<< "${SMOKE_ARMS-F_4_s42_rot15_tF Fb_4_s42_rot15_tF L_1_s42_rot15_tF}"
CHECKS=()
declare -A RESULT

check() {
    local name="$1"
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then RESULT[$name]=pass; else RESULT[$name]=FAIL; fi
    CHECKS+=("$name")
    echo "$(date +%H:%M:%S) $name: ${RESULT[$name]}"
}

shipped_commit() {
    git rev-parse HEAD
    [[ "$(git rev-parse HEAD)" == "$EXPECTED_COMMIT" && -z "$(git status --porcelain --untracked-files=no)" ]]
}

smoke() {
    (rotation_arm_args "$1" && python train.py "${ARM_ARGS[@]}" "${RECIPE[@]}" "output.out_dir=$OUT/$1" \
        training.num_epochs=1 training.limit_batches=0.1)
}

rotates() {
    cat > "$OUT/rotates_check.py" <<'EOF_PY'
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from activemri.training.builders import build_dataloaders


PINNED_ANGLES = (-15.0, -6.0, 0.0, 9.0, 15.0)
SLICES_PER_DATASET = 6


def support(item):
    return torch.view_as_complex(item['kspace'].contiguous()).abs().sum(0) > 0


def slices_whose_support_moves_with_the_angle(datasets):
    """The fixed region depends on each volume's acquired box (volumes differ in width), never on the angle: the same
    slice pinned to every angle in PINNED_ANGLES must have one support."""
    moved, checked = [], 0
    for position, dataset in enumerate(datasets):
        for index in torch.linspace(0, len(dataset) - 1, SLICES_PER_DATASET).long().tolist():
            supports = []
            for angle in PINNED_ANGLES:
                dataset.rotation_angle_deg = angle
                supports.append(support(dataset[index]))
            dataset.rotation_angle_deg = None
            checked += 1
            if not all(torch.equal(s, supports[0]) for s in supports):
                moved.append((position, index))
    return moved, checked


def main(run_dir):
    cfg = OmegaConf.load(Path(run_dir) / '.hydra' / 'config.yaml')
    train_loader, val_loader = build_dataloaders(cfg)
    problems = []
    for name, loader in (('train', train_loader), ('val', val_loader)):
        batch = next(iter(loader))
        angles = batch['rotation_deg'].tolist() if 'rotation_deg' in batch else []
        batch_supports = torch.view_as_complex(batch['kspace'].contiguous()).abs().sum(1) > 0
        distinct = len({tuple(s.flatten().nonzero().flatten().tolist()) for s in batch_supports})
        moved, checked = slices_whose_support_moves_with_the_angle(loader.dataset.datasets)
        print(name, 'rotation_max_deg', cfg.datasets.rotation_max_deg, 'angles', [round(a, 2) for a in angles],
              f'| distinct supports in the batch (one per acquired box): {distinct}',
              f'| slices pinned to {PINNED_ANGLES}: {checked}, support moved with the angle: {moved}')
        if len(set(angles)) < 3 or any(abs(a) > 15 for a in angles) or moved or not checked:
            problems.append(name)
    started, batches = time.time(), 0
    for batch in train_loader:
        batches += 1
        if batches == 30:
            break
    print(f'train loader, {cfg.datasets.num_workers} workers: {(time.time() - started) / batches:.2f} s per batch '
          f'of {cfg.training.batch_size} (first 30 batches, worker start-up included)')
    print('problems', problems)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
EOF_PY
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python "$OUT/rotates_check.py" "$OUT/$1"
}

score() {
    python scripts/eval/eval_multistep_adaptivity.py score --run "$OUT/$1" --name "$1" --out "$OUT/scores" \
        --limit 120 --no-wandb --gradients --workers 14
}

nulls() {
    python - "$OUT/scores" "$@" <<'EOF_PY'
import json, sys
from pathlib import Path

scores = Path(sys.argv[1])
problems = []
for name in sys.argv[2:]:
    scored = json.loads((scores / f'{name}.json').read_text())
    guards = scored['guards']
    print(name, 'rotation', scored['rotation'], 'realised', round(scored['means']['realised_fraction']['all'], 4),
          'PSNR', round(scored['means']['psnr']['all'], 3))
    if scored['rotation'].get('rotation_max_deg') != 15:
        problems.append(f"{name}: scored without the ±15° rotation ({scored['rotation']})")
    if not guards['realised_fraction_within_0.002']:
        problems.append(f"{name}: realised fraction off target")
    if not guards['no_draws_outside_the_acquired_region']:
        problems.append(f"{name}: up to {guards['most_draws_outside_the_acquired_region']} draws outside the acquired region")
    if name.startswith('L_'):
        continue
    moved = scored['data_swap']['moved_by_step']['all']
    if scored['counterfactual_with_own_data_reproduces_every_step'] is not True:
        problems.append(f'{name}: the swap function does not reproduce its own steps')
    if name.startswith('Fb_'):
        cost = scored['swap_cost']['psnr']['all']
        if any(value != 0 for value in moved) or cost['mean'] != 0 or cost['ci95'] != [0.0, 0.0]:
            problems.append(f"{name}: the twin's swap null fails (moved {moved}, cost {cost['mean']} {cost['ci95']})")
    elif not any(value > 0 for value in moved):
        problems.append(f'{name}: a data swap moved nothing, so it reads no data')
print('\n'.join(problems) or 'guards hold on the rotated dev half, the twin null holds and F reads its data')
sys.exit(1 if problems else 0)
EOF_PY
}

run_info_commits() {
    python - "$OUT" "$EXPECTED_COMMIT" "${#SMOKE_ARMS[@]}" <<'EOF_PY'
import json, sys
from pathlib import Path

infos = {path.parent.name: json.loads(path.read_text()) for path in Path(sys.argv[1]).glob('*/run_info.json')}
bad = {name: (info['commit'], info['dirty_tracked_files']) for name, info in infos.items()
       if info['commit'] != sys.argv[2] or info['dirty_tracked_files']}
print(f'{len(infos)} runs recorded', {name: info['commit'] for name, info in infos.items()})
print(f'not the shipped commit, or dirty: {bad}' if bad else 'every run recorded the shipped commit, clean')
sys.exit(1 if bad or len(infos) != int(sys.argv[3]) else 0)
EOF_PY
}

check commit shipped_commit
check tests python -m pytest -q tests
SCORED=()
for arm in ${SMOKE_ARMS[@]+"${SMOKE_ARMS[@]}"}; do
    check "smoke_$arm" smoke "$arm"
    check "rotates_$arm" rotates "$arm"
    check "score_$arm" score "$arm"
    SCORED+=("$arm")
done
[[ ${#SCORED[@]} -gt 0 ]] && check nulls nulls "${SCORED[@]}"
check run_info run_info_commits

echo
failed=0
for name in "${CHECKS[@]}"; do
    printf '  %-40s %s\n' "$name" "${RESULT[$name]}"
    [[ "${RESULT[$name]}" == pass ]] || failed=1
done
echo "logs: $OUT"
exit "$failed"
