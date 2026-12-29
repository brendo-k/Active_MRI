"""Before any training: does every arm start where the proposal says?

For each starting network (F_blue_s42, L_blue_s42-44) this builds its arms' models as train.py does, loads the baseline's
weights through the trainer's own loader (`output.init_checkpoint`), and on every FLAIR dev slice checks that
- the fixed-draw PSNR reproduces the baseline's stored score within 0.002 dB,
- `fixed` draws, in training mode, the mask the baseline draws at evaluation, and
- `learned` (offset 0) draws `fixed`'s mask; the count of differing locations is reported.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python reports/multistep_adaptivity__fixed_learned_map_r8/analysis/start_check.py
"""
import json
import logging
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / 'scripts' / 'eval')]

from activemri.training.builders import build_dataloaders, build_train_config  # noqa: E402
from activemri.training.trainer import Sequential_Trainer, build_model  # noqa: E402
from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402
from activemri.utils.multistep import masked_slice_metrics  # noqa: E402
from tests.test_fixed_learned_map_launch import LOCAL  # noqa: E402
from tests.test_multistep_launch import composed  # noqa: E402

STORED = Path('/export/scratch/bkadota/sdd_sync/scores')
TOLERANCE_DB = 0.002
STARTS = {'F_blue_s42': ('F_fixed_r1', 'F_learned_r1'), 'L_blue_s42': ('L_fixed_s42',), 'L_blue_s43': ('L_fixed_s43',),
          'L_blue_s44': ('L_fixed_s44',)}
DEVICE = 'cuda'


def arm_config(arm):
    import subprocess
    command = f'source "{LOCAL}" && finetune_arm_args "$1" && printf "%s\\0" "${{ARM_ARGS[@]}}" "${{RECIPE[@]}}"'
    built = subprocess.run(['bash', '-c', command, 'bash', arm], capture_output=True, text=True, check=True)
    return composed(built.stdout.split('\0')[:-1])


def started_model(options):
    trainer = Sequential_Trainer.__new__(Sequential_Trainer)
    trainer.model, trainer.device, trainer.logger = build_model(options).to(DEVICE), DEVICE, logging.getLogger(__name__)
    trainer._load_initial_weights(options.init_checkpoint)
    trainer.model.requires_grad_(False)
    trainer.model.store_visuals = False
    return trainer.model


@torch.no_grad()
def main():
    result = {}
    for start, arms in STARTS.items():
        configs = {arm: arm_config(arm) for arm in arms}
        options = {arm: build_train_config(cfg) for arm, cfg in configs.items()}
        models = {arm: started_model(options[arm]) for arm in arms}
        cfg = configs[arms[0]]
        cfg.datasets.num_workers = 4
        _, val_loader = build_dataloaders(cfg)
        psnr, differing, slices = [], {'training_vs_evaluation': 0, 'learned_vs_fixed': 0}, 0
        for batch in val_loader:
            kspace, target = batch['kspace'].to(DEVICE), batch['target'].to(DEVICE)
            fixed = models[arms[0]].eval()
            evaluated = fixed(target, kspace)
            metric_mask = metric_mask_from_real_kspace(kspace, batch['anatomy']).bool().float()
            psnr += masked_slice_metrics(evaluated['output'], target if target.dim() == 4 else target.unsqueeze(1),
                                         metric_mask)['psnr'].tolist()
            trained = fixed.train()(target, kspace)['mask']
            differing['training_vs_evaluation'] += int((trained != evaluated['mask']).sum())
            if len(arms) > 1:
                learned = models[arms[1]].train()(target, kspace)['mask']
                differing['learned_vs_fixed'] += int((learned != trained).sum())
            slices += len(kspace)
        stored = json.loads((STORED / f'{start}.json').read_text())['means']['psnr']['all']
        mean = sum(psnr) / len(psnr)
        result[start] = {'slices': slices, 'psnr_db': mean, 'stored_psnr_db': stored, 'differing_locations': differing,
                         'reproduces_the_stored_score': abs(mean - stored) <= TOLERANCE_DB}
        print(start, json.dumps(result[start]), flush=True)
    out = Path(__file__).resolve().parents[1] / 'start_check.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    assert all(entry['reproduces_the_stored_score'] for entry in result.values())


if __name__ == '__main__':
    main()
