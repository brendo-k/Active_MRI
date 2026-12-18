"""Training-free screen of support rules on all val slices, and the production supports every later readout uses.

Per val slice and rule (rules.py), from the fully sampled data and the null_region runs' saved val outputs (seeds 42-44,
images of sense_mask__loss_region_r8):
  area, background_zeroed, cut_area, cut_energy   (rules.support_stats)
  cut_cost_s<seed>  trainer-region PSNR of that run's output times the support, minus without (dB): what a network that
                    is otherwise unchanged loses by outputting zero outside the support
Per protocol: means over slices, and the worst slice (lowest seed-mean cut cost); per protocol and scanner stratum for
the key rules.

Production supports: the trained outline_region_s42 sensitivity network's forward with mask_method 'pre_outline' and
'pre_network' (the support depends only on the k-space centre, not on the weights). Checked per slice against the torch
rules (OUTLINE, CURRENT) and the 0.1 support saved by the scorer; saved to SUPPORTS (scores/supports.npz) in the scorer's
slice order. Also the forward's median time per batch with each mask_method.

    python reports/sense_mask__outline_support_r8/analysis/screen.py --device cuda:0
"""
import argparse
import json
import os
import sys
import time

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import (OUTLINE_EXP_DIR, PARKED_ANALYSIS, PROTOCOLS, RESULTS, SEEDS, SUPPORTS, arm,  # noqa: E402
                    image_file, reference_file, slices, strata, val_loader)
from rules import CURRENT, KEY_RULES, OUTLINE, all_rules, calibration_rss, support_stats, trainer_psnr  # noqa: E402

sys.path.insert(0, str(PARKED_ANALYSIS))
import score as parked_score  # noqa: E402

from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    device = args.device
    torch.backends.cudnn.benchmark = False
    parked_score.EXP_DIR = OUTLINE_EXP_DIR
    net = parked_score.load_model(arm('outline', 42), device)[0].sensetivity_net

    reference = np.load(reference_file())
    keys = list(reference['keys'])
    position = {key: i for i, key in enumerate(keys)}
    outputs = {}
    for seed in SEEDS:
        data = np.load(image_file(arm('null', seed)))
        assert list(data['keys']) == keys, seed
        outputs[seed] = data['output']
    condition = slices(arm('null', 42)).condition
    production = {'outline': np.zeros((len(keys), *reference['target'].shape[1:]), bool)}
    production['pre'] = np.zeros_like(production['outline'])
    checks = {'outline_vs_rule_slices_differing': 0, 'outline_vs_rule_max_pixels': 0,
              'pre_vs_rule_slices_differing': 0, 'pre_vs_scorer_slices_differing': 0}
    times = {'pre_outline': [], 'pre_network': []}
    rows, batch_sizes = [], []
    for batch in val_loader(arm('null', 42), args.num_workers):
        kspace_real, target = batch['kspace'].to(device), batch['target'].to(device).unsqueeze(1).float()
        kspace = torch.view_as_complex(kspace_real.contiguous())
        anatomies = list(batch['anatomy'])
        batch_sizes.append(len(anatomies))
        batch_keys = [f'{f}:{int(s)}' for f, s in zip(batch['fname'], batch['slice_id'])]
        index = [position[k] for k in batch_keys]
        trainer = metric_mask_from_real_kspace(kspace_real, anatomies).bool()
        r = calibration_rss(kspace)
        assert r.shape[-2:] == target.shape[-2:], (r.shape, target.shape)
        rules = all_rules(r)

        (_, outline_support), seconds = timed(lambda: net(kspace, mask_method='pre_outline'))
        times['pre_outline'].append(seconds)
        (_, pre_support), seconds = timed(lambda: net(kspace, mask_method='pre_network'))
        times['pre_network'].append(seconds)
        outline_support, pre_support = outline_support.bool(), pre_support.bool()
        differing = (outline_support != rules[OUTLINE]).sum(dim=(1, 2, 3))
        checks['outline_vs_rule_slices_differing'] += int((differing > 0).sum())
        checks['outline_vs_rule_max_pixels'] = max(checks['outline_vs_rule_max_pixels'], int(differing.max()))
        checks['pre_vs_rule_slices_differing'] += int(((pre_support != rules[CURRENT]).sum(dim=(1, 2, 3)) > 0).sum())
        scorer_pre = torch.from_numpy(reference['pre_support'][index]).to(device).unsqueeze(1)
        checks['pre_vs_scorer_slices_differing'] += int(((pre_support != scorer_pre).sum(dim=(1, 2, 3)) > 0).sum())
        production['outline'][index] = outline_support[:, 0].cpu().numpy()
        production['pre'][index] = pre_support[:, 0].cpu().numpy()

        nulls = {s: torch.from_numpy(outputs[s][index].astype(np.float32)).to(device).unsqueeze(1) for s in SEEDS}
        own = {s: trainer_psnr(nulls[s], target, trainer) for s in SEEDS}
        for name, support in rules.items():
            stats = support_stats(support, trainer, target)
            for s in SEEDS:
                stats[f'cut_cost_s{s}'] = trainer_psnr(nulls[s] * support, target, trainer) - own[s]
            for i, key in enumerate(batch_keys):
                rows.append({'key': key, 'fname': batch['fname'][i], 'condition': condition[key], 'rule': name,
                             **{k: float(v[i]) for k, v in stats.items()}})

    frame = pd.DataFrame(rows)
    cost_columns = [f'cut_cost_s{s}' for s in SEEDS]
    frame['cut_cost_mean'] = frame[cost_columns].mean(axis=1)
    frame['stratum'] = strata(frame.fname).values
    grouped = frame.groupby(['condition', 'rule'])
    summary = grouped[['area', 'background_zeroed', 'cut_area', 'cut_energy', *cost_columns, 'cut_cost_mean']].mean()
    summary['worst_slice_cut_cost'] = grouped.cut_cost_mean.min()
    summary['slices'] = grouped.size()
    key_frame = frame[frame.rule.isin(KEY_RULES)]
    by_stratum = key_frame.groupby(['condition', 'stratum', 'rule']).agg(
        slices=('key', 'size'), volumes=('fname', 'nunique'), cut_cost_mean=('cut_cost_mean', 'mean'),
        worst_slice_cut_cost=('cut_cost_mean', 'min'), background_zeroed=('background_zeroed', 'mean'),
        cut_area=('cut_area', 'mean'))
    checks['slices'] = len(keys)
    checks['protocol_slices'] = {p: int((condition == p).sum()) for p in PROTOCOLS}
    checks['median_forward_seconds'] = {name: float(np.median(values)) for name, values in times.items()}
    checks['batch_size'] = max(batch_sizes)

    RESULTS.mkdir(exist_ok=True)
    summary.reset_index().to_csv(RESULTS / 'screen_summary.csv', index=False)
    key_frame.drop(columns=['fname']).to_csv(RESULTS / 'screen_slices.csv', index=False)
    by_stratum.reset_index().to_csv(RESULTS / 'screen_scanners.csv', index=False)
    (RESULTS / 'screen_checks.json').write_text(json.dumps(checks, indent=1) + '\n')
    SUPPORTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SUPPORTS, keys=np.array(keys), outline=production['outline'], pre=production['pre'])
    with pd.option_context('display.width', 250, 'display.max_rows', 300):
        print(summary.round(4).to_string())
        print(by_stratum.round(4).to_string())
    print(json.dumps(checks, indent=1))


if __name__ == '__main__':
    main()
