"""The key support rules on the training split (20% of local v1 train volumes, the runs' own train loader): target and
fully sampled k-space only, no model. Per protocol, means over slices of rules.support_stats (area, background_zeroed,
cut_area, cut_energy; as % here), so the rule picked on val is checked on the data the networks train on.

    python reports/sense_mask__outline_support_r8/analysis/train_screen.py --device cuda:0
"""
import argparse
import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import MANIFEST, RESULTS, arm, train_loader  # noqa: E402
from rules import KEY_RULES, all_rules, calibration_rss, support_stats  # noqa: E402

from activemri.utils.metric_mask import metric_mask_from_real_kspace  # noqa: E402


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-workers', type=int, default=8)
    args = parser.parse_args()
    manifest = pd.read_csv(MANIFEST, keep_default_na=False).set_index('file')
    rows = []
    for batch in train_loader(arm('null', 42), args.num_workers):
        kspace_real = batch['kspace'].to(args.device)
        target = batch['target'].to(args.device).unsqueeze(1).float()
        kspace = torch.view_as_complex(kspace_real.contiguous())
        trainer = metric_mask_from_real_kspace(kspace_real, list(batch['anatomy'])).bool()
        rules = all_rules(calibration_rss(kspace))
        for name in KEY_RULES:
            stats = support_stats(rules[name], trainer, target)
            for i, fname in enumerate(batch['fname']):
                entry = manifest.loc[fname]
                condition = 'brain' if entry.anatomy == 'brain' else f'knee-{entry.protocol}'
                rows.append({'condition': condition, 'fname': fname, 'rule': name,
                             **{k: 100 * float(v[i]) for k, v in stats.items()}})
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(['condition', 'rule'])
    summary = grouped[['area', 'background_zeroed', 'cut_area', 'cut_energy']].mean()
    summary['slices'] = grouped.size()
    summary['volumes'] = grouped.fname.nunique()
    summary['max_slice_cut_area'] = grouped.cut_area.max()
    summary.reset_index().to_csv(RESULTS / 'screen_train.csv', index=False)
    print(summary.round(3).to_string())


if __name__ == '__main__':
    main()
