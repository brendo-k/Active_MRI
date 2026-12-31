"""The frozen criteria of proposal.md and the contrasts beside them, on the FLAIR dev half.

Every contrast is a per-slice difference averaged over its repeats (SeqMRI: 2, LOUPE: 3); its 95% interval resamples volumes. Groups:
all slices, the protocol where SeqMRI leads LOUPE (exactly 198 acquired columns x 320 rows; 6 of all 40 val volumes), and every other scan.
Writes results/contrasts.csv and results/criteria.json.

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/compare.py
"""
import json
import sys

import numpy as np
import pandas as pd

from common import AT_TEST, LOUPE, PAIRS, REPO, RESULTS, SEQMRI, arrays

sys.path.insert(0, str(REPO))
from activemri.utils.multistep import cluster_bootstrap  # noqa: E402

BAR_DB, DRAWS = 0.05, 10_000
CENTRE, PROTOCOL_BUDGET = 100, 198 * 320 / 8
METRICS = ('psnr', 'ssim', 'nmse')


def control(new):
    return PAIRS[new][0]


def differences(runs, first, second):
    return [(first(new), second(new)) for new in runs]


CONTRASTS = {
    'SeqMRI: new draw - blue noise': differences(SEQMRI, lambda n: n, control),
    'SeqMRI: trained with it - only at test': differences(SEQMRI, lambda n: n, lambda n: control(n) + AT_TEST),
    'SeqMRI: only at test - blue noise': differences(SEQMRI, lambda n: control(n) + AT_TEST, control),
    'LOUPE: new draw - blue noise': differences(LOUPE, lambda n: n, control),
    'LOUPE: trained with it - only at test': differences(LOUPE, lambda n: n, lambda n: control(n) + AT_TEST),
    'LOUPE: only at test - blue noise': differences(LOUPE, lambda n: control(n) + AT_TEST, control),
    'SeqMRI - LOUPE, blue noise': [('F_shifted_r1', 'L_shifted_s42')],
    'SeqMRI - LOUPE, new draw only at test': [('F_shifted_r1' + AT_TEST, 'L_shifted_s42' + AT_TEST)],
    'SeqMRI - LOUPE, new draw': [('F_greedy_r1', 'L_greedy_s42')],
}


def load():
    names = {name for pairs in CONTRASTS.values() for pair in pairs for name in pair}
    scores = {name: arrays(name) for name in sorted(names)}
    first = next(iter(scores.values()))
    for name, score in scores.items():
        if any((score[key] != first[key]).any() for key in ('volume', 'slice_id')) or score['draw_seeds'].tolist() != [0]:
            raise SystemExit(f'{name} was scored on other slices or draws')
    budget = np.round(first['step_budget'][:, :, 0].sum(1) + CENTRE)
    return scores, first['volume'], budget == PROTOCOL_BUDGET


def outcome(repeats, interval):
    if interval[1] < 0:
        return 'harm'
    if interval[0] <= 0:
        return 'no effect'
    return 'success' if min(repeats) >= BAR_DB else 'small'


def main():
    scores, volumes, protocol = load()
    groups = {'all': np.ones(len(volumes), bool), '198-line protocol': protocol, 'other scans': ~protocol}
    rows = []
    for label, pairs in CONTRASTS.items():
        for metric in METRICS:
            each = np.stack([scores[a][metric][:, 0] - scores[b][metric][:, 0] for a, b in pairs])
            for group, keep in groups.items():
                pooled = cluster_bootstrap(each.mean(0)[keep], volumes[keep], np.zeros(keep.sum()), draws=DRAWS)
                rows.append({'contrast': label, 'metric': metric, 'group': group, 'slices': int(keep.sum()), 'volumes': pooled['n_volumes'],
                             'mean': pooled['mean'], 'low': pooled['ci95'][0], 'high': pooled['ci95'][1],
                             **{f'repeat_{i + 1}': float(value) for i, value in enumerate(each[:, keep].mean(1))}})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'contrasts.csv', index=False, float_format='%.6f')
    print(table[table.metric == 'psnr'].round(3).to_string(index=False))

    criteria = {}
    for label in ('SeqMRI: new draw - blue noise', 'LOUPE: new draw - blue noise'):
        row = table[(table.contrast == label) & (table.metric == 'psnr') & (table.group == 'all')].iloc[0]
        repeats = [row[f'repeat_{i + 1}'] for i in range(len(CONTRASTS[label]))]
        criteria[label] = {'repeats_db': repeats, 'mean_db': row['mean'], 'ci95_db': [row.low, row.high], 'bar_db': BAR_DB,
                           'outcome': outcome(repeats, (row.low, row.high))}
    label = 'SeqMRI: trained with it - only at test'
    row = table[(table.contrast == label) & (table.metric == 'psnr') & (table.group == 'all')].iloc[0]
    criteria[label] = {'repeats_db': [row.repeat_1, row.repeat_2], 'mean_db': row['mean'], 'ci95_db': [row.low, row.high],
                       'outcome': 'training adds' if min(row.repeat_1, row.repeat_2) > 0 and row.low > 0 else 'training does not add'}
    (RESULTS / 'criteria.json').write_text(json.dumps(criteria, indent=2) + '\n')
    print(json.dumps(criteria, indent=1))


if __name__ == '__main__':
    main()
