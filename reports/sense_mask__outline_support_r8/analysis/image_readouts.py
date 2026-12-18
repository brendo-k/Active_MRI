"""Per-slice readouts from the saved val images of all nine runs (float16 outputs written by the parked scorer).

Regions per slice: trainer = the metric mask; pre support = the 0.1-threshold support; outline support = the frozen
outline (production code, screen.py's SUPPORTS); kept = trainer inside the pre support (the mechanism report's region).
Per arm and slice:
  okept_sse, ocut_sse      squared error in the trainer mask inside / outside the outline support
  trainer_sse_f16          their sum (checks the float16 images against the scorer's float32 trainer_sse)
  kept_offset              mean of (output - target) / peak over the kept region (> 0: too bright), as offset.py of
                           reports/sense_mask__zeroed_maps_mechanism_r8
Per slice (no model): ocut_count, ocut_energy (target^2) and okept_count; trainer_count; outline_area and pre_area
(share of the FOV); noise_floor = median of target / peak outside both the metric mask and the pre support (the RSS
background level: a per-slice noise proxy; NaN when fewer than 100 such pixels).

    python reports/sense_mask__outline_support_r8/analysis/image_readouts.py
"""
import numpy as np
import pandas as pd

from common import METHODS, RESULTS, SEEDS, SUPPORTS, arm, image_file, reference_file, slices

MIN_KEPT, MIN_BACKGROUND = 10, 100


def main():
    reference = np.load(reference_file())
    keys = reference['keys']
    supports = np.load(SUPPORTS)
    assert (supports['keys'] == keys).all(), 'supports and reference slice order differ'
    targets, trainers, pre = reference['target'], reference['trainer_mask'], reference['pre_support']
    assert (supports['pre'] == pre).all(), 'production 0.1 support differs from the scorer\'s'
    outline = supports['outline']
    condition = slices(arm('null', 42)).condition.loc[keys].values

    per_slice = []
    for i, key in enumerate(keys):
        target = targets[i].astype(np.float32)
        peak = target.max()
        ocut = trainers[i] & ~outline[i]
        background = ~trainers[i] & ~pre[i]
        per_slice.append({'key': key, 'condition': condition[i], 'peak': float(peak),
                          'trainer_count': int(trainers[i].sum()), 'okept_count': int((trainers[i] & outline[i]).sum()),
                          'ocut_count': int(ocut.sum()), 'ocut_energy': float((target[ocut] ** 2).sum()),
                          'trainer_energy': float((target[trainers[i]] ** 2).sum()),
                          'kept_count': int((trainers[i] & pre[i]).sum()),
                          'outline_area': float(outline[i].mean()), 'pre_area': float(pre[i].mean()),
                          'noise_floor': float(np.median(target[background]) / peak)
                          if background.sum() >= MIN_BACKGROUND else np.nan})
    pd.DataFrame(per_slice).to_csv(RESULTS / 'image_slices.csv', index=False)

    rows = []
    for seed in SEEDS:
        for method in METHODS:
            name = arm(method, seed)
            data = np.load(image_file(name))
            assert (data['keys'] == keys).all(), name
            outputs = data['output']
            for i, key in enumerate(keys):
                target = targets[i].astype(np.float32)
                peak = target.max()
                error = outputs[i].astype(np.float32) - target
                squared = error ** 2
                kept = trainers[i] & pre[i]
                okept, ocut = trainers[i] & outline[i], trainers[i] & ~outline[i]
                rows.append({'key': key, 'seed': seed, 'method': method,
                             'okept_sse': float(squared[okept].sum()), 'ocut_sse': float(squared[ocut].sum()),
                             'trainer_sse_f16': float(squared[trainers[i]].sum()),
                             'kept_offset': float(error[kept].mean() / peak) if kept.sum() >= MIN_KEPT else np.nan})
            print(name, 'done', flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / 'image_arm_slices.csv', index=False)


if __name__ == '__main__':
    main()
