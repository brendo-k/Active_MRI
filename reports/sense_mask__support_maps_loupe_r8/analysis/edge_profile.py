"""Where, relative to the pre_network support edge, does each arm's error sit, and with which sign?

Reads the saved val images (score.py): EXP_DIR/scores/reference_images.npz (target, pre_support, trainer_mask) and
EXP_DIR/scores/<arm>_images.npz (output). Every pixel gets a signed distance to the nearest edge of its slice's
support (px; negative inside the support, positive outside; holes such as the ventricles count as outside). Per arm,
protocol and scanner group (Biograph mMR apart from the rest), each distance bin reports, as a fraction of the slice's
target max:
  signed_error  mean of output - target (> 0: the output is too bright)
  abs_error     mean |output - target|
  output, target  mean values
over all pixels ('image') and over the trainer metric mask only ('trainer').

    python reports/sense_mask__support_maps_loupe_r8/analysis/edge_profile.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

EXP_DIR = Path(os.environ.get('EXP_DIR', '/export/scratch/bkadota/sense_mask__support_maps_loupe_r8'))
REPO = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parent.parent / 'results'
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'
ARMS = tuple(f'{method}_s{seed}' for seed in (42, 43, 44) for method in ('null', 'pre'))
BIN_EDGES = np.concatenate([[-1000], np.arange(-30, 31, 2), [1000]])
BANDS = {'inside >20 px': (-1000, -20), 'inside 10-20 px': (-20, -10), 'inside 4-10 px': (-10, -4),
         'inside 0-4 px': (-4, 0), 'outside 0-4 px': (0, 4), 'outside 4-10 px': (4, 10), 'outside >10 px': (10, 1000)}
SLICE_CHUNK = 64


def signed_distance(support):
    inside = distance_transform_edt(support)
    outside = distance_transform_edt(~support)
    return np.where(support, -inside + 0.5, outside - 0.5)


def slice_groups(keys):
    manifest = pd.read_csv(MANIFEST).set_index('file')
    rows = pd.DataFrame(json.loads((Path(RESULTS) / 'null_s42_slices.json').read_text()))
    rows['key'] = rows.fname + ':' + rows.slice_id.astype(str)
    rows = rows.set_index('key').loc[keys]
    scanner = np.where(manifest.loc[rows.fname, 'model'].values == 'Biograph_mMR', 'biograph', 'other')
    return rows.condition.values, scanner


def main():
    reference = np.load(EXP_DIR / 'scores' / 'reference_images.npz')
    keys = reference['keys']
    target = reference['target'].astype(np.float32)
    support = reference['pre_support']
    trainer = reference['trainer_mask']
    peak = target.reshape(len(keys), -1).max(axis=1)
    protocol, scanner = slice_groups(keys)
    distance = np.stack([signed_distance(s) for s in support])
    distance_bin = np.digitize(distance, BIN_EDGES[1:-1])
    nbins = len(BIN_EDGES) - 1
    groups = sorted({(p, s) for p, s in zip(protocol, scanner)})
    group_index = np.array([groups.index((p, s)) for p, s in zip(protocol, scanner)])

    rows = []
    for arm in ARMS:
        output = np.load(EXP_DIR / 'scores' / f'{arm}_images.npz')['output']
        assert output.shape == target.shape
        sums = {region: np.zeros((len(groups) * nbins, 5)) for region in ('image', 'trainer')}
        for start in range(0, len(keys), SLICE_CHUNK):
            chunk = slice(start, start + SLICE_CHUNK)
            scale = peak[chunk, None, None]
            out = output[chunk].astype(np.float32) / scale
            tgt = target[chunk] / scale
            error = out - tgt
            cell = (group_index[chunk, None, None] * nbins + distance_bin[chunk]).ravel()
            values = np.stack([np.ones_like(error), error, np.abs(error), out, tgt], axis=-1).reshape(-1, 5)
            for region, weight in (('image', None), ('trainer', trainer[chunk].ravel())):
                chosen = slice(None) if weight is None else weight
                for column in range(5):
                    sums[region][:, column] += np.bincount(cell[chosen], weights=values[chosen, column],
                                                           minlength=len(groups) * nbins)
        method, seed = arm.split('_s')
        for region, table in sums.items():
            for g, (prot, scan) in enumerate(groups):
                for b in range(nbins):
                    count, signed, absolute, out_sum, tgt_sum = table[g * nbins + b]
                    if count == 0:
                        continue
                    rows.append({'arm': arm, 'method': method, 'seed': int(seed), 'protocol': prot, 'scanner': scan,
                                 'region': region, 'bin_lo': float(BIN_EDGES[b]), 'bin_hi': float(BIN_EDGES[b + 1]),
                                 'pixels': int(count), 'signed_error': signed / count, 'abs_error': absolute / count,
                                 'output': out_sum / count, 'target': tgt_sum / count})
        print(arm, 'done', flush=True)

    profile = pd.DataFrame(rows)
    profile.to_csv(RESULTS / 'edge_profile.csv', index=False)

    bands = []
    for (region, method, protocol, scan), frame in profile.groupby(['region', 'method', 'protocol', 'scanner']):
        for band, (lo, hi) in BANDS.items():
            chosen = frame[(frame.bin_lo >= lo) & (frame.bin_hi <= hi)]
            per_seed = chosen.groupby('seed').apply(
                lambda f: pd.Series({name: np.average(f[name], weights=f.pixels)
                                     for name in ('signed_error', 'abs_error', 'output', 'target')}))
            bands.append({'region': region, 'method': method, 'protocol': protocol, 'scanner': scan, 'band': band,
                          **{f'{name}_seeds': [round(v, 5) for v in per_seed[name]] for name in per_seed.columns}})
    (RESULTS / 'edge_bands.json').write_text(json.dumps(bands, indent=1) + '\n')
    frame = pd.DataFrame(bands)
    frame = frame[(frame.region == 'image')]
    with pd.option_context('display.width', 250, 'display.max_rows', 400, 'display.max_colwidth', 40):
        print(frame[['method', 'protocol', 'scanner', 'band', 'signed_error_seeds', 'abs_error_seeds',
                     'target_seeds']].to_string(index=False))


if __name__ == '__main__':
    main()
