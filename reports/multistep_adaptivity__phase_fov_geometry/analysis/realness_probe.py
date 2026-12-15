"""Post-hoc probe (decided after seeing the E1 results): how far each val volume's coil-combined image is from real.

A one-sided (partial-Fourier-like) mask relies on X(-k) = conj(X(k)), i.e. on a real image x up to a global phase.
For each volume's middle slices, with fully sampled k-space and the run's own sensitivity network:
x = sum_c conj(S_c) IFFT(k_c) (the model's `_coil_combine`), and

    non-real fraction = (sum |x|^2 - |sum x^2|) / (2 sum |x|^2)

which is 0 for x = r * exp(i * constant) and 0.5 for a phase spread uniformly over the circle (energy-weighted over
the whole image). Also, the energy asymmetry of the coil-summed k-space about the grid centre column:
(E right of column 160 - E left) / (E right + E left), outside the 10 x 10 centre; and the sub-sample position of the
column-energy peak relative to column 160 (parabola through the log energy of the peak column and its neighbours).
Group summary: the six AXFLAIR_202 Aera volumes with 198 acquired phase-encode lines (the volumes where F leads by
> 0.6 dB) against the other 34, and Pearson / Spearman correlations over the 40 volumes of the k-space asymmetry with
F_white - L_white, F_white's side share and L_white's mirror cost (from analyze_geometry.py and the side files).

    CUDA_VISIBLE_DEVICES=0 python reports/multistep_adaptivity__phase_fov_geometry/analysis/realness_probe.py \
        --snapshot <phase_fov_geometry__run-3ed462c> --run checkpoints/L_white_s42 --scores <scores> \
        --geometry <geometry.csv> --results <report>/results/geometry_results.json --out <report>/results/realness
"""
import argparse
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_geometry  # noqa: E402

SLICES_PER_VOLUME = 3


def peak_offset(column_energy, centre):
    log_energy = column_energy.clamp_min(1e-30).log()
    p = int(log_energy.argmax())
    y0, y1, y2 = (float(log_energy[p + d]) for d in (-1, 0, 1))
    return p + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) - centre


def ranks(values):
    return np.argsort(np.argsort(values))


def side_shares(scores, name):
    side = np.load(scores / f'{name}__side.npz', allow_pickle=True)
    shares = {}
    for v, right, left in zip(side['volume'], side['right'], side['left']):
        shares.setdefault(v, []).append(right / max(right + left, 1))
    return {v: float(np.mean(s)) for v, s in shares.items()}


def is_cluster(row):
    return '_AXFLAIR_202_' in row['volume'] and row['pe_lines'] == '198'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True, help="analyze_geometry.py's geometry_results.json")
    parser.add_argument('--out', type=Path, required=True, help='output stem: <out>.csv and <out>.json')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    scorer = score_geometry.load_scorer(args.snapshot.resolve())
    datasets_config = scorer.datasets_config

    def local_datasets_config(run_dir, score_args):
        cfg = datasets_config(run_dir, score_args)
        cfg.datasets.roots.hpc = score_geometry.LOCAL_DATA_ROOT
        cfg.datasets.train_tier = 'S'
        return cfg

    scorer.datasets_config = local_datasets_config
    loader_args = types.SimpleNamespace(workers=2, val_half='all', data_root=[], chunk=1, device=args.device)
    dataset, collate = scorer.val_data(args.run, loader_args)
    model, checkpoint = scorer.load_run(args.run, 'last_model.pt', args.device)
    geometry = {r['file']: r for r in csv.DictReader(open(args.geometry))}
    z = np.load(args.scores / 'L_white_s42__none.npz', allow_pickle=True)
    centre, half = score_geometry.GRID_CENTRE, score_geometry.CALIBRATION_HALF

    rows = []
    for volume in sorted(set(z['volume'])):
        positions = np.nonzero(z['volume'] == volume)[0]
        order = positions[np.argsort(z['slice_id'][positions])]
        middle = len(order) // 2
        chosen = order[max(middle - SLICES_PER_VOLUME // 2, 0):][:SLICES_PER_VOLUME]
        non_real, asymmetry, peaks = [], [], []
        for position in chosen:
            batch = collate([dataset[int(z['dataset_index'][position])]])
            part = scorer.labelled(batch, checkpoint['options'], args.device)
            with torch.no_grad():
                sense_maps, _ = model.sense_maps_for(part['kspace'], None)
                coil_kspace = torch.view_as_complex(part['kspace'].contiguous())
                x = model._coil_combine(coil_kspace, sense_maps)[0]
            energy = x.abs().pow(2).sum()
            non_real.append(float((energy - x.pow(2).sum().abs()) / (2 * energy)))
            column_energy = coil_kspace[0].abs().pow(2).sum(dim=0)
            peaks.append(peak_offset(column_energy.sum(dim=0), centre))
            column_energy[centre - half:centre + half, centre - half:centre + half] = 0
            column_energy = column_energy.sum(dim=0)
            right, left = column_energy[centre + 1:].sum(), column_energy[:centre].sum()
            asymmetry.append(float((right - left) / (right + left)))
        g = geometry[volume]
        rows.append({'volume': volume, 'model': g['model'], 'field': g['field'], 'coils': g['coils'],
                     'enc_fov_y_mm': g['enc_fov_y_mm'], 'pe_lines': g['pe_lines'], 'readout': g['readout'],
                     'stratum': g['stratum'], 'val_half': g['val_half'], 'slices': len(chosen),
                     'non_real_fraction': float(np.mean(non_real)), 'kspace_right_minus_left': float(np.mean(asymmetry)),
                     'peak_offset_columns': float(np.mean(peaks))})
        print(f"{volume[16:-3]:22s} {g['model']:12s} non-real {rows[-1]['non_real_fraction']:.3f} "
              f"k asym {rows[-1]['kspace_right_minus_left']:+.3f}", flush=True)
    with open(args.out.with_suffix('.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    contrasts = json.loads(args.results.read_text())['contrasts']
    readouts = {'F_white - L_white, dB': contrasts['F_white_s42__none - L_white_s42__none']['all']['per_volume'],
                'L_white mirror - none, dB': contrasts['L_white_s42__mirror - L_white_s42__none']['all']['per_volume'],
                'F_white side share': side_shares(args.scores, 'F_white_s42__none')}
    asymmetry = np.array([r['kspace_right_minus_left'] for r in rows])
    correlations = {name: {'pearson': float(np.corrcoef(asymmetry, [values[r['volume']] for r in rows])[0, 1]),
                           'spearman': float(np.corrcoef(ranks(asymmetry),
                                                         ranks([values[r['volume']] for r in rows]))[0, 1])}
                    for name, values in readouts.items()}
    groups = {}
    for label, members in (('AXFLAIR_202, 198 lines', [r for r in rows if is_cluster(r)]),
                           ('other volumes', [r for r in rows if not is_cluster(r)])):
        groups[label] = {'volumes': len(members)}
        for key in ('non_real_fraction', 'kspace_right_minus_left', 'peak_offset_columns'):
            values = [r[key] for r in members]
            groups[label][key] = {'mean': float(np.mean(values)), 'min': float(np.min(values)), 'max': float(np.max(values))}
        for name, values in readouts.items():
            picked = [values[r['volume']] for r in members]
            groups[label][name] = {'mean': float(np.mean(picked)), 'min': float(np.min(picked)), 'max': float(np.max(picked))}
    args.out.with_suffix('.json').write_text(json.dumps({'run': str(args.run), 'slices_per_volume': SLICES_PER_VOLUME,
                                                         'groups': groups, 'correlations_over_volumes': correlations,
                                                         'rows': rows}, indent=1) + '\n')
    print(json.dumps({'groups': groups, 'correlations_over_volumes': correlations}, indent=1))


if __name__ == '__main__':
    main()
