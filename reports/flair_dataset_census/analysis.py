"""FLAIR dataset census grouped by acquisition subsets: header strata (all manifest FLAIR), image statistics (the 160
local volumes, scripts/data/flair_image_census.py) and the joint LOUPE+VarNet PSNR of the 40 val volumes
(reports/loupe_training__seed_spread_r8, J_s42/J_s43/J_s44 scored on their own masks).

    python reports/flair_dataset_census/analysis.py
"""
import gzip
import json
import pathlib
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = REPO / 'configs/datasets/fastmri_local_v1/manifest.csv'
CENSUS = REPO / 'configs/datasets/fastmri_local_v1/census_brain.json.gz'
STRATA_OUT = REPO / 'configs/datasets/fastmri_local_v1/flair_strata.csv'
SEED_SPREAD = REPO / 'reports/loupe_training__seed_spread_r8/full.per_slice.npz'
JOINT_RUNS = ('J_s42@J_s42', 'J_s43@J_s43', 'J_s44@J_s44')
FIGURES = HERE / 'figures'
GRID = 320
MODEL_ORDER = ['Aera', 'Skyra', 'Prisma_fit', 'Biograph_mMR', 'TrioTim']
COIL_GROUPS = [(0, 6, '4-6 ch'), (7, 14, '8-14 ch'), (15, 16, '16 ch'), (17, 99, '18-24 ch')]
METRICS = {
    'snr_wm': 'WM SNR',
    'snr_gm': 'cortex SNR',
    'cnr_gm_wm': 'cortex-WM CNR',
    'gm_over_wm': 'cortex / WM',
    'gm_over_wm_n4': 'cortex / WM (N4)',
    'csf_over_wm': 'CSF / WM (floor-corrected)',
    'csf_over_wm_n4': 'CSF / WM (floor-corrected, N4)',
    'csf_over_wm_band_psi': 'CSF / WM (floor from band noise)',
    'csf_floor_over_wm': 'noise floor / WM',
    'csf_over_wm_uncorrected': 'CSF / WM (raw RSS)',
    'wm_signal_normalised': 'WM / loader norm',
    'peak_over_norm': 'slice peak / loader norm',
    'reference_psnr_ceiling_db': 'reference noise PSNR (dB)',
}


def coil_group(coils):
    return next(label for low, high, label in COIL_GROUPS if low <= coils <= high)


def header_table():
    census = pd.DataFrame(json.load(gzip.open(CENSUS))['rows'])
    census = census[census.acquisition == 'AXFLAIR'].set_index('file')
    manifest = pd.read_csv(MANIFEST)
    flair = manifest[manifest.cls == 'FLAIR'].copy()
    extra = census.loc[flair.file]
    flair['TE_ms'] = extra.TE.values
    flair['slice_mm'] = extra.rec_fov_mm.str[2].values
    flair['recon_fov_mm'] = extra.rec_fov_mm.str[0].values
    flair['institution'] = extra.institution.values
    flair['coil_name'] = extra.coil_name.fillna('none').astype(str).str.split(':').str[0].values
    flair['columns'] = flair.kspace_shape.str.strip('[]').str.split(',').str[-1].astype(int)
    flair['rows_on_grid'] = np.minimum(flair.readout // 2, GRID)
    flair['grid_fill'] = flair.rows_on_grid * np.minimum(flair.acq_lines, GRID) / GRID ** 2
    flair['coil_group'] = flair.coils.map(coil_group)
    flair['local'] = flair.split.isin(['val', 'test']) | (flair.tier == 'S')
    unused = census.drop(index=flair.file)
    unused = unused.assign(field=unused.field_T.round(1), coils=unused.kspace_shape.str[1],
                           coil=unused.coil_name.fillna('none').astype(str).str.split(':').str[0],
                           official_split=unused.dir.str.contains('val').map({True: 'val', False: 'train'}))
    return flair, unused


def md_table(frame, floatfmt='.2f'):
    frame = frame.to_frame() if isinstance(frame, pd.Series) else frame
    flat = frame.reset_index()
    flat.columns = [' '.join(map(str, c)).strip() if isinstance(c, tuple) else str(c) for c in flat.columns]

    def cell(value):
        return format(value, floatfmt) if isinstance(value, (float, np.floating)) else str(value)

    lines = ['| ' + ' | '.join(flat.columns) + ' |', '|' + '---|' * len(flat.columns)]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in flat.itertuples(index=False)]
    return '\n'.join(lines)


def median_iqr(series):
    q1, q2, q3 = np.nanpercentile(series, [25, 50, 75])
    return f'{q2:.2f} [{q1:.2f}, {q3:.2f}]'


def grouped(frame, by, columns):
    table = frame.groupby(by, observed=True)[columns].agg(median_iqr)
    table.insert(0, 'volumes', frame.groupby(by, observed=True).size())
    return table.rename(columns=METRICS)


def recon_psnr():
    data = np.load(SEED_SPREAD, allow_pickle=True)
    brain = data['condition'] == 'brain'
    psnr = np.mean([data[f'{run}/psnr'] for run in JOINT_RUNS], axis=0)[brain]
    volumes = np.array([pathlib.Path(v).name for v in data['volume'][brain]])
    return pd.DataFrame({'file': volumes, 'psnr': psnr}).groupby('file').psnr.agg(['mean', 'size']).rename(
        columns={'mean': 'recon_psnr_db', 'size': 'scored_slices'})


def spearman_table(frame, columns):
    rho = pd.DataFrame(index=columns, columns=columns, dtype=float)
    for a in columns:
        for b in columns:
            if a == b:
                rho.loc[a, b] = 1.0
                continue
            ok = frame[[a, b]].dropna()
            rho.loc[a, b] = stats.spearmanr(ok[a], ok[b]).statistic
    return rho


def strip_by(ax, frame, column, by, order, title):
    for i, group in enumerate(order):
        values = frame.loc[frame[by] == group, column].dropna()
        jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, s=12, alpha=0.6)
        if len(values):
            ax.hlines(values.median(), i - 0.3, i + 0.3, color='k', lw=2)
    ax.set_xticks(range(len(order)), [f'{g}\n(n={int((frame[by] == g).sum())})' for g in order], fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(axis='y', alpha=0.3)


def figure_metrics_by(frame, by, order, name):
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for ax, column in zip(axes.flat, ['snr_wm', 'cnr_gm_wm', 'gm_over_wm', 'gm_over_wm_n4', 'csf_over_wm',
                                      'csf_floor_over_wm', 'csf_over_wm_uncorrected', 'wm_signal_normalised',
                                      'peak_over_norm', 'reference_psnr_ceiling_db']):
        strip_by(ax, frame, column, by, order, METRICS[column])
    fig.suptitle(f'FLAIR image statistics by {by} (160 local volumes; bar = median)')
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=110)
    plt.close(fig)


def figure_recon(val):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for model in MODEL_ORDER:
        sub = val[val.model == model]
        for ax, column in zip(axes, ['snr_wm', 'reference_psnr_ceiling_db', 'grid_fill']):
            ax.scatter(sub[column], sub.recon_psnr_db, label=f'{model} (n={len(sub)})', s=25)
    for ax, column, label in zip(axes, ['snr_wm', 'reference_psnr_ceiling_db', 'grid_fill'],
                                 ['WM SNR (fully sampled reference)', 'reference noise PSNR (dB)',
                                  'acquired fraction of the 320x320 grid']):
        rho = stats.spearmanr(val[column], val.recon_psnr_db, nan_policy='omit').statistic
        ax.set_xlabel(label)
        ax.set_title(f'Spearman rho = {rho:+.2f}', fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_xscale('log')
    axes[0].set_ylabel('joint LOUPE+VarNet R=8 PSNR (dB, 3-seed mean)')
    axes[0].legend(fontsize=8)
    fig.suptitle('FLAIR val volumes (n=40): reconstruction PSNR against reference SNR and grid fill')
    fig.tight_layout()
    fig.savefig(FIGURES / 'recon_psnr_vs_snr.png', dpi=110)
    plt.close(fig)


def figure_snr_vs_coils(frame):
    fig, ax = plt.subplots(figsize=(7, 5))
    for model in MODEL_ORDER:
        sub = frame[frame.model == model]
        ax.scatter(sub.coils + np.random.default_rng(1).uniform(-0.3, 0.3, len(sub)), sub.snr_wm, label=model, s=18)
    ax.set_yscale('log')
    ax.set_xlabel('receive channels')
    ax.set_ylabel('WM SNR')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / 'snr_vs_coils.png', dpi=110)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    flair, unused = header_table()
    images = pd.read_csv(HERE / 'image_metrics.csv')
    recon = recon_psnr()
    strata_columns = ['file', 'split', 'tier', 'field', 'model', 'institution', 'coils', 'coil_group', 'coil_name',
                      'readout', 'acq_lines', 'columns', 'grid_fill', 'slice_mm', 'recon_fov_mm', 'TE_ms', 'local']
    strata = flair[strata_columns].merge(images, on='file', how='left')
    strata.to_csv(STRATA_OUT, index=False, float_format='%.6g')
    strata = strata.merge(recon, on='file', how='left')
    strata[strata.recon_psnr_db.notna()][['file', 'recon_psnr_db', 'scored_slices']].to_csv(
        HERE / 'recon_psnr_val.csv', index=False, float_format='%.4f')
    local = strata[strata.local].copy()
    local['model'] = pd.Categorical(local.model, MODEL_ORDER)

    out = []
    out.append('## Header strata (manifest FLAIR, 419 volumes)\n')
    out.append(md_table(pd.crosstab([flair.field, flair.model], flair.split, margins=True)))
    out.append('\n### Confounds: scanner x site x coil count x matrix x slice thickness\n')
    joint = flair.groupby(['field', 'model', 'institution', 'coil_group', 'readout', 'slice_mm']).size().rename('volumes')
    out.append(md_table(joint.reset_index().set_index(['field', 'model']), floatfmt='.0f'))
    out.append('\n### Coil count by scanner\n')
    out.append(md_table(pd.crosstab([flair.field, flair.model], flair.coils)))
    out.append('\n### Acquired grid fill by scanner (fraction of the 320x320 grid with k-space)\n')
    out.append(md_table(flair.groupby('model')[['readout', 'acq_lines', 'grid_fill', 'TE_ms']].describe()
                        .loc[:, (slice(None), ['min', '50%', 'max'])]))
    out.append('\n### Not in the manifest (census rows left out)\n')
    out.append(md_table(unused.groupby(['official_split', 'model', 'coils', 'coil']).size().rename('volumes').to_frame(),
                        floatfmt='.0f'))
    out.append('\n### Local volumes vs manifest mix (share of volumes per scanner)\n')
    mix = pd.concat([flair.model.value_counts(normalize=True).rename('manifest'),
                     flair[flair.local].model.value_counts(normalize=True).rename('local 160')], axis=1)
    out.append(md_table(mix))

    out.append('\n## Image statistics (160 local volumes), median [IQR]\n')
    columns = list(METRICS)
    out.append('### By scanner\n')
    out.append(md_table(grouped(local, ['field', 'model'], columns)))
    out.append('\n### By coil group\n')
    out.append(md_table(grouped(local, ['coil_group'], columns)))
    out.append('\n### Within-scanner contrasts\n')
    skyra = local[local.model == 'Skyra']
    out.append('Skyra, 16 vs 20 coils (and others):\n')
    out.append(md_table(grouped(skyra, ['coils'], columns)))
    out.append('\nSkyra, slice thickness (mm):\n')
    out.append(md_table(grouped(skyra, ['slice_mm'], columns)))
    out.append('\nAera, readout samples (512 = 256 rows on the 320 grid):\n')
    out.append(md_table(grouped(local[local.model == 'Aera'], ['readout'], columns)))
    out.append('\nTrioTim, coils:\n')
    out.append(md_table(grouped(local[local.model == 'TrioTim'], ['coils'], columns)))

    rho_columns = ['coils', 'grid_fill', 'TE_ms', 'slice_mm', 'noise_coherence', 'snr_wm', 'cnr_gm_wm', 'gm_over_wm',
                   'gm_over_wm_n4', 'csf_over_wm', 'csf_over_wm_n4', 'csf_over_wm_uncorrected', 'wm_signal_normalised',
                   'peak_over_norm', 'csf_fraction']
    local['field_T'] = local.field.str.rstrip('T').astype(float)
    rho = spearman_table(local, ['field_T'] + rho_columns)
    rho.to_csv(HERE / 'spearman_local.csv', float_format='%.3f')
    out.append('\n## Spearman correlations (160 local volumes)\n')
    out.append(md_table(rho))

    val = local[local.recon_psnr_db.notna()].copy()
    out.append(f'\n## Reconstruction PSNR (joint LOUPE+VarNet R=8, 3 seeds; {len(val)} val volumes)\n')
    out.append(md_table(grouped(val, ['field', 'model'], ['recon_psnr_db', 'snr_wm', 'reference_psnr_ceiling_db', 'grid_fill'])))
    out.append('\n' + md_table(grouped(val, ['coil_group'], ['recon_psnr_db', 'snr_wm', 'grid_fill'])))
    recon_rho = {c: stats.spearmanr(val[c], val.recon_psnr_db, nan_policy='omit') for c in
                 ['snr_wm', 'reference_psnr_ceiling_db', 'grid_fill', 'coils', 'field_T', 'cnr_gm_wm', 'gm_over_wm',
                  'csf_over_wm', 'peak_over_norm', 'csf_fraction']}
    out.append('\n| feature | Spearman rho with recon PSNR | p |\n|---|---|---|')
    out += [f'| {c} | {r.statistic:+.2f} | {r.pvalue:.3f} |' for c, r in recon_rho.items()]
    design = np.column_stack([np.ones(len(val)), np.log(val.snr_wm), val.grid_fill])
    coef, *_ = np.linalg.lstsq(design, val.recon_psnr_db, rcond=None)
    residual = val.recon_psnr_db - design @ coef
    r2 = 1 - residual.var() / val.recon_psnr_db.var()
    out.append(f'\nOLS recon PSNR ~ ln(WM SNR) + grid fill: {coef[1]:+.2f} dB per e-fold SNR, {coef[2]:+.2f} dB per unit'
               f' grid fill, R^2 = {r2:.2f}. Residual by field: '
               + ', '.join(f'{f} {residual[val.field == f].mean():+.2f} dB' for f in sorted(val.field.unique())))
    val['ceiling_gap_db'] = val.reference_psnr_ceiling_db - val.recon_psnr_db
    out.append('\nNoise ceiling minus recon PSNR (dB), by scanner: ' + ', '.join(
        f'{m} {g:.2f}' for m, g in val.groupby('model', observed=True).ceiling_gap_db.median().items()))
    for c in ['snr_wm', 'grid_fill', 'coils']:
        r = stats.spearmanr(val[c], val.ceiling_gap_db, nan_policy='omit')
        out.append(f'\nSpearman rho(gap, {c}) = {r.statistic:+.2f} (p = {r.pvalue:.3f})')
    out.append('\n### CSF against the noise floor (volumes where CSF / WM corrected <= noise floor / WM)\n')
    local['csf_below_floor'] = local.csf_over_wm_uncorrected <= local.csf_floor_over_wm * 1.2
    out.append(md_table(local.groupby('model', observed=True).agg(
        volumes=('file', 'size'), csf_zero=('csf_over_wm', lambda x: int((x == 0).sum())),
        raw_within_1p2x_floor=('csf_below_floor', 'sum'))))
    qc = local[['band_over_air', 'noise_coherence', 'brain_over_support', 'hemisphere_balance_min']].describe().loc[['min', '50%', 'max']]
    out.append('\n## QC\n')
    out.append(md_table(qc, floatfmt='.3f'))
    out.append(f"\nVolumes with a one-sided brain mask on any middle slice (hemisphere balance < 0.6): "
               f"{int((local.one_sided_slices > 0).sum())}; slices flagged: {int(local.one_sided_slices.sum())} of "
               f"{int(local.middle_slices.sum())}.")
    out.append(f"\nVolumes with an empty ROI: CSF {int((local.csf_px == 0).sum())}, WM {int((local.wm_px == 0).sum())},"
               f" cortex {int((local.gm_px == 0).sum())}.")
    (HERE / 'tables.md').write_text('\n'.join(out) + '\n')

    figure_metrics_by(local, 'model', MODEL_ORDER, 'metrics_by_scanner.png')
    figure_metrics_by(local, 'coil_group', [g[2] for g in COIL_GROUPS], 'metrics_by_coil_group.png')
    figure_recon(val)
    figure_snr_vs_coils(local)
    print((HERE / 'tables.md').read_text())


if __name__ == '__main__':
    sys.exit(main())
