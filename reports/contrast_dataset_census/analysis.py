"""Brain T2, brain T1 (AXT1 / AXT1PRE / AXT1POST) and knee PD / PDFS census grouped by acquisition subsets, the
companion of reports/flair_dataset_census: header strata, per-volume image statistics (scripts/data/image_census.py)
and, where per-slice scores exist, reconstruction PSNR against reference SNR.

Inputs: the local v1 manifest + CoreHPC header censuses (T2, knee), results/census_t1.json.gz (all CoreHPC T1),
results/<cls>_image_metrics.csv (T2 / PD / PDFS: the 160 local volumes each; T1*: every CoreHPC volume),
reports/flair_dataset_census/image_metrics.csv (FLAIR, for the cross-contrast table), recon scores:
knee = reports/loupe_training__seed_spread_r8 J_s42/J_s43/J_s44 (3-seed mean), T2 = reports/
loss_domain__loupe_sense_phase_knee_r8 Tc_free_s42 (one seed, coil-image L1 loss, mean of its 2 mask draws).

    python reports/contrast_dataset_census/analysis.py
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
RESULTS = HERE / 'results'
FIGURES = HERE / 'figures'
DATASET = REPO / 'configs/datasets/fastmri_local_v1'
MANIFEST = DATASET / 'manifest.csv'
FLAIR_METRICS = REPO / 'reports/flair_dataset_census/image_metrics.csv'
SEED_SPREAD = REPO / 'reports/loupe_training__seed_spread_r8/full.per_slice.npz'
JOINT_RUNS = ('J_s42@J_s42', 'J_s43@J_s43', 'J_s44@J_s44')
T2_SCORES = REPO / 'reports/loss_domain__loupe_sense_phase_knee_r8/scores/Tc_free_s42.npz'
GRID = 320
MIN_COILS, MAX_COILS = 4, 20
MODEL_ORDER = ['Avanto', 'Aera', 'Skyra', 'Prisma_fit', 'Biograph_mMR', 'TrioTim']
COIL_GROUPS = [(0, 6, '2-6 ch'), (7, 14, '8-14 ch'), (15, 16, '15-16 ch'), (17, 99, '18-24 ch')]
T1_SERIES = {'AXT1': 'T1', 'AXT1PRE': 'T1PRE', 'AXT1POST': 'T1POST'}
BRAIN_METRICS = {
    'snr_object_median': 'brain SNR (brain mask, median pixel)',
    'object_q90_over_q10': 'brain intensity q90 / q10',
    'snr_wm': 'WM SNR',
    'snr_gm': 'GM SNR',
    'cnr_gm_wm': 'GM-WM CNR (per WM noise SD)',
    'gm_over_wm': 'GM / WM',
    'gm_over_wm_n4': 'GM / WM (N4)',
    'csf_over_wm': 'CSF / WM',
    'csf_over_wm_n4': 'CSF / WM (N4)',
    'csf_floor_over_wm': 'noise floor / WM',
    'reference_signal_normalised': 'WM / loader norm',
    'peak_over_norm': 'slice peak / loader norm',
    'reference_psnr_ceiling_db': 'reference noise PSNR (dB)',
}
T1_METRICS = {
    'snr_object_median': 'brain SNR (brain mask, median pixel)',
    'snr_support_median': 'metric-mask SNR (median pixel)',
    'object_q90_over_q10': 'brain intensity q90 / q10',
    'object_q90_over_q50': 'brain intensity q90 / q50',
    'reference_signal_normalised': 'brain median / loader norm',
    'peak_over_norm': 'slice peak / loader norm',
    'reference_psnr_ceiling_db': 'reference noise PSNR (dB)',
}
KNEE_METRICS = {
    'snr_object_median': 'knee SNR (median pixel)',
    'snr_object_q90': 'knee SNR (90th-percentile pixel)',
    'snr_object_q99': 'knee SNR (99th-percentile pixel)',
    'snr_support_median': 'metric-mask SNR (median pixel)',
    'object_q90_over_q10': 'intensity q90 / q10',
    'object_q90_over_q50': 'intensity q90 / q50',
    'reference_signal_normalised': 'median / loader norm',
    'peak_over_norm': 'slice peak / loader norm',
    'reference_psnr_ceiling_db': 'reference noise PSNR (dB)',
}


def coil_group(coils):
    return next(label for low, high, label in COIL_GROUPS if low <= coils <= high)


def read_census(path):
    rows = pd.DataFrame(json.load(gzip.open(path))['rows'])
    rows['coils'] = rows.kspace_shape.str[1]
    rows['readout'] = rows.kspace_shape.str[2]
    rows['acq_lines'] = rows.pe_max - rows.pe_min + 1
    rows['field'] = np.where(rows.field_T < 2.0, '1.5T', '3T')
    rows['official_split'] = rows.dir.str.extract(r'multicoil_(\w+)$', expand=False)
    rows['slice_mm'] = rows.rec_fov_mm.str[2]
    rows['coil_name'] = rows.coil_name.fillna('none').astype(str).str.split(':').str[0]
    rows['TE_ms'] = rows.TE
    rows['TR_ms'] = rows.TR
    rows['TI_ms'] = rows.TI
    return rows.set_index('file')


def add_grid(frame):
    frame['grid_fill'] = np.minimum(frame.readout // 2, GRID) * np.minimum(frame.acq_lines, GRID) / GRID ** 2
    frame['coil_group'] = frame.coils.map(coil_group)
    return frame


def manifest_strata(protocols, census):
    manifest = pd.read_csv(MANIFEST)
    chosen = manifest[manifest.protocol.isin(protocols)].copy()
    extra = census.loc[chosen.file]
    for column in ('institution', 'coil_name', 'slice_mm', 'TE_ms', 'TR_ms', 'TI_ms'):
        chosen[column] = extra[column].values
    chosen['local'] = chosen.split.isin(['val', 'test']) | (chosen.tier == 'S')
    return add_grid(chosen)


def t1_strata(census):
    frame = census[census.acquisition.isin(T1_SERIES)].reset_index()
    frame['protocol'] = frame.acquisition.map(T1_SERIES)
    frame['qc'] = np.where((frame.coils < MIN_COILS) | (frame.coils > MAX_COILS), 'coils', '')
    return add_grid(frame)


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
    if series.notna().sum() == 0:
        return 'n/a'
    q1, q2, q3 = np.nanpercentile(series, [25, 50, 75])
    return f'{q2:.2f} [{q1:.2f}, {q3:.2f}]'


def grouped(frame, by, metrics):
    table = frame.groupby(by, observed=True)[list(metrics)].agg(median_iqr)
    table.insert(0, 'volumes', frame.groupby(by, observed=True).size())
    return table.rename(columns=metrics)


def ordered(frame):
    frame = frame.copy()
    frame['model'] = pd.Categorical(frame.model, [m for m in MODEL_ORDER if m in set(frame.model)])
    return frame


def joint_recon_psnr():
    data = np.load(SEED_SPREAD, allow_pickle=True)
    psnr = np.mean([data[f'{run}/psnr'] for run in JOINT_RUNS], axis=0)
    frame = pd.DataFrame({'file': [pathlib.Path(v).name for v in data['volume']], 'condition': data['condition'],
                          'psnr': psnr})
    return frame[frame.condition != 'brain'].groupby('file').psnr.agg(['mean', 'size']).rename(
        columns={'mean': 'recon_psnr_db', 'size': 'scored_slices'})


def t2_recon_psnr():
    data = np.load(T2_SCORES, allow_pickle=True)
    frame = pd.DataFrame({'file': data['volume'], 'psnr': data['psnr'].mean(axis=1)})
    return frame.groupby('file').psnr.agg(['mean', 'size']).rename(
        columns={'mean': 'recon_psnr_db', 'size': 'scored_slices'})


def strip_by(ax, frame, column, by, order, title):
    for i, group in enumerate(order):
        values = frame.loc[frame[by] == group, column].dropna()
        jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, s=8, alpha=0.5)
        if len(values):
            ax.hlines(values.median(), i - 0.3, i + 0.3, color='k', lw=2)
    ax.set_xticks(range(len(order)), [f'{g}\n(n={int((frame[by] == g).sum())})' for g in order], fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.grid(axis='y', alpha=0.3)


def figure_by_scanner(frame, metrics, title, name):
    columns = list(metrics)
    fig, axes = plt.subplots(2, (len(columns) + 1) // 2, figsize=(4 * ((len(columns) + 1) // 2), 7.5))
    order = [m for m in MODEL_ORDER if m in set(frame.model)]
    for ax, column in zip(axes.flat, columns):
        strip_by(ax, frame, column, 'model', order, metrics[column])
    for ax in list(axes.flat)[len(columns):]:
        ax.axis('off')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=100)
    plt.close(fig)


def figure_cross_contrast(summary):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    classes = list(dict.fromkeys(summary['class']))
    models = [m for m in MODEL_ORDER if m in set(summary.model)]
    width = 0.8 / len(classes)
    for k, cls in enumerate(classes):
        sub = summary[summary['class'] == cls].set_index('model').reindex(models)
        for ax, column in zip(axes, ['snr', 'ceiling']):
            ax.bar(np.arange(len(models)) + (k - (len(classes) - 1) / 2) * width, sub[column], width, label=cls)
    for ax, label in zip(axes, ['median reference SNR (log)',
                                'median reference noise PSNR (dB)']):
        ax.set_xticks(range(len(models)), models, fontsize=8)
        ax.set_xlabel('scanner')
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_yscale('log')
    axes[1].set_ylim(25, 50)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle('Reference SNR (median pixel of the measured region; FLAIR: deep-WM ROI) and noise ceiling, by contrast and scanner')
    fig.tight_layout()
    fig.savefig(FIGURES / 'cross_contrast_snr.png', dpi=100)
    plt.close(fig)


def figure_recon(panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5))
    for ax, (title, val, snr_column) in zip(np.atleast_1d(axes), panels):
        for (model, protocol), sub in val.groupby(['model', 'protocol'], observed=True):
            ax.scatter(sub.reference_psnr_ceiling_db, sub.recon_psnr_db, s=25, label=f'{protocol} {model} (n={len(sub)})')
        lims = [min(val.recon_psnr_db.min(), val.reference_psnr_ceiling_db.min()) - 1,
                max(val.recon_psnr_db.max(), val.reference_psnr_ceiling_db.max()) + 1]
        ax.plot(lims, lims, 'k:', lw=1)
        rho = stats.spearmanr(val.reference_psnr_ceiling_db, val.recon_psnr_db).statistic
        ax.set_title(f'{title}: Spearman rho = {rho:+.2f}', fontsize=10)
        ax.set_xlabel('reference noise PSNR (dB)')
        ax.set_ylabel('recon PSNR (dB)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / 'recon_psnr_vs_ceiling.png', dpi=100)
    plt.close(fig)


def recon_section(val, snr_column, label):
    out = [f'\n### {label}: {len(val)} val volumes\n']
    out.append(md_table(grouped(val, ['protocol', 'field', 'model'],
                                {'recon_psnr_db': 'recon PSNR (dB)', snr_column: 'reference SNR',
                                 'reference_psnr_ceiling_db': 'noise ceiling (dB)', 'grid_fill': 'grid fill'})))
    out.append('\n| feature | Spearman rho with recon PSNR | p |\n|---|---|---|')
    for column in [snr_column, 'reference_psnr_ceiling_db', 'grid_fill', 'coils', 'field_T']:
        if val[column].nunique() > 1:
            r = stats.spearmanr(val[column], val.recon_psnr_db, nan_policy='omit')
            out.append(f'| {column} | {r.statistic:+.2f} | {r.pvalue:.3f} |')
    gap = val.reference_psnr_ceiling_db - val.recon_psnr_db
    out.append('\nNoise ceiling minus recon PSNR (dB), median by protocol x scanner: ' + ', '.join(
        f'{p} {m} {g:.2f}' for (p, m), g in gap.groupby([val.protocol, val.model], observed=True).median().items()))
    r = stats.spearmanr(val[snr_column], gap)
    out.append(f'\nSpearman rho(gap, {snr_column}) = {r.statistic:+.2f} (p = {r.pvalue:.3f})')
    return out


def knee_ratio_section(knee_local):
    """PD / PDFS (same scanner) and 3T / 1.5T (Skyra / Aera, same protocol) ratios of per-volume medians: noise SD,
    signal, and pixel SNR at the median, 90th and 99th percentile of the knee region."""
    columns = ['noise_sd_per_coil', 'object_signal_median', 'snr_object_median', 'snr_object_q90', 'snr_object_q99']
    medians = knee_local.groupby(['model', 'protocol'], observed=True)[columns + ['TR_ms', 'TE_ms']].median()
    models = [m for m in MODEL_ORDER if (m, 'PD') in medians.index and (m, 'PDFS') in medians.index]
    protocol_ratio = pd.DataFrame({m: medians.loc[(m, 'PD'), columns] / medians.loc[(m, 'PDFS'), columns] for m in models}).T
    field_ratio = pd.DataFrame({p: medians.loc[('Skyra', p), columns] / medians.loc[('Aera', p), columns]
                                for p in ('PD', 'PDFS')}).T
    return ['\nKnee PD / PDFS ratio of medians, same scanner (noise SD, signal, pixel SNR at q50 / q90 / q99):\n',
            md_table(protocol_ratio),
            '\nKnee 3T / 1.5T ratio of medians (Skyra / Aera), same protocol:\n', md_table(field_ratio),
            '\nKnee TR / TE (ms) by scanner x protocol (median):\n', md_table(medians[['TR_ms', 'TE_ms']], floatfmt='.0f')]


def main():
    FIGURES.mkdir(exist_ok=True)
    brain_census = read_census(DATASET / 'census_brain.json.gz')
    knee_census = read_census(DATASET / 'census_knee.json.gz')
    t1_census = read_census(RESULTS / 'census_t1.json.gz')

    t2 = manifest_strata(['T2'], brain_census)
    knee = manifest_strata(['PD', 'PDFS'], knee_census)
    t1 = t1_strata(t1_census)
    metrics = {cls: pd.read_csv(RESULTS / f'{cls}_image_metrics.csv') for cls in ('T2', 'PD', 'PDFS', 'T1', 'T1PRE', 'T1POST')}
    strata_columns = ['file', 'protocol', 'official_split', 'field', 'model', 'institution', 'coils', 'coil_group',
                      'coil_name', 'readout', 'acq_lines', 'grid_fill', 'slice_mm', 'TE_ms', 'TR_ms', 'TI_ms']
    t2 = t2.merge(metrics['T2'].drop(columns='cls'), on='file', how='left')
    knee = knee.merge(pd.concat([metrics['PD'], metrics['PDFS']]).drop(columns='cls'), on='file', how='left')
    t1 = t1.merge(pd.concat([metrics[c] for c in ('T1', 'T1PRE', 'T1POST')]).drop(columns='cls'), on='file', how='left')
    t2[strata_columns + ['split', 'tier', 'local'] + list(metrics['T2'].columns.drop(['file', 'cls']))].to_csv(
        DATASET / 't2_strata.csv', index=False, float_format='%.6g')
    knee[strata_columns + ['split', 'tier', 'local'] + list(metrics['PD'].columns.drop(['file', 'cls']))].to_csv(
        DATASET / 'knee_strata.csv', index=False, float_format='%.6g')
    t1[strata_columns + ['qc'] + list(metrics['T1'].columns.drop(['file', 'cls']))].to_csv(
        RESULTS / 't1_strata.csv', index=False, float_format='%.6g')

    for frame in (t2, knee, t1):
        frame['field_T'] = frame.field.str.rstrip('T').astype(float)
    t2_local = ordered(t2[t2.local & t2.snr_wm.notna()])
    knee_local = ordered(knee[knee.local & knee.snr_object_median.notna()])
    t1_imaged = ordered(t1[t1.snr_object_median.notna()])

    out = ['# Tables (generated by analysis.py)\n', '## 1. Header strata\n']
    out.append(f'### Brain T2: manifest ({len(t2)} volumes) by field x scanner x split\n')
    out.append(md_table(pd.crosstab([t2.field, t2.model], t2.split, margins=True)))
    out.append('\nT2 confounds (scanner x site x coil group x readout x slice mm):\n')
    out.append(md_table(t2.groupby(['field', 'model', 'institution', 'coil_group', 'readout', 'slice_mm']).size()
                        .rename('volumes').reset_index().set_index(['field', 'model']), floatfmt='.0f'))
    t2_census = brain_census[brain_census.acquisition == 'AXT2']
    left = t2_census.drop(index=t2.file)
    out.append(f'\nT2 census rows not in the manifest ({len(left)} of {len(t2_census)}), by scanner and coils:\n')
    out.append(md_table(pd.crosstab([left.field, left.model], left.coils.map(coil_group)), floatfmt='.0f'))

    out.append(f'\n### Knee: manifest ({len(knee)} volumes) by protocol x field x scanner x split\n')
    out.append(md_table(pd.crosstab([knee.protocol, knee.field, knee.model], knee.split, margins=True)))
    out.append('\nKnee coils / coil name / readout / acquired lines / slice mm by scanner:\n')
    out.append(md_table(knee.groupby(['field', 'model', 'coils', 'coil_name', 'readout', 'slice_mm']).size()
                        .rename('volumes').to_frame(), floatfmt='.0f'))
    left = knee_census.drop(index=knee.file)
    left = left.assign(protocol=np.where(left.acquisition.str.contains('PDFS'), 'PDFS', 'PD'))
    out.append(f'\nKnee census rows not in the manifest ({len(left)} of {len(knee_census)}):\n')
    out.append(md_table(pd.crosstab([left.protocol, left.field, left.model], left.official_split), floatfmt='.0f'))

    out.append(f'\n### Brain T1: every CoreHPC volume ({len(t1)}) by series x field x scanner x official split\n')
    out.append(md_table(pd.crosstab([t1.protocol, t1.field, t1.model], t1.official_split, margins=True)))
    out.append('\nT1 coil groups by series x scanner:\n')
    out.append(md_table(pd.crosstab([t1.protocol, t1.model], t1.coil_group), floatfmt='.0f'))
    out.append('\nT1 acquired phase lines, grid fill, TR / TE / TI (ms), slice mm by series x scanner (median):\n')
    out.append(md_table(t1.groupby(['protocol', 'model'])[['acq_lines', 'grid_fill', 'TR_ms', 'TE_ms', 'TI_ms', 'slice_mm']]
                        .median()))
    out.append(f"\nT1 volumes outside {MIN_COILS}-{MAX_COILS} coils (the local v1 coil QC): {int((t1.qc == 'coils').sum())}")

    out.append('\n## 2. Image statistics, median [IQR]\n')
    out.append(f'### Brain T2 ({len(t2_local)} local volumes) by scanner\n')
    out.append(md_table(grouped(t2_local, ['field', 'model'], BRAIN_METRICS)))
    out.append('\nT2 by coil group:\n')
    out.append(md_table(grouped(t2_local, ['coil_group'], BRAIN_METRICS)))
    out.append('\nT2 protocol (TE / TR, ms) against tissue contrast, by scanner (median):\n')
    out.append(md_table(t2_local.groupby('model', observed=True)[['TE_ms', 'TR_ms', 'gm_over_wm_n4', 'csf_over_wm_n4', 'snr_wm']]
                        .median()))
    out.append('\nT2 within scanner, by coils:\n')
    out.append(md_table(grouped(t2_local[t2_local.model.isin(['Skyra', 'Aera', 'TrioTim'])], ['model', 'coils'],
                                {k: BRAIN_METRICS[k] for k in ('snr_wm', 'gm_over_wm_n4', 'reference_psnr_ceiling_db')})))
    out.append('\nT2 within scanner, by readout:\n')
    out.append(md_table(grouped(t2_local, ['model', 'readout'],
                                {k: BRAIN_METRICS[k] for k in ('snr_wm', 'gm_over_wm_n4', 'reference_psnr_ceiling_db')})))

    out.append(f'\n### Knee ({len(knee_local)} local volumes) by protocol x scanner\n')
    out.append(md_table(grouped(knee_local, ['protocol', 'field', 'model'], KNEE_METRICS)))
    out += knee_ratio_section(knee_local)

    out.append(f'\n### Brain T1 ({len(t1_imaged)} CoreHPC volumes) by series x scanner\n')
    out.append(md_table(grouped(t1_imaged, ['protocol', 'field', 'model'], T1_METRICS)))
    out.append('\nT1 by series x coil group:\n')
    out.append(md_table(grouped(t1_imaged, ['protocol', 'coil_group'],
                                {k: T1_METRICS[k] for k in ('snr_object_median', 'object_q90_over_q10', 'reference_psnr_ceiling_db')})))
    out.append('\nT1 within scanner, by coils (series pooled):\n')
    out.append(md_table(grouped(t1_imaged, ['model', 'coils'],
                                {k: T1_METRICS[k] for k in ('snr_object_median', 'object_q90_over_q10', 'reference_psnr_ceiling_db')})))

    flair = pd.read_csv(FLAIR_METRICS).merge(pd.read_csv(MANIFEST)[['file', 'model']], on='file')
    summary = []
    for cls, frame, snr in (('FLAIR', flair, 'snr_wm'), ('T2', t2_local, 'snr_object_median'),
                            ('T1', t1_imaged[t1_imaged.protocol == 'T1'], 'snr_object_median'),
                            ('T1PRE', t1_imaged[t1_imaged.protocol == 'T1PRE'], 'snr_object_median'),
                            ('T1POST', t1_imaged[t1_imaged.protocol == 'T1POST'], 'snr_object_median'),
                            ('PD', knee_local[knee_local.protocol == 'PD'], 'snr_object_median'),
                            ('PDFS', knee_local[knee_local.protocol == 'PDFS'], 'snr_object_median')):
        for model, sub in frame.groupby(frame.model.astype(str)):
            summary.append({'class': cls, 'model': model, 'volumes': len(sub), 'snr': sub[snr].median(),
                            'ceiling': sub.reference_psnr_ceiling_db.median()})
    summary = pd.DataFrame(summary)
    out.append('\n## 3. Across contrasts: median reference SNR / noise ceiling (dB) by scanner\n')
    out.append('SNR = median pixel SNR of the segmentation-free region (T2 / T1: SynthStrip brain mask less 2 px; '
               'knee: metric mask less 3 px), except FLAIR = its geometric deep-WM ROI (no brain-mask column), so '
               'FLAIR is not on the same footing.\n')
    snr_table = summary.pivot(index='class', columns='model', values='snr').reindex(columns=[m for m in MODEL_ORDER if m in set(summary.model)])
    ceiling_table = summary.pivot(index='class', columns='model', values='ceiling').reindex(columns=snr_table.columns)
    count_table = summary.pivot(index='class', columns='model', values='volumes').reindex(columns=snr_table.columns)
    order = ['FLAIR', 'T2', 'T1', 'T1PRE', 'T1POST', 'PD', 'PDFS']
    out.append(md_table(snr_table.reindex(order), floatfmt='.1f'))
    out.append('\n' + md_table(ceiling_table.reindex(order), floatfmt='.1f'))
    out.append('\nVolumes per cell:\n')
    out.append(md_table(count_table.reindex(order).fillna(0).astype(int)))
    out.append('\nSpearman rho of reference SNR with coil count within each class (all scanners pooled; within one scanner):\n')
    out.append('| class | pooled rho (n) | within scanner: rho (n) |\n|---|---|---|')
    for cls, frame, snr in (('T2', t2_local, 'snr_object_median'),
                            ('T1POST', t1_imaged[t1_imaged.protocol == 'T1POST'], 'snr_object_median'),
                            ('T1PRE', t1_imaged[t1_imaged.protocol == 'T1PRE'], 'snr_object_median'),
                            ('T1', t1_imaged[t1_imaged.protocol == 'T1'], 'snr_object_median')):
        pooled = stats.spearmanr(frame.coils, frame[snr], nan_policy='omit').statistic
        within = []
        for model, sub in frame.groupby(frame.model.astype(str)):
            if sub.coils.nunique() > 1 and len(sub) >= 10:
                within.append(f'{model} {stats.spearmanr(sub.coils, sub[snr]).statistic:+.2f} ({len(sub)})')
        out.append(f'| {cls} | {pooled:+.2f} ({len(frame)}) | {", ".join(within) or "one coil count per scanner"} |')

    out.append('\n## 4. Reconstruction PSNR against reference SNR\n')
    knee_val = knee_local.merge(joint_recon_psnr(), on='file')
    t2_val = t2_local.merge(t2_recon_psnr(), on='file')
    knee_val[['file', 'protocol', 'recon_psnr_db', 'scored_slices']].to_csv(RESULTS / 'knee_recon_psnr_val.csv', index=False, float_format='%.4f')
    t2_val[['file', 'recon_psnr_db', 'scored_slices']].to_csv(RESULTS / 't2_recon_psnr_val.csv', index=False, float_format='%.4f')
    out += recon_section(knee_val, 'snr_object_median', 'Knee, joint LOUPE + VarNet R=8, 3-seed mean (J_s42-44)')
    out += recon_section(t2_val, 'snr_wm', 'Brain T2, LOUPE + VarNet R=8, coil-image L1 loss, seed 42 (Tc_free_s42)')

    out.append('\n## 5. QC\n')
    for name, frame, columns in (('T2', t2_local, ['air_px_min', 'band_over_air', 'noise_coherence', 'object_over_support', 'csf_fraction_brain', 'brain_order_ratio']),
                                 ('T1', t1_imaged, ['air_px_min', 'band_over_air', 'noise_coherence', 'object_over_support']),
                                 ('knee', knee_local, ['air_px_min', 'psi_pooled_slices', 'noise_coherence', 'object_over_support'])):
        out.append(f'\n{name}:\n')
        out.append(md_table(frame[columns].describe().loc[['min', '50%', 'max']], floatfmt='.3f'))
    out.append(f"\nKnee volumes with a pooled-Psi slice: {int((knee_local.psi_pooled_slices > 0).sum())} of {len(knee_local)}; "
               f"slices: {int(knee_local.psi_pooled_slices.sum())} of {int(knee_local.slices_used.sum())}; volumes with no "
               f"air at all: {int(knee_local.psi_unavailable.sum())}.")
    out.append(f"\nT2 volumes with an empty ROI: CSF {int((t2_local.csf_px == 0).sum())}, WM {int((t2_local.wm_px == 0).sum())}, "
               f"GM {int((t2_local.gm_px == 0).sum())}; with a pooled-Psi slice: {int((t2_local.psi_pooled_slices > 0).sum())}.")
    out.append(f"\nT1 volumes with a pooled-Psi slice: {int((t1_imaged.psi_pooled_slices > 0).sum())}; with an empty brain "
               f"mask: {int((t1_imaged.object_px == 0).sum())}.")
    missing = t1[t1.snr_object_median.isna()]
    out.append(f'\nT1 volumes without image statistics: {len(missing)}'
               + (f" ({', '.join(missing.file.head(10))})" if len(missing) else ''))
    (HERE / 'tables.md').write_text('\n'.join(out) + '\n')

    figure_by_scanner(t2_local, BRAIN_METRICS, f'Brain T2 by scanner ({len(t2_local)} local volumes; bar = median)', 't2_by_scanner.png')
    for protocol in ('T1', 'T1PRE', 'T1POST'):
        sub = t1_imaged[t1_imaged.protocol == protocol]
        figure_by_scanner(sub, T1_METRICS, f'Brain {protocol} by scanner ({len(sub)} CoreHPC volumes; bar = median)',
                          f'{protocol.lower()}_by_scanner.png')
    for protocol in ('PD', 'PDFS'):
        sub = knee_local[knee_local.protocol == protocol]
        figure_by_scanner(sub, KNEE_METRICS, f'Knee {protocol} by scanner ({len(sub)} local volumes; bar = median)',
                          f'knee_{protocol.lower()}_by_scanner.png')
    figure_cross_contrast(summary)
    figure_recon([('Knee PD + PDFS (3 seeds)', knee_val, 'snr_object_median'), ('Brain T2 (1 seed)', t2_val, 'snr_wm')])
    print((HERE / 'tables.md').read_text())


if __name__ == '__main__':
    sys.exit(main())
