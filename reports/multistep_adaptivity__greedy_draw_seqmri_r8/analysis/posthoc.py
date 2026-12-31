"""Added after the frozen comparison had been read. PSNR on the FLAIR dev half, in dB.

  networks.csv    mean PSNR, SSIM and NMSE of every scored network, with its own draw and with the new draw only at test
  posthoc.json    volumes_that_gain    of the 20 volumes, those where the new draw beats blue noise: per run and for the mean of a sampler's runs
                  run_noise            95% interval of the two SeqMRI contrasts from the spread between repeats (repeat_noise.json): one run's SD
                                       with 4 degrees of freedom, and an SE equal to it, because each contrast averages two differences of two runs
                  lead_over_all_runs   SeqMRI - LOUPE with every run of a sampler averaged first (2 and 3) instead of the one frozen pair
                  loupe_gain_minus_seqmri_gain

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/posthoc.py
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

import compare
from common import AT_TEST, CONTROLS, LOUPE, PAIRS, RESULTS, SEQMRI, STARTS, summary

REPEAT_PAIRS = 4


def interval(values, volumes):
    pooled = compare.cluster_bootstrap(values, volumes, np.zeros(len(values)), draws=compare.DRAWS)
    return {'mean': pooled['mean'], 'ci95': pooled['ci95']}


def main():
    scores, volumes, protocol = compare.load()

    def psnr(names):
        return np.mean([scores[name]['psnr'][:, 0] for name in names], axis=0)

    def volumes_that_gain(new):
        gain = psnr(new) - psnr([PAIRS[name][0] for name in new])
        return int((pd.Series(gain).groupby(volumes).mean() > 0).sum())

    names = [*PAIRS, *(name + suffix for name in (*CONTROLS, *STARTS) for suffix in ('', AT_TEST))]
    networks = pd.DataFrame([{'network': name, **{metric: summary(name)['means'][metric]['all'] for metric in compare.METRICS}} for name in names])
    networks.to_csv(RESULTS / 'networks.csv', index=False, float_format='%.5f')
    print(networks.to_string(index=False))

    sd = json.loads((RESULTS / 'repeat_noise.json').read_text())['seqmri_sd_of_one_run_db']
    half_width = float(stats.t.ppf(0.975, REPEAT_PAIRS) * sd)
    controls = {sampler: [PAIRS[name][0] for name in runs] for sampler, runs in (('SeqMRI', SEQMRI), ('LOUPE', LOUPE))}
    draws = {'blue noise': controls, 'new draw only at test': {s: [name + AT_TEST for name in runs] for s, runs in controls.items()},
             'new draw': {'SeqMRI': SEQMRI, 'LOUPE': LOUPE}}
    groups = {'all': np.ones(len(volumes), bool), '198-line protocol': protocol, 'other scans': ~protocol}
    gains = {sampler: psnr(draws['new draw'][sampler]) - psnr(controls[sampler]) for sampler in controls}
    trained_minus_at_test = psnr(SEQMRI) - psnr(draws['new draw only at test']['SeqMRI'])
    result = {
        'volumes_that_gain': {**{name: volumes_that_gain([name]) for name in PAIRS}, 'SeqMRI, mean': volumes_that_gain(SEQMRI),
                              'LOUPE, mean': volumes_that_gain(LOUPE)},
        'run_noise': {label: {'mean': float(values.mean()), 'ci95': [float(values.mean()) - half_width, float(values.mean()) + half_width]}
                      for label, values in (('SeqMRI: new draw - blue noise', gains['SeqMRI']),
                                            ('SeqMRI: trained with it - only at test', trained_minus_at_test))},
        'lead_over_all_runs': {draw: {group: interval((psnr(runs['SeqMRI']) - psnr(runs['LOUPE']))[keep], volumes[keep])
                                      for group, keep in groups.items()} for draw, runs in draws.items()},
        'loupe_gain_minus_seqmri_gain': interval(gains['LOUPE'] - gains['SeqMRI'], volumes)}
    (RESULTS / 'posthoc.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
