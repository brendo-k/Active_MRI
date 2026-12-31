"""How far two repeats of the same SeqMRI fine-tuning land apart, which the volume intervals of compare.py do not show.

Four settings were fine-tuned twice from F_blue_s42, with seeds 142 and 143: three draws of multistep_adaptivity__fixed_learned_map_r8 and
this experiment's new draw. One run's SD is the root mean square of the four differences over sqrt(2). The primary contrast averages two
differences of two runs each, so its standard error from this noise equals that SD. For LOUPE there are no repeats from one network; what is
known is how well the three networks agree on an effect. Writes results/repeat_noise.json.

    python reports/multistep_adaptivity__greedy_draw_seqmri_r8/analysis/repeat_noise.py
"""
import json

import numpy as np

from common import CONTROL_DIR, LOUPE, PAIRS, RESULTS, SCORES, arrays

REPEATED = {'F_shifted': CONTROL_DIR / 'scores', 'F_fixed': CONTROL_DIR / 'scores', 'F_learned': CONTROL_DIR / 'scores', 'F_greedy': SCORES}


def mean_psnr(name, folder):
    return float(arrays(name, folder)['psnr'][:, 0].mean())


def main():
    repeats = {setting: [mean_psnr(f'{setting}_r{r}', folder) for r in (1, 2)] for setting, folder in REPEATED.items()}
    differences = np.array([second - first for first, second in repeats.values()])
    loupe_gains = [mean_psnr(new, SCORES) - mean_psnr(PAIRS[new][0], SCORES) for new in LOUPE]
    result = {'seqmri_psnr_of_both_repeats': repeats, 'seqmri_sd_of_one_run_db': float(np.sqrt((differences ** 2).mean() / 2)),
              'loupe_gain_per_network_db': loupe_gains, 'loupe_sd_of_the_gain_db': float(np.std(loupe_gains, ddof=1))}
    (RESULTS / 'repeat_noise.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
