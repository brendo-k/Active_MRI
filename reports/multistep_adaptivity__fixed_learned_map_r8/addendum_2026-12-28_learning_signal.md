# Addendum: how the learned map is trained, and a learned version for LOUPE (2026-12-28, before any run with a learned map)

Written while the LOUPE `shifted` and `fixed` runs were finishing and before any run with a learned map was started. **The three success criteria, the recipe, and the `shifted` and
`fixed` versions are unchanged.** Two things change: the training signal of the learned map w, and LOUPE gets a `learned` version.

## Why the signal changes

LOUPE with a fixed map got worse in training: -0.21 and -0.23 dB against its starting networks (seeds 42, 43; the controls -0.02 dB), and its training loss rose. The
signal that moves the points is therefore wrong even on the data it is trained on. Checks with the networks frozen, on training volumes only (64 to train the map, 16 to
measure; validation data not used):

1. **The signal misjudges points in a mask that does not change** (`analysis/value_by_state.py`, `value_by_state.json`). It credits a location with -dL/dm. For a sampled
   location that says how the image would change if the measurement were scaled, not what would be lost without it. For LOUPE it predicts that removing samples helps and
   that adding random points helps; both hurt. A fixed map is told to swap sampled points for unsampled ones whatever they are worth. Under random shifts every location is
   missing in some slices, which hides the error.
2. **Judged only while missing** (`MissingPointCredit`; 10% of the locations left out at random), a learned map stops hurting LOUPE: about +0.01 dB after 100 steps, against
   -0.05 dB with the current signal. With 25% left out it hurts. On SeqMRI this version still hurt (-0.016 and -0.027 dB in two variants).
3. **It also has to compete locally.** Compared with the whole slice, the map moved samples between regions, which is the sampler's job. Compared only with neighbours (Gaussian,
   6 px), it reaches +0.028 [+0.022, +0.033] dB on LOUPE and +0.011 [+0.006, +0.016] dB on SeqMRI after 100 steps, with 9.5% and 6.2% fewer touching pairs
   (`analysis/gradient_check.py`, `gradient_check.json`).

These checks chose the rule; the 10% and the 6 px were the first values tried for the final rule (25% was tried for the version without neighbours).

## What changes

- **`learned`**: in training the steps run exactly as at test; then a random 10% of the locations is left out of the final mask and the next in line take their place, so the count holds.
  w's gradient counts only locations missing from that mask, weighs the left-out ones by 1 / 0.1 so that every location near its threshold is judged equally often, and subtracts
  the value of the samples nearby that would be displaced. So the network sets how many points a region gets, and the map which ones. At test nothing is left out. The frozen
  text described the signal shown above to be wrong; no run used it.
- **`L_learned_s42`, `_s43`, `_s44`**: LOUPE with the same learned map. The proposal left it out as "the same model"; it is the same model but not the same training. LOUPE's own map
  keeps its values (lr 0) and sets the density, as SeqMRI's U-Net does. Descriptive, read with the same bar; it is also the control for SeqMRI's version.
- **Dropped:** the six LOUPE runs with a ten times slower map, planned if criterion 1 is not met. They were to tell "determinism does not help" from "the mask moved too fast"; point 1 answers
  that directly.
- `fixed` keeps the current signal, as frozen. For SeqMRI that is a fair test: its U-Net is convolutional and cannot move single points, so errors that differ from point to point
  average out over a neighbourhood.

Criterion 3 (`learned - fixed`) now compares two differences at once: the learned map, and 10% of the points left out in training.
