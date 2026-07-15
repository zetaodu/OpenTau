# Spectral Flow Matching Toy Experiment

## Goal

Validate the core toy claim behind spatio-temporal spectral-decoupled flow
matching before touching VLA code:

- Low-frequency DCT coefficients can be trained from mixed human + robot data.
- High-frequency DCT coefficients should avoid human jitter and stay robot-like.
- Hard two-stage and smooth overlapping spectral schedules should be compared
  against ordinary time-domain and spectral flow matching baselines.

## Data Design

The synthetic dataset is generated directly in DCT coefficient space.

- `C_low`: shared human/robot intent templates sampled from 4 modes.
- `C_high_robot`: low-energy smooth robot execution detail.
- `C_high_human`: larger high-frequency jitter and burst noise.
- `action = IDCT(C)`.

This is more appropriate than a plain 2D Gaussian mixture because the method is
about temporal frequency decomposition.

## Compared Variants

- `time_robot`: standard time-domain flow matching on robot-only trajectories.
- `spectral_robot`: standard spectral flow matching on robot-only DCT
  coefficients.
- `spectral_mixed_all`: spectral flow matching on mixed human + robot data, all
  frequencies supervised.
- `spectral_mixed_masked`: low frequencies use mixed data; high-frequency
  supervision is active only for robot samples.
- `hard_piecewise_masked`: hard two-stage path. Early time moves only low
  frequencies, late time moves only high frequencies; human high frequency is
  masked.
- `smooth_piecewise_masked`: overlapping smooth low/high schedules; human high
  frequency is masked.

## Important Implementation Detail

Run 001 showed an invalid failure mode: without normalizing the training space,
all models generated far too much high-frequency energy. The target robot
high-frequency coefficients are tiny compared with unit Gaussian source noise,
so the model struggled to collapse high dimensions toward near-zero values.

Run 002 fixes this by normalizing the training space:

- robot-only variants use robot statistics;
- mixed-all uses human + robot statistics;
- masked variants use mixed low-frequency statistics and robot-only
  high-frequency statistics.

This makes the flow matching source/target scales comparable and gives a fairer
test of the spectral objective.

## Current Result Directory

`/data/prework/experiments/spectral_flow_matching_toy_v0/run_002_normalized`

Key files:

- `summary.md`
- `tables/metrics.csv`
- `tables/losses.csv`
- `plots/dct_spectrum.png`
- `plots/trajectories.png`
- `plots/pairwise_trajectories/*.png`
- `plots/pairwise_spectra/*.png`
- `plots/loss_curves.png`
- `samples.pt`

## First Interpretation

In `run_002_normalized`, `spectral_mixed_all` follows human high-frequency
statistics, while `spectral_mixed_masked`, `hard_piecewise_masked`, and
`smooth_piecewise_masked` remain close to robot high-frequency statistics.

This supports the narrow toy claim:

> If human and robot share low-frequency motion but human contains high-frequency
> jitter, masking human high-frequency flow supervision can preserve robot-like
> high-frequency outputs while still training low-frequency structure from mixed
> data.

It does not yet prove the hard two-stage VLA architecture is best. The strongest
toy baseline so far is the simpler `spectral_mixed_masked`; the hard/smooth
piecewise variants are viable but not clearly better in this first run.

## Pairwise Plot Reading

The global `trajectories.png` overlays too many generated methods and is only a
rough overview. Use the pairwise plots for actual inspection:

- `plots/pairwise_trajectories/spectral_mixed_all.png`
- `plots/pairwise_trajectories/spectral_mixed_masked.png`
- `plots/pairwise_spectra/spectral_mixed_all.png`
- `plots/pairwise_spectra/spectral_mixed_masked.png`

Each pairwise trajectory plot has three panels:

1. robot data
2. human data
3. one generated method

Each pairwise spectrum plot has exactly three curves:

1. robot data
2. human data
3. one generated method

This makes the key comparison clear: `spectral_mixed_all` follows human
high-frequency energy, while `spectral_mixed_masked` follows robot
high-frequency energy.

## Conditioned Stability Check

The follow-up run adds an explicit mode condition, analogous to a VLA condition
such as language/vision context:

`/data/prework/experiments/spectral_flow_matching_toy_v0/run_003_conditioned`

New metric:

- `condition_mode_accuracy`: generated low-frequency coefficients are assigned
  to the closest ground-truth mode template. Higher means the model obeys the
  condition.

Current result:

- `hard_piecewise_masked`: condition accuracy `1.0`
- `smooth_piecewise_masked`: condition accuracy `1.0`
- `spectral_mixed_masked`: condition accuracy `1.0`

The loss curves do not show divergence for hard/smooth piecewise schedules, but
their absolute loss values are not directly comparable to standard FM because
the active frequency blocks and masks differ. The more important checks are:

- condition accuracy;
- generated high-frequency energy;
- pairwise per-mode trajectory plots.

Per-mode plots:

- `plots/pairwise_by_mode/hard_piecewise_masked_mode0.png`
- `plots/pairwise_by_mode/smooth_piecewise_masked_mode0.png`
- and the corresponding files for modes 1-3.

First conclusion: in this controlled toy setup, hard and smooth piecewise flow do
not collapse under conditioning, and they generate the correct mode-level
trajectory shape. Smooth piecewise looks slightly cleaner visually, but the
simpler `spectral_mixed_masked` remains the strongest minimal baseline.

## Verification

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/scripts/test_spectral_flow_matching_toy.py
```

Expected result:

```text
3 passed
```
