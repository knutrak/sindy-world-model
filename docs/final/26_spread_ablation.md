# Spread ablation on val (10 Dec 2026)

Question (Knut): is the spread state worth keeping, given its rate equation has one-step R² 0.10?
Script: `experiments/final/spread_ablation.py` (new `spread=` option in `OneFit.simulate`; the default
"model" is the frozen rollout, unchanged). Output: `data/processed/exp17_final/one_fit/spread_ablation/`.
Val only; the frozen fit_rates.json is not refitted; test is not read. Same starts as `one_fit_rollout.py`.
Run time: about 4.5 min per army, mostly the bootstrap (1000 resamples by battle).

Three rollouts of the frozen physical one fit:
- **model**: the spread stepped by its equation (the frozen model);
- **hold**: the spread kept at its value at the start of each rollout;
- **zero**: the spread set to 0, so front = centre = back.

## Lead R² (margin R²)

| army | model 4 s | hold 4 s | zero 4 s | model 8 s | hold 8 s | zero 8 s |
|---|---|---|---|---|---|---|
| marines | 0.498 | 0.518 | 0.232 | 0.440 | 0.460 | 0.205 |
| marauders | 0.456 | 0.471 | 0.012 | 0.428 | 0.429 | 0.057 |
| stalkers | 0.543 | 0.555 | 0.302 | 0.558 | 0.585 | 0.340 |
| mixed | 0.528 | 0.538 | 0.329 | 0.500 | 0.514 | 0.269 |
| triple | 0.538 | 0.548 | 0.357 | 0.529 | 0.548 | 0.315 |
| **mean** | **0.513** | **0.526** | **0.246** | **0.491** | **0.507** | **0.237** |

## Health error (share of the side's start health)

| army | model 4 s | hold 4 s | zero 4 s | model 8 s | hold 8 s | zero 8 s |
|---|---|---|---|---|---|---|
| marines | 0.056 | 0.054 | 0.067 | 0.076 | 0.075 | 0.088 |
| marauders | 0.035 | 0.034 | 0.049 | 0.051 | 0.050 | 0.074 |
| stalkers | 0.024 | 0.024 | 0.030 | 0.037 | 0.037 | 0.047 |
| mixed | 0.038 | 0.038 | 0.045 | 0.055 | 0.055 | 0.066 |
| triple | 0.031 | 0.031 | 0.035 | 0.046 | 0.046 | 0.052 |

## Contact arrival (median predicted minus true, starts with neither side in contact)

model 0.38 s late in every army; hold the same (marines 0.25 s); zero 0.75 to 1.00 s late, and 5 to 10 % of
starts never reach contact (model 3 to 5 %).

## Paired bootstrap by battle (difference against model, 95 %)

- **zero**: lead R² lower at every horizon in every army (−0.16 to −0.49), health error higher everywhere.
- **hold**: lead R² higher at every horizon in every army (+0.001 to +0.032) except marauders at 8 s
  (spans 0); health error lower or equal (differences at most 0.0015).

## What it says

1. **The spread state is needed.** Without it (front = centre) the model predicts half the lead R²
   (0.49 → 0.24 at 8 s) and contact twice as late. The spread tells the model that the first units
   come into reach before the median does.
2. **The spread equation is not.** Holding the start spread fixed is slightly but consistently better
   than stepping it by its six-term equation (+0.013 lead R² at 4 s, +0.016 at 8 s, mean over armies).
   Within 8 s the spread changes little, and its fitted rate (one-step R² 0.10) adds noise rather than
   information.
3. Consequence for the report: the spread is a state that matters, but as a measured shape of the group,
   not as something the model predicts. A model with a fixed spread would drop 6 of the 22 terms and
   predict at least as well. Post hoc on val, so it is a finding, not a change to the frozen model.
