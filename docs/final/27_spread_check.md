# Spread check on fresh battles (10 Dec 2026, amendment 3)

Pre-registered in amendment 3 of `00_protocol.md` (commit 3e9f7c3, before the data existed). New split `check`:
1,000 battles per army, Red with its own random intents, seeds 64 500 000 + (never used before). Collection
10 min (8 processes), evaluation 28 min. Script `experiments/final/spread_check.py`, run once.
Output: `data/processed/exp17_final/one_fit/spread_check/` (scores, intervals, arrival). The frozen coefficients
are unchanged; nothing was refitted.

Three rollouts of the frozen physical one fit: **model** (the spread stepped by its equation, the frozen model),
**hold** (the spread kept at its measured value at each start), **zero** (spread 0, front = centre = back).

## Lead R², mean over the five armies

| h | model | hold | zero |
|---|---|---|---|
| 1 s | 0.441 | 0.443 | 0.161 |
| 2 s | 0.493 | 0.500 | 0.210 |
| 4 s | 0.506 | 0.520 | 0.244 |
| 8 s | 0.486 | 0.501 | 0.245 |

Per army at 4 s / 8 s (model → hold): marines 0.474 → 0.498 / 0.421 → 0.440; marauders 0.456 → 0.469 /
0.422 → 0.418; stalkers 0.535 → 0.549 / 0.564 → 0.591; mixed 0.517 → 0.526 / 0.493 → 0.506; triple
0.549 → 0.559 / 0.531 → 0.549. Zero at 4 s: 0.035 to 0.365.

## Health error, mean over armies

model 0.014, 0.023, 0.037, 0.053 at 1, 2, 4, 8 s; hold the same to three decimals (lower by at most 0.0015 per
army); zero 0.017, 0.028, 0.046, 0.066.

## Contact arrival (median predicted minus true)

model and hold: 0.25 s late (marines) and 0.38 s (the other armies); zero: 0.75 to 1.00 s late, and 6 to 10 % of
starts never reach contact (model 3 to 5 %).

## LTD2 lead R² (descriptive), mean over armies

model 0.334, 0.387, 0.374, 0.273; hold 0.336, 0.391, 0.386, 0.291; zero 0.144, 0.160, 0.098, −0.076.
Lower than the lead R² in health share for every variant: the LTD2 score also depends on the units alive, which
the model predicts less well than health.

## Paired 95 % intervals (bootstrap by battle)

- hold − model, lead R²: above 0 in every army at every horizon, except marauders at 8 s [−0.011, +0.004].
- zero − model, lead R²: below 0 in every army at every horizon (−0.16 to −0.49).

## Rules

- **H1 (a fixed spread is at least as good): passes.** Mean lead R² for hold is above model at 4 s (0.520 vs
  0.506) and 8 s (0.501 vs 0.486); the paired interval is not entirely below 0 in 5 of 5 armies at both horizons.
- **H2 (the spread is needed): passes.** At 4 s, zero is below model with the interval entirely below 0 in all
  5 armies.
- Replication: the frozen model's mean lead R² at 8 s is 0.486 here, against 0.480 on the test set and 0.49 on val.

## What it says

The validation result holds on fresh battles, almost to the third decimal. The spread is needed as a state (without
it the lead R² halves and contact comes twice as late), but its six-term equation is not: keeping the measured spread
of each start for the 8 s predicts the lead slightly better (+0.014 at 4 s, +0.015 at 8 s) and the health as well.
A model with the spread taken as measured has 16 fitted coefficients instead of 22.

# Planning with the spread held (amendment 4)

Pre-registered in amendment 4 (commit 82c3f4b, before the battles). 100 new battles per army and Red kind, seeds
66 000 000 +, the report's planner (`plan-keep:h4`) against the same planner with the live spread held
(`planhold-keep:h4`), the five fixed intents and random intents on the same battles. 8,000 battles, 15 min on
8 processes. Full tables: `27_planning_tables.md` (rows in `data/processed/exp17_final/planning/*_spread_check.csv`).
(A first start stopped at once on a shell quoting error in the policy list; no battle was written.)

## planhold − plan, final health margin, paired 95 % interval over seeds

| army | Red's own intents | game's script |
|---|---|---|
| marauders | −0.024 [−0.050, −0.001] | −0.004 [−0.018, +0.006] |
| marines | +0.017 [−0.001, +0.037] | −0.002 [−0.019, +0.014] |
| mixed | +0.020 [−0.006, +0.048] | −0.001 [−0.015, +0.011] |
| stalkers | −0.008 [−0.029, +0.009] | +0.007 [−0.005, +0.020] |
| triple | −0.006 [−0.030, +0.019] | −0.007 [−0.030, +0.014] |
| mean | −0.000 | −0.002 |

The two planners chose the same intents often enough to end with identical margins in 57-74 % of battles against
Red's intents and 78-90 % against the script.

**H3 (planning with the spread held is not worse): passes.** The interval is not entirely below 0 in 4 of 5 armies
against Red's intents (marauders just below, −0.001) and 5 of 5 against the script. With ten comparisons, one
interval just excluding 0 is about what chance gives.

## Against the references (planhold, Red's own intents)

Minus the best fixed intent (picked on the same battles): −0.040 (stalkers, interval below 0) to −0.000 (marines);
no army above. Minus random intents: +0.08 to +0.24, all above 0. Against the script: within ±0.03 of the best
fixed intent and of random in every army except stalkers (−0.07 against random, as for the frozen planner).
The planning conclusion is unchanged: better than random intents against Red's intents, not better than the best
fixed intent. The frozen planner on these battles: −0.050 to +0.020 against the best fixed intent.

## Summary of both checks

Holding the spread at its measured value instead of stepping it with the six-term equation predicts the lead
slightly better on fresh battles (+0.014 R² at 4 s, H1) and plans as well (H3); removing the spread halves the lead
R² (H2). A model of health, units alive and centre (16 fitted coefficients) with the spread read from the battle
does everything the 22-coefficient model does.
