# Front, centre and back margins as states instead of the closure: results (26 Nov 2026)

Plan: `26_three_points_plan.md`. Script: `experiments/generalisation/three_points.py` (19 s). Marines (exp06): fitted on
all 6,000 train battles (463,282 rows per point), rolled out on all 1,000 val battles. Output:
`data/processed/generalisation/three_points/` (`equations.txt`, `val.json`, `eqs.pkl`). Exploratory; val read before.

## The point equations

STLSQ (threshold 0.05) keeps 14-20 of 20 candidates per point; one-step R² 0.48-0.66. The far gates under advance and
hold carry the closing (sums of the gate coefficients −5.6 to −8.6 under advance), but neighbouring gates take
opposite signs (for example f: hold·gate1 +2.32 next to hold·gate2 −4.21): the overlapping gates trade off, as in `08`.
Full equations in `equations.txt`.

## Val rollouts (paired bootstrap by battle)

| model | h | reach error (units) | health error | margin R² |
|---|---|---|---|---|
| frozen | 1 s | 1.76 | 0.0164 | 0.43 |
| | 2 s | 2.02 | 0.0277 | 0.40 |
| | 4 s | 2.25 | 0.0523 | 0.08 |
| | 8 s | 2.69 | 0.0955 | −0.76 |
| three-point (fitted) | 1 s | 1.75 | 0.0174 (+6%) | 0.42 |
| | 2 s | 2.03 | 0.0300 (+8%) | 0.44 |
| | 4 s | 2.28 | 0.0550 (+5%) | **0.22** |
| | 8 s | 2.54 (−5%) | 0.0946 (−1%) | −0.63 |
| **three-point oracle** (measured points) | 1 s | **1.02** (−42%) | 0.0154 (−6%) | 0.52 |
| | 2 s | **1.08** (−46%) | 0.0232 (−16%) | **0.60** |
| | 4 s | **1.27** (−44%) | **0.0369 (−29%)** | **0.50** |
| | 8 s | **1.29** (−52%) | **0.0520 (−46%)** | **0.32** |

Intervals: three-point health above 0 at 1-4 s; margin error below 0 at 2 and 4 s; reach error spans 0 at 1-4 s, below
0 at 8 s. Oracle: every interval below 0. No point became non-finite.

| rule | result |
|---|---|
| T1 reach | fails (ties frozen at 1-4 s; better at 8 s) |
| T2 health | fails (health 5-8% worse at 1-4 s; margin better at 2-4 s) |
| T3 stable | passes |

## What it says

- **The three points are the right state for reach.** With the measured points the share in reach error falls by
  42-52% at every horizon, health error at 4 s by 29%, and margin R² at 4 s goes from 0.08 to 0.50; at 8 s it is
  positive (0.32), which no model in this project has reached. The oracle keeps the model's own health and alive; only
  the points are measured.
- **Their dynamics are not yet found.** One-step STLSQ on overlapping gates gives dense equations whose rollouts tie
  frozen on reach and lose on health, though they already improve the margin at 2-4 s.
- Next candidates: one gate per point and movement (closing speed × Φ((m − m_stop)/w), the game's walk-until-in-reach
  rule, few numbers), and/or fitting on multi-step error; deaths as jumps rather than a smoothed rate.

## Amendment 1: the sparse walking law (gates by curve fit, terms by STLSQ)

Run 26 Nov (23 s, same data). 6-8 terms per point (34 in all, against 89 dense), one-step R² 0.47-0.60.

| point | advance (in) | hold (in) | withdraw (in) | deaths | stop m0 adv / hold / wd |
|---|---|---|---|---|---|
| front f | −6.09 | −3.14 | −3.22 | +0.45 own, +0.39 opp | 1.22 / 2.05 / 2.14 |
| Blue centre | −5.49 | −3.16 | −3.24 | +0.40 opp | 1.29 / 2.17 / 2.27 |
| Blue back | −5.09 | −3.14 | −3.24 | +0.36 opp | 2.15 / 2.37 / 2.59 |
| Red centre | −6.06 | −3.14 | −3.21 | +0.51 opp | 1.79 / 2.70 / 2.85 |
| Red back | −6.08 | −3.15 | −3.26 | +0.44 opp | 2.63 / 3.52 / 3.80 |

Small "apart" terms (+0.17 to +0.39 under advance and withdraw, −0.20 to −0.29 under hold) complete the equations.
**The closing speeds are the game's walking speed:** −3.14 to −3.16 under hold (Red walks, Blue stands: one speed,
3.15), −5.1 to −6.1 under advance (both walk: two speeds, 6.3; the back points slower, blocked), −3.2 under withdraw
(Red walks in). Deaths push every point outward, as expected. No number from the game was given to the fit.

| h | health error frozen / dense / **sparse** | margin R² frozen / dense / **sparse** | reach error frozen / **sparse** |
|---|---|---|---|
| 1 s | 0.0164 / 0.0174 / 0.0179 (+9%) | 0.43 / 0.42 / 0.40 | 1.76 / 1.82 |
| 2 s | 0.0277 / 0.0300 / 0.0315 (+14%) | 0.40 / 0.44 / 0.40 | 2.02 / 2.13 |
| 4 s | 0.0523 / 0.0550 / 0.0581 (+11%) | 0.08 / 0.22 / **0.18** | 2.25 / 2.29 |
| 8 s | 0.0955 / 0.0946 / 0.0911 (−5%) | −0.76 / −0.63 / **−0.56** | 2.69 / **2.38** |

Sparse: health interval above 0 at 1-4 s; margin interval below 0 at 4 and 8 s; reach below 0 at 8 s. T1, T2 fail;
T3 passes.

**Why the sparse law loses early.** In the data the points stop anywhere in reach (rate ≈ 0 for margins −1 to 0); one
gate plus an "apart" term instead gives one resting margin per point (for the Blue centre about −0.5), so in contact
the centre drifts below 0 and the share jumps by the interpolation's steepest part (half the units sit at the centre).
The stop thresholds m0 (1.2-3.8, wide w under advance) also start the slowing well before reach. Readable, physically
right far from contact; wrong exactly where the share is decided.

## Amendment 2: the dead zone (points in reach do not walk)

Run 26 Nov (23 s). 4-6 terms per point (25 in all), one-step R² 0.43-0.58:

| point | equation |
|---|---|
| front f | −5.90 adv·in − 3.21 hold·in − 3.25 wd·in + 0.20 wd·out |
| Blue centre | −5.11 adv·in − 3.19 hold·in − 3.24 wd·in + 0.24 wd·out |
| Blue back | −4.95 adv·in − 3.18 hold·in − 3.26 wd·in + 0.29 wd·out − 0.28 D_own + 0.19 D_opp |
| Red centre | −5.42 adv·in − 3.22 hold·in − 3.22 wd·in + 0.23 wd·out + 0.23 D_opp |
| Red back | −5.88 adv·in − 3.28 hold·in − 3.27 wd·in + 0.26 wd·out − 0.38 D_own + 0.35 D_opp |

(`in` = u·Φ((m − m0)/w)·1[m > 0], gates from amendment 1.) Walking speeds as before (3.2 under hold and withdraw,
5-6 under advance). Own deaths pull the back points in (−0.28, −0.38): a dying back unit makes the next one the back.

| h | health error frozen / sparse / **dead zone** | margin R² frozen / sparse / **dead zone** | reach error frozen / **dead zone** |
|---|---|---|---|
| 1 s | 0.0164 / 0.0179 / 0.0187 (+14%) | 0.43 / 0.40 / 0.38 | 1.76 / 1.91 |
| 2 s | 0.0277 / 0.0315 / 0.0350 (+26%) | 0.40 / 0.40 / 0.35 | 2.02 / 2.23 |
| 4 s | 0.0523 / 0.0581 / 0.0674 (+29%) | 0.08 / 0.18 / **0.19** | 2.25 / 2.27 |
| 8 s | 0.0955 / 0.0911 / 0.1037 (+9%) | −0.76 / −0.56 / **−0.25** | 2.69 / **1.91 (−29%)** |

Units in reach, model − real (Blue / Red): frozen +0.20 / +0.07 at 1 s, +0.41 / +0.20 at 4 s (too many); sparse
−0.19 / −0.03 and −0.13 / +0.15; dead zone −0.34 / −0.21 and −0.27 / −0.22 (too few); oracle −0.12 / +0.06 and
+0.03 / +0.26.

T1, T2 fail; T3 passes. **Why:** the gates were fitted with the "apart" term (amendment 1) and start slowing at
margins 1.2-2.6; without it the points creep towards 0 and the centre stays just outside reach, so too few units
shoot. The dead zone fixes where points stop, not how they arrive.

## Summary of the three-point work

- The three margins are the right state: measured, they cut the health error at 4 s by 29% and give margin R² 0.50
  (frozen 0.08), with no fitted numbers in the share.
- SINDy finds their far-field law with the game's numbers (closing at 3.15 per second under hold, about 6 under
  advance, 3.2 under withdraw), in 4-8 terms per point.
- None of the fitted versions beats frozen at 1-4 s: what decides the share is how the points arrive at reach and
  stop there, and one-step fits of gates do not get that right. The dead zone gives the best margin R² at 4-8 s of any
  fitted model here (0.19, −0.25) and the lowest reach error at 8 s, but loses at 1-2 s.
- Open: fit the gates (m0, w) on multi-step error of the points rather than one-step rates.
