# Bootstrap stability of v2's centre and spread equations: results (28 Nov 2026)

Plan: `38_v2_stability_plan.md`. Script: `experiments/generalisation/v2_stability.py` (13 minutes: marines 133 s,
marauders 54 s, stalkers 102 s, mixed 350 s, three types 148 s). **Train only.** Output:
`data/processed/generalisation/v2_stability/` (`<army>.pkl` all refits, `summary.txt`, `terms.csv` one row per
candidate term). Exploratory.

**Check:** the refit on the full training set reproduces the frozen v2 (`32_v2_frozen_equations.txt`) in every army,
coefficients and α (max difference 0.0).

Per army: 100 bootstrap resamples of the training battles (with replacement), 100 random subsets of 1,000 and of 300
battles (without replacement), threshold 0.05; threshold sweep 0.03-0.10.

## 1. Exact frozen term set

Share of refits in which an equation keeps exactly the frozen terms (per (side, type) and equation), and in which all
equations of the army do.

| army | train battles | equations | per equation, bootstrap (range) | all of the army: bootstrap / 1,000 / 300 |
|---|---|---|---|---|
| marines | 6,000 | 4 | 65-100% (c': 65%, 84%; s': 100%, 100%) | 62% / 51% / 29% |
| marauders | 1,500 | 4 | 100% in all four | **100% / 100% / 79%** |
| stalkers | 1,500 | 4 | 37-100% (Blue s' 37%) | 25% / 41% / 13% |
| mixed | 6,000 | 8 | 61-100% | 26% / 9% / 2% |
| three types | 1,500 | 12 | 47-100% | 3% / 12% / 1% |

The exact set is a weak measure for the bigger armies: with 8 or 12 equations, a few borderline terms are enough to make
almost every refit differ somewhere. Sections 2-3 show which terms move.

## 2. Which terms are stable

Of the 172 terms in the frozen equations, **158 are kept in ≥ 95% of the bootstraps**; their 95% coefficient range is
within ±8% of the frozen value at the median, within ±15% for 85% of them and within ±25% for 93%.

| term (equation) | frozen in | kept in bootstraps: min / mean |
|---|---|---|
| walk_adv, walk_hold, walk_wd (c') | 46 equations | **100% / 100%** (300 battles: ≥ 99%) |
| D_own (c' and s') | 24 | 100% / 100% |
| wd·contact (s') | 16 | 100% / 100% |
| D_opp (c') | 16 | 82% / 99% |
| contact·s (s') | 14 | 67% / 97% |
| wd·out (c') | 14 | 65% / 96% |
| contact (c', s') | 13 | 47% / 87% |

**Frozen terms kept in < 95% of the bootstraps** (14 of 172):

| army | side, type | eq | term | frozen | bootstrap | 1,000 | 300 |
|---|---|---|---|---|---|---|---|
| marines | Blue | c' | wd·out | +0.299 | 65% | 58% | 51% |
| marines | Red | c' | wd·out | +0.355 | 84% | 63% | 57% |
| stalkers | Blue | c' | D_opp | +0.319 | 82% | 89% | 62% |
| mixed | Blue marine | s' | contact, 1 (together) | +0.063, −0.023 | 63% | 45% | 48% |
| mixed | Blue marauder | c' | contact | +0.102 | 65% | 76% | 64% |
| mixed | Red marine | c' | contact·c | −0.177 | 90% | 63% | 55% |
| three types | Blue marine | s' | contact | +0.060 | 47% | 63% | 46% |
| three types | Blue marauder | s' | contact·s, D_opp | −0.041, +0.129 | 67%, 76% | 75%, 79% | 61%, 57% |
| three types | Blue stalker | c' | contact, contact·c (together) | +0.125, +0.118 | 56% | 56% | 48% |
| three types | Red marine | s' | s | −0.055 | 70% | 74% | 52% |
| three types | Red marauder | s' | D_opp | +0.171 | 69% | 77% | 61% |

**Terms not in the frozen equations but kept in > 5% of the bootstraps:** stalkers Blue s' D_opp (63%, median +0.18)
and contact·s (28%); mixed Blue marine c' D_own (31%, +0.20) and Red marine c' D_own (7%); three types Blue marine s'
D_opp (29%), Blue stalker s' contact·s (34%), Red marine s' constant (31%), Red stalker s' D_opp (17%).

The unstable terms are of two kinds: small offsets in s' (contact, constant, s next to contact·s) that trade places
with each other, and the deaths terms D_opp / D_own, which are correlated (both sides lose units at the same time), so
one can stand in for the other. In marines, wd·out (the centre's drift while withdrawing out of reach) is kept in only
65-84%; withdraw is rare in exp06, and its job is partly done by walk_hold under the scaled walking library.

## 3. Walking fraction

All 46 walking terms are kept in every bootstrap and in ≥ 99% of the 300-battle subsets. Bootstrap 95% ranges:

| army | walk_adv | walk_hold | walk_wd |
|---|---|---|---|
| marines | B −0.302 to −0.286 (frozen −0.291); R −0.212 to −0.199 (−0.206) | B −0.300 to −0.259 (−0.278); R −0.247 to −0.215 (−0.230) | not kept |
| marauders | B −0.217 to −0.205 (−0.212); R −0.152 to −0.141 (−0.147) | B −0.188 to −0.157 (−0.174); R −0.147 to −0.122 (−0.136) | B 0.108-0.120 (0.114); R 0.112-0.125 (0.119) |
| stalkers | B −0.209 to −0.199 (−0.204); R −0.127 to −0.112 (−0.123) | B −0.110 to −0.093 (−0.101); R −0.085 to −0.068 (−0.079) | B 0.117-0.125 (0.122); R 0.111-0.120 (0.115) |
| mixed (4 types) | −0.206 to −0.124 | −0.192 to −0.125 | 0.065-0.091 |
| three types (6) | −0.137 to −0.091 | −0.136 to −0.088 | 0.065-0.108 |

Largest relative half-width of any walking range: 22% (three types Blue stalker walk_hold); most are within ±5-10%.
So the walking fraction of 0.1-0.3 of the game's speed is a stable number, and so is its ordering: highest for marines,
lower for stalkers and in the mixed armies, lowest for Red.

## 4. Spread: time constant and level in contact

From s': time constant τ = −1 / (coefficient of contact·s + coefficient of s), level = −(contact + constant)/(contact·s + s).

| army | side, type | τ frozen (s) | bootstrap 95% | 300 battles | level frozen | bootstrap | 300 battles |
|---|---|---|---|---|---|---|---|
| marines | Blue | 3.30 | 3.25-3.36 | 3.04-3.57 | 0.13 | 0.11-0.14 | 0.06-0.20 |
| | Red | 3.79 | 3.72-3.85 | 3.54-4.05 | 0 | 0 | 0 |
| marauders | Blue | 6.06 | 5.90-6.29 | 5.70-6.53 | 0 | 0 | 0-0.29 |
| | Red | 5.40 | 5.23-5.60 | 5.06-5.73 | 0.22 | 0.20-0.25 | 0.17-0.27 |
| stalkers | Blue | 8.10 | 7.42-8.36 | 7.14-8.72 | 0.37 | 0.24-0.38 | 0-0.41 |
| | Red | 8.52 | 8.22-8.85 | 8.04-9.18 | 0.39 | 0.37-0.42 | 0.34-0.43 |
| mixed | Blue marine | 4.11 | 4.01-4.62 | 3.79-4.96 | 0.16 | 0-0.18 | 0-0.22 |
| | Blue marauder | 5.89 | 5.71-6.00 | 5.32-7.08 | 0 | 0 | −0.14-0 |
| | Red marine | 2.98 | 2.92-3.05 | 2.71-3.38 | 0.21 | 0.19-0.22 | 0-0.32 |
| | Red marauder | 6.37 | 6.23-6.48 | 5.89-7.25 | 0 | 0 | 0 |
| three types | Blue marine | 4.11 | 3.93-5.38 | 3.75-5.52 | 0.25 | 0-0.26 | 0-0.27 |
| | Blue marauder | 6.09 | 5.82-7.13 | 5.65-7.29 | 0 | 0 | 0 |
| | Blue stalker | 8.43 | 7.51-8.72 | 7.05-8.97 | 0 | 0 | 0 |
| | Red marine | 2.99 | 2.80-3.11 | 2.64-3.65 | 0.23 | 0.21-0.27 | 0-0.29 |
| | Red marauder | 6.12 | 5.83-6.75 | 5.51-6.96 | 0 | 0 | 0 |
| | Red stalker | 8.02 | 7.42-8.46 | 7.00-8.81 | 0 | 0 | 0 |

The time constants are stable (mostly ±5%, up to +30% for three types Blue marine) and keep their order by unit type in
every army: marines 3-4 s, marauders 5.4-6.4 s, stalkers 8-8.5 s. The level the spread settles to is not: it is 0 or
0.1-0.4 depending on whether the small contact / constant terms survive (section 2).

## 5. Threshold sweep (full train)

Number of terms per equation, `*` = term set differs from frozen; last column: share of bootstraps where all of the
army's equations match frozen at that threshold. Full tables in `summary.txt`.

| threshold | marines | marauders | stalkers | mixed | three types |
|---|---|---|---|---|---|
| 0.03 | 2 of 4 differ (more terms) | 2 of 4 | 2 of 4 | 3 of 8 | 7 of 12 |
| 0.04 | same as 0.05 | same | 1 of 4 (Blue s' +D_opp +contact·s) | 2 of 8 | 5 of 12 |
| **0.05** | frozen (boot 62%) | frozen (100%) | frozen (25%) | frozen (26%) | frozen (3%) |
| 0.06 | 2 of 4 differ (−wd·out) | 1 of 4 | 2 of 4 | 5 of 8 | 5 of 12 |
| 0.08 | 2 of 4 | 3 of 4 | 3 of 4 | 8 of 8 | 9 of 12 |
| 0.10 | 3 of 4 | 4 of 4 | 4 of 4 | 8 of 8 | 11 of 12 |

What is removed first as the threshold rises (0.06-0.08): wd·out (marines, mixed, three types Blue), contact and
contact·c in c', the constant and contact in s', D_opp / D_own. What survives to 0.10 in every army: the walking terms
(except Red stalker walk_hold at ≥ 0.08), D_own in s', wd·contact, and contact·s or s. The equations change smoothly
with the threshold; there is no plateau around 0.05 where the term sets stay fixed except for marines (0.04-0.05) and
marauders.

## Reading

- **The terms that carry v2's dynamics are stable:** the walking terms (100% of refits, coefficients within ±5-20%),
  the spread's contraction in contact (contact·s, s) and its movement and deaths terms (wd·contact, D_own: 100%). The
  walking fraction 0.1-0.3 and the spread time constants (3-4 s marines, 5-6 s marauders, 8-8.5 s stalkers) can be
  reported as properties of the data, with the bootstrap ranges above.
- **The exact equations are not:** only marauders reproduce their full term set in every bootstrap. For three types
  the exact set comes back in 3% of resamples; for mixed in 26%. The flipping terms are small offsets (contact, the
  constant) and the correlated deaths terms (D_opp, D_own), plus wd·out in marines. Their coefficients are often not
  small (D_opp 0.13-0.32, wd·out 0.30-0.36), so "small" here means small in effect size, near the 0.05 threshold.
- **Consequence for the report:** `32_v2_frozen_equations.txt` is one draw. The report should give the inclusion
  frequencies (or mark the terms kept in < 95%), state the walking fraction and spread time constants with their
  ranges, and not interpret the spread's level in contact (0 vs 0.1-0.4), since that depends on the unstable terms.
  The blind test (exp15) tested this one draw; it does not say the other draws would pass, though most differ only in
  terms near the threshold.

Questions before writing it up: does the blind-test result depend on the unstable terms (one could roll out a few of
the bootstrap models on val to see whether the prediction moves)? And is wd·out's 65% in marines a sign that the
withdraw movement is under-identified in exp06, where Blue rarely withdraws out of reach?
