# Bootstrap stability of v2's centre and spread equations: plan (28 Nov 2026)

Written before any resample is fitted. Script: `experiments/generalisation/v2_stability.py`. **Train data only**
(exp06, exp07, exp08, exp09, exp12 train splits); no val, no held-out data. The frozen v2 files are read, not written.

## Why

The report's chapter 5 presents v2's centre (c') and spread (s') equations as selected by STLSQ, but unlike the
closure model they have had no stability check. If a refit on slightly different battles gives other terms, the
equations in `32_v2_frozen_equations.txt` are one draw, not "the" equations, and the report should say so.

## What is refitted

Exactly `centre_spread_types.fit` with `WALK=scaled`, threshold 0.05 (the gates are not used by the scaled walking
library, so they are not refitted). The margin points and the rows of each battle are built once; a resample
concatenates the rows of its battles (with repeats) and refits α (median over the resample's margin points) and both
equations for every (side, unit type). First check: the full train set must reproduce the frozen coefficients
(max difference ≤ 1e-9).

## Resamples per army (marines, marauders, stalkers, mixed, triple)

- **Bootstrap:** 100 resamples of the whole training set with replacement, by battle.
- **Smaller data:** 100 random subsets (without replacement) of 1,000 and of 300 battles.
- **Threshold sweep:** thresholds 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10 on the full training set (term sets), and
  the bootstrap's exact-frozen share at each threshold (same 100 resamples).

## Read-outs

Per (army, side, type, equation):

- inclusion frequency of each candidate term (share of resamples where it is non-zero);
- share of resamples with **exactly the frozen term set**; also per army, the share where all its equations match;
- coefficient median and 2.5-97.5% range over the resamples where the term is kept; for the walking terms
  (walk_adv, walk_hold, walk_wd, frozen −0.07 to −0.29 and +0.07 to +0.12) also over all resamples;
- R² spread.

## Expectations (Claude, before running)

- Walking terms (walk_adv, walk_hold) and the big terms (wd·out, D_opp in c'; wd·contact, D_own in s') kept in
  ≥ 95% of bootstraps; their coefficients within ±15% of frozen.
- Small terms near the threshold (contact·c, the constant, contact in s', s next to contact·s, D_own in c') flip:
  inclusion 30-80%. So the exact-frozen share is low (perhaps 10-50% per equation, under 5% per army), while the
  coefficients that carry the dynamics are stable. Subsets of 300 battles drop more of the small terms.
- Threshold: 0.03 adds terms, 0.08-0.10 removes the small ones; the walking and the main movement/deaths terms
  survive the whole sweep.

## What follows

Either way the report states the inclusion frequencies of v2's terms next to the frozen equations. If the large terms
are not stable (kept in < 80%), the report's reading of v2's equations (walking fraction, spread time constants)
must be weakened.
