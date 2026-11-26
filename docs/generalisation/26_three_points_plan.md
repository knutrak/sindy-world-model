# Front, centre and back margins as states instead of the closure: plan (26 Nov 2026)

Exploratory, asked by Knut after `docs/checks/three_distances.md` (three measured margin points give the share in reach
with R² 0.96 and no fitted numbers; closure 0.88 / 0.80). Written before any fit. Marines only (exp06); train fit,
val rollouts; the frozen pipeline as reference. Script: `experiments/generalisation/three_points.py`.

## Model

States: front f (smallest Blue-Red distance − 5.75, the same pair for both sides), centre c_s (median) and back b_s
(largest) of side s's nearest-enemy margins; 5 states replace the closure. Kept ordered (f ≤ c_s ≤ b_s).

Share in reach (no fitted numbers): linear interpolation of the margin distribution through f (0), c_s (0.5), b_s (1)
at margin 0, at least 1/n when f ≤ 0. R_s = A_s · share. Everything else (health, alive law, distance equation and its
gates) is frozen; the distance equation's movement terms keep the closure's shares.

Dynamics per point (margin m), STLSQ threshold 0.05 on SG-9 rates, all train steps with both sides alive:

    m' = Σ_u [a_u u + b_u u m + Σ_k c_uk u Φ((m − k)/0.5)] + d1 D_own + d2 D_opp,   u ∈ {adv, hold, wd}, k = 0..3

D = −(ln A)' (deaths; for f, D_blue and D_red). In rollouts the points start at the measured values and are driven by
the model's controls and deaths.

## Variants and read-outs (val, 1, 2, 4, 8 s, paired bootstrap by battle)

- frozen; **three-point** (fitted dynamics); **three-point oracle** (measured points along the horizon, an upper bound).
- **T1 reach:** reach error below frozen at 1, 2 and 4 s (95% interval below 0).
- **T2 health:** health error and margin error below frozen at 2 and 4 s.
- **T3 stable:** all points finite in every start point.

Expectation (Claude): the oracle clearly beats frozen (it reads the future); the fitted model passes T1 at 1-2 s; T2 at
4 s uncertain, since deaths move the points in jumps and the front point's dynamics near contact are not a clean gate.

## Amendment 1 (26 Nov, after `27`; before any sparse fit)

Dense gates gave 14-20 terms per point. Sparse walking law, fitted the pipeline's way (gates by curve fit, terms by
STLSQ, as the frozen distance equation):

1. **Gate per point and movement** (curve fit on SG-9 rates of steps with that movement):
   m' ≈ −a·Φ((m − m0)/w) + b·(1 − Φ((m − m0)/w)); keep m0 (where the point stops) and w.
2. **STLSQ** (threshold 0.05) on 8 candidates per point: u·Φ_u (walking in), u·(1 − Φ_u) (moving apart in reach) for
   u in adv, hold, wd, and D_own, D_opp (deaths).

Expected signs: u·Φ_u negative under adv and hold (closing; about −6.3 and −3.15 for the far points), withdraw far
negative (Red walks in, about −3.15); u·(1 − Φ_u) small positive; deaths positive for the back and centre points.
Read-outs T1-T3 as before, plus the number of terms.

## Amendment 2 (26 Nov, after the sparse results in `27`; before any dead-zone fit)

The sparse law gives each point a resting margin below 0 (Blue centre about −0.5), so the share drifts in contact. Dead
zone: a point in reach (m ≤ 0) does not walk; only deaths and withdraw move it.

    m' = Σ_{u in adv, hold, wd} c_u · u · Φ((m − m0_u)/w_u) · 1[m > 0]  +  c_out · wd · (1 − Φ_wd)  +  d1 D_own + d2 D_opp

Gates (m0, w) are those of amendment 1 (same curve fit); STLSQ (0.05) picks among the 6 terms. The "apart" terms under
advance and hold are dropped (in reach those points stand still). Expected: c_u as in amendment 1 (−6, −3.15, −3.2),
c_out > 0, deaths > 0; health at 1-2 s close to frozen (the measured start share is kept through contact). Read-outs
T1-T3 as before.
