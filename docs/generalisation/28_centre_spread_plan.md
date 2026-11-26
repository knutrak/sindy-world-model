# Centre and spread of the margins as states: plan (26 Nov 2026)

Exploratory, from Knut's ideas after `27`: the margins look like shifted copies that converge; the spread should move
opposite to the arrival; "spread grows in contact like a sigmoid and stays". Written before any fit. Marines (exp06);
train fit, val rollouts; script `experiments/generalisation/centre_spread.py`.

## What the data show first (train_0, single-movement battles, medians from first contact, advance)

| from contact | margin spread (back − front) | depth | width |
|---|---|---|---|
| 0 s | 2.1 | 0.66 | 0.65 |
| 1 s | 1.3 | 0.44 | 0.88 |
| 2 s | 0.9 | 0.34 | 0.94 |
| 5 s | 0.4 | 0.19 | 0.82 |

Width rises like a sigmoid in contact and stays (the formation becomes a line); depth and the margin spread shrink.
Feeding the true depth and width into the frozen closure at every step removes only 5% of the margin error at 4 s
(`planning/24`), so modelling the widening for the closure is capped low. The margin route is used instead (oracle:
−29% health error at 4 s, `27`).

## Model

States per side: centre c_s (median margin) and spread s_s (back − front). Front = c − α s, back = c + (1 − α) s, with
α_s = median of (c − f)/(b − f) on train. Share in reach: the interpolation of `27`, no fitted numbers. Contact_s =
Φ(−front_s / 0.3). Everything else frozen.

Candidates (STLSQ 0.05 on SG-9 rates, all train steps with both sides alive):

    c' = Σ_u a_u u Φ((c − m0_u)/w_u) 1[c > 0] + b1 contact + b2 contact·c + b3 wd (1 − Φ_wd) + d1 D_own + d2 D_opp
    s' = e1 contact + e2 contact·s + e3 s + e4 + Σ_u f_u u·contact + d3 D_own + d4 D_opp

Gates (m0_u, w_u) for c: the curve fit of `27` amendment 1 (c_blue, c_red). In contact the spread relaxes towards
e1/(−e2): Knut's sigmoid if that level is above the start, shrinking if below.

Expected: a_u ≈ −6 (adv), −3.15 (hold), −3.2 (wd); e2 ≈ −0.35 (τ ≈ 3 s) with a rest level 0-0.4 (shrinking);
deaths positive for s.

## Variants and read-outs (val, 1, 2, 4, 8 s)

frozen; three-point dead zone (`27`); **centre + spread**; **centre + spread oracle** (measured c and s, fixed α).

- **C1 reach**, **C2 health and margin** below frozen at 2 and 4 s (95% interval below 0); **C3** all states finite.
- Also the signed reach bias (units in reach, model − real), the quantity that sank the dead zone.

Amendment 1 (26 Nov, after the first rollout, before the rerun): the model rebuilds front and back with a fixed α, so
its start share differs from the measured one. Added variant **"+ start offset"**: the frozen pipeline's own rule
(measured start share − model share, fading in 1 s), so the comparison with frozen is like for like.
