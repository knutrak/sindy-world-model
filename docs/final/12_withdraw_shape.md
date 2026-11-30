# Shape of the withdraw term in the centre equation

## exp17 (one fit's rows)

Measured on train rows where the own side withdraws and the enemy holds (238,235 rows); physics: c'/v = 1 while walking away, 0 standing.

By W (share inside radius):

| W | rows | mean c'/v | median c'/v |
|---|---|---|---|
| (-0.001, 0.01] | 54869 | 0.008 | -0.0 |
| (0.01, 0.2] | 5427 | -0.011 | -0.0 |
| (0.2, 0.4] | 23048 | 0.014 | -0.0 |
| (0.4, 0.6] | 25324 | 0.061 | 0.001 |
| (0.6, 0.8] | 15537 | 0.143 | 0.097 |
| (0.8, 0.99] | 19437 | 0.18 | 0.133 |
| (0.99, 1.0] | 94593 | 0.258 | 0.207 |

By r_wd - rho - c (median unit inside radius if > 0):

| inside | rows | mean c'/v | median c'/v |
|---|---|---|---|
| (-9.001, -1.0] | 13226 | -0.019 | -0.0 |
| (-1.0, -0.5] | 9950 | -0.017 | -0.0 |
| (-0.5, -0.2] | 30982 | 0.014 | -0.0 |
| (-0.2, 0.0] | 48985 | 0.032 | -0.0 |
| (0.0, 0.2] | 11149 | 0.153 | 0.089 |
| (0.2, 0.5] | 18280 | 0.177 | 0.113 |
| (0.5, 1.0] | 30282 | 0.231 | 0.174 |
| (1.0, 2.0] | 51076 | 0.253 | 0.198 |
| (2.0, 9.0] | 24254 | 0.245 | 0.204 |

Centre refits, one-step R² on val:

| gate | terms | R² val | R² wd rows | marines | marauders | stalkers | mixed | triple | walk_own_wd | walk_opp_wd | wd_in_own | wd_in_opp | walk_own_wd_med | walk_opp_wd_med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| share | 13 | 0.362 | 0.223 | 0.424 | 0.445 | 0.387 | 0.373 | 0.287 | 0.291 | 0.287 | -0.207 | -0.239 |  |  |
| median | 12 | 0.358 | 0.219 | 0.42 | 0.44 | 0.383 | 0.367 | 0.287 | 0.318 | 0.278 | -0.219 | -0.226 |  |  |
| both | 14 | 0.362 | 0.224 | 0.424 | 0.444 | 0.387 | 0.371 | 0.289 | 0.123 | 0.176 | -0.229 | -0.24 | 0.201 | 0.11 |

## exp19 (radius drawn per battle)

Measured on train rows where the own side withdraws and the enemy holds (15,322 rows); physics: c'/v = 1 while walking away, 0 standing.

By W (share inside radius):

| W | rows | mean c'/v | median c'/v |
|---|---|---|---|
| (-0.001, 0.01] | 3773 | 0.01 | -0.0 |
| (0.01, 0.2] | 260 | -0.012 | -0.0 |
| (0.2, 0.4] | 1443 | 0.015 | -0.0 |
| (0.4, 0.6] | 1841 | 0.052 | -0.0 |
| (0.6, 0.8] | 1064 | 0.124 | 0.074 |
| (0.8, 0.99] | 1148 | 0.167 | 0.122 |
| (0.99, 1.0] | 5793 | 0.236 | 0.178 |

By r_wd - rho - c (median unit inside radius if > 0):

| inside | rows | mean c'/v | median c'/v |
|---|---|---|---|
| (-9.001, -1.0] | 1207 | -0.018 | -0.0 |
| (-1.0, -0.5] | 574 | -0.02 | -0.0 |
| (-0.5, -0.2] | 1793 | 0.021 | -0.0 |
| (-0.2, 0.0] | 3321 | 0.03 | -0.0 |
| (0.0, 0.2] | 775 | 0.147 | 0.077 |
| (0.2, 0.5] | 1282 | 0.158 | 0.096 |
| (0.5, 1.0] | 1910 | 0.212 | 0.155 |
| (1.0, 2.0] | 2946 | 0.24 | 0.184 |
| (2.0, 9.0] | 1507 | 0.199 | 0.137 |

Centre refits, one-step R² on val:

| gate | terms | R² val | R² wd rows | marines | marauders | stalkers | mixed | triple | walk_own_wd | walk_opp_wd | wd_in_own | wd_in_opp | walk_own_wd_med | walk_opp_wd_med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| share | 11 | 0.334 | 0.197 | 0.479 | 0.368 | 0.296 | 0.398 | 0.271 | 0.299 | 0.259 | -0.189 | -0.199 |  |  |
| median | 11 | 0.334 | 0.2 | 0.479 | 0.365 | 0.292 | 0.397 | 0.274 | 0.296 | 0.254 | -0.184 | -0.191 |  |  |
| both | 14 | 0.339 | 0.2 | 0.482 | 0.375 | 0.302 | 0.401 | 0.276 | 0.148 | 0.184 | -0.221 | -0.228 | 0.163 | 0.086 |


## Reading (30 Nov)

- Shape: the measured c'/v is about 0 until the median unit is inside the radius, then rises. So the onset is at the
  median, as suspected; but the median gate does not fit better than the share (exp17 val R² 0.358 vs 0.362; exp19
  0.334 vs 0.334). Offering both gives 0.362 / 0.339 with the walking split between the two terms. The shape is not
  where the 0.3 comes from.
- The level: with every unit inside the radius (W = 1), c'/v is only 0.26 (exp17), against 1 from the physics.
  - Part is chasing: a holding enemy walks once in contact. Enemy in contact: 0.17; enemy not in contact: 0.36.
  - Part depends on the army, not on the radius: with the enemy not in contact, marines 0.05, mixed and three types
    about 0.3, marauders and stalkers about 0.55 (exp17). In exp19, with the same drawn margins for every army, the same
    pattern holds (pure marines 0.07, marauders 0.51, stalkers 0.48), and the margin alone gives only 0.27 -> 0.40.
  - Pure-marine armies hardly move while every unit is inside the radius and no enemy is in contact (median margin
    0.40, against about 0.9-1.0 in the other armies); marines in mixed armies do move (0.27). Not explained yet.
    Candidates: something in the marine scenario (map, spawn, group size), the per-unit withdraw rule for small units
    (collisions), or the rate smoothing (9 steps, 1.1 s) washing out short walks. Worth checking in a replay before
    changing the term.

## Replay check: why pure marines barely open a gap (30 Nov)

Traced Blue-withdraw / Red-hold steps in exp17 val (snapshots, actions; scratch scripts, not kept).

| marines, closest pair | steps | Blue speed | Red speed | median margin |
|---|---|---|---|---|
| < 5.75 (in reach) | 441 | 2.38 | 2.16 | 0.34 |
| 5.75-6 (script: contact; model: not in reach) | 287 | 2.97 | 2.78 | 0.41 |
| 6-7 | 168 | 1.06 | 0.24 | 1.34 |
| > 7 | 346 | 0.06 | 0.01 | 1.86 |

| marauders, closest pair | steps | Blue speed | Red speed | median margin |
|---|---|---|---|---|
| < 6 (in reach) | 352 | 2.10 | 1.31 | 0.42 |
| 6-7 | 378 | 2.40 | 0.45 | 1.29 |
| > 7 | 1207 | 1.02 | 0.01 | 2.78 |

- Marines do walk away at full speed (3.15). The margin stays put because the holding Red chases them.
- Cause: hold's contact is taken from the game's action mask (`IntentPolicy.act`: any unit with an attack it can be
  ordered), and the game offers an attack on any enemy within 6 map units. A marine's reach is 5.75. Between 5.75 and
  6, the script says contact (Red walks) while the model's K, built from the reach, says not in contact (Red stands).
  For marauders and stalkers, reach = 6 = the order limit, so the two agree.
- The plateau c'/v by army follows from this: pure marines 0.05, armies with marines 0.3, marauders and stalkers 0.55.
- Also visible in the trails (12_withdraw_trails.png): units move only N/S/E/W (SMAC move actions), so walking away
  diagonally is a staircase and the speed along the away direction is below v (on average about 0.9 v).
- Candidate fix in the model: compute hold's contact from the order limit, margin < 6 - rho (0.25 for marines, 0 for
  the rest), not from the reach. Not tested yet.
