# Paired withdraw-radius test: exp17 (radius from weapon reach) vs exp18 (reach + 1.25)

- exp17: train 310,618 rows (2500 battles), val 121,277 rows; radii [np.float64(7.0), np.float64(8.0), np.float64(8.67), np.float64(8.83)]
- exp18: train 292,177 rows (2500 battles), val 114,516 rows; radii [np.float64(7.0), np.float64(7.25)]
- Pairing check (marines, same radius in both): rows identical = True

## One-step R² on own val (physical block)

| equation | data | gate | terms | R² val | marines | marauders | stalkers | mixed | triple |
|---|---|---|---|---|---|---|---|---|---|
| health | exp17 | radius of the data | 2 | 0.651 | 0.638 | 0.553 | 0.446 | 0.672 | 0.555 |
| health | exp18 | radius of the data | 2 | 0.642 | 0.64 | 0.515 | 0.41 | 0.667 | 0.559 |
| alive | exp17 | radius of the data | 1 | 0.251 | 0.348 | 0.147 | 0.101 | 0.258 | 0.038 |
| alive | exp18 | radius of the data | 1 | 0.254 | 0.349 | 0.13 | 0.093 | 0.273 | 0.067 |
| centre | exp17 | radius of the data | 11 | 0.354 | 0.408 | 0.418 | 0.367 | 0.381 | 0.285 |
| centre | exp18 | radius of the data | 12 | 0.27 | 0.392 | 0.307 | 0.206 | 0.329 | 0.216 |
| centre | exp18 | rho + 1.25 (no radius input) | 14 | 0.273 | 0.392 | 0.308 | 0.206 | 0.33 | 0.222 |
| spread | exp17 | radius of the data | 6 | 0.101 | 0.104 | 0.092 | 0.072 | 0.118 | 0.12 |
| spread | exp18 | radius of the data | 6 | 0.112 | 0.117 | 0.149 | 0.07 | 0.114 | 0.124 |

## Centre equation

**exp17**

```
c' = -0.338·walk_own_adv
     +0.254·walk_own_adv*K
     +0.309·walk_own_wd
     -0.380·walk_opp_adv
     +0.296·walk_opp_adv*K
     +0.267·walk_opp_wd
     -0.190·wd_in_own
     -0.198·wd_in_opp
     -0.239·contact*c
     +0.644·D_opp*l
     -0.098·1
```

**exp18**

```
c' = -0.271·walk_own_adv
     +0.223·walk_own_adv*K
     +0.240·walk_own_wd
     -0.330·walk_opp_adv
     +0.237·walk_opp_adv*K
     -0.055·walk_opp_hold
     +0.169·walk_opp_wd
     -0.109·wd_in_own
     -0.104·wd_in_opp
     -0.195·contact*c
     +0.598·D_opp*l
     -0.069·1
```

**exp18 rho+1.25**

```
c' = -0.271·walk_own_adv
     +0.223·walk_own_adv*K
     +0.244·walk_own_wd
     -0.330·walk_opp_adv
     +0.235·walk_opp_adv*K
     -0.057·walk_opp_hold
     +0.172·walk_opp_wd
     -0.119·wd_in_own
     -0.109·wd_in_opp
     -0.189·contact*c
     +0.346·D_own*l
     -0.227·D_side*l
     +0.590·D_opp*l
     -0.073·1
```

## Centre, bootstrap by battle (30 resamples of train, scored on the full own val): median [5 %, 95 %]

| data | R² val | terms | walk_own_wd | walk_opp_wd | wd_in_own | wd_in_opp |
|---|---|---|---|---|---|---|
| exp17 | 0.359 [0.354, 0.360] | 13.000 [11.000, 13.000] | 0.295 [0.286, 0.314] | 0.275 [0.262, 0.283] | -0.197 [-0.214, -0.183] | -0.215 [-0.235, -0.190] |
| exp18 | 0.272 [0.270, 0.274] | 13.000 [12.000, 15.000] | 0.241 [0.214, 0.252] | 0.171 [0.166, 0.176] | -0.113 [-0.136, 0.000] | -0.107 [-0.121, -0.096] |


## Reading (30 Nov)

- Pairing works: the marines have radius 7.0 in both and their rows are identical. Their R² still differs slightly
  because the coefficients are shared with the other armies.
- Health and alive barely change: the radius does not change firing (radius > reach in both, so a withdrawing unit
  never shoots).
- The centre rate is harder to predict with the uniform radius: val R² 0.354 → 0.270 (bootstrap 0.359 [0.354, 0.360]
  vs 0.272 [0.270, 0.274]), most in stalkers (0.367 → 0.206) and marauders (0.418 → 0.307). The R² are on different
  val data (same seeds, different battles), so this says the uniform-radius battles are harder to describe with these
  terms, not that one model is better than the other. Untested explanation: with a margin of 1.25 the withdrawing side
  stops just outside the enemy's reach, so it starts and stops more often, near the edge where the share-based gate
  is least accurate.
- The withdraw coefficients move further from 1 (walk_own_wd 0.30 → 0.24, walk_opp_wd 0.27 → 0.17; wd_in about half).
- With a uniform margin the radius input can be replaced by the fixed rule rho + 1.25 at no cost (R² 0.273 vs 0.270),
  but the fit keeps 14 terms instead of 12, so it is not sparser.
- Conclusion: no reason to change the data. The exp17 radii give the more predictable centre rate.
