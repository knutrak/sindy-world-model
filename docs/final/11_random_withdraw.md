# Withdraw radius drawn per battle and side (exp19)

Train 241,770 rows (2000 battles), val 93,132 rows. Own margin r_wd - rho: 1.00-3.20; corr(own, opp radius) = 0.01.

## One-step R² on val

| fit | terms | R² val | R² wd rows | marines | marauders | stalkers | mixed | triple |
|---|---|---|---|---|---|---|---|---|
| A centre, true radius | 11 | 0.334 | 0.197 | 0.479 | 0.368 | 0.296 | 0.398 | 0.271 |
| B centre, radius ignored (rho + 2) | 9 | 0.3 | 0.143 | 0.432 | 0.316 | 0.264 | 0.363 | 0.245 |
| C centre, + walk_wd x (margin - 2) | 11 | 0.334 | 0.197 | 0.479 | 0.368 | 0.296 | 0.398 | 0.271 |
| D0 spread, physical | 6 | 0.102 | 0.023 | 0.081 | 0.123 | 0.074 | 0.104 | 0.111 |
| D spread, + wd·v·W(1-W) | 7 | 0.105 | 0.033 | 0.086 | 0.128 | 0.077 | 0.108 | 0.115 |

## Equations

**A centre, true radius**

```
-0.322·walk_own_adv
     +0.248·walk_own_adv*K
     +0.299·walk_own_wd
     -0.365·walk_opp_adv
     +0.292·walk_opp_adv*K
     +0.259·walk_opp_wd
     -0.189·wd_in_own
     -0.199·wd_in_opp
     -0.249·contact*c
     +0.593·D_opp*l
     -0.106·1
```

**C centre with the gate terms**

```
-0.322·walk_own_adv
     +0.248·walk_own_adv*K
     +0.299·walk_own_wd
     -0.365·walk_opp_adv
     +0.292·walk_opp_adv*K
     +0.259·walk_opp_wd
     -0.189·wd_in_own
     -0.199·wd_in_opp
     -0.249·contact*c
     +0.593·D_opp*l
     -0.106·1
```

**D spread**

```
-0.137·contact*s
     +0.102·wd*contact*v
     +0.061·wd_opp*contact*v
     -0.647·D_own*l
     +0.341·D_opp*l
     -0.035·1
     -0.174·wd*v*W(1-W)
```

## walk_own_wd by own margin (centre refitted in each bin; physics predicts 1)

| own margin | rows | walk_own_wd | wd_in_own | walk_opp_wd |
|---|---|---|---|---|
| 1.00-1.67 | 75249 | 0.225 | -0.139 | 0.265 |
| 1.67-2.33 | 80618 | 0.294 | -0.177 | 0.25 |
| 2.33-3.00 | 83086 | 0.347 | -0.257 | 0.285 |


## Reading (30 Nov)

- The radius input carries information once it is no longer tied to the army: ignoring it (rho + 2 for every row)
  lowers centre R² on val from 0.334 to 0.300, and on rows where a side withdraws from 0.197 to 0.143.
- Gate shape: the interaction terms walk_*_wd x (margin - 2) fall below the threshold, so C = A. But fitted in bins of
  the own margin, walk_own_wd rises with the margin (0.23, 0.29, 0.35). The gate is slightly the wrong shape, and the
  effect is small next to the main gap: the coefficient is about 0.3 in every bin, where the physics predicts 1.
  Untested explanation for the 0.3: the centre is the median margin, which moves only when the median unit walks,
  while W counts every unit inside the radius; v·W is then the wrong shape for the median (closer to a step at W = 0.5).
- Spread: the new term wd·v·W(1-W) is kept with a negative sign (-0.17): while the front units walk away and the back
  ones stand, the group closes up. It is physically sensible but small: spread R² 0.102 -> 0.105, on withdraw rows
  0.023 -> 0.033.
- Not comparable with the exp17 one fit (different, smaller data).
