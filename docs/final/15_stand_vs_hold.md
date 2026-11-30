# Hold (exp17) against stand (exp20), paired battles

## The battles (val)

| data | army | battle s (median) | Blue wins | no contact (share of steps) |
|---|---|---|---|---|
| exp17 (hold) | marines | 11.7 | 0.48 | 0.291 |
| exp17 (hold) | marauders | 21.8 | 0.565 | 0.349 |
| exp17 (hold) | stalkers | 30.0 | 0.585 | 0.316 |
| exp17 (hold) | mixed | 17.4 | 0.53 | 0.298 |
| exp17 (hold) | triple | 22.4 | 0.495 | 0.296 |
| exp20 (stand) | marines | 15.3 | 0.5 | 0.367 |
| exp20 (stand) | marauders | 24.1 | 0.52 | 0.368 |
| exp20 (stand) | stalkers | 34.6 | 0.575 | 0.342 |
| exp20 (stand) | mixed | 21.8 | 0.47 | 0.36 |
| exp20 (stand) | triple | 26.1 | 0.49 | 0.327 |

## One-step R² on own val (physical block)

| equation | data | terms | R² val | R² hold/stand rows | marines | marauders | stalkers | mixed | triple |
|---|---|---|---|---|---|---|---|---|---|
| health | exp17 (hold) | 2 | 0.651 | 0.657 | 0.638 | 0.553 | 0.446 | 0.672 | 0.555 |
| health | exp20 (stand) | 2 | 0.639 | 0.626 | 0.645 | 0.538 | 0.438 | 0.681 | 0.542 |
| alive | exp17 (hold) | 1 | 0.251 | 0.242 | 0.348 | 0.147 | 0.101 | 0.258 | 0.038 |
| alive | exp20 (stand) | 1 | 0.237 | 0.217 | 0.343 | 0.146 | 0.102 | 0.249 | 0.044 |
| centre | exp17 (hold) | 11 | 0.354 | 0.441 | 0.408 | 0.418 | 0.367 | 0.381 | 0.285 |
| centre | exp20 (stand) | 11 | 0.359 | 0.461 | 0.424 | 0.421 | 0.378 | 0.403 | 0.273 |
| spread | exp17 (hold) | 6 | 0.101 | 0.111 | 0.104 | 0.092 | 0.072 | 0.118 | 0.12 |
| spread | exp20 (stand) | 8 | 0.106 | 0.107 | 0.113 | 0.122 | 0.068 | 0.13 | 0.123 |

## Centre equation (hold terms: physics -1 under hold, 0 under stand)

**exp17 (hold)**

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

**exp20 (stand)**

```
c' = -0.348·walk_own_adv
     +0.183·walk_own_adv*K
     +0.267·walk_own_wd
     -0.362·walk_opp_adv
     +0.275·walk_opp_adv*K
     +0.256·walk_opp_wd
     -0.169·wd_in_own
     -0.194·wd_in_opp
     +0.152·contact
     +0.783·D_opp*l
     -0.060·1
```

## How the own movement changes the centre (train, enemy advancing)

| data | own movement (enemy advances) | contact | rows | mean c'/v |
|---|---|---|---|---|
| exp17 (hold) | advance | before contact | 2145 | -0.811 |
| exp17 (hold) | advance | in contact | 70397 | -0.051 |
| exp17 (hold) | hold/stand | before contact | 4058 | -0.626 |
| exp17 (hold) | hold/stand | in contact | 41078 | -0.049 |
| exp17 (hold) | withdraw | before contact | 17248 | -0.083 |
| exp17 (hold) | withdraw | in contact | 15649 | 0.063 |
| exp20 (stand) | advance | before contact | 2576 | -0.775 |
| exp20 (stand) | advance | in contact | 82044 | -0.062 |
| exp20 (stand) | hold/stand | before contact | 5800 | -0.512 |
| exp20 (stand) | hold/stand | in contact | 48234 | -0.023 |
| exp20 (stand) | withdraw | before contact | 20544 | -0.086 |
| exp20 (stand) | withdraw | in contact | 17746 | 0.054 |

## Reading (30 Nov)

- The battles: with stand, battles last longer (marines 11.7 -> 15.3 s, marauders 21.8 -> 24.1 s, stalkers 30.0 ->
  34.6 s) and spend more time with no side in contact (29-35 % -> 33-37 % of steps). Blue wins stay near 50 %.
- One-step fit, on each set's own val: centre a little better (0.354 -> 0.359; on hold/stand rows 0.441 -> 0.461),
  spread a little better (0.101 -> 0.106, 8 terms instead of 6), health and alive a little worse (0.651 -> 0.639,
  0.251 -> 0.237). All differences are small, and the val sets differ (same seeds, different play).
- The hold terms drop out in both fits (on this 2,500-battle subset also with hold), so neither hold nor stand gets its
  own walking coefficient.
- How distinct: in contact, the centre barely moves under any movement but withdraw (c'/v about -0.05 for advance and
  hold in exp17; -0.06 advance vs -0.02 stand in exp20). Stand differs more from advance than hold does, but the
  centre is the wrong place to see it: units in reach stop walking under all three.
- Verdict: stand gives cleaner semantics and slightly cleaner centre/spread, at the cost of longer, emptier battles
  and slightly worse health. Not a reason to collect again for this thesis; a design choice for Phase 2.
