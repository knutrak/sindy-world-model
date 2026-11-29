# One fit across all armies: rates on train, one-step R² on val

Rows (every 4th step, both sides, every unit type): train 3,683,736, val 608,191. Thresholds health/alive 0.15, centre/spread 0.05 (standardised); sign rule on the physical terms. [exp] is the coefficient the physics in the term predicts.

## health

**physical** (2 of 6 terms; val R² 0.659)

```
health' = +0.709·damage [exp +1]
      +0.110·damage_alive
```

**challenger** (2 of 35 terms; val R² 0.659; generic terms kept: 0)

```
health' = +0.709·damage [exp +1]
      +0.110·damage_alive
```

**generic** (12 of 83 terms; val R² 0.439); largest effects: -0.070·A*H_opp, -0.057·A, +0.062·H*H_opp, +0.027·A^2, -0.049·H^2, +0.046·A*wd_opp, +0.024·H*A, +0.008·c

## alive

**physical** (1 of 4 terms; val R² 0.255)

```
alive' = +0.539·law
```

**challenger** (1 of 32 terms; val R² 0.255; generic terms kept: 0)

```
alive' = +0.539·law
```

**generic** (12 of 83 terms; val R² 0.129); largest effects: +0.176·H*A, -0.203·H^2, -0.125·A, +0.118·H*H_opp, +0.116·A*wd_opp, +0.113·H, -0.075·A*H_opp, +0.043·H_opp*A_opp

## centre

**physical** (13 of 16 terms; val R² 0.362)

```
centre' = -0.352·walk_own_adv [exp -1]
      +0.221·walk_own_adv*K
      -0.081·walk_own_hold [exp -1]
      +0.291·walk_own_wd [exp +1]
      -0.363·walk_opp_adv [exp -1]
      +0.296·walk_opp_adv*K
      +0.287·walk_opp_wd [exp +1]
      -0.207·wd_in_own
      -0.239·wd_in_opp
      +0.151·contact
      -0.152·contact*c
      +0.608·D_opp*l
      -0.135·1
```

**challenger** (22 of 45 terms; val R² 0.383; generic terms kept: 10)

```
centre' = -0.350·walk_own_adv [exp -1]
      +0.236·walk_own_adv*K
      -0.065·walk_own_hold [exp -1]
      +0.298·walk_own_wd [exp +1]
      -0.385·walk_opp_adv [exp -1]
      +0.283·walk_opp_adv*K
      -0.052·walk_opp_hold [exp -1]
      +0.260·walk_opp_wd [exp +1]
      -0.227·wd_in_own
      -0.230·wd_in_opp
      +0.528·D_opp*l
      +0.083·1
      -0.395·gen:H_opp
      +0.130·gen:A_opp
      -0.209·gen:H^2
      +0.206·gen:H*A
      -0.226·gen:H_opp^2
      +0.604·gen:H_opp*A_opp
      -0.125·gen:H_opp*c
      -0.228·gen:A_opp^2
      -0.061·gen:A_opp*c
      +0.012·gen:c^2
```

**generic** (25 of 83 terms; val R² 0.341); largest effects: +0.723·wd_own, +0.624·wd_opp, -0.303·c*adv_opp, -0.293·c*adv_own, -0.361·adv_own, -0.358·adv_opp, +0.418·adv_own*adv_opp, +0.125·A*s

## spread

**physical** (6 of 10 terms; val R² 0.102)

```
spread' = -0.130·contact*s
      +0.122·wd*contact*v
      +0.070·wd_opp*contact*v
      -0.666·D_own*l
      +0.375·D_opp*l
      -0.052·1
```

**challenger** (26 of 38 terms; val R² 0.121; generic terms kept: 20)

```
spread' = -0.128·contact*s
      +0.124·wd*contact*v
      +0.069·wd_opp*contact*v
      -0.680·D_own*l
      +0.316·D_opp*l
      -0.104·1
      -0.262·gen:H
      +0.285·gen:A
      -0.321·gen:H_opp
      +0.313·gen:A_opp
      -0.492·gen:H^2
      +0.511·gen:H*A
      +0.458·gen:H*H_opp
      -0.172·gen:H*A_opp
      +0.155·gen:H*s
      -0.119·gen:A^2
      -0.447·gen:A*H_opp
      +0.171·gen:A*A_opp
      -0.089·gen:A*s
      -0.282·gen:H_opp^2
      +0.629·gen:H_opp*A_opp
      +0.074·gen:H_opp*c
      -0.101·gen:H_opp*s
      -0.339·gen:A_opp^2
      -0.043·gen:A_opp*c
      +0.012·gen:s^2
```

**generic** (29 of 83 terms; val R² 0.074); largest effects: +0.597·H_opp*A_opp, -0.256·A_opp^2, -0.426·A*H_opp, -0.549·H^2, +0.346·H*A, +0.156·H*s, -0.107·A*s, +0.390·H*H_opp

## One-step R² on val, by army and unit type

| equation | library | terms | of | R² train | R² val | marauders/marauder | marines/marine | mixed/marauder | mixed/marine | stalkers/stalker | triple/marauder | triple/marine | triple/stalker |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| health | physical | 2 | 6 | 0.659 | 0.659 | 0.561 | 0.664 | 0.613 | 0.658 | 0.443 | 0.567 | 0.537 | 0.571 |
| health | challenger | 2 | 35 | 0.659 | 0.659 | 0.561 | 0.664 | 0.613 | 0.658 | 0.443 | 0.567 | 0.537 | 0.571 |
| health | generic | 12 | 83 | 0.439 | 0.439 | 0.528 | 0.273 | 0.076 | 0.363 | 0.293 | 0.129 | 0.274 | 0.066 |
| alive | physical | 1 | 4 | 0.258 | 0.255 | 0.165 | 0.349 | 0.046 | 0.298 | 0.104 | 0.011 | 0.122 | -0.006 |
| alive | challenger | 1 | 32 | 0.258 | 0.255 | 0.165 | 0.349 | 0.046 | 0.298 | 0.104 | 0.011 | 0.122 | -0.006 |
| alive | generic | 12 | 83 | 0.131 | 0.129 | 0.109 | -0.024 | -0.023 | 0.101 | 0.045 | -0.03 | 0.087 | -0.052 |
| centre | physical | 13 | 16 | 0.361 | 0.362 | 0.445 | 0.424 | 0.372 | 0.373 | 0.387 | 0.297 | 0.279 | 0.284 |
| centre | challenger | 22 | 45 | 0.38 | 0.383 | 0.464 | 0.453 | 0.397 | 0.397 | 0.401 | 0.32 | 0.309 | 0.303 |
| centre | generic | 25 | 83 | 0.333 | 0.341 | 0.412 | 0.402 | 0.342 | 0.376 | 0.331 | 0.29 | 0.319 | 0.272 |
| spread | physical | 6 | 10 | 0.102 | 0.102 | 0.105 | 0.101 | 0.094 | 0.131 | 0.084 | 0.102 | 0.148 | 0.081 |
| spread | challenger | 26 | 38 | 0.119 | 0.121 | 0.131 | 0.11 | 0.105 | 0.159 | 0.094 | 0.127 | 0.185 | 0.098 |
| spread | generic | 29 | 83 | 0.072 | 0.074 | 0.101 | 0.054 | 0.057 | 0.095 | 0.067 | 0.071 | 0.096 | 0.05 |

