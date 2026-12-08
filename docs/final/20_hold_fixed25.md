# Hold with reach + 2.5 against exp17's radii (paired pilot)

Both arms are the exp17 design with hold; only the withdraw radius differs. exp17 arm: the first 500 battles of exp17
train_0 and the first 200 of exp17 val (cached rows). exp23 arm: the same seeds replayed with radius reach + 2.5.
Each is fitted like the one fit (physical block, all four rates) on its own train and scored on its own val: one-step
R² and rollouts from every 8th step for 8 s (centre error, health error, margin R²).

Rule, fixed before the exp23 data were collected: a full collection with reach + 2.5 follows only if exp23's 8 s
centre error, averaged over the five armies, is more than 3 % below exp17's and its health error is not higher.

## One-step R² on own val

| radius | equation | terms | R² val | marines | marauders | stalkers | mixed | triple |
|---|---|---|---|---|---|---|---|---|
| exp17 radii | health | 2 | 0.651 | 0.638 | 0.553 | 0.446 | 0.672 | 0.555 |
| exp17 radii | alive | 1 | 0.251 | 0.348 | 0.147 | 0.101 | 0.258 | 0.038 |
| exp17 radii | centre | 11 | 0.354 | 0.408 | 0.418 | 0.367 | 0.381 | 0.285 |
| exp17 radii | spread | 6 | 0.101 | 0.104 | 0.092 | 0.072 | 0.118 | 0.12 |
| reach + 2.5 | health | 2 | 0.649 | 0.645 | 0.547 | 0.438 | 0.671 | 0.561 |
| reach + 2.5 | alive | 1 | 0.253 | 0.363 | 0.149 | 0.1 | 0.264 | 0.041 |
| reach + 2.5 | centre | 13 | 0.376 | 0.447 | 0.443 | 0.334 | 0.419 | 0.336 |
| reach + 2.5 | spread | 6 | 0.097 | 0.111 | 0.143 | 0.018 | 0.123 | 0.125 |

## Rollouts: centre error

```
h                 1.0         2.0         4.0         8.0         1.0         2.0         4.0         8.0
radius    exp17 radii exp17 radii exp17 radii exp17 radii reach + 2.5 reach + 2.5 reach + 2.5 reach + 2.5
army                                                                                                     
marines         0.333       0.397       0.397       0.422       0.370       0.461       0.482       0.510
marauders       0.362       0.465       0.491       0.487       0.339       0.423       0.440       0.434
stalkers        0.415       0.519       0.549       0.544       0.385       0.477       0.501       0.501
mixed           0.363       0.444       0.455       0.440       0.373       0.452       0.459       0.454
triple          0.379       0.476       0.505       0.504       0.402       0.503       0.530       0.539
```

## Rollouts: health error

```
h                 1.0         2.0         4.0         8.0         1.0         2.0         4.0         8.0
radius    exp17 radii exp17 radii exp17 radii exp17 radii reach + 2.5 reach + 2.5 reach + 2.5 reach + 2.5
army                                                                                                     
marines         0.019       0.033       0.056       0.076       0.019       0.033       0.055       0.074
marauders       0.013       0.022       0.035       0.052       0.013       0.022       0.034       0.049
stalkers        0.011       0.016       0.025       0.038       0.011       0.016       0.024       0.037
mixed           0.014       0.024       0.040       0.059       0.014       0.023       0.038       0.054
triple          0.012       0.019       0.032       0.047       0.012       0.019       0.030       0.045
```

## Rollouts: margin R²

```
h                 1.0         2.0         4.0         8.0         1.0         2.0         4.0         8.0
radius    exp17 radii exp17 radii exp17 radii exp17 radii reach + 2.5 reach + 2.5 reach + 2.5 reach + 2.5
army                                                                                                     
marines         0.521       0.505       0.466       0.360       0.510       0.499       0.483       0.403
marauders       0.423       0.460       0.457       0.418       0.426       0.466       0.478       0.462
stalkers        0.376       0.484       0.542       0.549       0.371       0.488       0.556       0.571
mixed           0.470       0.490       0.488       0.425       0.470       0.495       0.502       0.485
triple          0.444       0.514       0.532       0.493       0.442       0.520       0.550       0.547
```

## Mean over the five armies at 8 s

```
             centre error  health error  margin R²
radius                                            
exp17 radii        0.4794        0.0544     0.4487
reach + 2.5        0.4876        0.0516     0.4937
```

**Rule: not met, no full collection** (centre 0.4876 vs 0.4794, health 0.0516 vs 0.0544).

Non-finite rollouts (largest share): 0.0000

## Reading (1 Dec)

- Rule not met, so no full collection: the 8 s centre error is 1.7 % *higher* with reach + 2.5 (0.488 vs 0.479).
- The other two measures go the other way: health error 0.052 vs 0.054 (5 % lower) and margin R² 0.494 vs 0.449
  (+0.045, better in every army at 8 s; most in marines +0.04, marauders +0.04, mixed +0.06, triple +0.05).
  These were not part of the rule and are on different val battles (same seeds, different play).
- By army the centre splits: marines clearly worse (0.510 vs 0.422; their radius rose most, 7 -> 8.25) and triple
  worse (0.539 vs 0.504); marauders and stalkers better (0.434 vs 0.487, 0.501 vs 0.544; their radius barely moved,
  8.67 / 8.83 -> 8.5).
- One step: centre 0.376 vs 0.354 (13 terms against 11), the others about equal; stalkers' spread drops to 0.018.
