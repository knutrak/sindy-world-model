# Withdraw-radius rule under stand: paired test

Three datasets with stand in place of hold, the same battles (seeds of the first 500 of exp17 train_0 and the first
200 of exp17 val per army):
  per army   exp20: exp17's radii (7 / 8.67 / 8.83 / 8)
  fixed      exp22: largest reach + 2.5 for every army
  random     exp22: largest reach + U[1, 3] per battle and side
Each is fitted like the one fit (physical block, all four rates, thresholds and sign rule; stand in hold's column) on
its own train and scored on its own val: one-step R², and rollouts from every 8th step for 8 s with both sides' real
intents (models.one_fit.OneFit.simulate) with the side health error, margin R² and the centre error.

Decision rule (fixed before the data were collected, docs/final/16_protocol_stand.md amendment 1): the rule with the
lower 8 s rollout centre error averaged over the five armies, then the lower health error; if fixed and random are
within 3 % on the centre error, random, because it also supports a planner that varies the radius.

## One-step R² on own val

| rule | equation | terms | R² val | marines | marauders | stalkers | mixed | triple |
|---|---|---|---|---|---|---|---|---|
| per army | health | 2 | 0.639 | 0.645 | 0.538 | 0.438 | 0.681 | 0.542 |
| per army | alive | 1 | 0.237 | 0.343 | 0.146 | 0.102 | 0.249 | 0.044 |
| per army | centre | 11 | 0.359 | 0.424 | 0.421 | 0.378 | 0.403 | 0.273 |
| per army | spread | 8 | 0.106 | 0.113 | 0.122 | 0.068 | 0.13 | 0.123 |
| fixed | health | 1 | 0.593 | 0.594 | 0.47 | 0.385 | 0.641 | 0.508 |
| fixed | alive | 1 | 0.237 | 0.363 | 0.147 | 0.099 | 0.25 | 0.04 |
| fixed | centre | 11 | 0.391 | 0.496 | 0.415 | 0.34 | 0.452 | 0.344 |
| fixed | spread | 8 | 0.105 | 0.118 | 0.098 | 0.066 | 0.119 | 0.127 |
| random | health | 2 | 0.641 | 0.667 | 0.531 | 0.426 | 0.68 | 0.545 |
| random | alive | 1 | 0.239 | 0.356 | 0.148 | 0.096 | 0.25 | 0.044 |
| random | centre | 11 | 0.345 | 0.449 | 0.378 | 0.291 | 0.378 | 0.306 |
| random | spread | 7 | 0.103 | 0.109 | 0.1 | 0.071 | 0.111 | 0.12 |

## Rollouts: centre error

```
h              1.0      2.0      4.0      8.0    1.0    2.0    4.0    8.0    1.0    2.0    4.0    8.0
rule      per army per army per army per army  fixed  fixed  fixed  fixed random random random random
army                                                                                                 
marines      0.293    0.353    0.362    0.352  0.360  0.451  0.468  0.450  0.349  0.440  0.451  0.434
marauders    0.356    0.451    0.483    0.496  0.343  0.426  0.452  0.454  0.326  0.409  0.438  0.455
stalkers     0.406    0.510    0.539    0.543  0.390  0.477  0.505  0.506  0.353  0.428  0.451  0.447
mixed        0.346    0.426    0.449    0.444  0.369  0.459  0.486  0.482  0.356  0.445  0.472  0.470
triple       0.365    0.454    0.488    0.499  0.394  0.499  0.537  0.556  0.372  0.469  0.504  0.520
```

## Rollouts: health error

```
h              1.0      2.0      4.0      8.0    1.0    2.0    4.0    8.0    1.0    2.0    4.0    8.0
rule      per army per army per army per army  fixed  fixed  fixed  fixed random random random random
army                                                                                                 
marines      0.017    0.030    0.048    0.066  0.015  0.029  0.054  0.084  0.017  0.030  0.049  0.065
marauders    0.013    0.020    0.032    0.045  0.012  0.020  0.037  0.060  0.013  0.021  0.033  0.048
stalkers     0.010    0.015    0.022    0.034  0.010  0.015  0.026  0.044  0.010  0.015  0.023  0.035
mixed        0.013    0.021    0.034    0.048  0.011  0.021  0.037  0.059  0.013  0.021  0.034  0.049
triple       0.011    0.017    0.028    0.040  0.010  0.017  0.031  0.051  0.011  0.018  0.029  0.042
```

## Rollouts: margin R²

```
h              1.0      2.0      4.0      8.0    1.0    2.0    4.0    8.0    1.0    2.0    4.0    8.0
rule      per army per army per army per army  fixed  fixed  fixed  fixed random random random random
army                                                                                                 
marines      0.489    0.479    0.443    0.389  0.481  0.417  0.357  0.345  0.524  0.493  0.427  0.388
marauders    0.390    0.453    0.476    0.490  0.347  0.389  0.402  0.451  0.385  0.456  0.480  0.492
stalkers     0.354    0.470    0.533    0.570  0.355  0.451  0.497  0.515  0.352  0.469  0.544  0.590
mixed        0.467    0.484    0.494    0.464  0.422  0.429  0.443  0.434  0.468  0.496  0.516  0.490
triple       0.438    0.510    0.538    0.546  0.409  0.460  0.485  0.525  0.440  0.504  0.549  0.559
```

## Mean over the five armies at 8 s

```
          centre error  health error  margin R²
rule                                           
per army        0.4669        0.0466     0.4917
fixed           0.4896        0.0594     0.4540
random          0.4654        0.0476     0.5039
```

**Rule chosen by the decision rule: random (lowest 8 s centre error).** (per army is shown for reference; it is not a candidate.)

Non-finite rollouts (largest share): 0.0000

