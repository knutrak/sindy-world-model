# The one fit on exp21 (stand, random withdraw margin) against the exp17 one fit, each on its own val

As experiments/final/one_fit.py (three library blocks, thresholds, sign rule, every 4th step) with stand in hold's
column of the control vector and each row's own withdraw radius (largest reach + U[1, 3], recovered from the battle's
seed). Scores on exp21 val: one-step R² per rate and block, and rollouts from every 8th step for 8 s
(models.one_fit.OneFit.simulate, as one_fit_rollout.py) with the health error, margin R² and the centre error. The
exp17 one fit's numbers on exp17 val are shown beside them (one-step recomputed from its cached rows and fit_rates.json,
rollouts recomputed with the same code). The two val sets are different battles, so the comparison is of two
models each on its own design, not a paired test. The test splits are not built or read.

exp21 train: 4,330,510 rows from 30,000 battles.

## One-step R² on own val

| data | equation | block | terms | R² val | marines | marauders | stalkers | mixed | triple |
|---|---|---|---|---|---|---|---|---|---|
| exp17 | alive | challenger | 1 | 0.255 | 0.349 | 0.165 | 0.104 | 0.27 | 0.055 |
| exp21 | alive | challenger | 4 | 0.248 | 0.365 | 0.154 | 0.102 | 0.264 | 0.076 |
| exp17 | alive | generic | 12 | 0.129 | -0.024 | 0.109 | 0.045 | 0.118 | 0.015 |
| exp21 | alive | generic | 9 | 0.156 | 0.121 | 0.141 | 0.047 | 0.14 | 0.037 |
| exp17 | alive | physical | 1 | 0.255 | 0.349 | 0.165 | 0.104 | 0.27 | 0.055 |
| exp21 | alive | physical | 1 | 0.239 | 0.366 | 0.142 | 0.094 | 0.256 | 0.052 |
| exp17 | centre | challenger | 22 | 0.383 | 0.453 | 0.464 | 0.401 | 0.397 | 0.311 |
| exp21 | centre | challenger | 25 | 0.365 | 0.5 | 0.411 | 0.306 | 0.399 | 0.317 |
| exp17 | centre | generic | 25 | 0.341 | 0.402 | 0.412 | 0.331 | 0.359 | 0.292 |
| exp21 | centre | generic | 28 | 0.309 | 0.444 | 0.359 | 0.27 | 0.334 | 0.257 |
| exp17 | centre | physical | 13 | 0.362 | 0.424 | 0.445 | 0.387 | 0.373 | 0.287 |
| exp21 | centre | physical | 11 | 0.344 | 0.476 | 0.39 | 0.291 | 0.377 | 0.296 |
| exp17 | health | challenger | 2 | 0.659 | 0.664 | 0.561 | 0.443 | 0.681 | 0.559 |
| exp21 | health | challenger | 2 | 0.647 | 0.693 | 0.526 | 0.435 | 0.678 | 0.545 |
| exp17 | health | generic | 12 | 0.439 | 0.273 | 0.528 | 0.293 | 0.369 | 0.201 |
| exp21 | health | generic | 10 | 0.413 | 0.302 | 0.477 | 0.321 | 0.357 | 0.168 |
| exp17 | health | physical | 2 | 0.659 | 0.664 | 0.561 | 0.443 | 0.681 | 0.559 |
| exp21 | health | physical | 2 | 0.647 | 0.693 | 0.526 | 0.435 | 0.678 | 0.545 |
| exp17 | spread | challenger | 26 | 0.121 | 0.11 | 0.131 | 0.094 | 0.133 | 0.129 |
| exp21 | spread | challenger | 30 | 0.117 | 0.111 | 0.122 | 0.083 | 0.124 | 0.131 |
| exp17 | spread | generic | 29 | 0.074 | 0.054 | 0.101 | 0.067 | 0.077 | 0.068 |
| exp21 | spread | generic | 25 | 0.066 | 0.076 | 0.088 | 0.062 | 0.065 | 0.057 |
| exp17 | spread | physical | 6 | 0.102 | 0.101 | 0.105 | 0.084 | 0.114 | 0.104 |
| exp21 | spread | physical | 7 | 0.103 | 0.1 | 0.109 | 0.071 | 0.108 | 0.117 |

## Rollouts: centre error

```
h                       1.0    2.0    4.0    8.0    1.0    2.0    4.0    8.0
data                  exp21  exp21  exp21  exp21  exp17  exp17  exp17  exp17
block      army                                                             
physical   marines    0.344  0.431  0.453  0.455  0.325  0.390  0.396  0.393
           marauders  0.324  0.403  0.431  0.423  0.357  0.452  0.477  0.469
           stalkers   0.335  0.415  0.441  0.436  0.384  0.479  0.504  0.490
           mixed      0.358  0.455  0.492  0.491  0.360  0.445  0.465  0.458
           triple     0.375  0.480  0.519  0.522  0.384  0.474  0.491  0.483
challenger marines    0.338  0.414  0.429  0.472  0.318  0.380  0.386  0.417
           marauders  0.319  0.393  0.417  0.432  0.350  0.441  0.467  0.475
           stalkers   0.333  0.409  0.437  0.446  0.378  0.473  0.499  0.496
           mixed      0.357  0.448  0.479  0.502  0.354  0.437  0.458  0.463
           triple     0.376  0.473  0.512  0.533  0.377  0.464  0.482  0.479
```

## Rollouts: health error

```
h                       1.0    2.0    4.0    8.0    1.0    2.0    4.0    8.0
data                  exp21  exp21  exp21  exp21  exp17  exp17  exp17  exp17
block      army                                                             
physical   marines    0.017  0.030  0.049  0.065  0.019  0.033  0.056  0.076
           marauders  0.013  0.021  0.033  0.047  0.014  0.022  0.035  0.051
           stalkers   0.010  0.015  0.023  0.034  0.011  0.016  0.024  0.037
           mixed      0.013  0.021  0.034  0.049  0.014  0.024  0.038  0.055
           triple     0.011  0.018  0.029  0.042  0.012  0.020  0.031  0.046
challenger marines    0.017  0.030  0.048  0.064  0.019  0.033  0.055  0.074
           marauders  0.013  0.021  0.032  0.045  0.014  0.022  0.034  0.048
           stalkers   0.010  0.015  0.023  0.034  0.011  0.016  0.024  0.035
           mixed      0.013  0.021  0.034  0.049  0.014  0.024  0.038  0.054
           triple     0.011  0.018  0.028  0.041  0.012  0.020  0.031  0.045
```

## Rollouts: margin R²

```
h                       1.0    2.0    4.0    8.0    1.0    2.0    4.0    8.0
data                  exp21  exp21  exp21  exp21  exp17  exp17  exp17  exp17
block      army                                                             
physical   marines    0.516  0.513  0.465  0.395  0.536  0.528  0.498  0.440
           marauders  0.372  0.420  0.434  0.429  0.407  0.453  0.456  0.428
           stalkers   0.341  0.459  0.534  0.570  0.358  0.471  0.543  0.558
           mixed      0.478  0.511  0.509  0.494  0.497  0.528  0.528  0.500
           triple     0.417  0.483  0.513  0.519  0.428  0.506  0.538  0.529
challenger marines    0.514  0.516  0.483  0.427  0.532  0.529  0.509  0.463
           marauders  0.372  0.425  0.453  0.474  0.408  0.459  0.481  0.499
           stalkers   0.339  0.456  0.534  0.577  0.359  0.474  0.554  0.587
           mixed      0.476  0.509  0.510  0.505  0.494  0.525  0.532  0.523
           triple     0.415  0.480  0.511  0.523  0.427  0.505  0.540  0.542
```

## Mean over the five armies at 8 s

```
                  centre error  health error  margin R²
block      data                                        
physical   exp21        0.4654        0.0476     0.4814
           exp17        0.4584        0.0529     0.4911
challenger exp21        0.4770        0.0465     0.5012
           exp17        0.4662        0.0513     0.5227
```

## exp21 physical equations

**health**

```
health' = +0.729·damage [exp +1]
      +0.086·damage_alive
```

**alive**

```
alive' = +0.530·law
```

**centre**

```
centre' = -0.339·walk_own_adv [exp -1]
      +0.182·walk_own_adv*K
      +0.261·walk_own_wd [exp +1]
      -0.352·walk_opp_adv [exp -1]
      +0.268·walk_opp_adv*K
      +0.247·walk_opp_wd [exp +1]
      -0.165·wd_in_own
      -0.192·wd_in_opp
      +0.146·contact
      +0.772·D_opp*l
      -0.063·1
```

**spread**

```
spread' = +0.053·contact*v
      -0.099·contact*s
      -0.065·adv*contact*v
      +0.057·wd_opp*contact*v
      -0.799·D_own*l
      +0.426·D_opp*l
      -0.049·1
```

Non-finite rollouts (largest share): 0.0000

## Reading (30 Nov)

- One step, exp21 is a little worse: centre physical 0.344 vs 0.362, health 0.647 vs 0.659, alive 0.239 vs 0.255,
  spread equal (0.103 vs 0.102).
- Rollouts at 8 s, mean over armies (physical): centre error 0.465 vs 0.458, margin R² 0.481 vs 0.491, health error
  0.048 vs 0.053. The lower health error is the val battles, not the model: persistence (nothing changes) has 8 s
  health error 0.200 on exp21 val and 0.240 on exp17 val (stand battles have more time without contact). Relative to
  persistence the model's health error is 0.238 (exp21) vs 0.220 (exp17).
- By army the picture splits: exp21 is clearly better for marauders and stalkers (centre error 0.42 / 0.44 vs
  0.47 / 0.49), worse for marines, mixed and three types (0.46 / 0.49 / 0.52 vs 0.39 / 0.46 / 0.48).
- Physics: the hold column (now stand) has no term, as stand predicts (a standing side never walks); in exp17 hold had
  -0.08 where -1 was predicted. Withdraw terms 0.26 / 0.25 (exp17 0.29 / 0.29), damage 0.73 (0.71).
- Overall: no gain in prediction; exp17 is slightly ahead on every scale-free measure. exp21's gains are in the design
  (intents that do what their names say, the radius as a real input) and in what it allows a planner to choose.
- Decision on the role of exp21 (final model or comparison): Knut's, per the protocol. The exp21 test splits are
  untouched.
