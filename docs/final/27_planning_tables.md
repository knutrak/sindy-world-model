# The one fit as a planner (new battles, not the test seeds)

Battles as in the final dataset (`scripts/collect_final.py`: same maps, samplers, withdraw radii, full shields,
90 s limit), seeds 65 000 000 + 20 000 x army + 10 000 x Red kind (never used before). Red is played either by its
own random intent schedule (as in the data, `MirrorRed(IntentSchedule)`, its own stream) or by the game's script.
Every Blue policy meets the same battles (same seeds: same units, spawn, start health and Red schedule).

Blue policies:
    planhold-<red>:h<H>  as plan-<red>, with the spread held at its live value (amendment 4, 27_spread_check)
    plan-<red>:h<H>   the one fit (physical library) as the world model, re-plan every 1 s, candidate for 2 s then
                      advance/nearest to H s; <red> is the assumption about Red's intent (keep / average / worst,
                      `envs.planner.OneFitPlannerPolicy`); against the game's script, keep = advance/nearest
    fixed:<m>/<t>     one intent for the whole battle (the planner's five candidates)
    random            the data's random intent schedule
    oracle:h<H>       the same planning scheme with the real simulator as the model (copies of the game and of
                      Red's policy, so it also knows Red's future intents): what a perfect model would reach
    oracle-keep:h<H>  the fair oracle (added 9 Dec, report review): a copy of the game, but in the copy Red keeps
                      its current intent (read from Red's policy, as plan-keep does), so it does not know Red's
                      future intents. Splits the plan-keep vs oracle gap into model error and knowledge of Red.
                      Run against Red's random intents only (against the script it would equal oracle).
Score: final health margin (Blue minus Red, share of the side's full health at the start), and wins.
Rows: data/processed/exp17_final/planning/<army>_<red>.csv (one per seed and policy; reruns skip done rows).

## Red: its own random intents

```
                                  battles  margin   won  wall_s
army      policy                                               
marauders fixed:advance/focus         100   0.059  0.60   0.459
          fixed:advance/nearest       100   0.098  0.65   0.445
          fixed:hold/focus            100  -0.008  0.52   0.555
          fixed:hold/nearest          100   0.006  0.51   0.553
          fixed:withdraw/nearest      100  -0.797  0.00   1.009
          plan-keep:h4                100   0.118  0.68   0.984
          planhold-keep:h4            100   0.094  0.64   0.988
          random                      100  -0.008  0.47   0.581
marines   fixed:advance/focus         100   0.131  0.67   0.281
          fixed:advance/nearest       100   0.172  0.73   0.293
          fixed:hold/focus            100   0.120  0.67   0.343
          fixed:hold/nearest          100   0.154  0.68   0.359
          fixed:withdraw/nearest      100  -0.850  0.00   0.684
          plan-keep:h4                100   0.155  0.69   0.571
          planhold-keep:h4            100   0.172  0.72   0.561
          random                      100  -0.064  0.47   0.379
mixed     fixed:advance/focus         100   0.089  0.59   0.406
          fixed:advance/nearest       100   0.118  0.63   0.420
          fixed:hold/focus            100   0.072  0.60   0.473
          fixed:hold/nearest          100   0.091  0.57   0.477
          fixed:withdraw/nearest      100  -0.824  0.00   1.020
          plan-keep:h4                100   0.068  0.52   1.405
          planhold-keep:h4            100   0.088  0.58   1.375
          random                      100   0.007  0.54   0.511
stalkers  fixed:advance/focus         100   0.135  0.70   0.675
          fixed:advance/nearest       100   0.155  0.68   0.666
          fixed:hold/focus            100   0.026  0.58   0.804
          fixed:hold/nearest          100   0.041  0.57   0.785
          fixed:withdraw/nearest      100  -0.806  0.00   1.219
          plan-keep:h4                100   0.123  0.69   1.497
          planhold-keep:h4            100   0.115  0.67   1.479
          random                      100  -0.018  0.48   0.850
triple    fixed:advance/focus         100   0.103  0.69   0.540
          fixed:advance/nearest       100   0.107  0.62   0.546
          fixed:hold/focus            100   0.042  0.59   0.607
          fixed:hold/nearest          100   0.053  0.55   0.621
          fixed:withdraw/nearest      100  -0.826  0.00   1.224
          plan-keep:h4                100   0.102  0.64   2.125
          planhold-keep:h4            100   0.096  0.64   2.147
          random                      100  -0.018  0.46   0.673
```

Paired margin differences (planner minus reference, same battles, 95 % bootstrap over seeds). The best fixed intent is picked on the same battles, so it is an optimistic reference.

```
     army          planner                            against  battles       margin difference
marauders     plan-keep:h4 best fixed (fixed:advance/nearest)      100 +0.020 [-0.007, +0.049]
marauders     plan-keep:h4                             random      100 +0.126 [+0.081, +0.173]
marauders planhold-keep:h4 best fixed (fixed:advance/nearest)      100 -0.004 [-0.039, +0.029]
marauders planhold-keep:h4                             random      100 +0.102 [+0.051, +0.154]
  marines     plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.017 [-0.055, +0.023]
  marines     plan-keep:h4                             random      100 +0.219 [+0.151, +0.284]
  marines planhold-keep:h4 best fixed (fixed:advance/nearest)      100 -0.000 [-0.039, +0.041]
  marines planhold-keep:h4                             random      100 +0.235 [+0.170, +0.302]
    mixed     plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.050 [-0.090, -0.010]
    mixed     plan-keep:h4                             random      100 +0.061 [+0.002, +0.122]
    mixed planhold-keep:h4 best fixed (fixed:advance/nearest)      100 -0.030 [-0.070, +0.010]
    mixed planhold-keep:h4                             random      100 +0.081 [+0.023, +0.138]
 stalkers     plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.032 [-0.058, -0.004]
 stalkers     plan-keep:h4                             random      100 +0.141 [+0.096, +0.189]
 stalkers planhold-keep:h4 best fixed (fixed:advance/nearest)      100 -0.040 [-0.066, -0.013]
 stalkers planhold-keep:h4                             random      100 +0.133 [+0.088, +0.180]
   triple     plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.005 [-0.037, +0.029]
   triple     plan-keep:h4                             random      100 +0.120 [+0.065, +0.177]
   triple planhold-keep:h4 best fixed (fixed:advance/nearest)      100 -0.010 [-0.041, +0.020]
   triple planhold-keep:h4                             random      100 +0.114 [+0.062, +0.174]
```

## Red: the game script

```
                                  battles  margin   won  wall_s
army      policy                                               
marauders fixed:advance/focus         100  -0.014  0.54   0.313
          fixed:advance/nearest       100   0.037  0.53   0.320
          fixed:hold/focus            100   0.021  0.58   0.322
          fixed:hold/nearest          100   0.060  0.57   0.325
          fixed:withdraw/nearest      100  -0.267  0.00   3.178
          plan-keep:h4                100   0.062  0.57   0.680
          planhold-keep:h4            100   0.058  0.56   0.673
          random                      100   0.043  0.56   0.416
marines   fixed:advance/focus         100   0.091  0.68   0.211
          fixed:advance/nearest       100   0.089  0.62   0.222
          fixed:hold/focus            100   0.121  0.68   0.223
          fixed:hold/nearest          100   0.090  0.60   0.236
          fixed:withdraw/nearest      100  -0.274  0.00   3.515
          plan-keep:h4                100   0.100  0.61   0.421
          planhold-keep:h4            100   0.098  0.63   0.423
          random                      100   0.113  0.64   0.308
mixed     fixed:advance/focus         100   0.081  0.61   0.302
          fixed:advance/nearest       100   0.071  0.59   0.319
          fixed:hold/focus            100   0.082  0.65   0.305
          fixed:hold/nearest          100   0.074  0.60   0.330
          fixed:withdraw/nearest      100  -0.236  0.00   3.779
          plan-keep:h4                100   0.081  0.56   1.484
          planhold-keep:h4            100   0.080  0.59   1.284
          random                      100   0.083  0.64   0.428
stalkers  fixed:advance/focus         100   0.021  0.59   0.556
          fixed:advance/nearest       100   0.037  0.55   0.568
          fixed:hold/focus            100   0.011  0.55   0.560
          fixed:hold/nearest          100   0.045  0.59   0.565
          fixed:withdraw/nearest      100  -0.230  0.00   3.592
          plan-keep:h4                100   0.035  0.58   1.685
          planhold-keep:h4            100   0.043  0.59   1.533
          random                      100   0.117  0.72   0.791
triple    fixed:advance/focus         100   0.047  0.64   0.402
          fixed:advance/nearest       100   0.069  0.62   0.417
          fixed:hold/focus            100   0.050  0.63   0.403
          fixed:hold/nearest          100   0.075  0.63   0.426
          fixed:withdraw/nearest      100  -0.208  0.00   3.755
          plan-keep:h4                100   0.094  0.65   2.394
          planhold-keep:h4            100   0.087  0.63   2.171
          random                      100   0.066  0.57   0.537
```

Paired margin differences (planner minus reference, same battles, 95 % bootstrap over seeds). The best fixed intent is picked on the same battles, so it is an optimistic reference.

```
     army          planner                         against  battles       margin difference
marauders     plan-keep:h4 best fixed (fixed:hold/nearest)      100 +0.001 [-0.017, +0.024]
marauders     plan-keep:h4                          random      100 +0.019 [-0.025, +0.064]
marauders planhold-keep:h4 best fixed (fixed:hold/nearest)      100 -0.003 [-0.018, +0.014]
marauders planhold-keep:h4                          random      100 +0.014 [-0.030, +0.060]
  marines     plan-keep:h4   best fixed (fixed:hold/focus)      100 -0.021 [-0.058, +0.017]
  marines     plan-keep:h4                          random      100 -0.012 [-0.053, +0.027]
  marines planhold-keep:h4   best fixed (fixed:hold/focus)      100 -0.023 [-0.063, +0.017]
  marines planhold-keep:h4                          random      100 -0.015 [-0.059, +0.028]
    mixed     plan-keep:h4   best fixed (fixed:hold/focus)      100 -0.001 [-0.044, +0.042]
    mixed     plan-keep:h4                          random      100 -0.001 [-0.046, +0.044]
    mixed planhold-keep:h4   best fixed (fixed:hold/focus)      100 -0.002 [-0.043, +0.041]
    mixed planhold-keep:h4                          random      100 -0.002 [-0.045, +0.040]
 stalkers     plan-keep:h4 best fixed (fixed:hold/nearest)      100 -0.010 [-0.032, +0.012]
 stalkers     plan-keep:h4                          random      100 -0.081 [-0.132, -0.029]
 stalkers planhold-keep:h4 best fixed (fixed:hold/nearest)      100 -0.003 [-0.023, +0.018]
 stalkers planhold-keep:h4                          random      100 -0.074 [-0.123, -0.027]
   triple     plan-keep:h4 best fixed (fixed:hold/nearest)      100 +0.019 [-0.006, +0.044]
   triple     plan-keep:h4                          random      100 +0.028 [-0.014, +0.071]
   triple planhold-keep:h4 best fixed (fixed:hold/nearest)      100 +0.012 [-0.014, +0.038]
   triple planhold-keep:h4                          random      100 +0.021 [-0.015, +0.059]
```

