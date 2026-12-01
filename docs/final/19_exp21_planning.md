# The exp21 one fit as a planner (stand, random withdraw margin; new battles)

Battles as exp21 (`scripts/collect_stand_final.py`: maps, samplers, full shields, 90 s limit), new seeds 68 000 000 +
20 000 x army + i (never used before; not exp21's test seeds). Red plays its own random schedule with stand for hold
and its own random withdraw margin (`MirrorRed(RandomStandSchedule)`, as in the data). Every Blue policy meets the
same battles (same units, spawn, start health, Red schedule and Red radius).

Blue policies (Blue's withdraw radius is its largest reach + a margin; 2 is the middle of the data's U[1, 3]):
    plan-<red>:h4     the exp21 one fit (physical) as the world model, re-plan every 1 s, candidate for 2 s then
                      advance/nearest to 4 s, five candidates: advance and stand x nearest/focus, withdraw/nearest
                      at margin 2; <red> is the assumption about Red's intent (keep / average,
                      `envs.planner.OneFitPlannerPolicy`), Red's radius known
    plan-<red>-r:h4   the same with the withdraw margin as a choice: withdraw/nearest at margin 1, 2 or 3
                      (seven candidates)
    fixed:<m>/<t>     one intent for the whole battle (the five candidates, withdraw at margin 2)
    random            the data's random schedule (stand for hold, random margin)
    oracle:h4         the same scheme with the real simulator as the model (copies of the game and of Red's policy),
                      five candidates
Score: final health margin (Blue minus Red, share of the side's full health at the start), and wins.
Rows: data/processed/exp21_stand/planning/<army>.csv.

## All policies

```
                                  battles  margin   won  wall_s
army      policy                                               
marauders fixed:advance/focus         100   0.235  0.78   0.727
          fixed:advance/nearest       100   0.273  0.82   0.719
          fixed:stand/focus           100  -0.403  0.01   1.032
          fixed:stand/nearest         100  -0.420  0.00   1.031
          fixed:withdraw/nearest      100  -0.836  0.00   1.665
          oracle:h4                   100   0.367  0.94   8.039
          plan-average-r:h4           100   0.267  0.83   1.434
          plan-average:h4             100   0.271  0.83   1.454
          plan-keep-r:h4              100   0.255  0.79   1.405
          plan-keep:h4                100   0.266  0.81   1.407
          random                      100  -0.012  0.52   0.967
marines   fixed:advance/focus         100   0.287  0.82   0.359
          fixed:advance/nearest       100   0.332  0.84   0.360
          fixed:stand/focus           100  -0.416  0.04   0.592
          fixed:stand/nearest         100  -0.432  0.04   0.579
          fixed:withdraw/nearest      100  -0.778  0.00   1.093
          oracle:h4                   100   0.440  0.94   4.218
          plan-average-r:h4           100   0.336  0.83   0.836
          plan-average:h4             100   0.335  0.83   0.814
          plan-keep-r:h4              100   0.336  0.85   0.818
          plan-keep:h4                100   0.332  0.84   0.799
          random                      100   0.032  0.51   0.528
mixed     fixed:advance/focus         100   0.293  0.83   0.524
          fixed:advance/nearest       100   0.305  0.85   0.532
          fixed:stand/focus           100  -0.486  0.01   0.805
          fixed:stand/nearest         100  -0.469  0.00   0.824
          fixed:withdraw/nearest      100  -0.810  0.00   1.439
          oracle:h4                   100   0.448  0.97   7.515
          plan-average-r:h4           100   0.272  0.78   1.666
          plan-average:h4             100   0.301  0.83   1.616
          plan-keep-r:h4              100   0.279  0.82   1.647
          plan-keep:h4                100   0.302  0.85   1.615
          random                      100  -0.037  0.44   0.802
stalkers  fixed:advance/focus         100   0.235  0.79   0.803
          fixed:advance/nearest       100   0.250  0.81   0.807
          fixed:stand/focus           100  -0.428  0.04   1.054
          fixed:stand/nearest         100  -0.452  0.03   1.071
          fixed:withdraw/nearest      100  -0.812  0.00   1.510
          oracle:h4                   100   0.396  0.93  10.966
          plan-average-r:h4           100   0.234  0.79   1.832
          plan-average:h4             100   0.235  0.79   1.831
          plan-keep-r:h4              100   0.224  0.77   1.782
          plan-keep:h4                100   0.214  0.75   1.810
          random                      100   0.003  0.53   1.048
triple    fixed:advance/focus         100   0.244  0.88   0.619
          fixed:advance/nearest       100   0.257  0.85   0.620
          fixed:stand/focus           100  -0.483  0.01   0.869
          fixed:stand/nearest         100  -0.479  0.00   0.883
          fixed:withdraw/nearest      100  -0.787  0.00   1.482
          oracle:h4                   100   0.404  0.98   9.418
          plan-average-r:h4           100   0.218  0.77   2.708
          plan-average:h4             100   0.216  0.77   2.714
          plan-keep-r:h4              100   0.221  0.78   2.618
          plan-keep:h4                100   0.234  0.79   2.638
          random                      100  -0.058  0.43   0.861
```

## Paired margin differences (same battles, 95 % bootstrap over seeds; the best fixed intent is picked on the same battles)

```
     army           planner                            against  battles       margin difference
marauders plan-average-r:h4                    plan-average:h4      100 -0.003 [-0.014, +0.006]
marauders plan-average-r:h4 best fixed (fixed:advance/nearest)      100 -0.006 [-0.019, +0.006]
marauders plan-average-r:h4                             random      100 +0.279 [+0.229, +0.332]
marauders plan-average-r:h4                          oracle:h4      100 -0.100 [-0.124, -0.076]
marauders   plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.003 [-0.014, +0.007]
marauders   plan-average:h4                             random      100 +0.282 [+0.232, +0.335]
marauders   plan-average:h4                          oracle:h4      100 -0.096 [-0.120, -0.073]
marauders    plan-keep-r:h4                       plan-keep:h4      100 -0.010 [-0.019, -0.003]
marauders    plan-keep-r:h4 best fixed (fixed:advance/nearest)      100 -0.018 [-0.040, -0.001]
marauders    plan-keep-r:h4                             random      100 +0.267 [+0.215, +0.319]
marauders    plan-keep-r:h4                          oracle:h4      100 -0.112 [-0.142, -0.084]
marauders      plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.008 [-0.026, +0.008]
marauders      plan-keep:h4                             random      100 +0.277 [+0.226, +0.331]
marauders      plan-keep:h4                          oracle:h4      100 -0.101 [-0.130, -0.076]
  marines plan-average-r:h4                    plan-average:h4      100 +0.001 [-0.007, +0.010]
  marines plan-average-r:h4 best fixed (fixed:advance/nearest)      100 +0.004 [-0.014, +0.025]
  marines plan-average-r:h4                             random      100 +0.304 [+0.239, +0.373]
  marines plan-average-r:h4                          oracle:h4      100 -0.104 [-0.135, -0.076]
  marines   plan-average:h4 best fixed (fixed:advance/nearest)      100 +0.003 [-0.015, +0.021]
  marines   plan-average:h4                             random      100 +0.302 [+0.239, +0.366]
  marines   plan-average:h4                          oracle:h4      100 -0.105 [-0.136, -0.078]
  marines    plan-keep-r:h4                       plan-keep:h4      100 +0.004 [-0.014, +0.021]
  marines    plan-keep-r:h4 best fixed (fixed:advance/nearest)      100 +0.004 [-0.022, +0.030]
  marines    plan-keep-r:h4                             random      100 +0.304 [+0.242, +0.366]
  marines    plan-keep-r:h4                          oracle:h4      100 -0.104 [-0.136, -0.075]
  marines      plan-keep:h4 best fixed (fixed:advance/nearest)      100 +0.000 [-0.020, +0.021]
  marines      plan-keep:h4                             random      100 +0.300 [+0.242, +0.360]
  marines      plan-keep:h4                          oracle:h4      100 -0.108 [-0.137, -0.082]
    mixed plan-average-r:h4                    plan-average:h4      100 -0.028 [-0.056, -0.007]
    mixed plan-average-r:h4 best fixed (fixed:advance/nearest)      100 -0.032 [-0.070, +0.005]
    mixed plan-average-r:h4                             random      100 +0.310 [+0.247, +0.370]
    mixed plan-average-r:h4                          oracle:h4      100 -0.175 [-0.218, -0.137]
    mixed   plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.004 [-0.037, +0.028]
    mixed   plan-average:h4                             random      100 +0.338 [+0.277, +0.404]
    mixed   plan-average:h4                          oracle:h4      100 -0.147 [-0.183, -0.113]
    mixed    plan-keep-r:h4                       plan-keep:h4      100 -0.023 [-0.046, -0.002]
    mixed    plan-keep-r:h4 best fixed (fixed:advance/nearest)      100 -0.026 [-0.051, -0.002]
    mixed    plan-keep-r:h4                             random      100 +0.316 [+0.257, +0.378]
    mixed    plan-keep-r:h4                          oracle:h4      100 -0.169 [-0.214, -0.130]
    mixed      plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.003 [-0.026, +0.020]
    mixed      plan-keep:h4                             random      100 +0.339 [+0.282, +0.399]
    mixed      plan-keep:h4                          oracle:h4      100 -0.146 [-0.184, -0.112]
 stalkers plan-average-r:h4                    plan-average:h4      100 -0.001 [-0.011, +0.010]
 stalkers plan-average-r:h4 best fixed (fixed:advance/nearest)      100 -0.016 [-0.032, -0.003]
 stalkers plan-average-r:h4                             random      100 +0.231 [+0.185, +0.279]
 stalkers plan-average-r:h4                          oracle:h4      100 -0.162 [-0.196, -0.131]
 stalkers   plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.016 [-0.034, +0.001]
 stalkers   plan-average:h4                             random      100 +0.231 [+0.185, +0.280]
 stalkers   plan-average:h4                          oracle:h4      100 -0.161 [-0.193, -0.130]
 stalkers    plan-keep-r:h4                       plan-keep:h4      100 +0.010 [-0.003, +0.023]
 stalkers    plan-keep-r:h4 best fixed (fixed:advance/nearest)      100 -0.027 [-0.047, -0.007]
 stalkers    plan-keep-r:h4                             random      100 +0.220 [+0.175, +0.271]
 stalkers    plan-keep-r:h4                          oracle:h4      100 -0.172 [-0.207, -0.143]
 stalkers      plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.036 [-0.058, -0.016]
 stalkers      plan-keep:h4                             random      100 +0.210 [+0.165, +0.261]
 stalkers      plan-keep:h4                          oracle:h4      100 -0.182 [-0.218, -0.150]
   triple plan-average-r:h4                    plan-average:h4      100 +0.002 [-0.012, +0.017]
   triple plan-average-r:h4 best fixed (fixed:advance/nearest)      100 -0.039 [-0.073, -0.006]
   triple plan-average-r:h4                             random      100 +0.277 [+0.215, +0.337]
   triple plan-average-r:h4                          oracle:h4      100 -0.185 [-0.227, -0.145]
   triple   plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.041 [-0.073, -0.012]
   triple   plan-average:h4                             random      100 +0.275 [+0.213, +0.332]
   triple   plan-average:h4                          oracle:h4      100 -0.187 [-0.231, -0.148]
   triple    plan-keep-r:h4                       plan-keep:h4      100 -0.013 [-0.034, +0.009]
   triple    plan-keep-r:h4 best fixed (fixed:advance/nearest)      100 -0.036 [-0.065, -0.009]
   triple    plan-keep-r:h4                             random      100 +0.279 [+0.214, +0.340]
   triple    plan-keep-r:h4                          oracle:h4      100 -0.183 [-0.222, -0.147]
   triple      plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.023 [-0.046, -0.002]
   triple      plan-keep:h4                             random      100 +0.292 [+0.234, +0.351]
   triple      plan-keep:h4                          oracle:h4      100 -0.170 [-0.207, -0.136]
```

## Share of steps per intent, radius planners

```
     army            policy  advance/nearest  stand/nearest  withdraw@1/nearest  withdraw@2/nearest  withdraw@3/nearest
marauders plan-average-r:h4            0.891          0.049               0.023               0.013               0.025
marauders    plan-keep-r:h4            0.882          0.064               0.026               0.013               0.015
  marines plan-average-r:h4            0.845          0.072               0.044               0.014               0.026
  marines    plan-keep-r:h4            0.839          0.105               0.023               0.017               0.016
    mixed plan-average-r:h4            0.844          0.077               0.018               0.019               0.041
    mixed    plan-keep-r:h4            0.849          0.078               0.026               0.026               0.020
 stalkers plan-average-r:h4            0.891          0.045               0.012               0.012               0.041
 stalkers    plan-keep-r:h4            0.877          0.073               0.021               0.013               0.016
   triple plan-average-r:h4            0.826          0.074               0.011               0.021               0.067
   triple    plan-keep-r:h4            0.843          0.089               0.023               0.020               0.024
```

## Pooled over the five armies

```
          planner         against  battles       margin difference
plan-average-r:h4          random      500 +0.280 [+0.256, +0.307]
plan-average-r:h4       oracle:h4      500 -0.145 [-0.161, -0.129]
plan-average-r:h4 plan-average:h4      500 -0.006 [-0.013, +0.001]
  plan-average:h4          random      500 +0.286 [+0.260, +0.312]
  plan-average:h4       oracle:h4      500 -0.139 [-0.155, -0.125]
   plan-keep-r:h4          random      500 +0.277 [+0.252, +0.303]
   plan-keep-r:h4       oracle:h4      500 -0.148 [-0.164, -0.132]
   plan-keep-r:h4    plan-keep:h4      500 -0.007 [-0.014, +0.001]
     plan-keep:h4          random      500 +0.284 [+0.259, +0.309]
     plan-keep:h4       oracle:h4      500 -0.141 [-0.156, -0.127]
```

## Reading (30 Nov)

- The radius choice gives nothing: pooled over the five armies, plan-keep-r minus plan-keep -0.007 [-0.014, +0.001]
  and plan-average-r minus plan-average -0.006 [-0.013, +0.001]; slightly worse in mixed armies (-0.023 and -0.028,
  intervals below 0), no army clearly better. The radius planners do use all three margins, but withdraw is only
  5-8 % of their steps.
- The planner plays advance/nearest on 83-89 % of the steps and ends level with the best fixed intent (also
  advance/nearest): -0.04 to +0.004 by army, as with exp17 (-0.01 to -0.05).
- Stand is a weak intent: fixed stand loses almost every battle (margin -0.40 to -0.49, 0-4 % wins), where fixed hold
  in exp17 was about even (-0.02 to +0.14). A standing side only shoots with the units already in reach, while the
  rest of it waits. This also makes the random schedule weaker (margin about 0), so the planner's lead over random
  (+0.28 pooled) is larger than with exp17 (+0.09 to +0.17) without the planner being better.
- Gap to the oracle: -0.14 pooled (-0.10 to -0.19 by army), against -0.17 to -0.29 with exp17. The battles differ,
  so this is not a like-for-like comparison.
- Verdict: exp21 does not improve planning. Its new options (stand, the withdraw margin) are rarely worth choosing for
  this model, and stand on its own is a poor intent.
