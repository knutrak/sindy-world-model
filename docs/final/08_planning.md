# The one fit as a planner (new battles, not the test seeds)

Battles as in the final dataset (`scripts/collect_final.py`: same maps, samplers, withdraw radii, full shields,
90 s limit), seeds 65 000 000 + 20 000 x army + 10 000 x Red kind (never used before). Red is played either by its
own random intent schedule (as in the data, `MirrorRed(IntentSchedule)`, its own stream) or by the game's script.
Every Blue policy meets the same battles (same seeds: same units, spawn, start health and Red schedule).

Blue policies:
    plan-<red>:h<H>   the one fit (physical library) as the world model, re-plan every 1 s, candidate for 2 s then
                      advance/nearest to H s; <red> is the assumption about Red's intent (keep / average / worst,
                      `envs.planner.OneFitPlannerPolicy`); against the game's script, keep = advance/nearest
    fixed:<m>/<t>     one intent for the whole battle (the planner's five candidates)
    random            the data's random intent schedule
    oracle:h<H>       the same planning scheme with the real simulator as the model (copies of the game and of
                      Red's policy, so it also knows Red's future intents): what a perfect model would reach
Score: final health margin (Blue minus Red, share of the side's full health at the start), and wins.
Rows: data/processed/exp17_final/planning/<army>_<red>.csv (one per seed and policy; reruns skip done rows).

## Red: its own random intents

```
                                  battles  margin   won  wall_s
army      policy                                               
marauders fixed:advance/focus         100   0.104  0.64   0.558
          fixed:advance/nearest       100   0.141  0.68   0.571
          fixed:hold/focus            100   0.017  0.55   0.692
          fixed:hold/nearest          100   0.073  0.60   0.689
          fixed:withdraw/nearest      100  -0.804  0.00   1.263
          oracle:h4                   100   0.303  0.93   9.465
          plan-average:h4             100   0.099  0.61   1.739
          plan-keep:h4                100   0.128  0.67   1.516
          plan-worst:h4               100   0.096  0.63   1.717
          random                      100  -0.001  0.50   0.738
marines   fixed:advance/focus         100   0.100  0.62   0.320
          fixed:advance/nearest       100   0.137  0.63   0.341
          fixed:hold/focus            100   0.099  0.66   0.375
          fixed:hold/nearest          100   0.144  0.66   0.396
          fixed:withdraw/nearest      100  -0.843  0.00   0.771
          oracle:h4                   100   0.301  0.89   4.243
          plan-average:h4             100   0.127  0.65   1.032
          plan-keep:h4                100   0.133  0.64   0.943
          plan-worst:h4               100   0.114  0.62   1.028
          random                      100  -0.033  0.45   0.412
mixed     fixed:advance/focus         100   0.146  0.69   0.442
          fixed:advance/nearest       100   0.176  0.71   0.456
          fixed:hold/focus            100   0.097  0.63   0.525
          fixed:hold/nearest          100   0.105  0.60   0.544
          fixed:withdraw/nearest      100  -0.819  0.00   1.150
          oracle:h4                   100   0.367  0.92   8.286
          plan-average:h4             100   0.142  0.66   1.905
          plan-keep:h4                100   0.148  0.64   1.769
          plan-worst:h4               100   0.142  0.65   1.868
          random                      100   0.028  0.48   0.579
stalkers  fixed:advance/focus         100   0.083  0.62   0.849
          fixed:advance/nearest       100   0.145  0.70   0.845
          fixed:hold/focus            100  -0.018  0.51   0.995
          fixed:hold/nearest          100   0.023  0.52   0.979
          fixed:withdraw/nearest      100  -0.787  0.00   1.530
          oracle:h4                   100   0.300  0.91  13.773
          plan-average:h4             100   0.009  0.51   2.421
          plan-keep:h4                100   0.122  0.67   2.146
          plan-worst:h4               100   0.018  0.53   2.381
          random                      100   0.022  0.52   1.079
triple    fixed:advance/focus         100   0.130  0.69   0.554
          fixed:advance/nearest       100   0.141  0.69   0.563
          fixed:hold/focus            100   0.078  0.63   0.651
          fixed:hold/nearest          100   0.057  0.57   0.667
          fixed:withdraw/nearest      100  -0.806  0.00   1.260
          oracle:h4                   100   0.312  0.88  11.043
          plan-average:h4             100   0.095  0.64   3.245
          plan-keep:h4                100   0.109  0.64   2.933
          plan-worst:h4               100   0.103  0.62   3.248
          random                      100   0.004  0.53   0.691
```

Paired margin differences (planner minus reference, same battles, 95 % bootstrap over seeds). The best fixed intent is picked on the same battles, so it is an optimistic reference.

```
     army         planner                            against  battles       margin difference
marauders plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.042 [-0.073, -0.011]
marauders plan-average:h4                             random      100 +0.100 [+0.049, +0.151]
marauders plan-average:h4                          oracle:h4      100 -0.205 [-0.242, -0.168]
marauders    plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.013 [-0.043, +0.016]
marauders    plan-keep:h4                             random      100 +0.129 [+0.075, +0.183]
marauders    plan-keep:h4                          oracle:h4      100 -0.175 [-0.216, -0.138]
marauders   plan-worst:h4 best fixed (fixed:advance/nearest)      100 -0.045 [-0.093, +0.000]
marauders   plan-worst:h4                             random      100 +0.097 [+0.041, +0.153]
marauders   plan-worst:h4                          oracle:h4      100 -0.207 [-0.251, -0.169]
  marines plan-average:h4    best fixed (fixed:hold/nearest)      100 -0.016 [-0.042, +0.007]
  marines plan-average:h4                             random      100 +0.160 [+0.104, +0.216]
  marines plan-average:h4                          oracle:h4      100 -0.174 [-0.210, -0.140]
  marines    plan-keep:h4    best fixed (fixed:hold/nearest)      100 -0.011 [-0.042, +0.020]
  marines    plan-keep:h4                             random      100 +0.166 [+0.110, +0.222]
  marines    plan-keep:h4                          oracle:h4      100 -0.168 [-0.204, -0.132]
  marines   plan-worst:h4    best fixed (fixed:hold/nearest)      100 -0.030 [-0.058, -0.002]
  marines   plan-worst:h4                             random      100 +0.147 [+0.091, +0.205]
  marines   plan-worst:h4                          oracle:h4      100 -0.187 [-0.224, -0.149]
    mixed plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.034 [-0.077, +0.004]
    mixed plan-average:h4                             random      100 +0.114 [+0.054, +0.174]
    mixed plan-average:h4                          oracle:h4      100 -0.225 [-0.272, -0.183]
    mixed    plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.028 [-0.057, +0.001]
    mixed    plan-keep:h4                             random      100 +0.119 [+0.064, +0.176]
    mixed    plan-keep:h4                          oracle:h4      100 -0.220 [-0.266, -0.177]
    mixed   plan-worst:h4 best fixed (fixed:advance/nearest)      100 -0.034 [-0.079, +0.006]
    mixed   plan-worst:h4                             random      100 +0.114 [+0.053, +0.172]
    mixed   plan-worst:h4                          oracle:h4      100 -0.225 [-0.274, -0.180]
 stalkers plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.136 [-0.185, -0.095]
 stalkers plan-average:h4                             random      100 -0.013 [-0.071, +0.048]
 stalkers plan-average:h4                          oracle:h4      100 -0.292 [-0.350, -0.236]
 stalkers    plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.023 [-0.051, +0.004]
 stalkers    plan-keep:h4                             random      100 +0.101 [+0.046, +0.154]
 stalkers    plan-keep:h4                          oracle:h4      100 -0.178 [-0.218, -0.141]
 stalkers   plan-worst:h4 best fixed (fixed:advance/nearest)      100 -0.127 [-0.175, -0.086]
 stalkers   plan-worst:h4                             random      100 -0.003 [-0.057, +0.053]
 stalkers   plan-worst:h4                          oracle:h4      100 -0.282 [-0.338, -0.230]
   triple plan-average:h4 best fixed (fixed:advance/nearest)      100 -0.046 [-0.076, -0.014]
   triple plan-average:h4                             random      100 +0.091 [+0.040, +0.145]
   triple plan-average:h4                          oracle:h4      100 -0.217 [-0.259, -0.177]
   triple    plan-keep:h4 best fixed (fixed:advance/nearest)      100 -0.032 [-0.067, -0.000]
   triple    plan-keep:h4                             random      100 +0.105 [+0.050, +0.161]
   triple    plan-keep:h4                          oracle:h4      100 -0.203 [-0.245, -0.164]
   triple   plan-worst:h4 best fixed (fixed:advance/nearest)      100 -0.037 [-0.066, -0.008]
   triple   plan-worst:h4                             random      100 +0.100 [+0.048, +0.155]
   triple   plan-worst:h4                          oracle:h4      100 -0.208 [-0.250, -0.169]
```

## Red: the game script

```
                                  battles  margin   won  wall_s
army      policy                                               
marauders fixed:advance/focus         100  -0.037  0.43   0.372
          fixed:advance/nearest       100   0.006  0.50   0.380
          fixed:hold/focus            100  -0.036  0.47   0.381
          fixed:hold/nearest          100  -0.001  0.48   0.385
          fixed:withdraw/nearest      100  -0.279  0.00   3.802
          oracle:h4                   100   0.243  0.92   6.312
          plan-average:h4             100   0.013  0.50   1.177
          plan-keep:h4                100   0.010  0.48   1.328
          plan-worst:h4               100   0.002  0.46   1.284
          random                      100   0.002  0.49   0.524
marines   fixed:advance/focus         100   0.049  0.59   0.211
          fixed:advance/nearest       100   0.039  0.57   0.225
          fixed:hold/focus            100   0.103  0.70   0.219
          fixed:hold/nearest          100   0.045  0.55   0.233
          fixed:withdraw/nearest      100  -0.325  0.00   3.527
          oracle:h4                   100   0.287  0.94   3.076
          plan-average:h4             100   0.055  0.58   0.648
          plan-keep:h4                100   0.052  0.57   0.645
          plan-worst:h4               100   0.049  0.56   0.656
          random                      100   0.029  0.55   0.304
mixed     fixed:advance/focus         100   0.098  0.64   0.336
          fixed:advance/nearest       100   0.062  0.59   0.366
          fixed:hold/focus            100   0.096  0.66   0.345
          fixed:hold/nearest          100   0.085  0.62   0.372
          fixed:withdraw/nearest      100  -0.215  0.00   4.279
          oracle:h4                   100   0.336  0.93   7.202
          plan-average:h4             100   0.081  0.61   1.695
          plan-keep:h4                100   0.081  0.58   1.847
          plan-worst:h4               100   0.104  0.65   1.585
          random                      100   0.085  0.63   0.476
stalkers  fixed:advance/focus         100  -0.029  0.45   0.617
          fixed:advance/nearest       100   0.030  0.55   0.627
          fixed:hold/focus            100  -0.016  0.49   0.613
          fixed:hold/nearest          100   0.041  0.59   0.626
          fixed:withdraw/nearest      100  -0.206  0.00   4.182
          oracle:h4                   100   0.296  0.91  11.732
          plan-average:h4             100   0.021  0.58   2.446
          plan-keep:h4                100   0.033  0.60   2.318
          plan-worst:h4               100   0.023  0.57   2.435
          random                      100   0.104  0.72   0.908
triple    fixed:advance/focus         100   0.035  0.58   0.463
          fixed:advance/nearest       100   0.051  0.56   0.492
          fixed:hold/focus            100   0.050  0.61   0.473
          fixed:hold/nearest          100   0.087  0.63   0.492
          fixed:withdraw/nearest      100  -0.236  0.00   4.287
          oracle:h4                   100   0.293  0.93   9.774
          plan-average:h4             100   0.072  0.60   2.727
          plan-keep:h4                100   0.084  0.63   2.461
          plan-worst:h4               100   0.080  0.61   2.497
          random                      100   0.078  0.62   0.660
```

Paired margin differences (planner minus reference, same battles, 95 % bootstrap over seeds). The best fixed intent is picked on the same battles, so it is an optimistic reference.

```
     army         planner                            against  battles       margin difference
marauders plan-average:h4 best fixed (fixed:advance/nearest)      100 +0.007 [-0.014, +0.030]
marauders plan-average:h4                             random      100 +0.011 [-0.033, +0.053]
marauders plan-average:h4                          oracle:h4      100 -0.230 [-0.265, -0.196]
marauders    plan-keep:h4 best fixed (fixed:advance/nearest)      100 +0.005 [-0.017, +0.026]
marauders    plan-keep:h4                             random      100 +0.008 [-0.036, +0.051]
marauders    plan-keep:h4                          oracle:h4      100 -0.233 [-0.266, -0.196]
marauders   plan-worst:h4 best fixed (fixed:advance/nearest)      100 -0.004 [-0.023, +0.016]
marauders   plan-worst:h4                             random      100 -0.000 [-0.042, +0.047]
marauders   plan-worst:h4                          oracle:h4      100 -0.241 [-0.276, -0.206]
  marines plan-average:h4      best fixed (fixed:hold/focus)      100 -0.048 [-0.085, -0.014]
  marines plan-average:h4                             random      100 +0.026 [-0.020, +0.073]
  marines plan-average:h4                          oracle:h4      100 -0.232 [-0.270, -0.196]
  marines    plan-keep:h4      best fixed (fixed:hold/focus)      100 -0.051 [-0.088, -0.018]
  marines    plan-keep:h4                             random      100 +0.023 [-0.023, +0.068]
  marines    plan-keep:h4                          oracle:h4      100 -0.235 [-0.273, -0.199]
  marines   plan-worst:h4      best fixed (fixed:hold/focus)      100 -0.054 [-0.089, -0.019]
  marines   plan-worst:h4                             random      100 +0.020 [-0.026, +0.070]
  marines   plan-worst:h4                          oracle:h4      100 -0.237 [-0.277, -0.202]
    mixed plan-average:h4   best fixed (fixed:advance/focus)      100 -0.017 [-0.062, +0.025]
    mixed plan-average:h4                             random      100 -0.004 [-0.052, +0.040]
    mixed plan-average:h4                          oracle:h4      100 -0.255 [-0.293, -0.217]
    mixed    plan-keep:h4   best fixed (fixed:advance/focus)      100 -0.017 [-0.060, +0.025]
    mixed    plan-keep:h4                             random      100 -0.004 [-0.051, +0.037]
    mixed    plan-keep:h4                          oracle:h4      100 -0.255 [-0.294, -0.213]
    mixed   plan-worst:h4   best fixed (fixed:advance/focus)      100 +0.006 [-0.038, +0.049]
    mixed   plan-worst:h4                             random      100 +0.018 [-0.028, +0.061]
    mixed   plan-worst:h4                          oracle:h4      100 -0.232 [-0.269, -0.196]
 stalkers plan-average:h4    best fixed (fixed:hold/nearest)      100 -0.020 [-0.043, -0.000]
 stalkers plan-average:h4                             random      100 -0.083 [-0.127, -0.037]
 stalkers plan-average:h4                          oracle:h4      100 -0.275 [-0.322, -0.233]
 stalkers    plan-keep:h4    best fixed (fixed:hold/nearest)      100 -0.009 [-0.024, +0.006]
 stalkers    plan-keep:h4                             random      100 -0.072 [-0.121, -0.025]
 stalkers    plan-keep:h4                          oracle:h4      100 -0.264 [-0.307, -0.221]
 stalkers   plan-worst:h4    best fixed (fixed:hold/nearest)      100 -0.019 [-0.043, +0.004]
 stalkers   plan-worst:h4                             random      100 -0.082 [-0.129, -0.034]
 stalkers   plan-worst:h4                          oracle:h4      100 -0.274 [-0.320, -0.230]
   triple plan-average:h4    best fixed (fixed:hold/nearest)      100 -0.015 [-0.039, +0.009]
   triple plan-average:h4                             random      100 -0.005 [-0.051, +0.037]
   triple plan-average:h4                          oracle:h4      100 -0.221 [-0.255, -0.186]
   triple    plan-keep:h4    best fixed (fixed:hold/nearest)      100 -0.003 [-0.024, +0.018]
   triple    plan-keep:h4                             random      100 +0.006 [-0.034, +0.050]
   triple    plan-keep:h4                          oracle:h4      100 -0.209 [-0.241, -0.179]
   triple   plan-worst:h4    best fixed (fixed:hold/nearest)      100 -0.007 [-0.034, +0.020]
   triple   plan-worst:h4                             random      100 +0.003 [-0.040, +0.047]
   triple   plan-worst:h4                          oracle:h4      100 -0.213 [-0.247, -0.179]
```

