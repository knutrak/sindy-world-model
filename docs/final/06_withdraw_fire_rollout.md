# One fit: rollouts on val

From every 8th step where both sides are alive, health, alive, centre and spread of every (side, type) are stepped
forward together (Euler, 0.125 s) for 8 s, with both sides' real intents from the data. Units in reach: A times the
share read off the centre and spread (front c - s/2, back c + s/2, `centre_spread.interp_share`). Target choice:
each attacker splits its fire over the enemy types by their units in reach (by units alive if none is in reach), no
fitted numbers. A withdrawing side does not fire (in the game a withdrawing unit walks away instead of shooting while
an enemy is within the withdraw radius; measured, it deals about 1 % of the fire): the attackers' fire is multiplied
by 1 - their withdraw share. Team contact K = min(1, units in reach). No start offset on the reach.

Variants: the one fit with the physical, challenger and generic libraries; per-army fits of the physical library
(same code, train rows of the army only); the one fit's physical library with the measured centre and spread
(oracle); the one fit's physical library without the withdraw factor on the fire (as before 29 Nov); persistence. Scores per army: side health error (share of the side's full health at the battle start),
margin R² (change of Blue's minus Red's health share), and contact arrival (starts with neither side in contact:
predicted minus true time of the first contact).

## health error

```
h                                                            1.0    2.0    4.0    8.0
army      model                                                                      
marauders one fit, challenger                              0.014  0.022  0.034  0.048
          one fit, generic                                 0.014  0.022  0.035  0.051
          one fit, physical                                0.014  0.022  0.035  0.051
          one fit, physical, measured c and s (oracle)     0.013  0.019  0.026  0.036
          one fit, physical, withdrawing side fires (old)  0.015  0.024  0.038  0.054
          per-army fit, physical                           0.012  0.021  0.039  0.065
          persistence                                      0.029  0.058  0.114  0.221
marines   one fit, challenger                              0.019  0.033  0.055  0.074
          one fit, generic                                 0.028  0.050  0.087  0.135
          one fit, physical                                0.019  0.033  0.056  0.076
          one fit, physical, measured c and s (oracle)     0.017  0.025  0.038  0.058
          one fit, physical, withdrawing side fires (old)  0.022  0.037  0.061  0.081
          per-army fit, physical                           0.020  0.034  0.054  0.075
          persistence                                      0.050  0.099  0.196  0.354
mixed     one fit, challenger                              0.014  0.024  0.038  0.054
          one fit, generic                                 0.016  0.028  0.046  0.070
          one fit, physical                                0.014  0.024  0.038  0.055
          one fit, physical, measured c and s (oracle)     0.013  0.019  0.027  0.040
          one fit, physical, withdrawing side fires (old)  0.015  0.026  0.042  0.058
          per-army fit, physical                           0.013  0.023  0.044  0.070
          persistence                                      0.032  0.065  0.128  0.247
stalkers  one fit, challenger                              0.011  0.016  0.024  0.035
          one fit, generic                                 0.012  0.020  0.034  0.056
          one fit, physical                                0.011  0.016  0.024  0.037
          one fit, physical, measured c and s (oracle)     0.011  0.014  0.019  0.027
          one fit, physical, withdrawing side fires (old)  0.012  0.017  0.025  0.037
          per-army fit, physical                           0.010  0.016  0.028  0.048
          persistence                                      0.021  0.042  0.082  0.162
triple    one fit, challenger                              0.012  0.020  0.031  0.045
          one fit, generic                                 0.018  0.032  0.057  0.088
          one fit, physical                                0.012  0.020  0.031  0.046
          one fit, physical, measured c and s (oracle)     0.011  0.016  0.023  0.033
          one fit, physical, withdrawing side fires (old)  0.013  0.021  0.033  0.047
          per-army fit, physical                           0.012  0.021  0.039  0.068
          persistence                                      0.028  0.056  0.111  0.217
```

## margin R²

```
h                                                            1.0    2.0    4.0    8.0
army      model                                                                      
marauders one fit, challenger                              0.408  0.459  0.481  0.499
          one fit, generic                                 0.150  0.190  0.244  0.317
          one fit, physical                                0.407  0.453  0.456  0.428
          one fit, physical, measured c and s (oracle)     0.492  0.602  0.664  0.626
          one fit, physical, withdrawing side fires (old)  0.274  0.339  0.386  0.398
          per-army fit, physical                           0.367  0.411  0.444  0.473
          persistence                                     -0.000 -0.000 -0.001 -0.001
marines   one fit, challenger                              0.532  0.529  0.509  0.463
          one fit, generic                                 0.247  0.312  0.372  0.424
          one fit, physical                                0.536  0.528  0.498  0.440
          one fit, physical, measured c and s (oracle)     0.652  0.719  0.710  0.577
          one fit, physical, withdrawing side fires (old)  0.351  0.361  0.343  0.263
          per-army fit, physical                           0.538  0.557  0.561  0.526
          persistence                                     -0.000 -0.000 -0.000 -0.001
mixed     one fit, challenger                              0.494  0.525  0.532  0.523
          one fit, generic                                 0.169  0.199  0.231  0.281
          one fit, physical                                0.497  0.528  0.528  0.500
          one fit, physical, measured c and s (oracle)     0.587  0.676  0.713  0.680
          one fit, physical, withdrawing side fires (old)  0.349  0.396  0.418  0.425
          per-army fit, physical                           0.471  0.477  0.439  0.350
          persistence                                     -0.000 -0.000 -0.000 -0.000
stalkers  one fit, challenger                              0.359  0.474  0.554  0.587
          one fit, generic                                 0.118  0.140  0.172  0.294
          one fit, physical                                0.358  0.471  0.543  0.558
          one fit, physical, measured c and s (oracle)     0.415  0.590  0.721  0.740
          one fit, physical, withdrawing side fires (old)  0.242  0.353  0.464  0.525
          per-army fit, physical                           0.336  0.427  0.483  0.504
          persistence                                     -0.000 -0.000 -0.000 -0.000
triple    one fit, challenger                              0.427  0.505  0.540  0.542
          one fit, generic                                 0.095  0.104  0.122  0.183
          one fit, physical                                0.428  0.506  0.538  0.529
          one fit, physical, measured c and s (oracle)     0.511  0.643  0.723  0.716
          one fit, physical, withdrawing side fires (old)  0.305  0.385  0.444  0.474
          per-army fit, physical                           0.402  0.458  0.436  0.330
          persistence                                     -0.000 -0.000 -0.000 -0.000
```

## Contact arrival (starts with neither side in contact that reach contact within 8 s)

```
     army                                           model  far starts  true time to contact (median s)  predicted - true (median s)  never in 8 s
  marines                               one fit, physical        3840                             1.12                         0.38          0.03
  marines one fit, physical, withdrawing side fires (old)        3840                             1.12                         0.38          0.03
  marines                             one fit, challenger        3840                             1.12                         0.25          0.04
  marines                                one fit, generic        3840                             1.12                         0.88          0.11
  marines                          per-army fit, physical        3840                             1.12                         0.12          0.05
marauders                               one fit, physical        8022                             1.75                         0.38          0.05
marauders one fit, physical, withdrawing side fires (old)        8022                             1.75                         0.38          0.05
marauders                             one fit, challenger        8022                             1.75                         0.38          0.06
marauders                                one fit, generic        8022                             1.75                         0.62          0.10
marauders                          per-army fit, physical        8022                             1.75                         0.25          0.04
 stalkers                               one fit, physical        9164                             1.62                         0.38          0.05
 stalkers one fit, physical, withdrawing side fires (old)        9164                             1.62                         0.38          0.05
 stalkers                             one fit, challenger        9164                             1.62                         0.38          0.06
 stalkers                                one fit, generic        9164                             1.62                         0.88          0.13
 stalkers                          per-army fit, physical        9164                             1.62                         0.38          0.05
    mixed                               one fit, physical        5886                             1.50                         0.38          0.05
    mixed one fit, physical, withdrawing side fires (old)        5886                             1.50                         0.38          0.05
    mixed                             one fit, challenger        5886                             1.50                         0.38          0.07
    mixed                                one fit, generic        5886                             1.50                         0.88          0.14
    mixed                          per-army fit, physical        5886                             1.50                         0.25          0.04
   triple                               one fit, physical        6407                             1.25                         0.38          0.03
   triple one fit, physical, withdrawing side fires (old)        6407                             1.25                         0.38          0.03
   triple                             one fit, challenger        6407                             1.25                         0.38          0.05
   triple                                one fit, generic        6407                             1.25                         1.38          0.15
   triple                          per-army fit, physical        6407                             1.25                         0.50          0.03
```

Rollouts with a non-finite state (largest share over armies): {'one fit, challenger': 0.0, 'one fit, generic': 0.0, 'one fit, physical': 0.0, 'one fit, physical, measured c and s (oracle)': 0.0, 'one fit, physical, withdrawing side fires (old)': 0.0, 'per-army fit, physical': 0.0, 'persistence': 0.0}

