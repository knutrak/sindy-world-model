# One fit: rollouts on val

From every 8th step where both sides are alive, health, alive, centre and spread of every (side, type) are stepped
forward together (Euler, 0.125 s) for 8 s, with both sides' real intents from the data. Units in reach: A times the
share read off the centre and spread (front c - s/2, back c + s/2, `centre_spread.interp_share`). Target choice:
each attacker splits its fire over the enemy types by their units in reach (by units alive if none is in reach), no
fitted numbers. Team contact K = min(1, units in reach). No start offset on the reach.

Variants: the one fit with the physical, challenger and generic libraries; per-army fits of the physical library
(same code, train rows of the army only); the one fit's physical library with the measured centre and spread
(oracle); persistence. Scores per army: side health error (share of the side's full health at the battle start),
margin R² (change of Blue's minus Red's health share), and contact arrival (starts with neither side in contact:
predicted minus true time of the first contact).

## health error

```
h                                                         1.0    2.0    4.0    8.0
army      model                                                                   
marauders one fit, challenger                           0.015  0.024  0.037  0.051
          one fit, generic                              0.014  0.022  0.035  0.051
          one fit, physical                             0.015  0.024  0.038  0.054
          one fit, physical, measured c and s (oracle)  0.013  0.020  0.028  0.042
          per-army fit, physical                        0.013  0.023  0.039  0.061
          persistence                                   0.029  0.058  0.114  0.221
marines   one fit, challenger                           0.022  0.037  0.061  0.080
          one fit, generic                              0.028  0.050  0.087  0.135
          one fit, physical                             0.022  0.037  0.061  0.081
          one fit, physical, measured c and s (oracle)  0.019  0.029  0.047  0.075
          per-army fit, physical                        0.023  0.038  0.061  0.083
          persistence                                   0.050  0.099  0.196  0.354
mixed     one fit, challenger                           0.015  0.026  0.041  0.058
          one fit, generic                              0.016  0.028  0.046  0.070
          one fit, physical                             0.015  0.026  0.042  0.058
          one fit, physical, measured c and s (oracle)  0.014  0.021  0.031  0.049
          per-army fit, physical                        0.014  0.026  0.047  0.070
          persistence                                   0.032  0.065  0.128  0.247
stalkers  one fit, challenger                           0.012  0.017  0.025  0.035
          one fit, generic                              0.012  0.020  0.034  0.056
          one fit, physical                             0.012  0.017  0.025  0.037
          one fit, physical, measured c and s (oracle)  0.011  0.015  0.020  0.029
          per-army fit, physical                        0.011  0.017  0.028  0.045
          persistence                                   0.021  0.042  0.082  0.162
triple    one fit, challenger                           0.013  0.021  0.033  0.047
          one fit, generic                              0.018  0.032  0.057  0.088
          one fit, physical                             0.013  0.021  0.033  0.047
          one fit, physical, measured c and s (oracle)  0.012  0.017  0.025  0.037
          per-army fit, physical                        0.013  0.022  0.040  0.064
          persistence                                   0.028  0.056  0.111  0.217
```

## margin R²

```
h                                                         1.0    2.0    4.0    8.0
army      model                                                                   
marauders one fit, challenger                           0.272  0.338  0.398  0.450
          one fit, generic                              0.150  0.190  0.244  0.317
          one fit, physical                             0.274  0.339  0.386  0.398
          one fit, physical, measured c and s (oracle)  0.358  0.461  0.513  0.447
          per-army fit, physical                        0.240  0.315  0.398  0.462
          persistence                                  -0.000 -0.000 -0.001 -0.001
marines   one fit, challenger                           0.344  0.353  0.337  0.252
          one fit, generic                              0.247  0.312  0.372  0.424
          one fit, physical                             0.351  0.361  0.343  0.263
          one fit, physical, measured c and s (oracle)  0.445  0.503  0.462  0.223
          per-army fit, physical                        0.353  0.395  0.422  0.387
          persistence                                  -0.000 -0.000 -0.000 -0.001
mixed     one fit, challenger                           0.344  0.387  0.412  0.436
          one fit, generic                              0.169  0.199  0.231  0.281
          one fit, physical                             0.349  0.396  0.418  0.425
          one fit, physical, measured c and s (oracle)  0.429  0.510  0.532  0.456
          per-army fit, physical                        0.311  0.334  0.308  0.258
          persistence                                  -0.000 -0.000 -0.000 -0.000
stalkers  one fit, challenger                           0.241  0.352  0.468  0.544
          one fit, generic                              0.118  0.140  0.172  0.294
          one fit, physical                             0.242  0.353  0.464  0.525
          one fit, physical, measured c and s (oracle)  0.305  0.466  0.598  0.618
          per-army fit, physical                        0.214  0.318  0.436  0.516
          persistence                                  -0.000 -0.000 -0.000 -0.000
triple    one fit, challenger                           0.302  0.379  0.437  0.473
          one fit, generic                              0.095  0.104  0.122  0.183
          one fit, physical                             0.305  0.385  0.444  0.474
          one fit, physical, measured c and s (oracle)  0.375  0.487  0.559  0.527
          per-army fit, physical                        0.285  0.360  0.392  0.354
          persistence                                  -0.000 -0.000 -0.000 -0.000
```

## Contact arrival (starts with neither side in contact that reach contact within 8 s)

```
     army                  model  far starts  true time to contact (median s)  predicted - true (median s)  never in 8 s
  marines      one fit, physical        3840                             1.12                         0.38          0.03
  marines    one fit, challenger        3840                             1.12                         0.25          0.04
  marines       one fit, generic        3840                             1.12                         0.88          0.11
  marines per-army fit, physical        3840                             1.12                         0.12          0.05
marauders      one fit, physical        8022                             1.75                         0.38          0.05
marauders    one fit, challenger        8022                             1.75                         0.38          0.06
marauders       one fit, generic        8022                             1.75                         0.62          0.10
marauders per-army fit, physical        8022                             1.75                         0.25          0.04
 stalkers      one fit, physical        9164                             1.62                         0.38          0.05
 stalkers    one fit, challenger        9164                             1.62                         0.38          0.06
 stalkers       one fit, generic        9164                             1.62                         0.88          0.13
 stalkers per-army fit, physical        9164                             1.62                         0.38          0.05
    mixed      one fit, physical        5886                             1.50                         0.38          0.05
    mixed    one fit, challenger        5886                             1.50                         0.38          0.07
    mixed       one fit, generic        5886                             1.50                         0.88          0.14
    mixed per-army fit, physical        5886                             1.50                         0.25          0.04
   triple      one fit, physical        6407                             1.25                         0.38          0.03
   triple    one fit, challenger        6407                             1.25                         0.38          0.05
   triple       one fit, generic        6407                             1.25                         1.38          0.15
   triple per-army fit, physical        6407                             1.25                         0.50          0.03
```

Rollouts with a non-finite state (largest share over armies): {'one fit, challenger': 0.0, 'one fit, generic': 0.0, 'one fit, physical': 0.0, 'one fit, physical, measured c and s (oracle)': 0.0, 'per-army fit, physical': 0.0, 'persistence': 0.0}

