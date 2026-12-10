# The second test sets, read once (10 Dec 2026)

Builds the typed states of `test2` (2,000 battles per army, Red with its own intents) and `test2_game_red` (1,000,
Red played by the game's script; Red's intent given as advance/nearest) and evaluates, as the first test: rollouts
from every 8th step for 8 s with the real intents; health error, lead R², contact arrival and centre error at 1, 2, 4,
8 s; 95 % bootstrap intervals by battle. Models, all with the frozen coefficients (fit_rates.json, physical):
the main model (the spread held at its measured start value, 16 fitted coefficients in use), the frozen model (the
spread stepped by its equation, 22) and persistence. Paired bootstrap of main minus frozen. One-step R² of the
rates on the test rows. Writes docs/final/28_test2.md and refuses to run again once it exists.

## test2

### lead R², mean over the five armies

```
h                                 1.0    2.0    4.0    8.0
model                                                     
main model (spread held)        0.445  0.503  0.519  0.496
frozen model (spread equation)  0.442  0.497  0.506  0.479
persistence                    -0.000 -0.000 -0.000 -0.000
```

### lead R² at 4 and 8 s by army

```
h                              4.0                      8.0                            4.0                            8.0         4.0         8.0
model     main model (spread held) main model (spread held) frozen model (spread equation) frozen model (spread equation) persistence persistence
army                                                                                                                                             
marines                      0.524                    0.481                          0.503                          0.454        -0.0        -0.0
marauders                    0.445                    0.389                          0.430                          0.391        -0.0        -0.0
stalkers                     0.564                    0.596                          0.551                          0.571        -0.0        -0.0
mixed                        0.526                    0.489                          0.517                          0.474        -0.0        -0.0
triple                       0.538                    0.525                          0.530                          0.507        -0.0        -0.0
```

### health error, mean over the five armies

```
h                                 1.0    2.0    4.0    8.0
model                                                     
main model (spread held)        0.014  0.023  0.036  0.052
frozen model (spread equation)  0.014  0.023  0.037  0.053
persistence                     0.032  0.064  0.126  0.239
```

### health error at 4 and 8 s by army

```
h                              4.0                      8.0                            4.0                            8.0         4.0         8.0
model     main model (spread held) main model (spread held) frozen model (spread equation) frozen model (spread equation) persistence persistence
army                                                                                                                                             
marines                      0.055                    0.075                          0.056                          0.076       0.196       0.351
marauders                    0.035                    0.050                          0.035                          0.051       0.114       0.222
stalkers                     0.024                    0.036                          0.024                          0.036       0.082       0.161
mixed                        0.037                    0.054                          0.038                          0.055       0.128       0.245
triple                       0.031                    0.047                          0.032                          0.047       0.109       0.214
```

### centre error, mean over the five armies

```
h                                 1.0    2.0    4.0    8.0
model                                                     
main model (spread held)        0.363  0.453  0.479  0.490
frozen model (spread equation)  0.362  0.451  0.473  0.468
```

### centre error at 4 and 8 s by army

```
h                              4.0                      8.0                            4.0                            8.0
model     main model (spread held) main model (spread held) frozen model (spread equation) frozen model (spread equation)
army                                                                                                                     
marines                      0.402                    0.438                          0.396                          0.411
marauders                    0.497                    0.503                          0.489                          0.482
stalkers                     0.516                    0.522                          0.509                          0.499
mixed                        0.467                    0.472                          0.461                          0.452
triple                       0.513                    0.513                          0.509                          0.497
```

### With 95 % intervals (bootstrap by battle)

```
     army                          model   h         health error              lead R²
  marines       main model (spread held) 1.0 0.019 [0.019, 0.020] 0.540 [0.527, 0.552]
  marines       main model (spread held) 2.0 0.033 [0.033, 0.034] 0.546 [0.534, 0.558]
  marines       main model (spread held) 4.0 0.055 [0.054, 0.055] 0.524 [0.506, 0.542]
  marines       main model (spread held) 8.0 0.075 [0.073, 0.077] 0.481 [0.446, 0.511]
  marines frozen model (spread equation) 1.0 0.020 [0.019, 0.020] 0.537 [0.524, 0.549]
  marines frozen model (spread equation) 2.0 0.033 [0.033, 0.034] 0.537 [0.524, 0.550]
  marines frozen model (spread equation) 4.0 0.056 [0.055, 0.057] 0.503 [0.485, 0.521]
  marines frozen model (spread equation) 8.0 0.076 [0.074, 0.078] 0.454 [0.420, 0.485]
marauders       main model (spread held) 1.0 0.014 [0.013, 0.014] 0.404 [0.391, 0.417]
marauders       main model (spread held) 2.0 0.022 [0.022, 0.022] 0.450 [0.437, 0.464]
marauders       main model (spread held) 4.0 0.035 [0.034, 0.035] 0.445 [0.422, 0.465]
marauders       main model (spread held) 8.0 0.050 [0.049, 0.051] 0.389 [0.355, 0.418]
marauders frozen model (spread equation) 1.0 0.014 [0.013, 0.014] 0.399 [0.386, 0.412]
marauders frozen model (spread equation) 2.0 0.022 [0.022, 0.022] 0.440 [0.426, 0.454]
marauders frozen model (spread equation) 4.0 0.035 [0.035, 0.036] 0.430 [0.408, 0.451]
marauders frozen model (spread equation) 8.0 0.051 [0.050, 0.052] 0.391 [0.358, 0.420]
 stalkers       main model (spread held) 1.0 0.011 [0.011, 0.011] 0.365 [0.355, 0.374]
 stalkers       main model (spread held) 2.0 0.016 [0.016, 0.016] 0.483 [0.473, 0.494]
 stalkers       main model (spread held) 4.0 0.024 [0.024, 0.024] 0.564 [0.551, 0.576]
 stalkers       main model (spread held) 8.0 0.036 [0.035, 0.036] 0.596 [0.579, 0.612]
 stalkers frozen model (spread equation) 1.0 0.011 [0.011, 0.011] 0.363 [0.353, 0.372]
 stalkers frozen model (spread equation) 2.0 0.016 [0.016, 0.016] 0.478 [0.468, 0.489]
 stalkers frozen model (spread equation) 4.0 0.024 [0.024, 0.024] 0.551 [0.538, 0.563]
 stalkers frozen model (spread equation) 8.0 0.036 [0.035, 0.036] 0.571 [0.553, 0.588]
    mixed       main model (spread held) 1.0 0.014 [0.014, 0.014] 0.483 [0.470, 0.494]
    mixed       main model (spread held) 2.0 0.023 [0.023, 0.023] 0.526 [0.515, 0.539]
    mixed       main model (spread held) 4.0 0.037 [0.036, 0.037] 0.526 [0.511, 0.540]
    mixed       main model (spread held) 8.0 0.054 [0.053, 0.055] 0.489 [0.463, 0.511]
    mixed frozen model (spread equation) 1.0 0.014 [0.014, 0.014] 0.482 [0.469, 0.493]
    mixed frozen model (spread equation) 2.0 0.023 [0.023, 0.024] 0.523 [0.510, 0.535]
    mixed frozen model (spread equation) 4.0 0.038 [0.037, 0.038] 0.517 [0.501, 0.532]
    mixed frozen model (spread equation) 8.0 0.055 [0.054, 0.055] 0.474 [0.447, 0.496]
   triple       main model (spread held) 1.0 0.012 [0.012, 0.012] 0.432 [0.422, 0.443]
   triple       main model (spread held) 2.0 0.020 [0.019, 0.020] 0.508 [0.496, 0.518]
   triple       main model (spread held) 4.0 0.031 [0.031, 0.032] 0.538 [0.525, 0.552]
   triple       main model (spread held) 8.0 0.047 [0.046, 0.047] 0.525 [0.503, 0.544]
   triple frozen model (spread equation) 1.0 0.012 [0.012, 0.012] 0.432 [0.421, 0.442]
   triple frozen model (spread equation) 2.0 0.020 [0.019, 0.020] 0.505 [0.494, 0.516]
   triple frozen model (spread equation) 4.0 0.032 [0.031, 0.032] 0.530 [0.516, 0.544]
   triple frozen model (spread equation) 8.0 0.047 [0.046, 0.048] 0.507 [0.484, 0.527]
```

### Main minus frozen model, lead R², paired 95 % intervals

```
     army   h main minus frozen, lead R²
  marines 1.0    +0.003 [+0.002, +0.004]
  marines 2.0    +0.009 [+0.008, +0.010]
  marines 4.0    +0.021 [+0.018, +0.023]
  marines 8.0    +0.028 [+0.020, +0.035]
marauders 1.0    +0.005 [+0.005, +0.006]
marauders 2.0    +0.010 [+0.009, +0.012]
marauders 4.0    +0.015 [+0.012, +0.017]
marauders 8.0    -0.002 [-0.008, +0.004]
 stalkers 1.0    +0.002 [+0.002, +0.002]
 stalkers 2.0    +0.005 [+0.004, +0.006]
 stalkers 4.0    +0.013 [+0.012, +0.014]
 stalkers 8.0    +0.025 [+0.021, +0.028]
    mixed 1.0    +0.001 [+0.001, +0.002]
    mixed 2.0    +0.004 [+0.003, +0.005]
    mixed 4.0    +0.009 [+0.007, +0.011]
    mixed 8.0    +0.016 [+0.011, +0.020]
   triple 1.0    +0.001 [+0.000, +0.001]
   triple 2.0    +0.002 [+0.002, +0.003]
   triple 4.0    +0.008 [+0.007, +0.010]
   triple 8.0    +0.018 [+0.014, +0.021]
```

### Contact arrival (median predicted minus true)

```
     army                          model  starts  median late (s)  never  median true (s)
  marines       main model (spread held)    7620             0.25   0.03             1.12
  marines frozen model (spread equation)    7620             0.25   0.04             1.12
marauders       main model (spread held)   15956             0.38   0.05             1.62
marauders frozen model (spread equation)   15956             0.38   0.05             1.62
 stalkers       main model (spread held)   18585             0.38   0.04             1.62
 stalkers frozen model (spread equation)   18585             0.38   0.04             1.62
    mixed       main model (spread held)   11705             0.38   0.04             1.50
    mixed frozen model (spread equation)   11705             0.38   0.04             1.50
   triple       main model (spread held)   13482             0.38   0.03             1.25
   triple frozen model (spread equation)   13482             0.38   0.04             1.25
```

### One-step R² on the test rows

```
equation    rows  one-step R²
  health 1224461        0.659
   alive 1224461        0.256
  centre 1224461        0.357
  spread 1224461        0.103
```

Non-finite rollouts (largest share): 0.0000

## test2_game_red

### lead R², mean over the five armies

```
h                                 1.0    2.0    4.0    8.0
model                                                     
main model (spread held)        0.457  0.515  0.436 -0.010
frozen model (spread equation)  0.454  0.510  0.434  0.018
persistence                    -0.008 -0.012 -0.017 -0.027
```

### lead R² at 4 and 8 s by army

```
h                              4.0                      8.0                            4.0                            8.0         4.0         8.0
model     main model (spread held) main model (spread held) frozen model (spread equation) frozen model (spread equation) persistence persistence
army                                                                                                                                             
marines                      0.249                   -0.562                          0.248                         -0.440      -0.011      -0.017
marauders                    0.408                   -0.025                          0.418                          0.056      -0.011      -0.014
stalkers                     0.533                    0.331                          0.530                          0.313      -0.022      -0.033
mixed                        0.467                   -0.007                          0.457                         -0.019      -0.025      -0.044
triple                       0.526                    0.211                          0.515                          0.182      -0.015      -0.028
```

### health error, mean over the five armies

```
h                                 1.0    2.0    4.0    8.0
model                                                     
main model (spread held)        0.013  0.022  0.038  0.067
frozen model (spread equation)  0.013  0.022  0.040  0.069
persistence                     0.038  0.075  0.145  0.256
```

### health error at 4 and 8 s by army

```
h                              4.0                      8.0                            4.0                            8.0         4.0         8.0
model     main model (spread held) main model (spread held) frozen model (spread equation) frozen model (spread equation) persistence persistence
army                                                                                                                                             
marines                      0.064                    0.105                          0.066                          0.103       0.226       0.350
marauders                    0.035                    0.063                          0.037                          0.066       0.136       0.251
stalkers                     0.023                    0.041                          0.023                          0.046       0.089       0.171
mixed                        0.039                    0.071                          0.041                          0.073       0.154       0.278
triple                       0.030                    0.053                          0.031                          0.056       0.123       0.231
```

### centre error, mean over the five armies

```
h                                1.0    2.0    4.0    8.0
model                                                    
main model (spread held)        0.42  0.544  0.601  0.684
frozen model (spread equation)  0.42  0.544  0.603  0.712
```

### centre error at 4 and 8 s by army

```
h                              4.0                      8.0                            4.0                            8.0
model     main model (spread held) main model (spread held) frozen model (spread equation) frozen model (spread equation)
army                                                                                                                     
marines                      0.457                    0.571                          0.458                          0.599
marauders                    0.662                    0.763                          0.670                          0.807
stalkers                     0.726                    0.783                          0.729                          0.814
mixed                        0.556                    0.638                          0.557                          0.662
triple                       0.602                    0.666                          0.600                          0.678
```

### With 95 % intervals (bootstrap by battle)

```
     army                          model   h         health error                 lead R²
  marines       main model (spread held) 1.0 0.019 [0.018, 0.019]    0.486 [0.463, 0.506]
  marines       main model (spread held) 2.0 0.034 [0.033, 0.034]    0.460 [0.433, 0.488]
  marines       main model (spread held) 4.0 0.064 [0.062, 0.066]    0.249 [0.191, 0.300]
  marines       main model (spread held) 8.0 0.105 [0.099, 0.111] -0.562 [-0.764, -0.387]
  marines frozen model (spread equation) 1.0 0.019 [0.019, 0.019]    0.482 [0.459, 0.502]
  marines frozen model (spread equation) 2.0 0.034 [0.034, 0.035]    0.452 [0.425, 0.481]
  marines frozen model (spread equation) 4.0 0.066 [0.064, 0.068]    0.248 [0.193, 0.298]
  marines frozen model (spread equation) 8.0 0.103 [0.097, 0.110] -0.440 [-0.623, -0.282]
marauders       main model (spread held) 1.0 0.012 [0.012, 0.013]    0.444 [0.426, 0.462]
marauders       main model (spread held) 2.0 0.020 [0.020, 0.020]    0.501 [0.479, 0.522]
marauders       main model (spread held) 4.0 0.035 [0.034, 0.036]    0.408 [0.368, 0.442]
marauders       main model (spread held) 8.0 0.063 [0.061, 0.066]  -0.025 [-0.120, 0.063]
marauders frozen model (spread equation) 1.0 0.012 [0.012, 0.013]    0.440 [0.421, 0.458]
marauders frozen model (spread equation) 2.0 0.020 [0.020, 0.021]    0.497 [0.474, 0.518]
marauders frozen model (spread equation) 4.0 0.037 [0.036, 0.037]    0.418 [0.381, 0.450]
marauders frozen model (spread equation) 8.0 0.066 [0.065, 0.068]   0.056 [-0.029, 0.135]
 stalkers       main model (spread held) 1.0 0.010 [0.010, 0.010]    0.379 [0.366, 0.393]
 stalkers       main model (spread held) 2.0 0.014 [0.014, 0.015]    0.504 [0.487, 0.519]
 stalkers       main model (spread held) 4.0 0.023 [0.022, 0.023]    0.533 [0.507, 0.556]
 stalkers       main model (spread held) 8.0 0.041 [0.040, 0.043]    0.331 [0.277, 0.379]
 stalkers frozen model (spread equation) 1.0 0.010 [0.010, 0.010]    0.377 [0.363, 0.390]
 stalkers frozen model (spread equation) 2.0 0.015 [0.014, 0.015]    0.501 [0.484, 0.518]
 stalkers frozen model (spread equation) 4.0 0.023 [0.023, 0.024]    0.530 [0.505, 0.554]
 stalkers frozen model (spread equation) 8.0 0.046 [0.044, 0.047]    0.313 [0.258, 0.362]
    mixed       main model (spread held) 1.0 0.013 [0.013, 0.013]    0.511 [0.491, 0.528]
    mixed       main model (spread held) 2.0 0.022 [0.022, 0.022]    0.555 [0.533, 0.575]
    mixed       main model (spread held) 4.0 0.039 [0.038, 0.040]    0.467 [0.430, 0.500]
    mixed       main model (spread held) 8.0 0.071 [0.069, 0.074]  -0.007 [-0.113, 0.084]
    mixed frozen model (spread equation) 1.0 0.013 [0.013, 0.013]    0.509 [0.489, 0.526]
    mixed frozen model (spread equation) 2.0 0.022 [0.022, 0.023]    0.551 [0.529, 0.571]
    mixed frozen model (spread equation) 4.0 0.041 [0.040, 0.042]    0.457 [0.420, 0.490]
    mixed frozen model (spread equation) 8.0 0.073 [0.070, 0.075]  -0.019 [-0.128, 0.072]
   triple       main model (spread held) 1.0 0.011 [0.011, 0.012]    0.467 [0.449, 0.482]
   triple       main model (spread held) 2.0 0.018 [0.017, 0.018]    0.554 [0.536, 0.570]
   triple       main model (spread held) 4.0 0.030 [0.029, 0.031]    0.526 [0.499, 0.551]
   triple       main model (spread held) 8.0 0.053 [0.051, 0.055]    0.211 [0.140, 0.273]
   triple frozen model (spread equation) 1.0 0.011 [0.011, 0.012]    0.465 [0.448, 0.481]
   triple frozen model (spread equation) 2.0 0.018 [0.018, 0.018]    0.550 [0.532, 0.567]
   triple frozen model (spread equation) 4.0 0.031 [0.031, 0.032]    0.515 [0.487, 0.542]
   triple frozen model (spread equation) 8.0 0.056 [0.054, 0.057]    0.182 [0.110, 0.246]
```

### Main minus frozen model, lead R², paired 95 % intervals

```
     army   h main minus frozen, lead R²
  marines 1.0    +0.004 [+0.003, +0.005]
  marines 2.0    +0.007 [+0.005, +0.010]
  marines 4.0    +0.001 [-0.006, +0.008]
  marines 8.0    -0.122 [-0.153, -0.093]
marauders 1.0    +0.004 [+0.003, +0.005]
marauders 2.0    +0.004 [+0.002, +0.006]
marauders 4.0    -0.010 [-0.016, -0.005]
marauders 8.0    -0.081 [-0.097, -0.065]
 stalkers 1.0    +0.002 [+0.002, +0.003]
 stalkers 2.0    +0.003 [+0.002, +0.004]
 stalkers 4.0    +0.003 [-0.001, +0.007]
 stalkers 8.0    +0.018 [+0.007, +0.028]
    mixed 1.0    +0.002 [+0.001, +0.003]
    mixed 2.0    +0.004 [+0.003, +0.006]
    mixed 4.0    +0.010 [+0.007, +0.014]
    mixed 8.0    +0.012 [-0.001, +0.026]
   triple 1.0    +0.001 [+0.001, +0.002]
   triple 2.0    +0.004 [+0.002, +0.005]
   triple 4.0    +0.010 [+0.007, +0.014]
   triple 8.0    +0.029 [+0.019, +0.040]
```

### Contact arrival (median predicted minus true)

```
     army                          model  starts  median late (s)  never  median true (s)
  marines       main model (spread held)    2143            -0.12    0.0             1.25
  marines frozen model (spread equation)    2143            -0.12    0.0             1.25
marauders       main model (spread held)    4158            -0.25    0.0             1.62
marauders frozen model (spread equation)    4158            -0.25    0.0             1.62
 stalkers       main model (spread held)    5801            -0.25    0.0             1.75
 stalkers frozen model (spread equation)    5801            -0.25    0.0             1.75
    mixed       main model (spread held)    3014            -0.12    0.0             1.50
    mixed frozen model (spread equation)    3014            -0.12    0.0             1.50
   triple       main model (spread held)    3835            -0.25    0.0             1.62
   triple frozen model (spread equation)    3835            -0.25    0.0             1.62
```

### One-step R² on the test rows

```
equation   rows  one-step R²
  health 539651        0.719
   alive 539651        0.238
  centre 539651       -0.038
  spread 539651        0.148
```

Non-finite rollouts (largest share): 0.0000

## Rule H4 (amendment 5)

Mean lead R² on test2, main vs frozen: 4 s 0.519 vs 0.506; 8 s 0.496 vs 0.479. Armies whose paired interval is not entirely below 0: 5 of 5 at 4 s, 5 of 5 at 8 s. **H4 passes.**


## Reading (added after the run)

Collection 24 min (15,000 battles), evaluation 19 min, run once.

- **test2, Red with its own intents (H4 passes).** The main model is better than the frozen model at every horizon
  and in every army except marauders at 8 s (−0.002 [−0.008, +0.004]): mean lead R² 0.519 vs 0.506 at 4 s and
  0.496 vs 0.479 at 8 s. Health error the same or lower; contact timing the same. The frozen model replicates its
  first test (0.479 here, 0.480 there). The centre error is slightly higher for the main model (0.490 vs 0.468 at
  8 s), although the lead is predicted better.
- **test2_game_red, the game's Red (no rule).** Equal up to 2 s and close at 4 s (marauders −0.010, the others 0
  to +0.010), but at 8 s the main model is worse for marines (−0.12) and marauders (−0.08), better for stalkers
  (+0.02) and level for mixed and triple; mean 8 s lead R² −0.010 vs +0.018. Both models already fail at 8 s
  against the game's Red (lead R² about 0), as in the first test. Health error is still slightly lower for the main
  model (0.067 vs 0.069 at 8 s). The game's Red walks to a point and attacks what it meets, so the formations change
  more during 8 s; a spread held constant is a worse guess there, and the spread equation's adjustments helped a
  little.
