# Bootstrap of the val rollout scores (by battle, 1000 resamples)

Reference for the paired differences: one fit, physical. A difference interval that excludes 0 is a difference the resampling of battles does not explain.

## 2 s

```
     army                                        model  health error [95 %] Δerr vs ref [95 %]        margin R² [95 %] ΔR² vs ref [95 %]
marauders                          one fit, challenger 0.024 [0.023, 0.024]   [-0.000, -0.000]    0.338 [0.315, 0.362]  [-0.003, +0.002]
marauders                             one fit, generic 0.022 [0.022, 0.022]   [-0.002, -0.002]    0.190 [0.165, 0.212]  [-0.181, -0.116]
marauders                            one fit, physical 0.024 [0.024, 0.024]                  -    0.339 [0.315, 0.362]                 -
marauders one fit, physical, measured c and s (oracle) 0.020 [0.019, 0.020]   [-0.004, -0.004]    0.461 [0.441, 0.481]  [+0.110, +0.134]
marauders                       per-army fit, physical 0.023 [0.022, 0.023]   [-0.002, -0.001]    0.315 [0.292, 0.337]  [-0.030, -0.017]
marauders                                  persistence 0.058 [0.057, 0.059]   [+0.033, +0.035] -0.000 [-0.003, -0.000]  [-0.363, -0.315]
  marines                          one fit, challenger 0.037 [0.036, 0.038]   [-0.000, +0.000]    0.353 [0.324, 0.381]  [-0.011, -0.006]
  marines                             one fit, generic 0.050 [0.049, 0.051]   [+0.012, +0.014]    0.312 [0.296, 0.328]  [-0.084, -0.013]
  marines                            one fit, physical 0.037 [0.036, 0.038]                  -    0.361 [0.332, 0.390]                 -
  marines one fit, physical, measured c and s (oracle) 0.029 [0.029, 0.030]   [-0.008, -0.007]    0.503 [0.480, 0.524]  [+0.125, +0.158]
  marines                       per-army fit, physical 0.038 [0.037, 0.039]   [+0.001, +0.001]    0.395 [0.370, 0.419]  [+0.025, +0.042]
  marines                                  persistence 0.099 [0.097, 0.101]   [+0.060, +0.065] -0.000 [-0.003, -0.000]  [-0.391, -0.332]
    mixed                          one fit, challenger 0.026 [0.025, 0.026]   [+0.000, +0.000]    0.387 [0.362, 0.409]  [-0.011, -0.007]
    mixed                             one fit, generic 0.028 [0.027, 0.028]   [+0.002, +0.002]    0.199 [0.180, 0.217]  [-0.226, -0.167]
    mixed                            one fit, physical 0.026 [0.025, 0.026]                  -    0.396 [0.372, 0.418]                 -
    mixed one fit, physical, measured c and s (oracle) 0.021 [0.021, 0.021]   [-0.005, -0.005]    0.510 [0.490, 0.529]  [+0.102, +0.125]
    mixed                       per-army fit, physical 0.026 [0.025, 0.026]   [-0.000, +0.000]    0.334 [0.308, 0.358]  [-0.069, -0.057]
    mixed                                  persistence 0.065 [0.063, 0.066]   [+0.038, +0.040] -0.000 [-0.002, -0.000]  [-0.419, -0.372]
 stalkers                          one fit, challenger 0.017 [0.017, 0.017]   [-0.000, -0.000]    0.352 [0.333, 0.371]  [-0.002, +0.000]
 stalkers                             one fit, generic 0.020 [0.020, 0.020]   [+0.003, +0.003]    0.140 [0.118, 0.164]  [-0.241, -0.185]
 stalkers                            one fit, physical 0.017 [0.017, 0.017]                  -    0.353 [0.334, 0.372]                 -
 stalkers one fit, physical, measured c and s (oracle) 0.015 [0.015, 0.015]   [-0.002, -0.002]    0.466 [0.449, 0.480]  [+0.105, +0.122]
 stalkers                       per-army fit, physical 0.017 [0.017, 0.017]   [-0.000, +0.000]    0.318 [0.299, 0.337]  [-0.039, -0.031]
 stalkers                                  persistence 0.042 [0.041, 0.042]   [+0.024, +0.025] -0.000 [-0.002, -0.000]  [-0.373, -0.334]
   triple                          one fit, challenger 0.021 [0.021, 0.022]   [+0.000, +0.000]    0.379 [0.359, 0.400]  [-0.007, -0.004]
   triple                             one fit, generic 0.032 [0.032, 0.033]   [+0.011, +0.012]    0.104 [0.080, 0.128]  [-0.309, -0.251]
   triple                            one fit, physical 0.021 [0.021, 0.021]                  -    0.385 [0.365, 0.405]                 -
   triple one fit, physical, measured c and s (oracle) 0.017 [0.017, 0.018]   [-0.004, -0.004]    0.487 [0.469, 0.506]  [+0.091, +0.113]
   triple                       per-army fit, physical 0.022 [0.022, 0.022]   [+0.001, +0.001]    0.360 [0.340, 0.381]  [-0.030, -0.020]
   triple                                  persistence 0.056 [0.055, 0.057]   [+0.034, +0.036] -0.000 [-0.002, -0.000]  [-0.406, -0.365]
```

## 4 s

```
     army                                        model  health error [95 %] Δerr vs ref [95 %]        margin R² [95 %] ΔR² vs ref [95 %]
marauders                          one fit, challenger 0.037 [0.036, 0.038]   [-0.001, -0.001]    0.398 [0.368, 0.424]  [+0.007, +0.018]
marauders                             one fit, generic 0.035 [0.034, 0.035]   [-0.004, -0.003]    0.244 [0.214, 0.272]  [-0.179, -0.106]
marauders                            one fit, physical 0.038 [0.037, 0.039]                  -    0.386 [0.354, 0.414]                 -
marauders one fit, physical, measured c and s (oracle) 0.028 [0.027, 0.029]   [-0.010, -0.009]    0.513 [0.488, 0.538]  [+0.108, +0.147]
marauders                       per-army fit, physical 0.039 [0.038, 0.040]   [+0.000, +0.001]    0.398 [0.373, 0.423]  [+0.002, +0.023]
marauders                                  persistence 0.114 [0.112, 0.117]   [+0.074, +0.079] -0.001 [-0.004, -0.000]  [-0.414, -0.355]
  marines                          one fit, challenger 0.061 [0.059, 0.062]   [-0.001, -0.000]    0.337 [0.305, 0.370]  [-0.012, +0.000]
  marines                             one fit, generic 0.087 [0.085, 0.089]   [+0.024, +0.028]    0.372 [0.353, 0.390]  [-0.011, +0.069]
  marines                            one fit, physical 0.061 [0.060, 0.063]                  -    0.343 [0.309, 0.378]                 -
  marines one fit, physical, measured c and s (oracle) 0.047 [0.045, 0.048]   [-0.016, -0.014]    0.462 [0.428, 0.493]  [+0.095, +0.143]
  marines                       per-army fit, physical 0.061 [0.059, 0.062]   [-0.002, +0.000]    0.422 [0.395, 0.449]  [+0.065, +0.093]
  marines                                  persistence 0.196 [0.191, 0.201]   [+0.130, +0.139] -0.000 [-0.004, -0.000]  [-0.379, -0.310]
    mixed                          one fit, challenger 0.041 [0.041, 0.042]   [-0.000, +0.000]    0.412 [0.383, 0.439]  [-0.009, -0.002]
    mixed                             one fit, generic 0.046 [0.045, 0.047]   [+0.004, +0.005]    0.231 [0.206, 0.252]  [-0.219, -0.152]
    mixed                            one fit, physical 0.042 [0.041, 0.042]                  -    0.418 [0.388, 0.444]                 -
    mixed one fit, physical, measured c and s (oracle) 0.031 [0.031, 0.032]   [-0.011, -0.010]    0.532 [0.508, 0.556]  [+0.097, +0.132]
    mixed                       per-army fit, physical 0.047 [0.046, 0.048]   [+0.005, +0.006]    0.308 [0.271, 0.339]  [-0.120, -0.101]
    mixed                                  persistence 0.128 [0.125, 0.131]   [+0.084, +0.089] -0.000 [-0.003, -0.000]  [-0.445, -0.389]
 stalkers                          one fit, challenger 0.025 [0.025, 0.025]   [-0.000, -0.000]    0.468 [0.447, 0.490]  [+0.002, +0.007]
 stalkers                             one fit, generic 0.034 [0.034, 0.035]   [+0.008, +0.009]    0.172 [0.142, 0.201]  [-0.325, -0.260]
 stalkers                            one fit, physical 0.025 [0.025, 0.026]                  -    0.464 [0.441, 0.487]                 -
 stalkers one fit, physical, measured c and s (oracle) 0.020 [0.020, 0.020]   [-0.006, -0.005]    0.598 [0.581, 0.613]  [+0.121, +0.146]
 stalkers                       per-army fit, physical 0.028 [0.028, 0.029]   [+0.003, +0.003]    0.436 [0.414, 0.457]  [-0.034, -0.022]
 stalkers                                  persistence 0.082 [0.081, 0.084]   [+0.056, +0.058] -0.000 [-0.003, -0.000]  [-0.487, -0.442]
   triple                          one fit, challenger 0.033 [0.033, 0.034]   [+0.000, +0.000]    0.437 [0.411, 0.463]  [-0.010, -0.003]
   triple                             one fit, generic 0.057 [0.056, 0.058]   [+0.023, +0.025]    0.122 [0.089, 0.152]  [-0.354, -0.290]
   triple                            one fit, physical 0.033 [0.032, 0.034]                  -    0.444 [0.418, 0.469]                 -
   triple one fit, physical, measured c and s (oracle) 0.025 [0.024, 0.025]   [-0.009, -0.008]    0.559 [0.538, 0.581]  [+0.099, +0.131]
   triple                       per-army fit, physical 0.040 [0.039, 0.041]   [+0.006, +0.007]    0.392 [0.366, 0.417]  [-0.061, -0.044]
   triple                                  persistence 0.111 [0.109, 0.113]   [+0.076, +0.080] -0.000 [-0.003, -0.000]  [-0.470, -0.418]
```

## 8 s

```
     army                                        model  health error [95 %] Δerr vs ref [95 %]        margin R² [95 %] ΔR² vs ref [95 %]
marauders                          one fit, challenger 0.051 [0.050, 0.052]   [-0.003, -0.002]    0.450 [0.411, 0.484]  [+0.039, +0.066]
marauders                             one fit, generic 0.051 [0.050, 0.052]   [-0.004, -0.002]    0.317 [0.283, 0.352]  [-0.123, -0.034]
marauders                            one fit, physical 0.054 [0.053, 0.055]                  -    0.398 [0.352, 0.440]                 -
marauders one fit, physical, measured c and s (oracle) 0.042 [0.041, 0.043]   [-0.013, -0.011]    0.447 [0.408, 0.482]  [+0.019, +0.080]
marauders                       per-army fit, physical 0.061 [0.060, 0.063]   [+0.006, +0.009]    0.462 [0.429, 0.490]  [+0.046, +0.084]
marauders                                  persistence 0.221 [0.216, 0.226]   [+0.162, +0.172] -0.001 [-0.006, -0.000]  [-0.441, -0.354]
  marines                          one fit, challenger 0.080 [0.077, 0.082]   [-0.003, -0.001]    0.252 [0.193, 0.305]  [-0.028, +0.008]
  marines                             one fit, generic 0.135 [0.131, 0.140]   [+0.050, +0.058]    0.424 [0.397, 0.449]  [+0.101, +0.229]
  marines                            one fit, physical 0.081 [0.079, 0.084]                  -    0.263 [0.199, 0.317]                 -
  marines one fit, physical, measured c and s (oracle) 0.075 [0.073, 0.078]   [-0.008, -0.003]    0.223 [0.153, 0.280]  [-0.090, +0.004]
  marines                       per-army fit, physical 0.083 [0.080, 0.085]   [-0.001, +0.004]    0.387 [0.344, 0.422]  [+0.095, +0.158]
  marines                                  persistence 0.354 [0.344, 0.365]   [+0.263, +0.283] -0.001 [-0.009, -0.000]  [-0.320, -0.203]
    mixed                          one fit, challenger 0.058 [0.056, 0.059]   [-0.001, -0.000]    0.436 [0.401, 0.470]  [+0.003, +0.020]
    mixed                             one fit, generic 0.070 [0.069, 0.072]   [+0.010, +0.013]    0.281 [0.252, 0.305]  [-0.180, -0.107]
    mixed                            one fit, physical 0.058 [0.057, 0.060]                  -    0.425 [0.390, 0.459]                 -
    mixed one fit, physical, measured c and s (oracle) 0.049 [0.047, 0.050]   [-0.011, -0.008]    0.456 [0.419, 0.493]  [+0.001, +0.060]
    mixed                       per-army fit, physical 0.070 [0.068, 0.072]   [+0.011, +0.013]    0.258 [0.212, 0.302]  [-0.187, -0.148]
    mixed                                  persistence 0.247 [0.241, 0.253]   [+0.183, +0.194] -0.000 [-0.005, -0.000]  [-0.460, -0.391]
 stalkers                          one fit, challenger 0.035 [0.035, 0.036]   [-0.002, -0.001]    0.544 [0.519, 0.568]  [+0.012, +0.026]
 stalkers                             one fit, generic 0.056 [0.055, 0.057]   [+0.018, +0.020]    0.294 [0.259, 0.327]  [-0.266, -0.194]
 stalkers                            one fit, physical 0.037 [0.036, 0.038]                  -    0.525 [0.498, 0.551]                 -
 stalkers one fit, physical, measured c and s (oracle) 0.029 [0.028, 0.029]   [-0.009, -0.008]    0.618 [0.596, 0.637]  [+0.075, +0.111]
 stalkers                       per-army fit, physical 0.045 [0.044, 0.046]   [+0.008, +0.009]    0.516 [0.492, 0.538]  [-0.019, +0.002]
 stalkers                                  persistence 0.162 [0.159, 0.165]   [+0.123, +0.128] -0.000 [-0.005, -0.000]  [-0.552, -0.499]
   triple                          one fit, challenger 0.047 [0.046, 0.048]   [-0.000, +0.000]    0.473 [0.437, 0.505]  [-0.008, +0.007]
   triple                             one fit, generic 0.088 [0.087, 0.090]   [+0.040, +0.043]    0.183 [0.145, 0.219]  [-0.327, -0.250]
   triple                            one fit, physical 0.047 [0.046, 0.048]                  -    0.474 [0.437, 0.504]                 -
   triple one fit, physical, measured c and s (oracle) 0.037 [0.036, 0.038]   [-0.011, -0.009]    0.527 [0.495, 0.557]  [+0.028, +0.078]
   triple                       per-army fit, physical 0.064 [0.063, 0.066]   [+0.017, +0.018]    0.354 [0.315, 0.391]  [-0.139, -0.103]
   triple                                  persistence 0.217 [0.213, 0.221]   [+0.166, +0.174] -0.000 [-0.003, -0.000]  [-0.505, -0.437]
```

