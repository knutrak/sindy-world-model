# Bootstrap of the val rollout scores (by battle, 1000 resamples)

Reference for the paired differences: one fit, physical. A difference interval that excludes 0 is a difference the resampling of battles does not explain.

## 2 s

```
     army                                           model  health error [95 %] Δerr vs ref [95 %]        margin R² [95 %] ΔR² vs ref [95 %]
marauders                             one fit, challenger 0.022 [0.022, 0.022]   [-0.000, -0.000]    0.459 [0.440, 0.478]  [+0.004, +0.008]
marauders                                one fit, generic 0.022 [0.022, 0.022]   [-0.000, +0.000]    0.190 [0.165, 0.212]  [-0.289, -0.239]
marauders                               one fit, physical 0.022 [0.022, 0.023]                  -    0.453 [0.433, 0.473]                 -
marauders    one fit, physical, measured c and s (oracle) 0.019 [0.018, 0.019]   [-0.004, -0.004]    0.602 [0.587, 0.616]  [+0.137, +0.161]
marauders one fit, physical, withdrawing side fires (old) 0.024 [0.024, 0.024]   [+0.002, +0.002]    0.339 [0.315, 0.362]  [-0.130, -0.100]
marauders                          per-army fit, physical 0.021 [0.021, 0.022]   [-0.001, -0.000]    0.411 [0.391, 0.430]  [-0.049, -0.037]
marauders                                     persistence 0.058 [0.057, 0.059]   [+0.035, +0.037] -0.000 [-0.003, -0.000]  [-0.473, -0.434]
  marines                             one fit, challenger 0.033 [0.033, 0.034]   [-0.000, +0.000]    0.529 [0.510, 0.547]  [-0.002, +0.003]
  marines                                one fit, generic 0.050 [0.049, 0.051]   [+0.016, +0.018]    0.312 [0.296, 0.328]  [-0.243, -0.189]
  marines                               one fit, physical 0.033 [0.033, 0.034]                  -    0.528 [0.509, 0.548]                 -
  marines    one fit, physical, measured c and s (oracle) 0.025 [0.025, 0.026]   [-0.009, -0.008]    0.719 [0.706, 0.732]  [+0.176, +0.207]
  marines one fit, physical, withdrawing side fires (old) 0.037 [0.036, 0.038]   [+0.003, +0.004]    0.361 [0.332, 0.390]  [-0.186, -0.150]
  marines                          per-army fit, physical 0.034 [0.033, 0.035]   [+0.000, +0.001]    0.557 [0.540, 0.574]  [+0.022, +0.035]
  marines                                     persistence 0.099 [0.097, 0.101]   [+0.064, +0.068] -0.000 [-0.003, -0.000]  [-0.548, -0.509]
    mixed                             one fit, challenger 0.024 [0.023, 0.024]   [-0.000, +0.000]    0.525 [0.507, 0.541]  [-0.004, -0.001]
    mixed                                one fit, generic 0.028 [0.027, 0.028]   [+0.004, +0.004]    0.199 [0.180, 0.217]  [-0.353, -0.305]
    mixed                               one fit, physical 0.024 [0.023, 0.024]                  -    0.528 [0.510, 0.544]                 -
    mixed    one fit, physical, measured c and s (oracle) 0.019 [0.018, 0.019]   [-0.005, -0.005]    0.676 [0.663, 0.688]  [+0.138, +0.159]
    mixed one fit, physical, withdrawing side fires (old) 0.026 [0.025, 0.026]   [+0.002, +0.002]    0.396 [0.372, 0.418]  [-0.146, -0.119]
    mixed                          per-army fit, physical 0.023 [0.023, 0.024]   [-0.001, -0.000]    0.477 [0.457, 0.496]  [-0.056, -0.045]
    mixed                                     persistence 0.065 [0.063, 0.066]   [+0.040, +0.042] -0.000 [-0.002, -0.000]  [-0.545, -0.511]
 stalkers                             one fit, challenger 0.016 [0.016, 0.016]   [-0.000, -0.000]    0.474 [0.459, 0.488]  [+0.002, +0.004]
 stalkers                                one fit, generic 0.020 [0.020, 0.020]   [+0.004, +0.004]    0.140 [0.118, 0.164]  [-0.354, -0.306]
 stalkers                               one fit, physical 0.016 [0.016, 0.017]                  -    0.471 [0.456, 0.486]                 -
 stalkers    one fit, physical, measured c and s (oracle) 0.014 [0.014, 0.014]   [-0.002, -0.002]    0.590 [0.577, 0.600]  [+0.109, +0.129]
 stalkers one fit, physical, withdrawing side fires (old) 0.017 [0.017, 0.017]   [+0.001, +0.001]    0.353 [0.334, 0.372]  [-0.130, -0.108]
 stalkers                          per-army fit, physical 0.016 [0.016, 0.016]   [-0.000, +0.000]    0.427 [0.411, 0.444]  [-0.048, -0.039]
 stalkers                                     persistence 0.042 [0.041, 0.042]   [+0.025, +0.026] -0.000 [-0.002, -0.000]  [-0.486, -0.456]
   triple                             one fit, challenger 0.020 [0.019, 0.020]   [-0.000, +0.000]    0.505 [0.489, 0.522]  [-0.002, +0.001]
   triple                                one fit, generic 0.032 [0.032, 0.033]   [+0.012, +0.013]    0.104 [0.080, 0.128]  [-0.427, -0.375]
   triple                               one fit, physical 0.020 [0.019, 0.020]                  -    0.506 [0.489, 0.523]                 -
   triple    one fit, physical, measured c and s (oracle) 0.016 [0.016, 0.016]   [-0.004, -0.003]    0.643 [0.630, 0.654]  [+0.126, +0.147]
   triple one fit, physical, withdrawing side fires (old) 0.021 [0.021, 0.021]   [+0.001, +0.002]    0.385 [0.365, 0.405]  [-0.131, -0.110]
   triple                          per-army fit, physical 0.021 [0.020, 0.021]   [+0.001, +0.001]    0.458 [0.440, 0.475]  [-0.054, -0.043]
   triple                                     persistence 0.056 [0.055, 0.057]   [+0.036, +0.038] -0.000 [-0.002, -0.000]  [-0.523, -0.489]
```

## 4 s

```
     army                                           model  health error [95 %] Δerr vs ref [95 %]        margin R² [95 %] ΔR² vs ref [95 %]
marauders                             one fit, challenger 0.034 [0.034, 0.035]   [-0.001, -0.001]    0.481 [0.455, 0.505]  [+0.019, +0.030]
marauders                                one fit, generic 0.035 [0.034, 0.035]   [-0.001, +0.000]    0.244 [0.214, 0.272]  [-0.244, -0.182]
marauders                               one fit, physical 0.035 [0.034, 0.036]                  -    0.456 [0.429, 0.483]                 -
marauders    one fit, physical, measured c and s (oracle) 0.026 [0.025, 0.026]   [-0.010, -0.009]    0.664 [0.647, 0.680]  [+0.189, +0.228]
marauders one fit, physical, withdrawing side fires (old) 0.038 [0.037, 0.039]   [+0.003, +0.003]    0.386 [0.354, 0.414]  [-0.086, -0.056]
marauders                          per-army fit, physical 0.039 [0.038, 0.040]   [+0.003, +0.004]    0.444 [0.419, 0.469]  [-0.022, -0.003]
marauders                                     persistence 0.114 [0.112, 0.117]   [+0.077, +0.081] -0.001 [-0.004, -0.000]  [-0.484, -0.430]
  marines                             one fit, challenger 0.055 [0.054, 0.056]   [-0.001, -0.001]    0.509 [0.484, 0.534]  [+0.006, +0.017]
  marines                                one fit, generic 0.087 [0.085, 0.089]   [+0.030, +0.034]    0.372 [0.353, 0.390]  [-0.158, -0.092]
  marines                               one fit, physical 0.056 [0.054, 0.057]                  -    0.498 [0.472, 0.523]                 -
  marines    one fit, physical, measured c and s (oracle) 0.038 [0.037, 0.038]   [-0.019, -0.017]    0.710 [0.690, 0.727]  [+0.188, +0.233]
  marines one fit, physical, withdrawing side fires (old) 0.061 [0.060, 0.063]   [+0.005, +0.006]    0.343 [0.309, 0.378]  [-0.177, -0.134]
  marines                          per-army fit, physical 0.054 [0.053, 0.055]   [-0.002, -0.000]    0.561 [0.540, 0.582]  [+0.052, +0.075]
  marines                                     persistence 0.196 [0.191, 0.201]   [+0.136, +0.145] -0.000 [-0.004, -0.000]  [-0.524, -0.473]
    mixed                             one fit, challenger 0.038 [0.037, 0.039]   [-0.000, -0.000]    0.532 [0.510, 0.553]  [+0.001, +0.007]
    mixed                                one fit, generic 0.046 [0.045, 0.047]   [+0.007, +0.008]    0.231 [0.206, 0.252]  [-0.324, -0.269]
    mixed                               one fit, physical 0.038 [0.038, 0.039]                  -    0.528 [0.506, 0.549]                 -
    mixed    one fit, physical, measured c and s (oracle) 0.027 [0.026, 0.027]   [-0.012, -0.011]    0.713 [0.699, 0.727]  [+0.169, +0.203]
    mixed one fit, physical, withdrawing side fires (old) 0.042 [0.041, 0.042]   [+0.003, +0.003]    0.418 [0.388, 0.444]  [-0.124, -0.097]
    mixed                          per-army fit, physical 0.044 [0.043, 0.045]   [+0.006, +0.007]    0.439 [0.412, 0.465]  [-0.097, -0.079]
    mixed                                     persistence 0.128 [0.125, 0.131]   [+0.087, +0.092] -0.000 [-0.003, -0.000]  [-0.550, -0.506]
 stalkers                             one fit, challenger 0.024 [0.023, 0.024]   [-0.000, -0.000]    0.554 [0.536, 0.571]  [+0.008, +0.013]
 stalkers                                one fit, generic 0.034 [0.034, 0.035]   [+0.009, +0.010]    0.172 [0.142, 0.201]  [-0.400, -0.343]
 stalkers                               one fit, physical 0.024 [0.024, 0.025]                  -    0.543 [0.524, 0.562]                 -
 stalkers    one fit, physical, measured c and s (oracle) 0.019 [0.019, 0.019]   [-0.005, -0.005]    0.721 [0.709, 0.732]  [+0.164, +0.193]
 stalkers one fit, physical, withdrawing side fires (old) 0.025 [0.025, 0.026]   [+0.001, +0.001]    0.464 [0.441, 0.487]  [-0.089, -0.069]
 stalkers                          per-army fit, physical 0.028 [0.027, 0.028]   [+0.003, +0.004]    0.483 [0.462, 0.502]  [-0.068, -0.053]
 stalkers                                     persistence 0.082 [0.081, 0.084]   [+0.057, +0.059] -0.000 [-0.003, -0.000]  [-0.562, -0.525]
   triple                             one fit, challenger 0.031 [0.030, 0.032]   [-0.000, +0.000]    0.540 [0.519, 0.560]  [-0.001, +0.005]
   triple                                one fit, generic 0.057 [0.056, 0.058]   [+0.025, +0.027]    0.122 [0.089, 0.152]  [-0.446, -0.386]
   triple                               one fit, physical 0.031 [0.031, 0.032]                  -    0.538 [0.517, 0.558]                 -
   triple    one fit, physical, measured c and s (oracle) 0.023 [0.023, 0.023]   [-0.009, -0.008]    0.723 [0.709, 0.736]  [+0.168, +0.201]
   triple one fit, physical, withdrawing side fires (old) 0.033 [0.032, 0.034]   [+0.002, +0.002]    0.444 [0.418, 0.469]  [-0.105, -0.083]
   triple                          per-army fit, physical 0.039 [0.039, 0.040]   [+0.008, +0.008]    0.436 [0.410, 0.460]  [-0.113, -0.094]
   triple                                     persistence 0.111 [0.109, 0.113]   [+0.078, +0.082] -0.000 [-0.003, -0.000]  [-0.559, -0.518]
```

## 8 s

```
     army                                           model  health error [95 %] Δerr vs ref [95 %]        margin R² [95 %] ΔR² vs ref [95 %]
marauders                             one fit, challenger 0.048 [0.047, 0.049]   [-0.003, -0.002]    0.499 [0.463, 0.530]  [+0.058, +0.085]
marauders                                one fit, generic 0.051 [0.050, 0.052]   [-0.001, +0.001]    0.317 [0.283, 0.352]  [-0.149, -0.071]
marauders                               one fit, physical 0.051 [0.050, 0.052]                  -    0.428 [0.384, 0.467]                 -
marauders    one fit, physical, measured c and s (oracle) 0.036 [0.035, 0.037]   [-0.016, -0.014]    0.626 [0.598, 0.652]  [+0.169, +0.231]
marauders one fit, physical, withdrawing side fires (old) 0.054 [0.053, 0.055]   [+0.003, +0.004]    0.398 [0.352, 0.440]  [-0.049, -0.012]
marauders                          per-army fit, physical 0.065 [0.064, 0.067]   [+0.013, +0.016]    0.473 [0.438, 0.502]  [+0.029, +0.063]
marauders                                     persistence 0.221 [0.216, 0.226]   [+0.166, +0.175] -0.001 [-0.006, -0.000]  [-0.469, -0.385]
  marines                             one fit, challenger 0.074 [0.071, 0.077]   [-0.003, -0.002]    0.463 [0.423, 0.498]  [+0.010, +0.039]
  marines                                one fit, generic 0.135 [0.131, 0.140]   [+0.056, +0.063]    0.424 [0.397, 0.449]  [-0.058, +0.033]
  marines                               one fit, physical 0.076 [0.074, 0.079]                  -    0.440 [0.391, 0.480]                 -
  marines    one fit, physical, measured c and s (oracle) 0.058 [0.056, 0.060]   [-0.020, -0.015]    0.577 [0.532, 0.612]  [+0.097, +0.177]
  marines one fit, physical, withdrawing side fires (old) 0.081 [0.079, 0.084]   [+0.004, +0.006]    0.263 [0.199, 0.317]  [-0.209, -0.147]
  marines                          per-army fit, physical 0.075 [0.072, 0.077]   [-0.004, +0.001]    0.526 [0.492, 0.553]  [+0.064, +0.113]
  marines                                     persistence 0.354 [0.344, 0.365]   [+0.269, +0.288] -0.001 [-0.009, -0.000]  [-0.481, -0.392]
    mixed                             one fit, challenger 0.054 [0.053, 0.055]   [-0.002, -0.001]    0.523 [0.493, 0.554]  [+0.015, +0.031]
    mixed                                one fit, generic 0.070 [0.069, 0.072]   [+0.013, +0.016]    0.281 [0.252, 0.305]  [-0.250, -0.185]
    mixed                               one fit, physical 0.055 [0.054, 0.056]                  -    0.500 [0.468, 0.531]                 -
    mixed    one fit, physical, measured c and s (oracle) 0.040 [0.039, 0.040]   [-0.017, -0.014]    0.680 [0.656, 0.704]  [+0.155, +0.205]
    mixed one fit, physical, withdrawing side fires (old) 0.058 [0.057, 0.060]   [+0.003, +0.003]    0.425 [0.390, 0.459]  [-0.089, -0.061]
    mixed                          per-army fit, physical 0.070 [0.069, 0.072]   [+0.014, +0.017]    0.350 [0.309, 0.393]  [-0.168, -0.130]
    mixed                                     persistence 0.247 [0.241, 0.253]   [+0.186, +0.197] -0.000 [-0.005, -0.000]  [-0.532, -0.469]
 stalkers                             one fit, challenger 0.035 [0.035, 0.036]   [-0.002, -0.001]    0.587 [0.565, 0.607]  [+0.023, +0.036]
 stalkers                                one fit, generic 0.056 [0.055, 0.057]   [+0.018, +0.020]    0.294 [0.259, 0.327]  [-0.294, -0.232]
 stalkers                               one fit, physical 0.037 [0.036, 0.037]                  -    0.558 [0.532, 0.581]                 -
 stalkers    one fit, physical, measured c and s (oracle) 0.027 [0.027, 0.028]   [-0.010, -0.009]    0.740 [0.724, 0.754]  [+0.163, +0.202]
 stalkers one fit, physical, withdrawing side fires (old) 0.037 [0.036, 0.038]   [+0.000, +0.000]    0.525 [0.498, 0.551]  [-0.042, -0.024]
 stalkers                          per-army fit, physical 0.048 [0.047, 0.050]   [+0.011, +0.012]    0.504 [0.478, 0.527]  [-0.065, -0.042]
 stalkers                                     persistence 0.162 [0.159, 0.165]   [+0.123, +0.128] -0.000 [-0.005, -0.000]  [-0.582, -0.533]
   triple                             one fit, challenger 0.045 [0.044, 0.046]   [-0.001, -0.001]    0.542 [0.510, 0.569]  [+0.006, +0.019]
   triple                                one fit, generic 0.088 [0.087, 0.090]   [+0.041, +0.044]    0.183 [0.145, 0.219]  [-0.383, -0.306]
   triple                               one fit, physical 0.046 [0.045, 0.047]                  -    0.529 [0.497, 0.557]                 -
   triple    one fit, physical, measured c and s (oracle) 0.033 [0.033, 0.034]   [-0.014, -0.012]    0.716 [0.696, 0.734]  [+0.162, +0.213]
   triple one fit, physical, withdrawing side fires (old) 0.047 [0.046, 0.048]   [+0.001, +0.001]    0.474 [0.437, 0.504]  [-0.068, -0.042]
   triple                          per-army fit, physical 0.068 [0.066, 0.070]   [+0.021, +0.023]    0.330 [0.285, 0.369]  [-0.220, -0.179]
   triple                                     persistence 0.217 [0.213, 0.221]   [+0.167, +0.175] -0.000 [-0.003, -0.000]  [-0.558, -0.497]
```

