# Planning horizon sweep, 2-8 s, frozen and v2 planners: results

Plan: `56_horizon_sweep_plan.md`. Script: `experiments/planning/v2_plan56.py`. Seeds of `53`/`55` (already used:
exploratory), 400 per scenario, paired across horizons; 3, 4, 6 s from `53`/`55`.

## Win rate by horizon

```
h                      2      3      4      5      6      8
scenario planner                                           
S1       model     0.678  0.675  0.675  0.675  0.678  0.672
         model-v2  0.665  0.675  0.680  0.680  0.678  0.672
         oracle5   0.878  0.938    NaN    NaN  0.955  0.942
S2       model     0.688  0.692  0.695  0.712  0.735  0.728
         model-v2  0.670  0.670  0.715  0.725  0.735  0.720
         oracle5   0.868  0.922    NaN    NaN  0.960  0.955
S3       model     0.720  0.705  0.622  0.575  0.570  0.588
         model-v2  0.615  0.772  0.775  0.605  0.530  0.442
         oracle5   0.902  0.908    NaN    NaN  0.985  0.992
S5       model     0.532  0.532  0.535  0.538  0.552  0.562
         model-v2  0.530  0.530  0.528  0.538  0.562  0.562
         oracle5   0.562  0.628    NaN    NaN  0.790  0.812
S6       model     0.642  0.662  0.705  0.695  0.708  0.688
         model-v2  0.622  0.648  0.658  0.695  0.705  0.675
         oracle5   0.828  0.902    NaN    NaN  0.950  0.965
```

## Mean final margin by horizon

```
h                      2      3      4      5      6      8
scenario planner                                           
S1       model     0.082  0.082  0.082  0.080  0.080  0.078
         model-v2  0.077  0.080  0.080  0.083  0.082  0.081
         oracle5   0.184  0.221    NaN    NaN  0.255  0.265
S2       model     0.086  0.095  0.100  0.106  0.109  0.105
         model-v2  0.082  0.088  0.111  0.116  0.129  0.130
         oracle5   0.197  0.237    NaN    NaN  0.282  0.301
S3       model     0.159  0.190  0.160  0.145  0.137  0.125
         model-v2  0.074  0.195  0.208  0.144  0.098  0.041
         oracle5   0.274  0.338    NaN    NaN  0.374  0.381
S5       model     0.028  0.035  0.043  0.051  0.056  0.053
         model-v2  0.026  0.033  0.048  0.056  0.068  0.077
         oracle5   0.106  0.140    NaN    NaN  0.215  0.241
S6       model     0.063  0.072  0.083  0.087  0.091  0.083
         model-v2  0.057  0.068  0.077  0.087  0.090  0.099
         oracle5   0.178  0.217    NaN    NaN  0.258  0.278
```

## Mean win rate over the main scenarios (S1, S2, S5, S6)

```
h             2      3      4      5      6      8
planner                                           
model     0.635  0.641  0.652  0.655  0.668  0.662
model-v2  0.622  0.631  0.645  0.659  0.670  0.658
oracle5   0.784  0.847    NaN    NaN  0.914  0.919
```

Best horizon (highest mean over main scenarios): frozen **6 s**, v2 **6 s**.

**Common gain (both planners beat 3 s in at least one main scenario, lose in none): 4 s, 6 s, 8 s.**

## Paired comparisons (win rate)

```
scenario         comparison  difference              95% read-out   n
      S1    model 2 s − 3 s       0.002 [-0.005, +0.010]     ties 400
      S1    model 4 s − 3 s       0.000 [-0.010, +0.010]     ties 400
      S1    model 5 s − 3 s       0.000 [-0.010, +0.010]     ties 400
      S1    model 6 s − 3 s       0.002 [-0.007, +0.013]     ties 400
      S1    model 8 s − 3 s      -0.002 [-0.015, +0.007]     ties 400
      S1 model-v2 2 s − 3 s      -0.010 [-0.030, +0.007]     ties 400
      S1 model-v2 4 s − 3 s       0.005 [-0.007, +0.020]     ties 400
      S1 model-v2 5 s − 3 s       0.005 [-0.013, +0.022]     ties 400
      S1 model-v2 6 s − 3 s       0.002 [-0.015, +0.020]     ties 400
      S1 model-v2 8 s − 3 s      -0.002 [-0.025, +0.020]     ties 400
      S1 v2 − frozen at 2 s      -0.012 [-0.035, +0.010]     ties 400
      S1 v2 − frozen at 3 s       0.000 [-0.018, +0.020]     ties 400
      S1 v2 − frozen at 4 s       0.005 [-0.015, +0.025]     ties 400
      S1 v2 − frozen at 5 s       0.005 [-0.015, +0.025]     ties 400
      S1 v2 − frozen at 6 s       0.000 [-0.020, +0.020]     ties 400
      S1 v2 − frozen at 8 s       0.000 [-0.022, +0.025]     ties 400
      S2    model 2 s − 3 s      -0.005 [-0.018, +0.005]     ties 400
      S2    model 4 s − 3 s       0.002 [-0.010, +0.015]     ties 400
      S2    model 5 s − 3 s       0.020 [+0.000, +0.040]     ties 400
      S2    model 6 s − 3 s       0.042 [+0.020, +0.065]    beats 400
      S2    model 8 s − 3 s       0.035 [+0.013, +0.060]    beats 400
      S2 model-v2 2 s − 3 s       0.000 [-0.022, +0.022]     ties 400
      S2 model-v2 4 s − 3 s       0.045 [+0.020, +0.070]    beats 400
      S2 model-v2 5 s − 3 s       0.055 [+0.022, +0.087]    beats 400
      S2 model-v2 6 s − 3 s       0.065 [+0.033, +0.100]    beats 400
      S2 model-v2 8 s − 3 s       0.050 [+0.013, +0.087]    beats 400
      S2 v2 − frozen at 2 s      -0.018 [-0.043, +0.007]     ties 400
      S2 v2 − frozen at 3 s      -0.022 [-0.050, +0.005]     ties 400
      S2 v2 − frozen at 4 s       0.020 [-0.010, +0.050]     ties 400
      S2 v2 − frozen at 5 s       0.012 [-0.025, +0.048]     ties 400
      S2 v2 − frozen at 6 s       0.000 [-0.035, +0.037]     ties 400
      S2 v2 − frozen at 8 s      -0.008 [-0.045, +0.030]     ties 400
      S3    model 2 s − 3 s       0.015 [-0.033, +0.062]     ties 400
      S3    model 4 s − 3 s      -0.082 [-0.128, -0.037]    loses 400
      S3    model 5 s − 3 s      -0.130 [-0.173, -0.085]    loses 400
      S3    model 6 s − 3 s      -0.135 [-0.180, -0.090]    loses 400
      S3    model 8 s − 3 s      -0.118 [-0.165, -0.068]    loses 400
      S3 model-v2 2 s − 3 s      -0.158 [-0.198, -0.117]    loses 400
      S3 model-v2 4 s − 3 s       0.002 [-0.028, +0.033]     ties 400
      S3 model-v2 5 s − 3 s      -0.168 [-0.210, -0.128]    loses 400
      S3 model-v2 6 s − 3 s      -0.242 [-0.290, -0.198]    loses 400
      S3 model-v2 8 s − 3 s      -0.330 [-0.383, -0.278]    loses 400
      S3 v2 − frozen at 2 s      -0.105 [-0.150, -0.060]    loses 400
      S3 v2 − frozen at 3 s       0.068 [+0.018, +0.117]    beats 400
      S3 v2 − frozen at 4 s       0.152 [+0.100, +0.205]    beats 400
      S3 v2 − frozen at 5 s       0.030 [-0.022, +0.083]     ties 400
      S3 v2 − frozen at 6 s      -0.040 [-0.095, +0.010]     ties 400
      S3 v2 − frozen at 8 s      -0.145 [-0.203, -0.090]    loses 400
      S5    model 2 s − 3 s       0.000 [+0.000, +0.000]     ties 400
      S5    model 4 s − 3 s       0.002 [+0.000, +0.007]     ties 400
      S5    model 5 s − 3 s       0.005 [+0.000, +0.013]     ties 400
      S5    model 6 s − 3 s       0.020 [+0.007, +0.035]    beats 400
      S5    model 8 s − 3 s       0.030 [+0.013, +0.050]    beats 400
      S5 model-v2 2 s − 3 s       0.000 [-0.007, +0.007]     ties 400
      S5 model-v2 4 s − 3 s      -0.002 [-0.007, +0.000]     ties 400
      S5 model-v2 5 s − 3 s       0.008 [-0.003, +0.020]     ties 400
      S5 model-v2 6 s − 3 s       0.032 [+0.015, +0.052]    beats 400
      S5 model-v2 8 s − 3 s       0.032 [+0.013, +0.052]    beats 400
      S5 v2 − frozen at 2 s      -0.002 [-0.013, +0.007]     ties 400
      S5 v2 − frozen at 3 s      -0.002 [-0.010, +0.005]     ties 400
      S5 v2 − frozen at 4 s      -0.008 [-0.018, +0.003]     ties 400
      S5 v2 − frozen at 5 s       0.000 [-0.015, +0.015]     ties 400
      S5 v2 − frozen at 6 s       0.010 [-0.015, +0.035]     ties 400
      S5 v2 − frozen at 8 s       0.000 [-0.025, +0.025]     ties 400
      S6    model 2 s − 3 s      -0.020 [-0.045, +0.003]     ties 400
      S6    model 4 s − 3 s       0.042 [+0.018, +0.070]    beats 400
      S6    model 5 s − 3 s       0.032 [+0.000, +0.063]     ties 400
      S6    model 6 s − 3 s       0.045 [+0.010, +0.078]    beats 400
      S6    model 8 s − 3 s       0.025 [-0.013, +0.062]     ties 400
      S6 model-v2 2 s − 3 s      -0.025 [-0.055, +0.005]     ties 400
      S6 model-v2 4 s − 3 s       0.010 [-0.022, +0.043]     ties 400
      S6 model-v2 5 s − 3 s       0.048 [+0.007, +0.085]    beats 400
      S6 model-v2 6 s − 3 s       0.058 [+0.015, +0.100]    beats 400
      S6 model-v2 8 s − 3 s       0.028 [-0.015, +0.070]     ties 400
      S6 v2 − frozen at 2 s      -0.020 [-0.052, +0.013]     ties 400
      S6 v2 − frozen at 3 s      -0.015 [-0.050, +0.020]     ties 400
      S6 v2 − frozen at 4 s      -0.048 [-0.087, -0.007]    loses 400
      S6 v2 − frozen at 5 s       0.000 [-0.045, +0.043]     ties 400
      S6 v2 − frozen at 6 s      -0.002 [-0.045, +0.037]     ties 400
      S6 v2 − frozen at 8 s      -0.012 [-0.055, +0.030]     ties 400
```

## Mechanism: switches per re-plan, near-tie share, withdraw share

```
                  near-tie                                    switches/replan                                    withdraw                                   
h                        2      3      4      5      6      8               2      3      4      5      6      8        2      3      4      5      6      8
scenario planner                                                                                                                                            
S1       model       0.951  0.910  0.902  0.905  0.908  0.908           0.204  0.211  0.230  0.247  0.250  0.257    0.013  0.023  0.020  0.012  0.007  0.004
         model-v2    0.497  0.426  0.426  0.422  0.421  0.416           0.200  0.161  0.157  0.161  0.162  0.164    0.005  0.008  0.008  0.011  0.011  0.015
S2       model       0.975  0.932  0.904  0.885  0.871  0.885           0.180  0.181  0.192  0.211  0.225  0.246    0.058  0.084  0.092  0.117  0.083  0.049
         model-v2    0.485  0.386  0.427  0.355  0.333  0.319           0.266  0.227  0.161  0.169  0.173  0.179    0.038  0.068  0.050  0.094  0.093  0.093
S3       model       0.894  0.825  0.708  0.621  0.623  0.692           0.283  0.262  0.226  0.204  0.205  0.246    0.134  0.194  0.400  0.468  0.434  0.327
         model-v2    0.726  0.455  0.440  0.419  0.346  0.353           0.294  0.321  0.307  0.250  0.194  0.176    0.066  0.195  0.242  0.291  0.383  0.330
S5       model       0.954  0.875  0.856  0.816  0.809  0.851           0.173  0.180  0.199  0.209  0.212  0.217    0.099  0.155  0.132  0.149  0.131  0.073
         model-v2    0.493  0.369  0.437  0.378  0.329  0.305           0.281  0.263  0.175  0.171  0.190  0.181    0.057  0.098  0.066  0.092  0.100  0.111
S6       model       0.960  0.868  0.784  0.730  0.686  0.671           0.198  0.202  0.210  0.202  0.207  0.231    0.075  0.114  0.123  0.173  0.162  0.160
         model-v2    0.485  0.353  0.353  0.362  0.341  0.239           0.322  0.297  0.285  0.257  0.230  0.190    0.049  0.080  0.101  0.112  0.155  0.247
```

