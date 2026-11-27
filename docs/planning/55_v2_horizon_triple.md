# Longer planning horizons and three-type armies, v2 against the frozen planner: results

Plan: `54_v2_horizon_triple_plan.md`. Script: `experiments/planning/v2_plan54.py`. S1-S5 on `53`'s seeds (3 s
results from `53`, paired); S6 three types, seeds 62 100 000 +, 400 battles; five team-level candidates.

## S6: choice of the best fixed intent (200 battles, seeds 62 000 000 +)

```
policy
fixed:advance/focus       0.525
fixed:advance/nearest     0.530
fixed:hold/focus          0.565
fixed:hold/nearest        0.590
fixed:withdraw/focus      0.000
fixed:withdraw/nearest    0.000
```
Best fixed intent for S6: **fixed:hold/nearest**.

## Wins

```
                        S1     S2     S3     S4     S5     S6
policy                                                       
fixed:hold/focus     0.698    NaN  0.530  0.100    NaN    NaN
model-v2:h3          0.675  0.670  0.772  0.092  0.530  0.648
model-v2:h4          0.680  0.715  0.775  0.100  0.528  0.658
model-v2:h6          0.678  0.735  0.530  0.160  0.562  0.705
model:h3             0.675  0.692  0.705  0.078  0.532  0.662
model:h4             0.675  0.695  0.622  0.090  0.535  0.705
model:h6             0.678  0.735  0.570  0.145  0.552  0.708
oracle5-h3           0.938  0.922  0.908  0.292  0.628  0.902
oracle5-h6           0.955  0.960  0.985  0.532  0.790  0.950
fixed:advance/focus    NaN  0.682    NaN    NaN  0.535    NaN
fixed:hold/nearest     NaN    NaN    NaN    NaN    NaN  0.630
```

## Mean final margin

```
                        S1     S2     S3     S4     S5     S6
policy                                                       
fixed:hold/focus     0.094    NaN  0.011 -0.295    NaN    NaN
model-v2:h3          0.080  0.088  0.195 -0.279  0.033  0.068
model-v2:h4          0.080  0.111  0.208 -0.255  0.048  0.077
model-v2:h6          0.082  0.129  0.098 -0.221  0.068  0.090
model:h3             0.082  0.095  0.190 -0.277  0.035  0.072
model:h4             0.082  0.100  0.160 -0.259  0.043  0.083
model:h6             0.080  0.109  0.137 -0.233  0.056  0.091
oracle5-h3           0.221  0.237  0.338 -0.099  0.140  0.217
oracle5-h6           0.255  0.282  0.374 -0.013  0.215  0.258
fixed:advance/focus    NaN  0.081    NaN    NaN  0.021    NaN
fixed:hold/nearest     NaN    NaN    NaN    NaN    NaN  0.063
```

## Paired comparisons (win rate)

```
scenario    flag             rule      policy       against  difference              95% read-out   n  v2 6 s share of 6 s ceiling
      S1                       H1    model:h6      model:h3       0.002 [-0.007, +0.015]     ties 400                          NaN
      S1                       H2 model-v2:h6      model:h3       0.002 [-0.018, +0.022]     ties 400                          NaN
      S1                       H3 model-v2:h6      model:h6       0.000 [-0.020, +0.020]     ties 400                          NaN
      S1                       H4 model-v2:h6    hold/focus      -0.020 [-0.058, +0.015]     ties 400                          NaN
      S1         4 s: v2 − frozen model-v2:h4      model:h4       0.005 [-0.015, +0.025]     ties 400                          NaN
      S1          v2 6 s − v2 3 s model-v2:h6   model-v2:h3       0.002 [-0.015, +0.020]     ties 400                          NaN
      S1              ceiling 6 s  oracle5-h6    hold/focus       0.258 [+0.212, +0.302]    beats 400                       -0.078
      S2                       H1    model:h6      model:h3       0.042 [+0.020, +0.068]    beats 400                          NaN
      S2                       H2 model-v2:h6      model:h3       0.042 [+0.007, +0.077]    beats 400                          NaN
      S2                       H3 model-v2:h6      model:h6       0.000 [-0.037, +0.035]     ties 400                          NaN
      S2                       H4 model-v2:h6 advance/focus       0.052 [+0.018, +0.087]    beats 400                          NaN
      S2         4 s: v2 − frozen model-v2:h4      model:h4       0.020 [-0.007, +0.048]     ties 400                          NaN
      S2          v2 6 s − v2 3 s model-v2:h6   model-v2:h3       0.065 [+0.033, +0.100]    beats 400                          NaN
      S2              ceiling 6 s  oracle5-h6 advance/focus       0.278 [+0.233, +0.325]    beats 400                        0.189
      S3 flagged               H1    model:h6      model:h3      -0.135 [-0.177, -0.090]    loses 400                          NaN
      S3 flagged               H2 model-v2:h6      model:h3      -0.175 [-0.228, -0.120]    loses 400                          NaN
      S3 flagged               H3 model-v2:h6      model:h6      -0.040 [-0.092, +0.013]     ties 400                          NaN
      S3 flagged               H4 model-v2:h6    hold/focus       0.000 [-0.048, +0.050]     ties 400                          NaN
      S3 flagged 4 s: v2 − frozen model-v2:h4      model:h4       0.152 [+0.102, +0.205]    beats 400                          NaN
      S3 flagged  v2 6 s − v2 3 s model-v2:h6   model-v2:h3      -0.242 [-0.290, -0.195]    loses 400                          NaN
      S3 flagged      ceiling 6 s  oracle5-h6    hold/focus       0.455 [+0.407, +0.505]    beats 400                        0.000
      S4 flagged               H1    model:h6      model:h3       0.068 [+0.043, +0.095]    beats 400                          NaN
      S4 flagged               H2 model-v2:h6      model:h3       0.082 [+0.052, +0.115]    beats 400                          NaN
      S4 flagged               H3 model-v2:h6      model:h6       0.015 [-0.015, +0.048]     ties 400                          NaN
      S4 flagged               H4 model-v2:h6    hold/focus       0.060 [+0.025, +0.095]    beats 400                          NaN
      S4 flagged 4 s: v2 − frozen model-v2:h4      model:h4       0.010 [-0.007, +0.028]     ties 400                          NaN
      S4 flagged  v2 6 s − v2 3 s model-v2:h6   model-v2:h3       0.068 [+0.035, +0.100]    beats 400                          NaN
      S4 flagged      ceiling 6 s  oracle5-h6    hold/focus       0.432 [+0.383, +0.482]    beats 400                        0.139
      S5                       H1    model:h6      model:h3       0.020 [+0.007, +0.035]    beats 400                          NaN
      S5                       H2 model-v2:h6      model:h3       0.030 [+0.010, +0.050]    beats 400                          NaN
      S5                       H3 model-v2:h6      model:h6       0.010 [-0.013, +0.033]     ties 400                          NaN
      S5                       H4 model-v2:h6 advance/focus       0.028 [+0.005, +0.050]    beats 400                          NaN
      S5         4 s: v2 − frozen model-v2:h4      model:h4      -0.008 [-0.020, +0.003]     ties 400                          NaN
      S5          v2 6 s − v2 3 s model-v2:h6   model-v2:h3       0.032 [+0.015, +0.052]    beats 400                          NaN
      S5              ceiling 6 s  oracle5-h6 advance/focus       0.255 [+0.212, +0.300]    beats 400                        0.108
      S6                       H1    model:h6      model:h3       0.045 [+0.012, +0.080]    beats 400                          NaN
      S6                       H2 model-v2:h6      model:h3       0.042 [+0.003, +0.083]    beats 400                          NaN
      S6                       H3 model-v2:h6      model:h6      -0.002 [-0.043, +0.037]     ties 400                          NaN
      S6                       H4 model-v2:h6  hold/nearest       0.075 [+0.022, +0.128]    beats 400                          NaN
      S6         4 s: v2 − frozen model-v2:h4      model:h4      -0.048 [-0.087, -0.010]    loses 400                          NaN
      S6          v2 6 s − v2 3 s model-v2:h6   model-v2:h3       0.058 [+0.015, +0.100]    beats 400                          NaN
      S6              ceiling 6 s  oracle5-h6  hold/nearest       0.320 [+0.275, +0.367]    beats 400                        0.234
```

- **H1 (frozen at 6 s loses to frozen at 3 s in at least two main scenarios): does not hold.**
- **H2 (primary; v2 at 6 s beats frozen at 3 s in at least one main scenario, loses in none): holds.**
- **H3 (v2 at 6 s against frozen at 6 s): does not hold.**
- **H4 (v2 at 6 s against the best fixed intent): holds.**

## Picks (share of re-plans)

```
             pick_advance/nearest  pick_advance/focus  pick_hold/nearest  pick_hold/focus  pick_withdraw/nearest scenario
policy                                                                                                                   
model-v2:h3                 0.059               0.776              0.010            0.148                  0.008       S1
model-v2:h4                 0.054               0.773              0.008            0.158                  0.008       S1
model-v2:h6                 0.053               0.755              0.006            0.174                  0.011       S1
model:h3                    0.014               0.617              0.018            0.328                  0.023       S1
model:h4                    0.014               0.601              0.015            0.350                  0.020       S1
model:h6                    0.015               0.581              0.000            0.398                  0.007       S1
model-v2:h3                 0.060               0.696              0.039            0.137                  0.068       S2
model-v2:h4                 0.038               0.672              0.142            0.099                  0.050       S2
model-v2:h6                 0.037               0.705              0.010            0.154                  0.093       S2
model:h3                    0.010               0.605              0.059            0.243                  0.084       S2
model:h4                    0.010               0.599              0.059            0.241                  0.092       S2
model:h6                    0.010               0.593              0.032            0.283                  0.083       S2
model-v2:h3                 0.067               0.463              0.021            0.255                  0.195       S3
model-v2:h4                 0.049               0.417              0.077            0.214                  0.242       S3
model-v2:h6                 0.032               0.342              0.031            0.212                  0.383       S3
model:h3                    0.006               0.227              0.009            0.564                  0.194       S3
model:h4                    0.006               0.183              0.025            0.386                  0.400       S3
model:h6                    0.007               0.168              0.050            0.342                  0.434       S3
model-v2:h3                 0.072               0.346              0.076            0.357                  0.149       S4
model-v2:h4                 0.046               0.312              0.165            0.373                  0.104       S4
model-v2:h6                 0.038               0.332              0.028            0.451                  0.150       S4
model:h3                    0.018               0.205              0.050            0.467                  0.260       S4
model:h4                    0.013               0.200              0.081            0.461                  0.244       S4
model:h6                    0.014               0.214              0.030            0.544                  0.197       S4
model-v2:h3                 0.061               0.618              0.054            0.170                  0.098       S5
model-v2:h4                 0.039               0.561              0.193            0.142                  0.066       S5
model-v2:h6                 0.038               0.602              0.028            0.231                  0.100       S5
model:h3                    0.010               0.494              0.031            0.310                  0.155       S5
model:h4                    0.010               0.487              0.066            0.305                  0.132       S5
model:h6                    0.011               0.472              0.022            0.363                  0.131       S5
model-v2:h3                 0.061               0.622              0.031            0.206                  0.080       S6
model-v2:h4                 0.061               0.588              0.066            0.184                  0.101       S6
model-v2:h6                 0.040               0.537              0.103            0.164                  0.155       S6
model:h3                    0.009               0.532              0.065            0.280                  0.114       S6
model:h4                    0.006               0.538              0.063            0.269                  0.123       S6
model:h6                    0.006               0.514              0.059            0.259                  0.162       S6
```

