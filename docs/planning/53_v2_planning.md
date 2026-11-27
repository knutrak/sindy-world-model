# Planning with pipeline v2 against the frozen pipeline: results

Plan: `52_v2_planning_plan.md`. Script: `experiments/planning/v2_plan52.py`. Seeds 61 x00 000 +, 400 per
scenario, paired; five team-level candidates; scripted Red.

## Wins

```
                        S1     S2     S3     S4     S5
policy                                                
fixed:hold/focus     0.698    NaN  0.530  0.100    NaN
model-v2:h3          0.675  0.670  0.772  0.092  0.530
model:h3             0.675  0.692  0.705  0.078  0.532
oracle5-h3           0.938  0.922  0.908  0.292  0.628
fixed:advance/focus    NaN  0.682    NaN    NaN  0.535
```

## Mean final margin (Blue − Red health, share of start)

```
                        S1     S2     S3     S4     S5
policy                                                
fixed:hold/focus     0.094    NaN  0.011 -0.295    NaN
model-v2:h3          0.080  0.088  0.195 -0.279  0.033
model:h3             0.082  0.095  0.190 -0.277  0.035
oracle5-h3           0.221  0.237  0.338 -0.099  0.140
fixed:advance/focus    NaN  0.081    NaN    NaN  0.021
```

## Paired comparisons (win rate)

```
scenario    flag            rule      policy       against  difference              95% read-out   n  v2 share of ceiling
      S1                      Q1 model-v2:h3      model:h3       0.000 [-0.018, +0.018]     ties 400                  NaN
      S1                      Q2 model-v2:h3    hold/focus      -0.022 [-0.060, +0.013]     ties 400                  NaN
      S1         frozen vs fixed    model:h3    hold/focus      -0.022 [-0.058, +0.013]     ties 400                  NaN
      S1                 ceiling  oracle5-h3    hold/focus       0.240 [+0.200, +0.282]    beats 400               -0.094
      S2                      Q1 model-v2:h3      model:h3      -0.022 [-0.050, +0.005]     ties 400                  NaN
      S2                      Q2 model-v2:h3 advance/focus      -0.012 [-0.040, +0.015]     ties 400                  NaN
      S2         frozen vs fixed    model:h3 advance/focus       0.010 [-0.005, +0.028]     ties 400                  NaN
      S2                 ceiling  oracle5-h3 advance/focus       0.240 [+0.195, +0.282]    beats 400               -0.052
      S3 flagged              Q1 model-v2:h3      model:h3       0.068 [+0.018, +0.120]    beats 400                  NaN
      S3 flagged              Q2 model-v2:h3    hold/focus       0.242 [+0.198, +0.290]    beats 400                  NaN
      S3 flagged frozen vs fixed    model:h3    hold/focus       0.175 [+0.120, +0.228]    beats 400                  NaN
      S3 flagged         ceiling  oracle5-h3    hold/focus       0.378 [+0.328, +0.427]    beats 400                0.642
      S4 flagged              Q1 model-v2:h3      model:h3       0.015 [+0.003, +0.030]    beats 400                  NaN
      S4 flagged              Q2 model-v2:h3    hold/focus      -0.008 [-0.030, +0.013]     ties 400                  NaN
      S4 flagged frozen vs fixed    model:h3    hold/focus      -0.022 [-0.043, -0.003]    loses 400                  NaN
      S4 flagged         ceiling  oracle5-h3    hold/focus       0.192 [+0.155, +0.235]    beats 400               -0.039
      S5                      Q1 model-v2:h3      model:h3      -0.002 [-0.013, +0.005]     ties 400                  NaN
      S5                      Q2 model-v2:h3 advance/focus      -0.005 [-0.015, +0.005]     ties 400                  NaN
      S5         frozen vs fixed    model:h3 advance/focus      -0.002 [-0.013, +0.005]     ties 400                  NaN
      S5                 ceiling  oracle5-h3 advance/focus       0.092 [+0.065, +0.122]    beats 400               -0.054
```

**Q1 (v2 beats the frozen planner in at least one of S1, S2, S5 and loses in none): does not hold.**

**Q2 (v2 beats the best fixed intent in at least one of S1, S2, S5 and loses in none): does not hold.**

## Picks (share of re-plans)

```
             pick_advance/nearest  pick_advance/focus  pick_hold/nearest  pick_hold/focus  pick_withdraw/nearest scenario
policy                                                                                                                   
model-v2:h3                 0.059               0.776              0.010            0.148                  0.008       S1
model:h3                    0.014               0.617              0.018            0.328                  0.023       S1
model-v2:h3                 0.060               0.696              0.039            0.137                  0.068       S2
model:h3                    0.010               0.605              0.059            0.243                  0.084       S2
model-v2:h3                 0.067               0.463              0.021            0.255                  0.195       S3
model:h3                    0.006               0.227              0.009            0.564                  0.194       S3
model-v2:h3                 0.072               0.346              0.076            0.357                  0.149       S4
model:h3                    0.018               0.205              0.050            0.467                  0.260       S4
model-v2:h3                 0.061               0.618              0.054            0.170                  0.098       S5
model:h3                    0.010               0.494              0.031            0.310                  0.155       S5
```

## Reading

- **Q1 does not hold:** v2 ties the frozen planner in S1 (+0.0), S2 (−2.2) and S5 (−0.2). In the flagged scenarios it
  beats it: S3 range asymmetry **+6.8 points** [+1.8, +12.0] (77.2% against 70.5% wins) and S4 Blue weaker +1.5
  [+0.3, +3.0].
- **Q2 does not hold:** v2 ties the best fixed intent in S1, S2, S5 (as the frozen planner does) and beats it in S3
  (+24.2).
- Both planners stay far below the matched ceiling (oracle +9 to +38 points over best fixed) in S1, S2, S4, S5; in S3
  v2 reaches 64% of it.
- **v2 decides differently:** it picks advance/focus more and hold/focus less in every scenario (S1 0.78 / 0.15
  against 0.62 / 0.33), and advance/nearest more (0.06-0.07 against 0.01-0.02): it no longer scores advance and hold
  the same. Where the choice matters most (S3, where one side outranges the other), that helps; elsewhere the better
  margin prediction does not change the outcome.
- As expected in the plan (mostly ties; a clear Q1 win would be a surprise). The S3 gain is in a flagged scenario.
