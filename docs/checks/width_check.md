# Width check: does formation shape explain what v2 misses? (val, exploratory)

Script: `experiments/checks/width_check.py`. Depth and width: standard deviation of a side's alive units along
and across the line between the two centroids (`states/geometry.py`). r = log((depth + 0.25)/(width + 0.25)):
positive = column, negative = line. Held-out: 2-fold by battle on val, refit on one half, R² on the other.

## Formations at the start

```
     army  battles  start depth (median)  start width (median)  start log(depth/width) IQR
  marines     1000                  0.68                  0.68                        0.27
marauders      500                  0.99                  0.98                        0.30
 stalkers      300                  1.07                  1.11                        0.30
    mixed     1000                  0.89                  0.89                        0.24
   triple      500                  1.03                  1.02                        0.27
```

## A. Spread rate s' (frozen v2 equation from train; residual on val)

```
     army           key   rows  frozen R²  ρ(resid, r) all  ρ(resid, r) contact  ρ(resid, r0) all  held-out ΔR² +r  held-out ΔR² +r0  held-out R² base
  marines   blue marine  75110      0.222           -0.069               -0.080            -0.022            0.028             0.004             0.219
  marines    red marine  75110      0.227           -0.017                0.013            -0.028            0.003             0.003             0.227
marauders blue marauder  64445      0.198           -0.022                0.019            -0.004            0.006             0.000             0.196
marauders  red marauder  64445      0.205           -0.069                0.006            -0.026            0.024             0.003             0.204
 stalkers  blue stalker  71145      0.140           -0.016                0.022             0.011            0.002             0.000             0.140
 stalkers   red stalker  71145      0.130           -0.059                0.014            -0.014            0.016             0.000             0.129
    mixed   blue marine 103970      0.198           -0.025               -0.014            -0.010            0.018             0.003             0.196
    mixed blue marauder 113506      0.179           -0.043               -0.033            -0.008            0.008             0.000             0.178
    mixed    red marine  91550      0.221           -0.040               -0.064            -0.002            0.018             0.001             0.219
    mixed  red marauder 118062      0.137           -0.022                0.007            -0.011            0.001             0.000             0.135
   triple   blue marine  57876      0.218           -0.033               -0.019            -0.024            0.025             0.001             0.214
   triple blue marauder  68800      0.192           -0.022               -0.000             0.009            0.010             0.000             0.188
   triple  blue stalker  70358      0.156           -0.049               -0.022             0.014            0.012             0.000             0.154
   triple    red marine  48250      0.224           -0.049               -0.137            -0.010            0.029             0.002             0.222
   triple  red marauder  68262      0.152           -0.037                0.003             0.007           -0.002             0.000             0.148
   triple   red stalker  72615      0.132           -0.066               -0.036             0.006            0.002             0.000             0.132
```

## B. Health: damage taken against enemy units in reach (single-type armies)

```
     army side (damage taken)  rows  R² a·reach  ρ(resid, enemy/own width)  ρ(resid, enemy depth/width)  held-out ΔR² +width ratio  held-out ΔR² +enemy depth/width
  marines                blue 61972       0.652                      0.024                       -0.072                      0.000                            0.014
  marines                 red 61972       0.612                     -0.053                       -0.010                     -0.000                            0.007
marauders                blue 49234       0.314                     -0.057                       -0.009                      0.004                            0.015
marauders                 red 49234       0.379                     -0.000                       -0.022                      0.000                            0.011
 stalkers                blue 53237       0.183                     -0.039                       -0.032                      0.007                            0.011
 stalkers                 red 53237       0.256                      0.059                       -0.069                      0.009                            0.026
```

## Reading (Claude, 27 Nov)

- **Spawns are round blobs.** At the start depth ≈ width in every army (median ratio 1.0, IQR of log ratio about
  0.27), so the start shape hardly varies between battles: as a fixed input (r0) it adds nothing (ΔR² ≤ 0.004).
- **Spread rate:** the shape as it changes over time adds 0.00-0.03 held-out R² on a base of 0.13-0.23; correlations
  with the v2 residual are |ρ| < 0.08 (one 0.14, triple red marine in contact). Part of even that may run the other
  way (the shape changes because the spread closes), and a state would need its own equation.
- **Health:** the width ratio between the sides adds nothing beyond units in reach (ΔR² ≤ 0.009); the enemy's
  depth/width adds 0.01-0.03.
- **Verdict:** no width state. The missing axis is not what limits v2 in these battles. The s' equation explains only
  13-23% of the measured step-to-step rate, so most of what it misses is noise in s (the spread is max − min of the
  margins and jumps when a front or back unit dies), not shape.
- **Scope:** this holds for the spawns in our samplers. Armies that start as lines, concaves or columns would vary
  far more in shape, and the answer could differ there.
