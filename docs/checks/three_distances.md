# Front, centre and back distances (descriptive, 26 Nov 2026)

Script: `experiments/checks/three_distances.py`. Marine train battles (exp06 train_0, first 1,000). Each alive unit's reach margin = distance to its nearest enemy − 5.75; per side and step front = smallest, centre = median, back = largest margin. Counted units with margin ≤ 0 equal the typed reach column (largest difference 0.000). Fitted maps on half the battles, R² on the other half.

## Share in reach from the points (R²)

```
side                                            blue        red
steps                                      85544.000  85544.000
centroid distance d (binned)                   0.711      0.719
centre margin only (binned)                    0.907      0.889
front, centre, back: interpolated, no fit      0.962      0.957
front, centre, back: binned 3-D map            0.956      0.956
```

Reference (all 6,000 battles, `reach_shape.md`): frozen closure 0.882 (Blue), 0.799 (Red).

## How the points move: median rate of the margin (map units per second) by margin zone

Two walking speeds (both sides closing) = −6.3; one = −3.15.

```
zone                  < −1 (deep in reach)  −1 to 0  0 to 1  1 to 3  > 3 (far)
side movement point                                                           
blue advance  back                    0.00     0.00   -0.15   -1.51      -5.77
              centre                  0.29    -0.01   -0.83   -3.21      -6.11
              front                   0.45     0.00   -1.87   -5.25      -6.23
     hold     back                    0.00     0.00   -0.14   -0.13      -3.15
              centre                  0.29    -0.01   -0.62   -0.04      -3.14
              front                   0.44     0.00   -0.18   -0.04      -3.15
     withdraw back                     NaN     0.25    0.30    0.02      -3.15
              centre                   NaN     0.23    0.16    0.00      -3.14
              front                   3.06     0.05    0.38   -0.00      -3.15
red  advance  back                    0.31     0.00   -0.19   -1.19      -5.94
              centre                  0.41    -0.01   -0.42   -2.36      -6.16
              front                   0.45     0.00   -1.87   -5.25      -6.23
     hold     back                     NaN     0.00   -0.17   -0.15      -3.11
              centre                  0.42    -0.01   -0.34   -0.02      -3.13
              front                   0.44     0.00   -0.18   -0.04      -3.15
     withdraw back                     NaN     0.22    0.29    0.07      -2.98
              centre                   NaN     0.17    0.17    0.01      -3.14
              front                   3.06     0.05    0.38   -0.00      -3.15
```

Figure: `figures/three_distances.png`.

## What it says

- **Three points carry the share in reach almost fully:** interpolating between them with no fitted numbers gives
  R² 0.96 for both sides, against 0.88 (Blue) and 0.80 (Red) for the frozen closure. The centre margin alone gives
  0.91 / 0.89; centroid distance alone 0.71 / 0.72.
- **The points move by the game's walking rule:** far from reach (margin > 3) they close at about two walking speeds
  under advance (−6.1 to −6.2; both sides walk) and one under hold (−3.1; only Red walks); in reach (margin ≤ 0) they
  stop (rate 0.00 to −0.01). In between (0-3) the rate falls off, the back point earliest blocked. Under withdraw, Blue
  keeps the margins near 0-0.3 (the scripts stop at the withdraw radius).
- The front point is the same pair of units for both sides (smallest Blue-Red distance), so its rows agree.
- These are measured points, one step at a time. Whether the three points can be predicted forward (with deaths, which
  move the back and front points) is the next question.
