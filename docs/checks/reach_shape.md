# What the share in reach looks like (descriptive, 26 Nov 2026)

Script: `experiments/checks/reach_shape.py`. Marine train battles (exp06), 1022564 side-steps with both sides alive. R² of a binned map of the share fitted on half the battles, tested on the other half; ρ = 5.75; d is the distance to the type's front (centroid distance minus front offset). Reference: the frozen closure's formula.

## How much each variable explains

```
side                                 blue         red
steps                          511282.000  511282.000
d                                   0.700       0.712
(d-rho)/depth_own                   0.669       0.712
(d-rho-depth_opp)/depth_own         0.765       0.796
(d-rho)/(depth_own+depth_opp)       0.688       0.721
z closure                           0.885       0.809
2-D (d, depth_own)                  0.744       0.745
3-D (d, depth_own, depth_opp)       0.808       0.810
closure itself                      0.882       0.799
```

## Hysteresis: the share at the same distance (0.5 bins, 3-9) and own depth (tertiles), moving apart minus approaching

```
      cells  mean gap (apart − approaching)  largest gap
side                                                    
blue     22                          -0.023        0.219
red      22                           0.037        0.414
```

Figure: `figures/reach_shape.png`.

## Where the closure is wrong (train, both halves)

| distance band d | % of steps | Blue: share / closure | Red: share / closure | Red: % of the closure's squared error |
|---|---|---|---|---|
| < 5 | 5.5 | 0.45-0.76 / 0.54-0.78 | 0.37-0.71 / 0.64-0.86 | 42 |
| 5-7 | 76 | 0.28-0.94 / 0.30-0.92 | 0.28-0.93 / 0.26-0.93 | 56 |
| > 7 | 19 | ≈ 0 / ≈ 0 | ≈ 0 / ≈ 0 | 2 |

The share is not monotone in d: it peaks at d ≈ 5.3-5.5 and falls when the centres come closer (0.4-0.6 at d ≈ 3-4),
which a Φ curve cannot do. Blue spreads out when close (depth 1.6-2.5), and the closure follows through its depth term;
Red stays compact (depth ≈ 0.4) and the closure stays high while only about half of Red can shoot.

## Candidate functions (fitted on half the battles, R² on the other half)

| function | fitted numbers | Blue | Red |
|---|---|---|---|
| Φ((ρ + depth_opp − d) / depth_own), no fitted numbers | 0 | 0.758 | 0.664 |
| the same × (1 − k·max(depth_opp − c0, 0)) | 2 | 0.758 | 0.811 |
| frozen closure | 3 | 0.882 | 0.799 |
| frozen closure × short-range drop (1 − c·Φ((d_low − d)/w)) | 3 + 3 | 0.882 | 0.828 |
| **frozen closure × (1 − k·max(depth_opp − c0, 0))** | 3 + 2 | 0.882 (k ≈ −0.1, no gain) | **0.900** (k 0.31, c0 0.67) |

- **Dropping the closure entirely costs Blue:** with no fitted numbers, Blue's R² falls from 0.88 to 0.76. The width and
  front-unit terms of the closure carry real information for Blue.
- **Red gains from one factor:** Red's share falls by about 0.31 per map unit of Blue's depth beyond 0.67, at every
  distance below about 7.4. A scattered Blue leaves Red units without a target in reach; the closure's front-unit term
  assumes the opposite (a deeper enemy has its front closer). R² 0.80 → 0.90, and the error at d < 5 halves
  (0.29 → 0.14).
- These are one-step fits on measured states. In rollouts the formation is held at its start value, so the gain there
  is untested.
