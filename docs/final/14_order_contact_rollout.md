# Rollouts on val with hold's contact at the order limit

Same starts and rollout as experiments/final/one_fit_rollout.py (every 8th step, 8 s, both sides' real intents), for
  current      the one fit (physical block), team contact K from the units in reach,
  rule only    the same coefficients, K from the units that can be ordered to attack (margin < 6 - rho),
  rule + refit as rule only, with the centre rate refitted on train with K at the order limit (front_distance <= 6,
               experiments/final/order_contact.py); the other rates are the one fit's.
Scores per army and horizon: side health error and margin R² (as one_fit_rollout.py), and the centre error (mean
absolute error of the predicted centre of every (side, type), map units), on all starts and on starts where one side
withdraws and the other holds. Marauders and stalkers are the control: reach = order limit, so nothing should change.
Train and val only.

Refitted centre: -0.361·walk_own_adv, +0.238·walk_own_adv*K, -0.073·walk_own_hold, +0.287·walk_own_wd, -0.390·walk_opp_adv, +0.274·walk_opp_adv*K, -0.066·walk_opp_hold, +0.251·walk_opp_wd, -0.200·wd_in_own, -0.211·wd_in_opp, +0.169·contact, +0.637·D_opp*l, -0.082·1

## health error

```
h                         1.0    2.0    4.0    8.0
army      variant                                 
marines   current       0.019  0.033  0.056  0.076
          rule only     0.020  0.034  0.059  0.081
          rule + refit  0.020  0.034  0.059  0.081
marauders current       0.014  0.022  0.035  0.051
          rule only     0.014  0.022  0.035  0.051
          rule + refit  0.014  0.022  0.035  0.050
stalkers  current       0.011  0.016  0.024  0.037
          rule only     0.011  0.016  0.024  0.037
          rule + refit  0.011  0.016  0.024  0.036
mixed     current       0.014  0.024  0.038  0.055
          rule only     0.014  0.024  0.039  0.056
          rule + refit  0.014  0.024  0.039  0.055
triple    current       0.012  0.020  0.031  0.046
          rule only     0.012  0.020  0.031  0.046
          rule + refit  0.012  0.019  0.031  0.045
```

## margin R²

```
h                         1.0    2.0    4.0    8.0
army      variant                                 
marines   current       0.536  0.528  0.498  0.440
          rule only     0.528  0.513  0.479  0.430
          rule + refit  0.527  0.511  0.474  0.421
marauders current       0.407  0.453  0.456  0.428
          rule only     0.407  0.453  0.456  0.428
          rule + refit  0.408  0.459  0.475  0.469
stalkers  current       0.358  0.471  0.543  0.558
          rule only     0.358  0.471  0.543  0.558
          rule + refit  0.360  0.476  0.554  0.571
mixed     current       0.497  0.528  0.528  0.500
          rule only     0.494  0.522  0.522  0.497
          rule + refit  0.494  0.524  0.531  0.517
triple    current       0.428  0.506  0.538  0.529
          rule only     0.427  0.505  0.537  0.529
          rule + refit  0.430  0.510  0.549  0.544
```

## centre error

```
h                         1.0    2.0    4.0    8.0
army      variant                                 
marines   current       0.325  0.390  0.396  0.393
          rule only     0.338  0.411  0.421  0.420
          rule + refit  0.336  0.412  0.433  0.429
marauders current       0.357  0.452  0.477  0.469
          rule only     0.357  0.452  0.477  0.470
          rule + refit  0.357  0.454  0.483  0.475
stalkers  current       0.384  0.479  0.504  0.490
          rule only     0.384  0.480  0.504  0.491
          rule + refit  0.384  0.482  0.510  0.495
mixed     current       0.360  0.445  0.465  0.458
          rule only     0.363  0.451  0.472  0.465
          rule + refit  0.360  0.447  0.474  0.466
triple    current       0.384  0.474  0.491  0.483
          rule only     0.384  0.475  0.492  0.484
          rule + refit  0.382  0.473  0.492  0.483
```

## centre error, wd vs hold starts

```
h                         1.0    2.0    4.0    8.0
army      variant                                 
marines   current       0.414  0.520  0.507  0.416
          rule only     0.414  0.536  0.538  0.443
          rule + refit  0.403  0.529  0.545  0.453
marauders current       0.496  0.589  0.540  0.451
          rule only     0.496  0.589  0.542  0.453
          rule + refit  0.498  0.594  0.548  0.461
stalkers  current       0.576  0.657  0.563  0.506
          rule only     0.576  0.658  0.563  0.507
          rule + refit  0.576  0.652  0.558  0.512
mixed     current       0.477  0.583  0.549  0.483
          rule only     0.477  0.587  0.555  0.494
          rule + refit  0.469  0.576  0.552  0.491
triple    current       0.483  0.568  0.516  0.480
          rule only     0.483  0.569  0.517  0.482
          rule + refit  0.478  0.558  0.512  0.484
```

Starts per army (all, wd vs hold): {'marauders': {'starts': 22013, 'wd vs hold starts': 2891}, 'marines': {'starts': 12302, 'wd vs hold starts': 1706}, 'mixed': {'starts': 18756, 'wd vs hold starts': 2531}, 'stalkers': {'starts': 30317, 'wd vs hold starts': 3842}, 'triple': {'starts': 22321, 'wd vs hold starts': 2716}}
Non-finite rollouts (largest share): 0.0000

## Reading (30 Nov)

- Control works: for marauders and stalkers "rule only" is identical to "current" (reach = order limit).
- Marines get worse, not better, at every horizon: health error at 8 s 0.076 -> 0.081, margin R² 0.440 -> 0.421-0.430,
  centre error 0.393 -> 0.420-0.429, and also on the starts where one side withdraws and the other holds
  (0.416 -> 0.443-0.453 at 8 s). Mixed and three types: no change worth mentioning.
- The refit moves the shared coefficients a little, which helps marauders and stalkers in margin R² at 8 s
  (0.428 -> 0.469, 0.558 -> 0.571) but not their centre error.
- Caveat: here K at the order limit is used in every term that takes K, including the jam term of advance
  (walk_*_adv*K), which is about units blocking each other in reach and arguably should keep the reach. One-step, the
  hold-only variant was no better than this one (order_contact.py), so it is unlikely to change the verdict.
- Verdict: no improvement, so no reason to change the final model or collect again. The order limit stays a
  described limitation: it explains the marines' withdraw plateau, but correcting it does not make the predictions
  better.
