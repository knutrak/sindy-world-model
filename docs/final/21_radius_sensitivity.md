# Withdraw margin: rollout error by margin (exp19)

exp19 is the exp17 design (hold) with each side's withdraw radius = largest reach + a margin drawn per battle from
U[1, 3]. One model (physical block, all four rates, one-fit thresholds and sign rule) is fitted on exp19 train and
rolled out on exp19 val from every 8th step (models.one_fit.OneFit.simulate, each side's own radius). The errors are
scored per side and grouped by that side's margin: centre error (mean absolute error of the side's centres, map
units) and health error (side health as a share of its start health), at 4 and 8 s, for all starts and for starts
where the side withdraws at some point within the horizon. 95 % intervals: bootstrap over battles.
Figure: docs/final/21_radius_sensitivity.png.

## centre error at 4 s, all starts

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 7232 | 0.4252 | 0.4093 | 0.4417 |
| 1.5-2.0 | 6619 | 0.476 | 0.4415 | 0.5262 |
| 2.0-2.5 | 6979 | 0.4823 | 0.4614 | 0.5058 |
| 2.5-3.0 | 6470 | 0.5204 | 0.4976 | 0.5427 |

## centre error at 4 s, starts where the side withdraws

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 3398 | 0.4669 | 0.4434 | 0.4892 |
| 1.5-2.0 | 2948 | 0.5433 | 0.5064 | 0.5883 |
| 2.0-2.5 | 3345 | 0.5834 | 0.5529 | 0.6144 |
| 2.5-3.0 | 3100 | 0.6657 | 0.6372 | 0.6962 |

## health error at 4 s, all starts

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 7284 | 0.036 | 0.0344 | 0.0377 |
| 1.5-2.0 | 6661 | 0.0356 | 0.0339 | 0.0372 |
| 2.0-2.5 | 7038 | 0.0354 | 0.0338 | 0.0372 |
| 2.5-3.0 | 6521 | 0.036 | 0.0342 | 0.0378 |

## health error at 4 s, starts where the side withdraws

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 3412 | 0.0374 | 0.0349 | 0.0399 |
| 1.5-2.0 | 2958 | 0.0386 | 0.0363 | 0.0412 |
| 2.0-2.5 | 3364 | 0.0373 | 0.0352 | 0.0397 |
| 2.5-3.0 | 3123 | 0.0382 | 0.0355 | 0.0409 |

## centre error at 8 s, all starts

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 5645 | 0.4089 | 0.3907 | 0.4296 |
| 1.5-2.0 | 5135 | 0.4698 | 0.4309 | 0.5182 |
| 2.0-2.5 | 5477 | 0.4725 | 0.4457 | 0.5017 |
| 2.5-3.0 | 5077 | 0.5138 | 0.4875 | 0.5417 |

## centre error at 8 s, starts where the side withdraws

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 3715 | 0.4313 | 0.4089 | 0.454 |
| 1.5-2.0 | 3278 | 0.4861 | 0.4548 | 0.523 |
| 2.0-2.5 | 3689 | 0.5202 | 0.4912 | 0.5494 |
| 2.5-3.0 | 3410 | 0.5815 | 0.5521 | 0.6123 |

## health error at 8 s, all starts

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 5696 | 0.0526 | 0.05 | 0.0553 |
| 1.5-2.0 | 5177 | 0.0521 | 0.0494 | 0.0552 |
| 2.0-2.5 | 5534 | 0.0499 | 0.047 | 0.0527 |
| 2.5-3.0 | 5127 | 0.0509 | 0.0483 | 0.0538 |

## health error at 8 s, starts where the side withdraws

| bin | rows | mean | lo | hi |
|---|---|---|---|---|
| 1.0-1.5 | 3742 | 0.0532 | 0.0498 | 0.0565 |
| 1.5-2.0 | 3298 | 0.0527 | 0.0497 | 0.0564 |
| 2.0-2.5 | 3724 | 0.0495 | 0.0466 | 0.0526 |
| 2.5-3.0 | 3439 | 0.0508 | 0.0475 | 0.0541 |

## Centre error at 8 s against persistence (centre kept at its start value), all starts

```
            centre error  centre persistence  model / persistence
bin                                                              
[1.0, 1.5)         0.409               1.138                0.359
[1.5, 2.0)         0.470               1.187                0.396
[2.0, 2.5)         0.472               1.190                0.397
[2.5, 3.0)         0.514               1.344                0.382
```

## Centre error at 8 s against persistence (centre kept at its start value), side withdraws

```
            centre error  centre persistence  model / persistence
bin                                                              
[1.0, 1.5)         0.431               1.186                0.364
[1.5, 2.0)         0.486               1.235                0.394
[2.0, 2.5)         0.520               1.295                0.402
[2.5, 3.0)         0.581               1.464                0.397
```

## Centre error at 8 s by army and margin (all starts)

```
bin        [1.0, 1.5)  [1.5, 2.0)  [2.0, 2.5)  [2.5, 3.0)
army                                                     
marauders       0.367       0.405       0.459       0.484
marines         0.421       0.484       0.439       0.477
mixed           0.419       0.438       0.476       0.522
stalkers        0.396       0.417       0.466       0.484
triple          0.454       0.601       0.514       0.574
```

