# Bigger battles: v2 against the own pipeline outside the training sizes: results

Plan: `34_v2_bigger_plan.md`. Script: `experiments/generalisation/v2_bigger.py` (the blind test's evaluation).
Data: exp16 (seeds 63 x00 000 +), 500 battles per set. Frozen models unchanged.

## Rules

- **G1 (primary, margin better at 2 s and 4 s in the largest sets, both armies): not met** {"marines_big": false, "marauders_big": true}
- **G2 (v2's margin R² gain at 4 s larger in the largest set than in control): not met** {"marines": false, "marauders": true}
- **G3 (health ≤ 1.05 × own at 2 s, ≤ 1.10 × own at 4 s, largest sets): met** {"marines_big": true, "marauders_big": true}
- **G4 (stable): met**

## Summary

```
                    own margin R²  v2 margin R²  oracle margin R²  own health error  v2 health ratio  own reach bias B  v2 reach bias B
set            h                                                                                                                       
marines_ctrl   1.0          0.403         0.443             0.456             0.016            0.999             0.237           -0.003
               2.0          0.325         0.445             0.510             0.027            1.008             0.365            0.057
               4.0         -0.110         0.110             0.328             0.052            1.030             0.399            0.012
               8.0         -1.231        -1.079             0.098             0.093            1.063             0.133           -0.223
marines_mid    1.0          0.481         0.514             0.545             0.029            0.925             1.538            0.599
               2.0          0.391         0.487             0.604             0.060            0.899             1.916            0.730
               4.0          0.042         0.146             0.469             0.118            0.945             1.447            0.237
               8.0         -0.696        -1.035            -0.001             0.188            1.057            -0.033           -1.379
marines_big    1.0          0.552         0.573             0.630             0.046            0.856             3.312            1.324
               2.0          0.444         0.509             0.694             0.104            0.837             4.093            1.639
               4.0          0.019         0.088             0.608             0.214            0.884             3.041            0.910
               8.0         -0.627        -1.138             0.194             0.314            1.024            -0.456           -2.462
marauders_ctrl 1.0          0.378         0.381             0.372             0.011            1.031             0.247           -0.130
               2.0          0.399         0.446             0.479             0.020            1.051             0.347           -0.269
               4.0          0.204         0.425             0.488             0.037            1.025             0.352           -0.277
               8.0         -0.269         0.231             0.324             0.067            0.944             0.141           -0.028
marauders_big  1.0          0.405         0.413             0.412             0.015            1.006             0.694           -0.008
               2.0          0.391         0.482             0.517             0.028            0.976             0.969           -0.144
               4.0          0.125         0.444             0.532             0.057            0.910             0.932           -0.185
               8.0         -0.349         0.203             0.332             0.103            0.847             0.372           -0.091
```

## All numbers

```
          army  model   h  battles  starts  health error  margin R²  reach bias B  reach bias R  not finite            set  health ratio         health 95%         margin 95%
  marines_ctrl    own 1.0      500    4781        0.0157     0.4031        0.2365        0.1684         0.0   marines_ctrl           NaN                NaN                NaN
  marines_ctrl    own 2.0      500    4281        0.0273     0.3250        0.3654        0.2676         0.0   marines_ctrl           NaN                NaN                NaN
  marines_ctrl    own 4.0      495    3282        0.0518    -0.1101        0.3994        0.3237         0.0   marines_ctrl           NaN                NaN                NaN
  marines_ctrl    own 8.0      273    1567        0.0931    -1.2306        0.1332        0.8244         0.0   marines_ctrl           NaN                NaN                NaN
  marines_ctrl     v2 1.0      500    4781        0.0157     0.4432       -0.0034        0.2320         0.0   marines_ctrl        0.9986 [-0.0003, +0.0003] [-0.0015, -0.0007]
  marines_ctrl     v2 2.0      500    4281        0.0275     0.4451        0.0565        0.3652         0.0   marines_ctrl        1.0080 [-0.0008, +0.0011] [-0.0051, -0.0019]
  marines_ctrl     v2 4.0      495    3282        0.0534     0.1103        0.0118        0.5654         0.0   marines_ctrl        1.0305 [-0.0008, +0.0039] [-0.0112, -0.0023]
  marines_ctrl     v2 8.0      273    1567        0.0990    -1.0786       -0.2230        0.7023         0.0   marines_ctrl        1.0628 [+0.0007, +0.0107] [-0.0123, +0.0052]
  marines_ctrl oracle 1.0      500    4781        0.0149     0.4564       -0.1067        0.1529         0.0   marines_ctrl        0.9497 [-0.0011, -0.0004] [-0.0023, -0.0010]
  marines_ctrl oracle 2.0      500    4281        0.0230     0.5097       -0.0830        0.2220         0.0   marines_ctrl        0.8409 [-0.0054, -0.0033] [-0.0083, -0.0041]
  marines_ctrl oracle 4.0      495    3282        0.0375     0.3276       -0.1113        0.2673         0.0   marines_ctrl        0.7246 [-0.0173, -0.0113] [-0.0253, -0.0136]
  marines_ctrl oracle 8.0      273    1567        0.0535     0.0976       -0.1054        0.3225         0.0   marines_ctrl        0.5743 [-0.0520, -0.0293] [-0.0753, -0.0451]
   marines_mid    own 1.0      500    6334        0.0292     0.4813        1.5381        1.0614         0.0    marines_mid           NaN                NaN                NaN
   marines_mid    own 2.0      500    5834        0.0601     0.3906        1.9156        1.2845         0.0    marines_mid           NaN                NaN                NaN
   marines_mid    own 4.0      500    4834        0.1179     0.0420        1.4466        0.8585         0.0    marines_mid           NaN                NaN                NaN
   marines_mid    own 8.0      433    2864        0.1876    -0.6960       -0.0325        0.7536         0.0    marines_mid           NaN                NaN                NaN
   marines_mid     v2 1.0      500    6334        0.0270     0.5140        0.5991        1.0907         0.0    marines_mid        0.9246 [-0.0027, -0.0017] [-0.0025, -0.0011]
   marines_mid     v2 2.0      500    5834        0.0540     0.4871        0.7300        1.5868         0.0    marines_mid        0.8993 [-0.0078, -0.0044] [-0.0074, -0.0027]
   marines_mid     v2 4.0      500    4834        0.1114     0.1462        0.2369        1.6091         0.0    marines_mid        0.9447 [-0.0099, -0.0031] [-0.0121, -0.0002]
   marines_mid     v2 8.0      433    2864        0.1983    -1.0349       -1.3787        0.5502         0.0    marines_mid        1.0568 [+0.0037, +0.0173] [+0.0114, +0.0416]
   marines_mid oracle 1.0      500    6334        0.0246     0.5447       -0.3664        0.1503         0.0    marines_mid        0.8439 [-0.0052, -0.0039] [-0.0039, -0.0018]
   marines_mid oracle 2.0      500    5834        0.0396     0.6043       -0.2775        0.3904         0.0    marines_mid        0.6597 [-0.0224, -0.0187] [-0.0164, -0.0100]
   marines_mid oracle 4.0      500    4834        0.0677     0.4688       -0.2482        0.8075         0.0    marines_mid        0.5745 [-0.0549, -0.0456] [-0.0450, -0.0307]
   marines_mid oracle 8.0      433    2864        0.1175    -0.0005       -0.4203        1.2352         0.0    marines_mid        0.6261 [-0.0846, -0.0582] [-0.0965, -0.0595]
   marines_big    own 1.0      500    7981        0.0456     0.5519        3.3124        2.3381         0.0    marines_big           NaN                NaN                NaN
   marines_big    own 2.0      500    7481        0.1039     0.4436        4.0934        2.8913         0.0    marines_big           NaN                NaN                NaN
   marines_big    own 4.0      500    6481        0.2138     0.0192        3.0413        2.1015         0.0    marines_big           NaN                NaN                NaN
   marines_big    own 8.0      491    4484        0.3138    -0.6272       -0.4563        0.8940         0.0    marines_big           NaN                NaN                NaN
   marines_big     v2 1.0      500    7981        0.0390     0.5727        1.3237        2.0948         0.0    marines_big        0.8556 [-0.0074, -0.0059] [-0.0025, -0.0008]
   marines_big     v2 2.0      500    7481        0.0870     0.5090        1.6388        2.9931         0.0    marines_big        0.8374 [-0.0192, -0.0146] [-0.0073, -0.0015]
   marines_big     v2 4.0      500    6481        0.1889     0.0881        0.9101        3.1274         0.0    marines_big        0.8838 [-0.0296, -0.0203] [-0.0104, +0.0095]
   marines_big     v2 8.0      491    4484        0.3214    -1.1377       -2.4617        0.3279         0.0    marines_big        1.0244 [-0.0002, +0.0151] [+0.0409, +0.0853]
   marines_big oracle 1.0      500    7981        0.0309     0.6298       -0.4419        0.2151         0.0    marines_big        0.6770 [-0.0156, -0.0138] [-0.0056, -0.0034]
   marines_big oracle 2.0      500    7481        0.0493     0.6938       -0.3577        0.4946         0.0    marines_big        0.4748 [-0.0573, -0.0516] [-0.0263, -0.0190]
   marines_big oracle 4.0      500    6481        0.0836     0.6075       -0.3422        0.9809         0.0    marines_big        0.3910 [-0.1370, -0.1239] [-0.0839, -0.0631]
   marines_big oracle 8.0      491    4484        0.1553     0.1942       -0.6548        1.8481         0.0    marines_big        0.4949 [-0.1718, -0.1457] [-0.1597, -0.1110]
marauders_ctrl    own 1.0      500    8166        0.0113     0.3777        0.2473        0.1522         0.0 marauders_ctrl           NaN                NaN                NaN
marauders_ctrl    own 2.0      500    7666        0.0196     0.3990        0.3467        0.2383         0.0 marauders_ctrl           NaN                NaN                NaN
marauders_ctrl    own 4.0      500    6666        0.0374     0.2040        0.3516        0.2736         0.0 marauders_ctrl           NaN                NaN                NaN
marauders_ctrl    own 8.0      481    4676        0.0673    -0.2687        0.1406        0.2153         0.0 marauders_ctrl           NaN                NaN                NaN
marauders_ctrl     v2 1.0      500    8166        0.0117     0.3812       -0.1296        0.0084         0.0 marauders_ctrl        1.0309 [+0.0002, +0.0004] [-0.0003, -0.0000]
marauders_ctrl     v2 2.0      500    7666        0.0206     0.4462       -0.2691       -0.0271         0.0 marauders_ctrl        1.0508 [+0.0006, +0.0013] [-0.0019, -0.0008]
marauders_ctrl     v2 4.0      500    6666        0.0383     0.4252       -0.2768       -0.0241         0.0 marauders_ctrl        1.0251 [-0.0001, +0.0020] [-0.0076, -0.0044]
marauders_ctrl     v2 8.0      481    4676        0.0635     0.2306       -0.0281        0.2030         0.0 marauders_ctrl        0.9442 [-0.0067, -0.0007] [-0.0216, -0.0128]
marauders_ctrl oracle 1.0      500    8166        0.0120     0.3716       -0.2169       -0.1164         0.0 marauders_ctrl        1.0611 [+0.0005, +0.0008] [-0.0001, +0.0004]
marauders_ctrl oracle 2.0      500    7666        0.0191     0.4792       -0.1641       -0.0354         0.0 marauders_ctrl        0.9716 [-0.0010, -0.0001] [-0.0024, -0.0010]
marauders_ctrl oracle 4.0      500    6666        0.0306     0.4885       -0.0851        0.0748         0.0 marauders_ctrl        0.8190 [-0.0080, -0.0056] [-0.0101, -0.0060]
marauders_ctrl oracle 8.0      481    4676        0.0490     0.3241        0.0025        0.2146         0.0 marauders_ctrl        0.7281 [-0.0214, -0.0151] [-0.0283, -0.0171]
 marauders_big    own 1.0      500    9700        0.0152     0.4052        0.6939        0.4970         0.0  marauders_big           NaN                NaN                NaN
 marauders_big    own 2.0      500    9200        0.0280     0.3908        0.9690        0.7133         0.0  marauders_big           NaN                NaN                NaN
 marauders_big    own 4.0      500    8200        0.0570     0.1250        0.9316        0.7017         0.0  marauders_big           NaN                NaN                NaN
 marauders_big    own 8.0      500    6200        0.1027    -0.3487        0.3719        0.3467         0.0  marauders_big           NaN                NaN                NaN
 marauders_big     v2 1.0      500    9700        0.0153     0.4134       -0.0080        0.1791         0.0  marauders_big        1.0057 [-0.0002, +0.0003] [-0.0008, -0.0002]
 marauders_big     v2 2.0      500    9200        0.0274     0.4820       -0.1445        0.2274         0.0  marauders_big        0.9761 [-0.0015, +0.0001] [-0.0036, -0.0015]
 marauders_big     v2 4.0      500    8200        0.0518     0.4437       -0.1845        0.2545         0.0  marauders_big        0.9100 [-0.0077, -0.0031] [-0.0147, -0.0078]
 marauders_big     v2 8.0      500    6200        0.0871     0.2029       -0.0907        0.3966         0.0  marauders_big        0.8474 [-0.0210, -0.0106] [-0.0353, -0.0214]
 marauders_big oracle 1.0      500    9700        0.0159     0.4125       -0.4209       -0.2408         0.0  marauders_big        1.0472 [+0.0003, +0.0010] [-0.0007, +0.0002]
 marauders_big oracle 2.0      500    9200        0.0257     0.5169       -0.3286       -0.1154         0.0  marauders_big        0.9171 [-0.0034, -0.0014] [-0.0043, -0.0017]
 marauders_big oracle 4.0      500    8200        0.0418     0.5322       -0.1565        0.1294         0.0  marauders_big        0.7341 [-0.0180, -0.0127] [-0.0189, -0.0108]
 marauders_big oracle 8.0      500    6200        0.0673     0.3321        0.0459        0.4212         0.0  marauders_big        0.6551 [-0.0416, -0.0303] [-0.0462, -0.0289]
```

## Reading (Claude, 27 Nov)

- **Marauders, 15-18 per side (1.3× the training maximum): v2 holds and its lead grows.** Margin R² at 4 s own 0.13 →
  v2 0.44 (control 0.20 → 0.43), at 8 s −0.35 → 0.20; health error 9-15% below own at 4-8 s.
- **Marines, 36-44 per side (3×): v2 better only at short horizons.** Margin R² at 2 s 0.44 → 0.51 (better), at 4 s
  0.02 → 0.09 (interval crosses 0, so G1 missed), at 8 s −0.63 → −1.14 (worse). v2's margin gain at 4 s shrinks with
  size: control +0.22, mid +0.10, big +0.07 (G2 missed).
- **Health went the other way from the expectation:** v2's health error is 12-16% *below* own for big marines at
  1-4 s (G3 met), because the own closure puts 3-4 too many Blue units in reach (v2 1-1.6).
- **Both models over-predict reach in big marine battles** (Red units in reach +2-3 for both at 2-4 s), while the oracle
  (measured centre and spread) reaches margin R² 0.61 at 4 s. So the form still describes the battle; what fails is
  predicting how the points move in a deep formation, most likely the spread closing too fast (its rate was fitted on
  6-14 units).
- **Expectation (34) against outcome:** G1 expected to hold in both: held for marauders, missed for marines at 4 s. G2
  expected for marines: missed. G3 expected missed for marines: met. G4 met.
