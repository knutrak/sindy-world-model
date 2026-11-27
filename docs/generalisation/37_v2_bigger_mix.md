# Bigger battles: v2 against the own pipeline outside the training sizes: results

Plan: `36_v2_bigger_mix_plan.md`. Script: `experiments/generalisation/v2_bigger.py` (the blind test's evaluation).
Data: exp16 (seeds 63 x00 000 +), 500 battles per set. Frozen models unchanged.

## Rules

- **G1 (primary, margin better at 2 s and 4 s in the largest sets, both armies): met** {"mixed_big": true, "triple_big": true}
- **G2 (v2's margin R² gain at 4 s larger in the largest set than in control): not met** {"mixed": false, "triple": true}
- **G3 (health ≤ 1.05 × own at 2 s, ≤ 1.10 × own at 4 s, largest sets): met** {"mixed_big": true, "triple_big": true}
- **G4 (stable): met**

## Summary

```
                 own margin R²  v2 margin R²  oracle margin R²  own health error  v2 health ratio  own reach bias B  v2 reach bias B
set         h                                                                                                                       
mixed_ctrl  1.0          0.400         0.432             0.478             0.020            0.987             0.244            0.075
            2.0          0.367         0.468             0.569             0.035            1.001             0.373            0.078
            4.0          0.056         0.356             0.543             0.067            0.984             0.418            0.107
            8.0         -0.526        -0.063             0.228             0.120            0.904             0.319            0.016
mixed_big   1.0          0.469         0.482             0.501             0.025            1.006             0.690            0.269
            2.0          0.454         0.503             0.582             0.046            1.028             0.997            0.291
            4.0          0.203         0.370             0.548             0.093            1.024             1.052            0.268
            8.0         -0.314        -0.154             0.190             0.170            0.974             0.587           -0.098
triple_ctrl 1.0          0.369         0.382             0.417             0.026            0.997             0.212            0.099
            2.0          0.391         0.444             0.546             0.042            1.020             0.312            0.156
            4.0          0.240         0.418             0.591             0.078            1.054             0.324            0.126
            8.0         -0.161         0.132             0.388             0.143            0.976             0.141           -0.083
triple_big  1.0          0.430         0.433             0.459             0.033            1.010             0.680            0.318
            2.0          0.436         0.494             0.575             0.057            1.031             0.994            0.460
            4.0          0.251         0.455             0.614             0.114            1.073             1.028            0.412
            8.0         -0.172         0.213             0.435             0.218            0.981             0.576            0.112
```

## All numbers

```
       army  model   h  battles  starts  health error  margin R²  reach bias B  reach bias R  not finite         set  health ratio         health 95%         margin 95%
 mixed_ctrl    own 1.0      500    7387        0.0202     0.3999        0.2441        0.2106         0.0  mixed_ctrl           NaN                NaN                NaN
 mixed_ctrl    own 2.0      500    6887        0.0354     0.3665        0.3734        0.3419         0.0  mixed_ctrl           NaN                NaN                NaN
 mixed_ctrl    own 4.0      500    5887        0.0673     0.0559        0.4180        0.3591         0.0  mixed_ctrl           NaN                NaN                NaN
 mixed_ctrl    own 8.0      461    3913        0.1200    -0.5263        0.3191        0.2791         0.0  mixed_ctrl           NaN                NaN                NaN
 mixed_ctrl     v2 1.0      500    7387        0.0199     0.4317        0.0754        0.2549         0.0  mixed_ctrl        0.9866 [-0.0006, +0.0000] [-0.0017, -0.0007]
 mixed_ctrl     v2 2.0      500    6887        0.0355     0.4676        0.0783        0.4148         0.0  mixed_ctrl        1.0010 [-0.0013, +0.0011] [-0.0063, -0.0024]
 mixed_ctrl     v2 4.0      500    5887        0.0662     0.3564        0.1075        0.4719         0.0  mixed_ctrl        0.9842 [-0.0049, +0.0020] [-0.0191, -0.0069]
 mixed_ctrl     v2 8.0      461    3913        0.1085    -0.0629        0.0162        0.4521         0.0  mixed_ctrl        0.9042 [-0.0186, -0.0045] [-0.0367, -0.0106]
 mixed_ctrl oracle 1.0      500    7387        0.0187     0.4778       -0.0419        0.1401         0.0  mixed_ctrl        0.9264 [-0.0019, -0.0011] [-0.0030, -0.0017]
 mixed_ctrl oracle 2.0      500    6887        0.0289     0.5694        0.0101        0.2314         0.0  mixed_ctrl        0.8164 [-0.0079, -0.0053] [-0.0107, -0.0063]
 mixed_ctrl oracle 4.0      500    5887        0.0464     0.5431        0.0627        0.3473         0.0  mixed_ctrl        0.6897 [-0.0249, -0.0176] [-0.0325, -0.0195]
 mixed_ctrl oracle 8.0      461    3913        0.0766     0.2283        0.0437        0.4591         0.0  mixed_ctrl        0.6385 [-0.0507, -0.0360] [-0.0668, -0.0374]
  mixed_big    own 1.0      500    9197        0.0247     0.4695        0.6895        0.5183         0.0   mixed_big           NaN                NaN                NaN
  mixed_big    own 2.0      500    8697        0.0457     0.4536        0.9973        0.7743         0.0   mixed_big           NaN                NaN                NaN
  mixed_big    own 4.0      500    7697        0.0927     0.2031        1.0523        0.8192         0.0   mixed_big           NaN                NaN                NaN
  mixed_big    own 8.0      497    5697        0.1698    -0.3145        0.5866        0.5908         0.0   mixed_big           NaN                NaN                NaN
  mixed_big     v2 1.0      500    9197        0.0249     0.4824        0.2691        0.5824         0.0   mixed_big        1.0060 [-0.0001, +0.0004] [-0.0013, -0.0004]
  mixed_big     v2 2.0      500    8697        0.0470     0.5030        0.2911        0.9291         0.0   mixed_big        1.0278 [+0.0002, +0.0023] [-0.0044, -0.0010]
  mixed_big     v2 4.0      500    7697        0.0950     0.3696        0.2683        1.0945         0.0   mixed_big        1.0243 [-0.0012, +0.0054] [-0.0145, -0.0040]
  mixed_big     v2 8.0      497    5697        0.1654    -0.1541       -0.0977        0.8988         0.0   mixed_big        0.9739 [-0.0119, +0.0023] [-0.0240, +0.0023]
  mixed_big oracle 1.0      500    9197        0.0246     0.5015       -0.1900        0.1516         0.0   mixed_big        0.9969 [-0.0005, +0.0004] [-0.0020, -0.0007]
  mixed_big oracle 2.0      500    8697        0.0397     0.5817       -0.0978        0.3017         0.0   mixed_big        0.8683 [-0.0074, -0.0047] [-0.0095, -0.0051]
  mixed_big oracle 4.0      500    7697        0.0668     0.5482        0.0323        0.5419         0.0   mixed_big        0.7199 [-0.0294, -0.0225] [-0.0325, -0.0201]
  mixed_big oracle 8.0      497    5697        0.1166     0.1898        0.0559        0.7951         0.0   mixed_big        0.6864 [-0.0616, -0.0446] [-0.0702, -0.0412]
triple_ctrl    own 1.0      500    9543        0.0260     0.3695        0.2123        0.2237         0.0 triple_ctrl           NaN                NaN                NaN
triple_ctrl    own 2.0      500    9043        0.0424     0.3913        0.3115        0.3532         0.0 triple_ctrl           NaN                NaN                NaN
triple_ctrl    own 4.0      500    8043        0.0776     0.2405        0.3238        0.3938         0.0 triple_ctrl           NaN                NaN                NaN
triple_ctrl    own 8.0      494    6043        0.1427    -0.1611        0.1407        0.2966         0.0 triple_ctrl           NaN                NaN                NaN
triple_ctrl     v2 1.0      500    9543        0.0259     0.3820        0.0987        0.2016         0.0 triple_ctrl        0.9975 [-0.0003, +0.0001] [-0.0012, -0.0005]
triple_ctrl     v2 2.0      500    9043        0.0432     0.4440        0.1559        0.4059         0.0 triple_ctrl        1.0198 [+0.0001, +0.0016] [-0.0043, -0.0015]
triple_ctrl     v2 4.0      500    8043        0.0817     0.4185        0.1264        0.4728         0.0 triple_ctrl        1.0539 [+0.0020, +0.0063] [-0.0131, -0.0048]
triple_ctrl     v2 8.0      494    6043        0.1393     0.1321       -0.0831        0.3451         0.0 triple_ctrl        0.9761 [-0.0083, +0.0014] [-0.0272, -0.0097]
triple_ctrl oracle 1.0      500    9543        0.0247     0.4169       -0.0096        0.0984         0.0 triple_ctrl        0.9537 [-0.0015, -0.0009] [-0.0021, -0.0012]
triple_ctrl oracle 2.0      500    9043        0.0361     0.5463        0.0547        0.1868         0.0 triple_ctrl        0.8513 [-0.0073, -0.0054] [-0.0091, -0.0055]
triple_ctrl oracle 4.0      500    8043        0.0545     0.5910        0.1696        0.3441         0.0 triple_ctrl        0.7027 [-0.0259, -0.0204] [-0.0279, -0.0177]
triple_ctrl oracle 8.0      494    6043        0.0898     0.3880        0.2457        0.5079         0.0 triple_ctrl        0.6292 [-0.0587, -0.0469] [-0.0589, -0.0365]
 triple_big    own 1.0      500   11948        0.0327     0.4301        0.6803        0.5553         0.0  triple_big           NaN                NaN                NaN
 triple_big    own 2.0      500   11448        0.0571     0.4355        0.9938        0.8558         0.0  triple_big           NaN                NaN                NaN
 triple_big    own 4.0      500   10448        0.1137     0.2511        1.0281        0.9544         0.0  triple_big           NaN                NaN                NaN
 triple_big    own 8.0      500    8448        0.2176    -0.1720        0.5761        0.6876         0.0  triple_big           NaN                NaN                NaN
 triple_big     v2 1.0      500   11948        0.0331     0.4331        0.3180        0.4134         0.0  triple_big        1.0103 [+0.0000, +0.0006] [-0.0012, -0.0002]
 triple_big     v2 2.0      500   11448        0.0589     0.4940        0.4596        0.8015         0.0  triple_big        1.0313 [+0.0007, +0.0027] [-0.0063, -0.0024]
 triple_big     v2 4.0      500   10448        0.1220     0.4554        0.4124        0.9834         0.0  triple_big        1.0730 [+0.0054, +0.0111] [-0.0211, -0.0100]
 triple_big     v2 8.0      500    8448        0.2134     0.2128        0.1121        0.8203         0.0  triple_big        0.9811 [-0.0107, +0.0022] [-0.0521, -0.0264]
 triple_big oracle 1.0      500   11948        0.0324     0.4591       -0.1839        0.0299         0.0  triple_big        0.9893 [-0.0007, +0.0001] [-0.0020, -0.0007]
 triple_big oracle 2.0      500   11448        0.0497     0.5746       -0.0795        0.1617         0.0  triple_big        0.8706 [-0.0087, -0.0062] [-0.0112, -0.0068]
 triple_big oracle 4.0      500   10448        0.0796     0.6141        0.1163        0.4185         0.0  triple_big        0.7006 [-0.0373, -0.0309] [-0.0393, -0.0264]
 triple_big oracle 8.0      500    8448        0.1339     0.4352        0.3235        0.7508         0.0  triple_big        0.6153 [-0.0912, -0.0760] [-0.0918, -0.0617]
```

## Reading (Claude, 27 Nov)

- **v2 beats the own model on the margin in both bigger armies, at every horizon** (G1 met). Margin R² at 4 s: mixed
  0.20 → 0.37, three types 0.25 → 0.46; at 8 s mixed −0.31 → −0.15, three types −0.17 → 0.21.
- **The lead shrinks with size for mixed, not for three types** (G2 split): gain at 4 s mixed control +0.30 → big +0.17,
  three types +0.18 → +0.20. Part of the shrink is the own model getting better in bigger battles (mixed 0.06 → 0.20).
- **Health holds within the rule but is slightly worse:** v2/own 1.02-1.03 for mixed big, **1.07 for three types big at
  4 s** (interval above 0), against 1.05 in control. The same direction as the blind test, where three types was the
  weakest on health.
- **Across both parts (`35`, `37`):** the armies without or with few marines (marauders, three types) keep v2's lead
  when bigger; marines (3×) and mixed (marines are 70% of a mixed army) lose part of it. This fits the spread rate as
  the weak point for many small, fast units.
- **Expectation (36) against outcome:** G1 met (expected), G2 expected for mixed and uncertain for three types: the
  opposite came out; G3 met (expected), G4 met.
