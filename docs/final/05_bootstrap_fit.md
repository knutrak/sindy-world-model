# Bootstrap of the fitted terms (train battles resampled within each army, 30 refits)

kept: share of refits that keep the term; lo-hi: 2.5-97.5 % of its coefficient over the refits (0 when dropped).

## health, physical

```
        term  full fit  kept    lo    hi
      damage     0.709   1.0 0.706 0.711
damage_alive     0.110   1.0 0.109 0.110
```

## health, challenger

```
        term  full fit  kept    lo    hi
      damage     0.709   1.0 0.706 0.711
damage_alive     0.110   1.0 0.109 0.110
```

## alive, physical

```
term  full fit  kept    lo    hi
 law     0.539   1.0 0.539 0.541
```

## alive, challenger

```
       term  full fit  kept     lo    hi
        law     0.539 1.000  0.459 0.541
    gen:H*A     0.000 0.100  0.000 0.035
      A_own     0.000 0.067  0.000 0.024
    gen:H^2     0.000 0.067 -0.029 0.000
gen:H*H_opp     0.000 0.067  0.000 0.041
gen:A*H_opp     0.000 0.067 -0.029 0.000
    gen:A^2     0.000 0.033 -0.006 0.000
```

## centre, physical

```
          term  full fit  kept     lo     hi
  walk_own_adv    -0.352   1.0 -0.366 -0.349
walk_own_adv*K     0.221   1.0  0.206  0.224
 walk_own_hold    -0.081   1.0 -0.107 -0.079
   walk_own_wd     0.291   1.0  0.271  0.292
  walk_opp_adv    -0.363   1.0 -0.367 -0.360
walk_opp_adv*K     0.296   1.0  0.292  0.298
   walk_opp_wd     0.287   1.0  0.277  0.290
     wd_in_own    -0.207   1.0 -0.210 -0.186
     wd_in_opp    -0.239   1.0 -0.242 -0.220
       contact     0.151   1.0  0.148  0.165
       D_opp*l     0.608   1.0  0.601  0.637
             1    -0.135   1.0 -0.139 -0.099
     contact*c    -0.152   0.8 -0.157  0.000
```

## centre, challenger

```
           term  full fit  kept     lo     hi
   walk_own_adv    -0.350 1.000 -0.363 -0.348
        D_opp*l     0.528 1.000  0.518  0.534
    gen:A_opp*c    -0.061 1.000 -0.077 -0.046
    gen:A_opp^2    -0.228 1.000 -0.278 -0.096
    gen:H_opp*c    -0.125 1.000 -0.140 -0.100
gen:H_opp*A_opp     0.604 1.000  0.355  0.814
 walk_own_adv*K     0.236 1.000  0.212  0.238
      gen:H_opp    -0.395 1.000 -0.425 -0.225
              1     0.083 1.000  0.066  0.101
        gen:H*A     0.206 1.000  0.176  0.761
      wd_in_opp    -0.230 1.000 -0.241 -0.225
      wd_in_own    -0.227 1.000 -0.231 -0.208
  walk_own_hold    -0.065 1.000 -0.096 -0.065
    walk_own_wd     0.298 1.000  0.278  0.299
   walk_opp_adv    -0.385 1.000 -0.388 -0.367
 walk_opp_adv*K     0.283 1.000  0.281  0.301
        gen:c^2     0.012 1.000  0.010  0.014
    walk_opp_wd     0.260 1.000  0.257  0.282
    gen:H_opp^2    -0.226 0.967 -0.391 -0.082
        gen:H^2    -0.209 0.733 -0.436  0.000
        gen:A^2     0.000 0.633 -0.247  0.000
    gen:H*A_opp     0.000 0.600 -0.463  0.000
  walk_opp_hold    -0.052 0.600 -0.055  0.000
    gen:A*H_opp     0.000 0.600 -0.459  0.000
    gen:H*H_opp     0.000 0.567  0.000  0.641
    gen:A*A_opp     0.000 0.567  0.000  0.249
        gen:H*s     0.000 0.500 -0.156  0.000
        gen:A*s     0.000 0.500  0.000  0.117
      gen:A_opp     0.130 0.500  0.000  0.156
    gen:H_opp*s     0.000 0.033 -0.026  0.000
    gen:A_opp*s     0.000 0.033  0.000  0.017
```

## spread, physical

```
            term  full fit  kept     lo     hi
       contact*s    -0.130   1.0 -0.132 -0.127
    wd*contact*v     0.122   1.0  0.120  0.124
wd_opp*contact*v     0.070   1.0  0.070  0.072
         D_own*l    -0.666   1.0 -0.670 -0.663
         D_opp*l     0.375   1.0  0.367  0.383
               1    -0.052   1.0 -0.054 -0.050
```

## spread, challenger

```
            term  full fit  kept     lo     hi
     gen:H*A_opp    -0.172 1.000 -0.240 -0.118
     gen:H*H_opp     0.458 1.000  0.372  0.569
     gen:A_opp*c    -0.043 1.000 -0.048 -0.037
     gen:A_opp^2    -0.339 1.000 -0.359 -0.314
     gen:H_opp*s    -0.101 1.000 -0.107 -0.088
     gen:H_opp*c     0.074 1.000  0.071  0.080
 gen:H_opp*A_opp     0.629 1.000  0.558  0.693
     gen:H_opp^2    -0.282 1.000 -0.333 -0.237
         gen:A*s    -0.089 1.000 -0.102 -0.062
     gen:A*A_opp     0.171 1.000  0.134  0.218
     gen:A*H_opp    -0.447 1.000 -0.542 -0.387
         gen:A^2    -0.119 1.000 -0.153 -0.100
         gen:H*s     0.155 1.000  0.123  0.172
       contact*s    -0.128 1.000 -0.170 -0.126
         gen:s^2     0.012 1.000  0.011  0.018
         gen:H*A     0.511 1.000  0.438  0.590
         gen:H^2    -0.492 1.000 -0.548 -0.423
       gen:A_opp     0.313 1.000  0.299  0.324
       gen:H_opp    -0.321 1.000 -0.337 -0.293
           gen:A     0.285 1.000  0.265  0.300
           gen:H    -0.262 1.000 -0.280 -0.225
               1    -0.104 1.000 -0.154 -0.103
         D_opp*l     0.316 1.000  0.308  0.331
         D_own*l    -0.680 1.000 -0.687 -0.677
wd_opp*contact*v     0.069 1.000  0.068  0.071
    wd*contact*v     0.124 1.000  0.123  0.127
           gen:c     0.000 0.400  0.000  0.030
         gen:c*s     0.000 0.400 -0.011  0.000
       contact*v     0.000 0.400  0.000  0.023
         gen:A*c     0.000 0.067 -0.031  0.000
```

