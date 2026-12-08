# The test sets of exp17, read once (8 Dec 2026)

Builds the typed states of `test` (2,000 battles per army, Red with its own intents) and `test_game_red` (1,000, Red
played by the game's script; Red's intent given as advance/nearest), and evaluates the fixed shared model and the
reference models exactly as on val: rollouts from every 8th step for 8 s with the real intents (health error, lead R²,
centre error at 1, 2, 4, 8 s), 95 % bootstrap intervals by battle for the shared model and for the paired difference
with the separate fits, and one-step R² of the four rates on the test rows. Writes docs/final/24_test.md and refuses to
run again once it exists.

## test

### lead R², mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
shared model                              0.441  0.492  0.505  0.480
Lanchester (game)                        -0.949 -1.376 -1.806 -1.671
Lanchester (fitted)                       0.198  0.255  0.304  0.304
dense SINDy (generic)                     0.158  0.189  0.213  0.254
dense SINDy (challenger)                  0.426  0.485  0.517  0.523
neural network                            0.419  0.491  0.417  0.229
neural network (states and intents only)  0.184  0.155  0.069 -0.009
shared model, challenger                  0.440  0.493  0.513  0.508
shared model, generic                     0.157  0.189  0.230  0.304
separate fit per army                     0.419  0.460  0.466  0.432
shared model, measured positions          0.529  0.646  0.707  0.677
persistence                              -0.000 -0.000 -0.000 -0.000
```

### lead R² at 4 and 8 s by army

```
h                  4.0          8.0               4.0               8.0                 4.0                 8.0                   4.0                   8.0                      4.0                      8.0            4.0            8.0                                      4.0                                      8.0                      4.0                      8.0                   4.0                   8.0                   4.0                   8.0                              4.0                              8.0         4.0         8.0
model     shared model shared model Lanchester (game) Lanchester (game) Lanchester (fitted) Lanchester (fitted) dense SINDy (generic) dense SINDy (generic) dense SINDy (challenger) dense SINDy (challenger) neural network neural network neural network (states and intents only) neural network (states and intents only) shared model, challenger shared model, challenger shared model, generic shared model, generic separate fit per army separate fit per army shared model, measured positions shared model, measured positions persistence persistence
army                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
marines          0.502        0.452            -1.553            -1.064               0.221               0.091                 0.321                 0.367                    0.528                    0.487          0.606          0.510                                    0.336                                    0.301                    0.510                    0.476                 0.377                 0.447                 0.562                 0.540                            0.713                            0.607      -0.000      -0.000
marauders        0.427        0.384            -2.807            -2.447               0.277               0.280                 0.249                 0.283                    0.492                    0.510          0.413          0.213                                    0.209                                    0.090                    0.451                    0.452                 0.230                 0.306                 0.414                 0.440                            0.646                            0.612      -0.000      -0.000
stalkers         0.533        0.553            -1.329            -1.580               0.385               0.457                 0.210                 0.252                    0.525                    0.565          0.424          0.107                                    0.111                                   -0.016                    0.542                    0.578                 0.180                 0.296                 0.474                 0.512                            0.719                            0.739      -0.001      -0.001
mixed            0.532        0.498            -1.683            -1.461               0.310               0.320                 0.225                 0.246                    0.532                    0.530          0.354          0.195                                   -0.016                                   -0.099                    0.531                    0.512                 0.238                 0.286                 0.449                 0.365                            0.729                            0.700      -0.001      -0.000
triple           0.530        0.511            -1.658            -1.801               0.326               0.372                 0.061                 0.120                    0.508                    0.523          0.290          0.121                                   -0.295                                   -0.324                    0.533                    0.521                 0.125                 0.185                 0.430                 0.305                            0.729                            0.725      -0.000      -0.000
```

### health error, mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
shared model                              0.014  0.023  0.037  0.054
Lanchester (game)                         0.050  0.085  0.127  0.147
Lanchester (fitted)                       0.024  0.041  0.063  0.086
dense SINDy (generic)                     0.017  0.028  0.049  0.076
dense SINDy (challenger)                  0.014  0.023  0.037  0.052
neural network                            0.011  0.018  0.032  0.055
neural network (states and intents only)  0.015  0.026  0.045  0.074
shared model, challenger                  0.014  0.023  0.037  0.052
shared model, generic                     0.018  0.030  0.052  0.080
separate fit per army                     0.013  0.023  0.041  0.066
shared model, measured positions          0.013  0.019  0.027  0.039
persistence                               0.032  0.064  0.126  0.240
```

### health error at 4 and 8 s by army

```
h                  4.0          8.0               4.0               8.0                 4.0                 8.0                   4.0                   8.0                      4.0                      8.0            4.0            8.0                                      4.0                                      8.0                      4.0                      8.0                   4.0                   8.0                   4.0                   8.0                              4.0                              8.0         4.0         8.0
model     shared model shared model Lanchester (game) Lanchester (game) Lanchester (fitted) Lanchester (fitted) dense SINDy (generic) dense SINDy (generic) dense SINDy (challenger) dense SINDy (challenger) neural network neural network neural network (states and intents only) neural network (states and intents only) shared model, challenger shared model, challenger shared model, generic shared model, generic separate fit per army separate fit per army shared model, measured positions shared model, measured positions persistence persistence
army                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
marines          0.056        0.077             0.172             0.169               0.097               0.121                 0.084                 0.131                    0.053                    0.073          0.039          0.061                                    0.069                                    0.113                    0.056                    0.075                 0.088                 0.136                 0.054                 0.075                            0.038                            0.059       0.195       0.352
marauders        0.036        0.052             0.138             0.157               0.059               0.079                 0.033                 0.049                    0.034                    0.047          0.027          0.048                                    0.030                                    0.049                    0.035                    0.049                 0.035                 0.050                 0.039                 0.067                            0.026                            0.037       0.115       0.223
stalkers         0.024        0.037             0.085             0.119               0.041               0.061                 0.033                 0.054                    0.024                    0.035          0.020          0.041                                    0.031                                    0.054                    0.024                    0.035                 0.034                 0.055                 0.028                 0.049                            0.019                            0.027       0.082       0.163
mixed            0.038        0.055             0.132             0.153               0.066               0.089                 0.042                 0.065                    0.039                    0.055          0.039          0.068                                    0.045                                    0.073                    0.038                    0.054                 0.046                 0.070                 0.044                 0.070                            0.027                            0.039       0.128       0.246
triple           0.031        0.047             0.107             0.137               0.054               0.078                 0.052                 0.079                    0.034                    0.049          0.033          0.059                                    0.051                                    0.080                    0.031                    0.046                 0.057                 0.087                 0.039                 0.069                            0.023                            0.033       0.109       0.214
```

### centre error, mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
shared model                              0.364  0.452  0.472  0.463
Lanchester (game)                         0.511  0.817  1.143  1.382
Lanchester (fitted)                       0.511  0.817  1.143  1.382
dense SINDy (generic)                     0.379  0.486  0.532  0.555
dense SINDy (challenger)                  0.357  0.441  0.463  0.481
neural network                            0.323  0.458  0.690  1.492
neural network (states and intents only)  0.323  0.423  0.481  0.519
shared model, challenger                  0.358  0.443  0.463  0.475
shared model, generic                     0.380  0.489  0.537  0.562
separate fit per army                     0.356  0.440  0.460  0.465
```

### centre error at 4 and 8 s by army

```
h                  4.0          8.0               4.0               8.0                 4.0                 8.0                   4.0                   8.0                      4.0                      8.0            4.0            8.0                                      4.0                                      8.0                      4.0                      8.0                   4.0                   8.0                   4.0                   8.0
model     shared model shared model Lanchester (game) Lanchester (game) Lanchester (fitted) Lanchester (fitted) dense SINDy (generic) dense SINDy (generic) dense SINDy (challenger) dense SINDy (challenger) neural network neural network neural network (states and intents only) neural network (states and intents only) shared model, challenger shared model, challenger shared model, generic shared model, generic separate fit per army separate fit per army
army                                                                                                                                                                                                                                                                                                                                                                                                                                                                   
marines          0.401        0.404             1.116             1.612               1.116               1.612                 0.503                 0.567                    0.400                    0.441          0.601          1.476                                    0.461                                    0.535                    0.395                    0.432                 0.504                 0.571                 0.363                 0.412
marauders        0.476        0.463             1.208             1.390               1.208               1.390                 0.514                 0.523                    0.454                    0.459          0.723          1.736                                    0.432                                    0.453                    0.466                    0.467                 0.523                 0.533                 0.410                 0.410
stalkers         0.507        0.495             1.184             1.306               1.184               1.306                 0.575                 0.586                    0.492                    0.501          0.795          1.756                                    0.507                                    0.527                    0.501                    0.503                 0.582                 0.591                 0.498                 0.494
mixed            0.466        0.457             1.121             1.350               1.121               1.350                 0.513                 0.537                    0.469                    0.492          0.639          1.237                                    0.473                                    0.510                    0.460                    0.475                 0.516                 0.543                 0.476                 0.467
triple           0.507        0.497             1.085             1.254               1.085               1.254                 0.553                 0.562                    0.502                    0.514          0.693          1.256                                    0.530                                    0.567                    0.496                    0.497                 0.558                 0.571                 0.554                 0.544
```

### Shared model with 95 % intervals (bootstrap by battle)

```
     army   h         health error              lead R²
  marines 1.0 0.020 [0.019, 0.020] 0.541 [0.528, 0.554]
  marines 2.0 0.034 [0.033, 0.034] 0.538 [0.523, 0.551]
  marines 4.0 0.056 [0.056, 0.057] 0.502 [0.484, 0.519]
  marines 8.0 0.077 [0.076, 0.079] 0.452 [0.422, 0.484]
marauders 1.0 0.014 [0.014, 0.014] 0.395 [0.381, 0.409]
marauders 2.0 0.023 [0.022, 0.023] 0.431 [0.415, 0.445]
marauders 4.0 0.036 [0.036, 0.037] 0.427 [0.406, 0.449]
marauders 8.0 0.052 [0.051, 0.053] 0.384 [0.353, 0.412]
 stalkers 1.0 0.011 [0.011, 0.011] 0.351 [0.341, 0.359]
 stalkers 2.0 0.016 [0.016, 0.016] 0.463 [0.451, 0.474]
 stalkers 4.0 0.024 [0.024, 0.025] 0.533 [0.520, 0.546]
 stalkers 8.0 0.037 [0.036, 0.037] 0.553 [0.534, 0.571]
    mixed 1.0 0.014 [0.014, 0.014] 0.494 [0.482, 0.504]
    mixed 2.0 0.024 [0.023, 0.024] 0.530 [0.518, 0.543]
    mixed 4.0 0.038 [0.038, 0.039] 0.532 [0.516, 0.547]
    mixed 8.0 0.055 [0.054, 0.056] 0.498 [0.474, 0.520]
   triple 1.0 0.012 [0.012, 0.012] 0.427 [0.417, 0.437]
   triple 2.0 0.020 [0.019, 0.020] 0.501 [0.490, 0.511]
   triple 4.0 0.031 [0.031, 0.032] 0.530 [0.515, 0.544]
   triple 8.0 0.047 [0.046, 0.048] 0.511 [0.489, 0.532]
```

### Separate fit per army minus shared model, lead R², paired 95 % intervals

```
     army   h separate minus shared, lead R²
  marines 1.0        +0.004 [+0.001, +0.006]
  marines 2.0        +0.027 [+0.023, +0.031]
  marines 4.0        +0.060 [+0.053, +0.068]
  marines 8.0        +0.088 [+0.073, +0.105]
marauders 1.0        -0.039 [-0.041, -0.036]
marauders 2.0        -0.044 [-0.048, -0.040]
marauders 4.0        -0.013 [-0.019, -0.006]
marauders 8.0        +0.056 [+0.044, +0.071]
 stalkers 1.0        -0.023 [-0.026, -0.021]
 stalkers 2.0        -0.046 [-0.049, -0.042]
 stalkers 4.0        -0.059 [-0.064, -0.055]
 stalkers 8.0        -0.041 [-0.049, -0.034]
    mixed 1.0        -0.027 [-0.030, -0.025]
    mixed 2.0        -0.050 [-0.054, -0.046]
    mixed 4.0        -0.082 [-0.089, -0.076]
    mixed 8.0        -0.132 [-0.146, -0.120]
   triple 1.0        -0.026 [-0.028, -0.023]
   triple 2.0        -0.048 [-0.052, -0.044]
   triple 4.0        -0.100 [-0.108, -0.094]
   triple 8.0        -0.206 [-0.223, -0.191]
```

### One-step R² on the test rows

```
equation    rows  one-step R² (shared model)
  health 1226500                       0.657
   alive 1226500                       0.258
  centre 1226500                       0.359
  spread 1226500                       0.099
```

Non-finite rollouts (largest share): 0.0000

## test_game_red

### lead R², mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
shared model                              0.465  0.524  0.454  0.069
Lanchester (game)                        -0.744 -1.076 -1.390 -1.476
Lanchester (fitted)                       0.232  0.287  0.300  0.178
dense SINDy (generic)                    -0.020 -0.058 -0.107 -0.185
dense SINDy (challenger)                  0.445  0.505  0.471  0.258
neural network                            0.254  0.178 -0.193 -0.749
neural network (states and intents only) -0.070 -0.211 -0.454 -0.778
shared model, challenger                  0.464  0.524  0.468  0.139
shared model, generic                     0.052  0.055  0.052 -0.006
separate fit per army                     0.450  0.511  0.449  0.077
shared model, measured positions          0.520  0.627  0.646  0.511
persistence                              -0.009 -0.013 -0.019 -0.029
```

### lead R² at 4 and 8 s by army

```
h                  4.0          8.0               4.0               8.0                 4.0                 8.0                   4.0                   8.0                      4.0                      8.0            4.0            8.0                                      4.0                                      8.0                      4.0                      8.0                   4.0                   8.0                   4.0                   8.0                              4.0                              8.0         4.0         8.0
model     shared model shared model Lanchester (game) Lanchester (game) Lanchester (fitted) Lanchester (fitted) dense SINDy (generic) dense SINDy (generic) dense SINDy (challenger) dense SINDy (challenger) neural network neural network neural network (states and intents only) neural network (states and intents only) shared model, challenger shared model, challenger shared model, generic shared model, generic separate fit per army separate fit per army shared model, measured positions shared model, measured positions persistence persistence
army                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
marines          0.310       -0.331            -1.125            -1.127               0.286              -0.016                 0.117                -0.017                    0.398                    0.011         -0.070         -0.681                                   -0.069                                   -0.511                    0.337                   -0.202                 0.128                -0.076                 0.442                 0.077                            0.492                            0.160      -0.018      -0.019
marauders        0.424        0.111            -1.890            -1.708               0.261               0.169                 0.003                -0.118                    0.464                    0.311         -0.159         -0.701                                   -0.238                                   -0.773                    0.448                    0.204                 0.102                -0.017                 0.447                 0.240                            0.636                            0.547      -0.007      -0.015
stalkers         0.558        0.350            -1.160            -1.377               0.339               0.309                -0.351                -0.436                    0.518                    0.418         -0.494         -0.934                                   -0.673                                   -1.217                    0.564                    0.403                -0.116                -0.183                 0.541                 0.369                            0.717                            0.701      -0.029      -0.043
mixed            0.473        0.058            -1.304            -1.395               0.311               0.194                -0.008                -0.072                    0.483                    0.244         -0.115         -0.683                                   -0.450                                   -0.569                    0.479                    0.105                 0.125                 0.142                 0.379                -0.212                            0.667                            0.485      -0.019      -0.030
triple           0.503        0.155            -1.472            -1.771               0.300               0.233                -0.294                -0.284                    0.491                    0.306         -0.126         -0.747                                   -0.842                                   -0.820                    0.511                    0.183                 0.019                 0.103                 0.434                -0.088                            0.717                            0.659      -0.023      -0.040
```

### health error, mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
shared model                              0.013  0.022  0.039  0.068
Lanchester (game)                         0.042  0.070  0.102  0.122
Lanchester (fitted)                       0.024  0.041  0.068  0.097
dense SINDy (generic)                     0.018  0.033  0.060  0.094
dense SINDy (challenger)                  0.013  0.023  0.042  0.069
neural network                            0.013  0.024  0.049  0.099
neural network (states and intents only)  0.017  0.032  0.059  0.097
shared model, challenger                  0.013  0.022  0.038  0.065
shared model, generic                     0.019  0.034  0.061  0.096
separate fit per army                     0.013  0.022  0.041  0.070
shared model, measured positions          0.012  0.018  0.028  0.045
persistence                               0.037  0.074  0.145  0.255
```

### health error at 4 and 8 s by army

```
h                  4.0          8.0               4.0               8.0                 4.0                 8.0                   4.0                   8.0                      4.0                      8.0            4.0            8.0                                      4.0                                      8.0                      4.0                      8.0                   4.0                   8.0                   4.0                   8.0                              4.0                              8.0         4.0         8.0
model     shared model shared model Lanchester (game) Lanchester (game) Lanchester (fitted) Lanchester (fitted) dense SINDy (generic) dense SINDy (generic) dense SINDy (challenger) dense SINDy (challenger) neural network neural network neural network (states and intents only) neural network (states and intents only) shared model, challenger shared model, challenger shared model, generic shared model, generic separate fit per army separate fit per army shared model, measured positions shared model, measured positions persistence persistence
army                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
marines          0.065        0.102             0.131             0.136               0.102               0.126                 0.096                 0.128                    0.063                    0.095          0.066          0.121                                    0.086                                    0.124                    0.062                    0.097                 0.107                 0.144                 0.066                 0.102                            0.047                            0.078       0.231       0.364
marauders        0.037        0.067             0.113             0.129               0.061               0.090                 0.039                 0.065                    0.036                    0.063          0.044          0.090                                    0.042                                    0.076                    0.035                    0.062                 0.039                 0.066                 0.036                 0.062                            0.026                            0.041       0.132       0.244
stalkers         0.023        0.045             0.075             0.105               0.044               0.073                 0.045                 0.082                    0.025                    0.047          0.035          0.078                                    0.042                                    0.079                    0.022                    0.042                 0.042                 0.077                 0.023                 0.044                            0.018                            0.028       0.088       0.169
mixed            0.040        0.070             0.104             0.124               0.072               0.104                 0.051                 0.085                    0.045                    0.074          0.056          0.112                                    0.057                                    0.096                    0.040                    0.068                 0.050                 0.084                 0.045                 0.077                            0.028                            0.046       0.150       0.268
triple           0.032        0.057             0.088             0.114               0.061               0.094                 0.068                 0.109                    0.040                    0.067          0.047          0.096                                    0.067                                    0.108                    0.031                    0.056                 0.066                 0.110                 0.036                 0.067                            0.023                            0.036       0.123       0.231
```

### centre error, mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
shared model                              0.423  0.548  0.612  0.728
Lanchester (game)                         0.471  0.717  1.007  1.298
Lanchester (fitted)                       0.471  0.717  1.007  1.298
dense SINDy (generic)                     0.396  0.509  0.593  0.725
dense SINDy (challenger)                  0.404  0.519  0.591  0.711
neural network                            0.419  0.619  1.075  2.939
neural network (states and intents only)  0.387  0.519  0.628  0.783
shared model, challenger                  0.404  0.521  0.591  0.704
shared model, generic                     0.396  0.509  0.593  0.723
separate fit per army                     0.425  0.548  0.613  0.736
```

### centre error at 4 and 8 s by army

```
h                  4.0          8.0               4.0               8.0                 4.0                 8.0                   4.0                   8.0                      4.0                      8.0            4.0            8.0                                      4.0                                      8.0                      4.0                      8.0                   4.0                   8.0                   4.0                   8.0
model     shared model shared model Lanchester (game) Lanchester (game) Lanchester (fitted) Lanchester (fitted) dense SINDy (generic) dense SINDy (generic) dense SINDy (challenger) dense SINDy (challenger) neural network neural network neural network (states and intents only) neural network (states and intents only) shared model, challenger shared model, challenger shared model, generic shared model, generic separate fit per army separate fit per army
army                                                                                                                                                                                                                                                                                                                                                                                                                                                                   
marines          0.433        0.577             1.039             1.464               1.039               1.464                 0.384                 0.522                    0.408                    0.548          0.984          3.746                                    0.408                                    0.548                    0.416                    0.552                 0.383                 0.516                 0.424                 0.618
marauders        0.693        0.837             1.040             1.322               1.040               1.322                 0.669                 0.825                    0.654                    0.789          1.259          3.375                                    0.691                                    0.862                    0.659                    0.795                 0.665                 0.820                 0.667                 0.803
stalkers         0.737        0.822             1.019             1.247               1.019               1.247                 0.717                 0.820                    0.707                    0.792          1.256          2.842                                    0.746                                    0.877                    0.711                    0.793                 0.715                 0.820                 0.726                 0.799
mixed            0.595        0.727             0.998             1.299               0.998               1.299                 0.575                 0.726                    0.584                    0.736          0.946          2.549                                    0.621                                    0.794                    0.575                    0.715                 0.576                 0.728                 0.610                 0.743
triple           0.603        0.675             0.939             1.160               0.939               1.160                 0.622                 0.729                    0.601                    0.691          0.931          2.184                                    0.675                                    0.833                    0.592                    0.664                 0.625                 0.732                 0.639                 0.717
```

### Shared model with 95 % intervals (bootstrap by battle)

```
     army   h         health error                 lead R²
  marines 1.0 0.019 [0.019, 0.019]    0.515 [0.494, 0.536]
  marines 2.0 0.034 [0.033, 0.034]    0.498 [0.471, 0.522]
  marines 4.0 0.065 [0.063, 0.067]    0.310 [0.261, 0.358]
  marines 8.0 0.102 [0.097, 0.108] -0.331 [-0.486, -0.187]
marauders 1.0 0.012 [0.012, 0.013]    0.441 [0.423, 0.459]
marauders 2.0 0.021 [0.020, 0.021]    0.495 [0.472, 0.514]
marauders 4.0 0.037 [0.036, 0.038]    0.424 [0.389, 0.459]
marauders 8.0 0.067 [0.065, 0.069]    0.111 [0.030, 0.183]
 stalkers 1.0 0.010 [0.010, 0.010]    0.391 [0.378, 0.405]
 stalkers 2.0 0.014 [0.014, 0.014]    0.523 [0.506, 0.540]
 stalkers 4.0 0.023 [0.023, 0.024]    0.558 [0.532, 0.581]
 stalkers 8.0 0.045 [0.044, 0.047]    0.350 [0.299, 0.396]
    mixed 1.0 0.013 [0.013, 0.013]    0.510 [0.494, 0.527]
    mixed 2.0 0.022 [0.022, 0.022]    0.561 [0.540, 0.580]
    mixed 4.0 0.040 [0.039, 0.041]    0.473 [0.436, 0.504]
    mixed 8.0 0.070 [0.068, 0.073]   0.058 [-0.037, 0.145]
   triple 1.0 0.012 [0.011, 0.012]    0.466 [0.452, 0.481]
   triple 2.0 0.018 [0.018, 0.019]    0.544 [0.527, 0.559]
   triple 4.0 0.032 [0.031, 0.033]    0.503 [0.474, 0.530]
   triple 8.0 0.057 [0.056, 0.059]    0.155 [0.081, 0.224]
```

### Separate fit per army minus shared model, lead R², paired 95 % intervals

```
     army   h separate minus shared, lead R²
  marines 1.0        +0.016 [+0.012, +0.021]
  marines 2.0        +0.047 [+0.039, +0.054]
  marines 4.0        +0.132 [+0.115, +0.151]
  marines 8.0        +0.408 [+0.347, +0.477]
marauders 1.0        -0.026 [-0.029, -0.022]
marauders 2.0        -0.016 [-0.021, -0.012]
marauders 4.0        +0.022 [+0.014, +0.032]
marauders 8.0        +0.129 [+0.108, +0.151]
 stalkers 1.0        -0.017 [-0.020, -0.014]
 stalkers 2.0        -0.022 [-0.025, -0.018]
 stalkers 4.0        -0.017 [-0.023, -0.011]
 stalkers 8.0        +0.018 [+0.006, +0.033]
    mixed 1.0        -0.029 [-0.034, -0.025]
    mixed 2.0        -0.047 [-0.053, -0.041]
    mixed 4.0        -0.094 [-0.107, -0.083]
    mixed 8.0        -0.270 [-0.302, -0.240]
   triple 1.0        -0.018 [-0.021, -0.015]
   triple 2.0        -0.028 [-0.034, -0.023]
   triple 4.0        -0.069 [-0.078, -0.060]
   triple 8.0        -0.243 [-0.274, -0.216]
```

### One-step R² on the test rows

```
equation   rows  one-step R² (shared model)
  health 544473                       0.720
   alive 544473                       0.241
  centre 544473                      -0.057
  spread 544473                       0.147
```

Non-finite rollouts (largest share): 0.0000

