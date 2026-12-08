# The one fit against other world models (exp17 val)

Models, all simulated by the same code (models.one_fit.OneFit.simulate, the one fit's rules for units in reach, fire
and contact), from every 8th step of the val battles for 8 s with both sides' real intents:
  one fit             the physical one fit (fit_rates.json)
  Lanchester (game)   Lanchester's aimed-fire (square) law with the game's rates and nothing fitted: every enemy unit
                      alive fires at its damage per second (health' = -F_alive), the units alive fall in proportion
                      to the health (power 1), the positions do not change
  Lanchester (fitted) the same two terms with one fitted coefficient each (least squares on train, all armies)
  neural network      a multilayer perceptron per rate (3 x 128, SiLU) on every input the library is built from
                      (states, intents, unit statistics, incoming fire, contact, death rates), trained on 1.2 million
                      train rows; per rate only the inputs that rate's library uses; no hand-made terms
  neural network (states and intents only)
                      the same network given only the generic library's information: the six states and both
                      sides' intents (no unit statistics, fire, contact or death rates)
  dense SINDy         the generic and the challenger library with threshold 0 (every term kept, least squares)
  persistence         nothing changes
Threshold sweep: STLSQ thresholds 0 to 0.5 for the physical and generic libraries, number of terms against one-step
val R² per rate.

## One-step R² on val

```
equation                                  health  alive  centre  spread
model                                                                  
Lanchester (game)                         -3.714 -0.102  -0.008  -0.043
Lanchester (fitted)                        0.223  0.255  -0.008  -0.043
dense SINDy (generic)                      0.492  0.210   0.344   0.084
dense SINDy (challenger)                   0.687  0.293   0.387   0.124
neural network                             0.774  0.443   0.576   0.291
neural network (states and intents only)   0.571  0.254   0.454   0.138
```

```
equation                  health  alive  centre  spread
model                                                  
Lanchester (game)            1.0    1.0     0.0     0.0
Lanchester (fitted)          1.0    1.0     0.0     0.0
dense SINDy (generic)       83.0   83.0    83.0    83.0
dense SINDy (challenger)    35.0   32.0    45.0    38.0
```

## margin R², mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
one fit                                   0.445  0.497  0.513  0.491
Lanchester (game)                        -0.930 -1.326 -1.722 -1.572
Lanchester (fitted)                       0.206  0.267  0.323  0.328
dense SINDy (generic)                     0.169  0.198  0.218  0.252
dense SINDy (challenger)                  0.430  0.490  0.523  0.529
neural network                            0.414  0.496  0.414  0.214
neural network (states and intents only)  0.183  0.155  0.073  0.009
persistence                              -0.000 -0.000 -0.000 -0.001
```

## margin R² at 8 s by army

```
model      one fit  Lanchester (game)  Lanchester (fitted)  dense SINDy (generic)  dense SINDy (challenger)  neural network  neural network (states and intents only)  persistence
army                                                                                                                                                                              
marines      0.440             -1.026                0.123                  0.355                     0.476           0.470                                     0.314       -0.001
marauders    0.428             -2.221                0.323                  0.310                     0.533           0.242                                     0.154       -0.001
stalkers     0.558             -1.432                0.477                  0.257                     0.576           0.119                                     0.050       -0.000
mixed        0.500             -1.476                0.329                  0.216                     0.528           0.144                                    -0.115       -0.000
triple       0.529             -1.707                0.388                  0.124                     0.532           0.096                                    -0.357       -0.000
```

## health error, mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
one fit                                   0.014  0.023  0.037  0.053
Lanchester (game)                         0.050  0.084  0.125  0.145
Lanchester (fitted)                       0.024  0.040  0.062  0.084
dense SINDy (generic)                     0.016  0.028  0.049  0.076
dense SINDy (challenger)                  0.014  0.023  0.036  0.051
neural network                            0.011  0.018  0.032  0.056
neural network (states and intents only)  0.015  0.026  0.045  0.073
persistence                               0.032  0.064  0.126  0.240
```

## health error at 8 s by army

```
model      one fit  Lanchester (game)  Lanchester (fitted)  dense SINDy (generic)  dense SINDy (challenger)  neural network  neural network (states and intents only)  persistence
army                                                                                                                                                                              
marines      0.076              0.162                0.113                  0.130                     0.072           0.063                                     0.112        0.354
marauders    0.051              0.157                0.078                  0.049                     0.046           0.048                                     0.048        0.221
stalkers     0.037              0.120                0.061                  0.054                     0.035           0.040                                     0.053        0.162
mixed        0.055              0.153                0.089                  0.065                     0.055           0.068                                     0.073        0.247
triple       0.046              0.132                0.078                  0.081                     0.048           0.060                                     0.081        0.217
```

## centre error, mean over the five armies

```
h                                           1.0    2.0    4.0    8.0
model                                                               
one fit                                   0.362  0.448  0.467  0.458
Lanchester (game)                         0.509  0.813  1.136  1.373
Lanchester (fitted)                       0.509  0.813  1.136  1.373
dense SINDy (generic)                     0.376  0.481  0.524  0.544
dense SINDy (challenger)                  0.355  0.437  0.459  0.474
neural network                            0.323  0.459  0.698  1.581
neural network (states and intents only)  0.320  0.419  0.476  0.510
```

## centre error at 8 s by army

```
model      one fit  Lanchester (game)  Lanchester (fitted)  dense SINDy (generic)  dense SINDy (challenger)  neural network  neural network (states and intents only)
army                                                                                                                                                                 
marines      0.393              1.622                1.622                  0.543                     0.426           1.810                                     0.516
marauders    0.469              1.380                1.380                  0.534                     0.470           1.810                                     0.466
stalkers     0.490              1.296                1.296                  0.575                     0.492           1.730                                     0.521
mixed        0.458              1.360                1.360                  0.519                     0.483           1.277                                     0.494
triple       0.483              1.206                1.206                  0.547                     0.498           1.281                                     0.553
```

Non-finite rollouts (largest share per model): {'Lanchester (fitted)': 0.0, 'Lanchester (game)': 0.0, 'dense SINDy (challenger)': 0.0, 'dense SINDy (generic)': 0.0, 'neural network': 0.0, 'neural network (states and intents only)': 0.0, 'one fit': 0.0, 'persistence': 0.0}

## Threshold sweep

```
                    terms                     R² val                     
equation           health alive centre spread health  alive centre spread
block    threshold                                                       
physical 0.000        6.0   4.0   16.0   10.0  0.664  0.275  0.364  0.102
         0.002        5.0   4.0   16.0    9.0  0.664  0.275  0.364  0.102
         0.005        5.0   4.0   16.0    9.0  0.664  0.275  0.364  0.102
         0.010        5.0   4.0   16.0    7.0  0.664  0.275  0.364  0.102
         0.020        5.0   4.0   16.0    6.0  0.664  0.275  0.364  0.102
         0.050        3.0   3.0   13.0    6.0  0.661  0.275  0.362  0.102
         0.100        2.0   2.0    7.0    3.0  0.659  0.261  0.343  0.081
         0.150        2.0   1.0    6.0    2.0  0.659  0.255  0.330  0.066
         0.250        1.0   1.0    6.0    0.0  0.603  0.255  0.330 -0.043
         0.400        1.0   1.0    0.0    0.0  0.603  0.255 -0.008 -0.043
generic  0.000       83.0  83.0   83.0   83.0  0.492  0.210  0.344  0.084
         0.002       75.0  75.0   80.0   78.0  0.492  0.210  0.344  0.084
         0.005       64.0  68.0   71.0   73.0  0.492  0.210  0.344  0.084
         0.010       55.0  60.0   58.0   61.0  0.492  0.210  0.344  0.084
         0.020       41.0  51.0   46.0   43.0  0.491  0.209  0.344  0.083
         0.050       31.0  28.0   25.0   29.0  0.488  0.201  0.341  0.074
         0.100       19.0  17.0   11.0   11.0  0.471  0.185  0.321  0.041
         0.150       12.0  12.0    4.0    4.0  0.439  0.129  0.268  0.014
         0.250        6.0   6.0    0.0    0.0  0.316  0.063 -0.008 -0.043
         0.400        4.0   6.0    0.0    0.0  0.137  0.063 -0.008 -0.043
```

