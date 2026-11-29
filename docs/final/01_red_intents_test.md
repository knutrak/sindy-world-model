# Red's own intents and full shields: small tests (29 Nov 2026)

Exploratory checks for the final dataset (`00_protocol.md`). All data was collected in a scratch folder on seeds
19 995 000 - 19 999 999 (smoke-test range, not kept, not part of any split). Code: `play_episode` / `collect` take
`red_policy=MirrorRed(...)` (commit 466229d) and now `full_shields=True`; typed states and `add_controls` carry Red's
intents (`red_advance`, `red_hold`, `red_withdraw`, `red_focus`); prototype model: `experiments/final/red_intents_test.py`.

## 1. Symmetry in the data (both sides with random intents)

Blue's win rate (95 % bootstrap) and speed towards the enemy's centroid (map units/s) by the side's own movement,
groups 3-8 apart. Marines with the old start rule; the other armies with full shields.

| army | battles | Blue wins | advance B / R | hold B / R | withdraw B / R | Red's movement = Blue's (independent: 0.38) |
|---|---|---|---|---|---|---|
| marines | 2,004 | 0.496 [0.474, 0.518] | 0.60 / 0.60 | 0.39 / 0.40 | −1.63 / −1.61 | 0.383 |
| marauders | 300 | 0.513 [0.457, 0.570] | 0.44 / 0.47 | 0.12 / 0.11 | −2.06 / −1.99 | 0.360 |
| stalkers | 300 | 0.477 [0.420, 0.533] | 0.46 / 0.46 | 0.11 / 0.12 | −2.30 / −2.29 | 0.375 |
| mixed | 300 | 0.557 [0.500, 0.610] | 0.58 / 0.49 | 0.24 / 0.23 | −1.93 / −2.03 | 0.362 |
| three types | 300 | 0.527 [0.473, 0.583] | 0.57 / 0.52 | 0.15 / 0.16 | −1.89 / −1.93 | 0.372 |

No battle reached the 90 s limit. Mixed is the one to watch (Blue's win rate at the edge of its interval and Blue's
advance a little faster); recheck on the pilot with more battles.

## 2. Full shields

| data | start shield / max (median, min) | recovered before the first hit | after a hit |
|---|---|---|---|
| stalkers, old rule (val, `docs/checks/shield_regen.md`) | 0.73 | 9.7 % of all damage | 1.9 % |
| stalkers, full shields (300) | 1.00, 0.84 | 0.2 % | 1.2 % |
| three types, old rule (val) | 0.72 | 8.4 % | 0.9 % |
| three types, full shields (300) | 1.00, 0.90 | 0.1 % | 0.7 % |

The free health during the approach is gone. (The minimum is below 1 where the start health is too low to leave
1 hp under a full shield; then the shield is lowered, as the rule says.)

## 3. Marines: symmetric library, fit and rollout (prototype)

2,004 marine battles, 1,503 to fit and 501 to check (split by battle). Health: dH/dt = k · enemy units in reach ·
(1 − enemy withdraws); alive: d ln A/dt = (p + p_f · enemy focus) · d ln H/dt; centre and spread with STLSQ (0.05).
Symmetric library: each side's own intents and the enemy's intents (own and enemy walking at their own speeds).
Blue-only library: the frozen v2's inputs (only Blue's intents; Red assumed to always walk and shoot).

### symmetric library

```
blue: health k -0.1878; alive p 0.378 + 0.080·focus_enemy; α 0.469
   c' = -0.314·own_advance -0.121·own_hold +0.085·own_withdraw -0.294·enemy_advance -0.118·enemy_hold +0.083·enemy_withdraw +0.474·own_wd*out +0.406·contact +0.308·contact*c +0.566·D_opp   [R² 0.36, 10 terms]
   s' = +0.111·contact -0.307·contact*s +0.077·s -0.162·1 +0.349·own_withdraw*contact +0.290·enemy_withdraw*contact -0.412·D_own +0.369·D_opp   [R² 0.14, 8 terms]
red: health k -0.1878; alive p 0.364 + 0.091·focus_enemy; α 0.462
   c' = -0.316·own_advance -0.131·own_hold +0.093·own_withdraw -0.289·enemy_advance -0.112·enemy_hold +0.080·enemy_withdraw +0.367·own_wd*out +0.410·contact +0.314·contact*c +0.578·D_opp   [R² 0.36, 10 terms]
   s' = +0.093·contact -0.296·contact*s +0.068·s -0.151·1 +0.357·own_withdraw*contact +0.288·enemy_withdraw*contact -0.410·D_own +0.384·D_opp   [R² 0.14, 8 terms]
```

Rollout on val:

```
     starts  health error Blue  health error Red  margin R²
h                                                          
1.0    5866              0.017             0.018      0.506
2.0    5365              0.032             0.033      0.488
4.0    4363              0.060             0.060      0.367
8.0    2430              0.092             0.094      0.197
```

### Blue-only library (frozen v2 inputs)

```
blue: health k -0.1823; alive p 0.378 + 0.080·focus_enemy; α 0.469
   c' = -0.158·walk_advance -0.165·walk_hold +0.118·wd*out +0.146·contact +0.574·D_opp   [R² 0.20, 5 terms]
   s' = +0.137·contact -0.294·contact*s +0.070·s -0.135·1 +0.097·own_withdraw*contact -0.500·D_own +0.347·D_opp   [R² 0.13, 7 terms]
red: health k -0.1878; alive p 0.364 + 0.091·focus_enemy; α 0.462
   c' = -0.134·walk_advance -0.141·walk_hold +0.328·D_own +0.507·D_opp   [R² 0.16, 4 terms]
   s' = +0.100·contact -0.275·contact*s +0.057·s -0.114·1 +0.078·own_withdraw*contact -0.422·D_own +0.301·D_opp   [R² 0.12, 7 terms]
```

Rollout on val:

```
     starts  health error Blue  health error Red  margin R²
h                                                          
1.0    5866              0.023             0.018      0.321
2.0    5365              0.049             0.035      0.197
4.0    4363              0.110             0.070     -0.224
8.0    2430              0.192             0.119     -1.158
```

### Oracle (measured units in reach, symmetric health and alive)

```
     starts  health error Blue  health error Red  margin R²
h                                                          
1.0    5866              0.014             0.014      0.648
2.0    5365              0.022             0.022      0.763
4.0    4363              0.038             0.039      0.812
8.0    2430              0.066             0.068      0.822
```


## Reading

- **Collection with intents on both sides is symmetric** in every army: equal speeds for each movement and Blue's
  win rate within a few points of 0.5 (mixed borderline, to recheck). Red's schedule is independent of Blue's.
- **Fitted separately, Blue's and Red's equations come out almost the same**: the same firepower (−0.188 for both),
  the same alive law (0.38 / 0.36), and centre and spread terms within about 0.01-0.1 of each other. That supports one
  shared set of equations for both sides in the final model.
- **With Red's intents, the symmetric library is needed:** on this data the frozen v2's inputs give margin R² −0.22 at
  4 s and double Blue's health error, because they assume Red always walks and shoots. The symmetric library gives 0.37
  at 4 s, and the same error for both sides.
- **New in the equations:** the enemy's walking enters with about the same coefficient as one's own (−0.29 against
  −0.31, as both walk at the same speed), and hold is not standing still (−0.12: holding units still close in when an
  enemy is near). The centre has 10 terms and the spread 8.
- **The alive exponent is much lower than with the game's scripted Red** (0.37 against 0.66 / 0.56 in exp06). Not
  explained yet; worth a look before the final fit.
- **The oracle (measured units in reach) reaches margin R² 0.81 at 4 s**, so predicting the centre and spread is still
  where most of the error is.
