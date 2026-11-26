# Centre and spread of the margins for other unit types and mixed armies: plan (26 Nov 2026)

Exploratory, asked by Knut after `29`. Written before any fit for these armies. Script:
`experiments/generalisation/centre_spread_types.py`. Train fit, val rollouts; the army's own pipeline model as
reference (frozen set for marines, marauders, mixed; `stalker_model.pkl`, `triple_model.pkl` for stalkers and three
types, same configuration).

## Model (as `28`, per side and unit type)

- Each alive unit's margin: distance to its nearest enemy of any type minus their pair reach (capped at 6); a unit is
  in reach when its margin ≤ 0 (checked against the typed reach columns).
- States per (side, type): centre c (median margin) and spread s (largest − smallest); front = c − α s, back =
  c + (1 − α) s, α per (side, type) = train median. Share in reach by the interpolation of `27`; contact = Φ(−front/0.3).
- Gates (m0, w) per (side, type) and movement: curve fit of the centre's rate, as `27` amendment 1.
- Candidates as `28`; deaths: D_own from the type's own alive, D_opp from the enemy side's total alive. STLSQ 0.05.
- Start offset as the pipelines' rule (measured − model share, fading in 1 s).

## Armies

marines (exp06, 6,000 train / 1,000 val; must reproduce `29`), marauders (exp09, 1,500 / 300), stalkers (exp07,
1,500 / 300), mixed (exp08, 6,000 / 1,000), three types (exp12, 1,500 / 300).

## Read-outs per army (val, 1, 2, 4, 8 s, paired bootstrap by battle)

Team-level health error (mean over sides), margin R², units in reach (error and bias), against the army's own model;
oracle (measured centre and spread) as the upper bound. Expected: walking speeds per type (marines and marauders
3.15, stalkers 4.13, so about 4.1 under hold and 8.3 under advance for stalkers); margin gain where marines gained;
mixed and three types harder (more states, fewer units per type).

## Amendment 1 (26 Nov, after `31`; before any fit with these terms): walking speed as an input

Outside marines the fitted gates gave approach speeds far below the game's (advance 2.4-2.8 against 6.3-8.3) and too few
units in reach. The walking term now takes the game's speeds instead of fitted gates. For side s, type t (v from
SMAClite's unit files: marine and marauder 3.15, stalker 4.13; v̄ = the side's alive-weighted mean speed):

| movement | closing speed V of the centre margin, Blue type t | Red type t |
|---|---|---|
| advance | v_t + v̄_Red (both walk) | v_t + v̄_Blue |
| hold, withdraw | v̄_Red (only Red walks) | v_t |

    walk_u = u · V_u · Φ(c / 0.3)       (walks until the centre is in reach; fixed gate at margin 0, width 0.3)

Two variants, otherwise the candidates of `28` (contact, contact·c, wd·(1 − Φ(c/0.3)), D_own, D_opp; spread
unchanged):
- **fixed:** c' = −Σ_u walk_u + (terms selected by STLSQ on the remainder): no fitted walking numbers.
- **scaled:** walk_u among the candidates; STLSQ picks the coefficients (expected about −1).

Expected: units in reach no longer short in marauders, stalkers and three types; marines and mixed about as before.
