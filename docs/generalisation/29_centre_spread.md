# Centre and spread of the margins as states: results (26 Nov 2026)

Plan: `28_centre_spread_plan.md`. Script: `experiments/generalisation/centre_spread.py` (17 s). Marines (exp06):
fitted on all 6,000 train battles (463,282 rows per equation), rolled out on all 1,000 val battles. Output:
`data/processed/generalisation/centre_spread/`. Exploratory; val read before.

## The equations (STLSQ 0.05; 25 terms in all, every sign as expected)

α (centre between front and back): Blue 0.478, Red 0.448.

| | equation | one-step R² |
|---|---|---|
| c_Blue' | −4.79 adv·in − 3.19 hold·in − 3.34 wd·in − 0.24 contact − 0.41 contact·c + 0.39 wd·out + 0.29 D_opp | 0.60 |
| s_Blue' | 0.11 contact − 0.25 contact·s − 0.06 s − 0.07 + 0.37 wd·contact − 0.40 D_own + 0.20 D_opp | 0.23 |
| c_Red' | −5.00 adv·in − 3.22 hold·in − 3.32 wd·in − 0.22 contact − 0.32 contact·c + 0.35 wd·out + 0.44 D_opp | 0.52 |
| s_Red' | −0.26 contact·s + 0.29 wd·contact − 0.38 D_own + 0.24 D_opp | 0.23 |

- The centre walks in at the game's speeds (3.2 under hold and withdraw: one walking speed; 4.8-5.0 under advance)
  and comes to rest in contact at c = −0.58 (Blue) and −0.70 (Red), just inside reach.
- **The spread shrinks in contact** towards 0.13 (Blue) and 0.00 (Red), with time constants 3.3 and 3.8 s. The
  grow-to-a-plateau form (Knut's sigmoid) was among the candidates; STLSQ chose shrinking. It is the formation width
  that follows the sigmoid (0.65 → 0.93 within 1-2 s of contact, `28`), not the spread of distances to the enemy.
- Own deaths narrow the spread (−0.40, −0.38: a dying back unit makes a nearer one the back), enemy deaths widen it
  (+0.20, +0.24: nearest enemies die, distances grow), withdraw in contact widens it (+0.37, +0.29).

## Val rollouts

| h | health error: frozen / c+s / **c+s + start offset** / oracle | margin R²: frozen / **c+s + offset** / oracle | reach bias Blue/Red: frozen / **c+s + offset** |
|---|---|---|---|
| 1 s | 0.0164 / 0.0178 / **0.0168 (+2%)** / 0.0157 | 0.43 / **0.43** / 0.47 | +0.20/+0.07 / **−0.02/+0.08** |
| 2 s | 0.0277 / 0.0308 / **0.0293 (+6%)** / 0.0238 | 0.40 / **0.43** / 0.54 | +0.31/+0.12 / **+0.04/+0.14** |
| 4 s | 0.0523 / 0.0557 / **0.0543 (+4%)** / 0.0382 | 0.08 / **0.19** / 0.43 | +0.37/+0.17 / **−0.01/+0.18** |
| 8 s | 0.0955 / 0.0900 / **0.0893 (−6%)** / 0.0540 | −0.76 / **−0.69** / 0.25 | +0.21/+0.56 / **−0.13/+0.42** |

c+s + start offset against frozen (paired bootstrap by battle): **margin error interval below 0 at 1, 2, 4 and 8 s**;
health error above 0 at 1 and 2 s, touching 0 at 4 s ([−0.0000, +0.0040]), spanning 0 at 8 s; reach error spans 0
at 1-4 s, below 0 at 8 s. No state became non-finite.

| rule | result |
|---|---|
| C1 reach | fails (ties frozen at 1-4 s; better at 8 s) |
| C2 health and margin | **margin passes** at 2 and 4 s; health fails narrowly (+6%, +4%) |
| C3 stable | passes |

## What it says

- **The best fitted alternative to the closure so far.** It predicts *who is gaining* better than frozen at every
  horizon (margin R² 0.08 → 0.19 at 4 s), while each side's health is a few per cent worse at 1-4 s.
- **It removes the closure's bias for Blue:** frozen has +0.2 to +0.4 Blue units too many in reach; centre + spread
  has −0.13 to +0.04. Red's bias is unchanged (+0.08 to +0.42).
- **It is readable and physical:** walking speeds from the game, a resting margin just inside reach, a spread that
  closes in about 3.5 s, and death and withdraw terms with clear meanings.
- **Headroom:** with measured centre and spread (fixed α) the health error at 4 s is 27% below frozen and margin R²
  0.43; the fitted dynamics reach about a quarter of that on the margin and none on health.
- **Costs:** 4 states and 25 terms plus α and 12 gate numbers, against the closure's 6 numbers for marines; marines
  only (mixed would need the points per unit type).
