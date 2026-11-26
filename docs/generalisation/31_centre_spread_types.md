# Centre and spread of the margins for other unit types and mixed armies: results (26 Nov 2026)

Plan: `30_centre_spread_types_plan.md`. Script: `experiments/generalisation/centre_spread_types.py` (78 s for all five).
Train fit, val rollouts against each army's own pipeline model. Output: `data/processed/generalisation/
centre_spread_types/` (`equations.txt`, `val.json`, `models.pkl`). Marines reproduce `29` exactly; the margin count
equals the typed reach columns in every army (largest difference 0.000). Exploratory; val read before.

## Against each army's own model (val; health error = mean over sides; margin R²; units in reach, model − real)

| army | h | health: own → c+s (change) | margin R²: own → c+s → oracle | reach bias Blue/Red: own → c+s |
|---|---|---|---|---|
| marines | 2 s | 0.0277 → 0.0293 (+6%) | 0.40 → **0.43** → 0.54 | +0.31/+0.12 → +0.04/+0.14 |
| | 4 s | 0.0523 → 0.0543 (+4%) | 0.08 → **0.19** → 0.43 | +0.37/+0.17 → −0.01/+0.18 |
| | 8 s | 0.0955 → 0.0893 (−6%) | −0.76 → **−0.69** → 0.25 | |
| marauders | 2 s | 0.0203 → 0.0214 (+5%) | 0.34 → 0.38 → 0.46 | +0.31/+0.26 → −0.40/+0.00 |
| | 4 s | 0.0386 → 0.0409 (+6%) | 0.09 → 0.18 → 0.47 | +0.24/+0.24 → −0.62/+0.06 |
| | 8 s | 0.0669 → 0.0767 (+15%) | −0.32 → −0.54 → 0.26 | |
| stalkers | 2 s | 0.0145 → 0.0150 (+4%) | 0.39 → **0.43** → 0.42 | +0.16/+0.06 → −0.44/−0.32 |
| | 4 s | 0.0242 → 0.0260 (+7%) | 0.29 → **0.50** → 0.51 | +0.13/+0.05 → −0.60/−0.44 |
| | 8 s | 0.0444 → 0.0506 (+14%) | 0.06 → **0.44** → 0.44 | |
| **mixed** | 2 s | 0.0346 → 0.0349 (+1%) | 0.37 → **0.47** → 0.56 | +0.35/+0.30 → +0.05/+0.15 |
| | 4 s | 0.0640 → **0.0628 (−2%)** | 0.15 → **0.40** → 0.53 | +0.37/+0.31 → +0.12/+0.12 |
| | 8 s | 0.1132 → **0.1056 (−7%)** | −0.36 → **0.05** → 0.19 | |
| three types | 2 s | 0.0431 → 0.0453 (+5%) | 0.42 → 0.42 → 0.57 | +0.30/+0.32 → −0.30/+0.23 |
| | 4 s | 0.0799 → 0.0865 (+8%) | 0.28 → 0.26 → 0.60 | +0.32/+0.34 → −0.53/+0.39 |
| | 8 s | 0.1450 → 0.1659 (+14%) | −0.01 → −0.53 → 0.43 | |

Margin error against own (paired bootstrap): below 0 at every horizon for marines, stalkers (2-8 s) and **mixed (1-8 s)**;
spans 0 for marauders at 1-4 s and three types at 1-4 s; above 0 for both at 8 s. Health: mixed equal at 1-4 s and
better at 8 s (interval below 0); worse elsewhere at 2-4 s (intervals above 0). No state became non-finite.

**Oracle** (measured centre and spread): health error at 4 s 16-29% below each own model, margin R² at 4 s 0.43-0.60.

## The equations (`equations.txt`)

- **Marines:** as `29`; walking speeds 3.2 (hold, withdraw) and 4.8-5.0 (advance).
- **Other armies:** advance 2.4-5.0, hold only 0.25-0.45 (one exception, −21.9 for Red marines in three types), withdraw
  3.3-10 (stalkers −20.5): outside marines the selected walking coefficients do not match the game's speeds (stalkers
  4.13). Several gates were fitted narrow where few rows exist, and the coefficients trade off against them.
- **Spread:** shrinks in contact everywhere, towards 0-0.4, with time constants 3-8.5 s (longest for stalkers, 8-8.5 s).
- 4-8 terms per equation; one-step R² 0.26-0.60, lower for the mixed and three-type armies.

## What it says

- **Mixed armies: the best result so far.** Health equal at 1-4 s and 7% better at 8 s; margin R² 0.15 → 0.40 at 4 s
  and positive at 8 s; Blue's reach bias from +0.37 to +0.12. Better than its own model on every quantity at 4-8 s.
- **Stalkers: margin much better** (0.29 → 0.50 at 4 s, 0.06 → 0.44 at 8 s), health 4-14% worse.
- **Marauders and three types: no gain.** Health 5-15% worse; margin ties at 1-4 s and is worse at 8 s.
- **Where it fails, it has too few units in reach** (Blue −0.4 to −0.7 for marauders, stalkers, three types): the
  same failure as the dead zone (`27`). The centre's fitted approach is too slow for these armies (advance 2.4-2.8
  against 6.3-8.3 expected), so units arrive late.
- **The state is right in every army** (oracle −16 to −29% health error at 4 s); the dynamics carry over well for mixed
  marine-marauder armies and poorly for the others.

## Amendment 1: walking speed as an input (plan `30`, amendment 1)

Run 26 Nov (about 80 s per variant). Output in `centre_spread_types/fixed/` and `.../scaled/`.

**Fixed** (walk at the game's speed until the centre is in reach, coefficient −1): one-step R² of the centre −2.7 to
−11 in every army; the median unit does not walk freely until it is in reach. **Scaled** (STLSQ picks the
coefficient): 0.10-0.29 of the game's closing speed under advance and hold in every army (marines 0.29 / 0.28 for
Blue), withdraw +0.07 to +0.12; 4-8 terms per equation. So the centre closes at about a fifth of the walking speed,
the same fraction across unit types: the median unit is mostly blocked or already standing.

Against each army's own model (val):

| army | margin R² 4 s: own → scaled | margin R² 8 s: own → scaled | health 1 / 2 / 4 / 8 s vs own |
|---|---|---|---|
| marines | 0.08 → 0.19 | −0.76 → −0.81 | +1 / +3 / +4 / +8% |
| marauders | 0.09 → **0.40** | −0.32 → **+0.17** | +3 / +5 / +2 / −2% |
| stalkers | 0.29 → **0.53** | 0.06 → **0.50** | +0 / +3 / +2 / −5% |
| mixed | 0.15 → **0.38** | −0.36 → −0.12 | +0 / +3 / +3 / −2% |
| three types | 0.28 → **0.39** | −0.01 → **+0.11** | +1 / +4 / +10 / +3% |

Margin error against own: interval below 0 at 1, 2 and 4 s in every army (three types at 4 s: [−0.0092, +0.0002]),
and at 8 s for marauders, stalkers and mixed. Health: +0 to +5% at 1-2 s (intervals above 0, except stalkers and
mixed at 1 s); at 4 s ties for marauders, stalkers and mixed, +4% marines, +10% three types; at 8 s ties or better
except marines (+8%). Units in reach at 4 s (Blue/Red): marauders −0.28/−0.08, stalkers −0.43/−0.18, marines
−0.00/+0.50, mixed +0.07/+0.45, three types −0.02/+0.42 (own models +0.13 to +0.37).

**What it says:** with the walking speed as an input and one fitted scale, the same structure improves the margin in
all five armies, at roughly the cost of a few per cent of health error per side. It is the first variant that carries
over to marauders, stalkers and three types; for mixed it is close to the fitted-gate version. Red now tends to have
too many units in reach (+0.4 to +0.5 in marines, mixed, three types).
