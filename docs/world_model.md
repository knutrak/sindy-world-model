# The world-model interface (Phase 1, step 7)

Code: `src/sindy_wm/world_model.py`. Models: `configs/world_models/v2/*.json` (pipeline v2, the default) and
`configs/world_models/*.json` (the closure model). Tests: `tests/test_world_model.py`.
Demo: `uv run scripts/world_model_demo.py` (or `... mixed 7`).

It wraps two frozen models without changing them:

- **v2** (default): pipeline v2, the model of chapter 5. Each side's nearest-enemy margins are summarised by
  their centre and spread per unit type, which are states with their own equations; walking speeds from the
  game are inputs (`docs/generalisation/32_v2_blind_plan.md`, blind test `33_v2_blind.md`). Health, alive and
  distance equations are the army's frozen pipeline.
- **closure**: the frozen pipeline with its share-in-reach closure (`docs/generalisation/06_frozen_equations.md`).

Nothing was refitted or re-evaluated to make it.

## Use

```python
from sindy_wm.world_model import WorldModel

WorldModel.available()                    # ['marauders', 'marines', 'mixed']
wm = WorldModel.load("marines")           # pipeline v2
old = WorldModel.load("marines", model="closure")   # the closure model, same calls
print(wm.equations())                     # closure model's health, alive, distance + v2's c and s

state = wm.observe(env)                   # a live SMAClite game
state = wm.state_from_units(units)        # or a table of units from anywhere

pred = wm.predict(state, "hold/focus", horizon=2.0)
pred = wm.predict(state, [("withdraw/nearest", 1.0), ("advance/focus", 1.0)])
pred.margin_gain, pred.trajectory         # numbers: hp, units, map units, seconds
print(pred.to_text())                     # the same for a person or an LLM

wm.compare(state)                         # every intent, best predicted hp margin first
policy = wm.planner()                     # a Blue policy that plans with the model
```

`units` is a list of dicts or a DataFrame, one row per unit:

| column | meaning |
|---|---|
| `team` | `"blue"` (controlled) or `"red"` |
| `unit_type` | `"MARINE"` or `"MARAUDER"` |
| `x`, `y`, `hp` | centre position in map units, hit points |
| `shield`, `alive` | optional (default 0, and hp > 0) |

An intent is `<movement>/<target>`: `advance`, `hold` or `withdraw`, with `nearest` or `focus`. `kite`,
`stand` and the other later intents are refused: the frozen models were not fitted on them.

`compare` plays a single intent for 2 s and then `advance/nearest` to the horizon, as the planner experiments
did; `predict` plays exactly what it is given. `wm.planner()` is `CentreSpreadPlannerPolicy` for v2 (the
planner of `docs/planning/52`) and `PipelinePlannerPolicy` for the closure model; `compare(horizon=3, commit=2)`
scores the candidates exactly as they do.

For v2, `state_from_units` / `observe` also compute the front, centre and back margin of each side and type
(`State.points`, `states.margins.margin_points`). A side without a unit type gets no points for it (it is far out
of reach), so uneven mixes work.

## How far to trust it

**v2**, from its blind test (exp15, `docs/generalisation/33_v2_blind.md`, recorded in
`data/processed/v2_blind/blind_rows.json`):

| model | reliable horizon | margin R² at 1, 2, 4, 8 s | typical hp error per side at 2 s / 4 s |
|---|---|---|---|
| marines | 2 s | 0.45, 0.46, 0.17, −1.05 | 12 / 24 hp |
| marauders | 4 s | 0.37, 0.43, 0.41, 0.23 | 26 / 48 hp |
| mixed | 4 s | 0.45, 0.48, 0.38, −0.09 | 16 / 30 hp |

Here the reliable horizon is the longest tested horizon up to which margin R² is at least 0.3: the threshold of
the closure model's rule below. The blind test recorded no interval for R², so the lower-bound part of that rule
is not applied, and the tested horizons are 1, 2, 4 and 8 s (no 3 s). The blind test recorded health error only,
so v2's typical error is in hp only. The blind test is a different held-out set from the closure model's, so the
two tables are not a comparison; that comparison is in `33_v2_blind.md` (v2's margin error below the own model's at
2 and 4 s in all five armies; its health error 1-8% higher at 2 and 4 s).

**closure**, from its one held-out run (`docs/generalisation/04_test_results.md`):

| model | reliable horizon | typical error per side at 2 s (hp, units, distance) |
|---|---|---|
| marines | 2 s | 12 hp, 0.56, 0.36 |
| marauders | 3 s | 25 hp, 0.49, 0.44 |
| mixed | 3 s | 15 hp, 0.50, 0.42 |

The reliable horizon is the longest with margin R² of at least 0.3 and a lower interval bound above 0. Past the
reliable horizon, predictions of either model carry a warning.

- **Ranking intents is weaker than predicting outcomes.** Planners using the frozen model tied or lost to the
  best fixed intent in most scenarios and beat it only in S3 (`docs/planning/21_rq5_report.md`). In contact, hold
  and advance are nearly the same prediction, as they are nearly the same battle. Read small gaps in `compare`
  as ties.
- **Formation is held fixed** at its value in the starting state (depth and width; v2's centre and spread move).
- **False stand-offs (closure model).** For shallow formations the closing gate can stop the teams just outside
  reach, and the model then predicts no damage at all. Such predictions carry a warning. On training battles
  (exploratory, 25 Nov: the first 600 battles per scenario, starts with no withdraw before the horizon), 3-4% of
  predictions at 2 and 3 s were stand-offs. The real battle fought on in 10-14% of them at 2 s and 18-35% at 3 s
  (0.3-0.6% and 0.6-1.2% of all predictions). v2 walks the centre in at the game's speed and does not stop two
  flat lines (`test_stand_off_is_flagged`); a v2 prediction with no damage and no movement still gets a warning,
  but how often v2 makes one was not measured.
- **Only marines, marauders and mixed.** v2 also has frozen models for stalkers and three types
  (`models.centre_spread.load_frozen`), but their own pipelines have no JSON file yet, so the interface does not
  offer them.
- **Not checked by the code:** whether the battle resembles the training battles (6-14 Red units, Blue / Red
  strength ratio 0.85-1.18 at the start, open map, the scripted Red AI). Uneven mixes were tested; underdog
  battles (S4) are outside the range.

## What ties it to SMAClite

Relevant for another simulator such as VR-Forces:

- unit hp, range, radius and (v2) walking speed come from SMAClite's unit files (`states.typed.unit_stats`), also
  when a model is loaded from JSON; so SMAClite must be installed, and new unit types need an entry there and a
  refit;
- the firing limit of 6 and the withdraw radius are SMAClite and script settings, stored in each model's file;
- `state_from_units` is the only place a state enters, and takes plain unit tables.

## Rebuilding the files

```bash
uv run scripts/export_world_models.py
```

This needs the fitted pickles in `data/` (from `experiments/generalisation/frozen_models.py`, and
`data/processed/v2_blind/frozen_v2.pkl` with `blind_rows.json` for v2). Loading the JSON files does not. Each v2
file holds the army's whole closure pipeline plus the centre and spread equations, so it loads on its own.

## Where the v2 code is

Pipeline v2 is part of the package (moved 28 Nov, no number changed; `tests/test_centre_spread.py` checks the
package against the scripts bitwise on val battles of marines, stalkers, mixed and three types):

| package | moved from |
|---|---|
| `models/centre_spread.py`: `CentreSpreadPipeline` (alias `TypedCS`), `fit`, `speeds`, `lib_c_walk` | `experiments/generalisation/centre_spread_types.py` |
| `models/centre_spread.py`: `contact`, `lib_c`, `lib_s` | `experiments/generalisation/centre_spread.py` |
| `models/centre_spread.py`: `interp_share` | `experiments/checks/three_distances.py` |
| `models/centre_spread.py`: `load_frozen`, `base_model`, `start_points` | new: the frozen files, and the planner's start points |
| `states/margins.py`: `margin_points`, with the empty-type guard | `centre_spread_types.margin_points` + `experiments/planning/v2_plan52.safe_margin_points` |
| `envs/planner.py`: `CentreSpreadPlannerPolicy` | `experiments/planning/v2_plan52.V2PlannerPolicy` |

`v2_plan52.py` now imports these (its old names remain for `v2_plan54.py`). The three scripts in the first
three rows are left byte-identical: their checksums are in `data/processed/v2_blind/frozen.sha256`, and
`v2_blind.py` and `v2_bigger.py` refuse to run if they change.
