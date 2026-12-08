# SINDy world models of small-scale combat

NTNU project with FFI (Phase 1: preparation report, autumn 2026; Phase 2: master's thesis, spring 2027).
Battles in [SMAClite](https://github.com/uoe-agents/smaclite) are turned into a compact world model by sparse
identification (SINDy): one set of four equations (health, units alive, centre and spread of the distances to the
enemy) shared by every army, unit type and side, with both sides' intents as inputs. Phase 2 uses the model as a
world model for an LLM-driven agent.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync                          # creates .venv; SMAClite is pinned to a commit, rtree overridden to >=1.1
uv sync --extra explore          # adds PyTorch (only for the neural-network baseline)
uv run pytest                    # test suite
```

## Layout

```
src/sindy_wm/
  envs/       SMAClite wrapper: scenarios, battle sampling, intents for both sides (intents.py), planner
  io/         recording battles to data/raw/ (collect.py, storage.py)
  states/     per-type states and margins from the recorded units
  models/     universal.py (candidate libraries and rows), one_fit.py (simulating the shared model)
scripts/      data collection (collect_final.py = exp17) and build_typed_states.py
experiments/final/   fitting, rollouts, bootstrap, baselines, planning, test evaluation, report figures
docs/final/          protocol (00), development log (01) and one note per result (02-24)
report/              the report (separate git repo, synced with Overleaf; not in this repo)
data/, runs/         datasets and outputs (not in git)
```

## The final model

Data: exp17, five armies (marines, marauders, stalkers and two mixes), 6,000 training battles each, Red and Blue
with random intents; protocol in `docs/final/00_protocol.md`.

```bash
uv run scripts/collect_final.py run train val test test_game_red    # ~1.5 h on 8 processes
uv run python experiments/final/one_fit.py rows train val           # states and rows
uv run python experiments/final/one_fit.py fit                      # fit the three libraries
uv run python experiments/final/one_fit_rollout.py                  # 8 s rollouts on val
uv run python experiments/final/baselines.py train | rollout        # Lanchester, neural network, dense SINDy
uv run python experiments/final/planning.py run --n 100             # the model as a planner
```

The model is frozen at the cut-off in protocol amendment 2; `experiments/final/test_eval.py` reads the test sets
once and refuses to run again. Using the fitted model:

```python
from sindy_wm.models.one_fit import OneFit

model = OneFit.load("data/processed/exp17_final/one_fit/fit_rates.json", ("marine",), {"blue": 7.0, "red": 7.0})
H, Kpred, blown = model.simulate(H0, A0, c0, s0, U_in, focus, steps=64)   # see the docstring for the inputs
```

`sindy_wm.envs.planner.OneFitPlannerPolicy` plays Blue in a running battle with the model.

## Conventions

- Raw data are never overwritten; every dataset records its seeds and the git commit that produced it
  (collection refuses an uncommitted tree).
- Train, validation and test are split by battle; test sets are read once, after the model is fixed.
- Ruff for linting and formatting (pre-commit).
- Earlier models, datasets (exp01-exp16) and notebooks are kept as the development history (`docs/`, `notebooks/`).
