"""Write the frozen models to configs/world_models/ for `sindy_wm.world_model`.

Closure models (configs/world_models/*.json): the fitted pipelines
(`experiments/generalisation/frozen_models.py`, train only) and the error numbers already recorded by
their one held-out run (docs/generalisation/04_test_results.json).

Pipeline v2 (configs/world_models/v2/*.json): the same pipelines with the frozen centre and spread
equations (data/processed/v2_blind/frozen_v2.pkl) and the numbers recorded by v2's blind test
(data/processed/v2_blind/blind_rows.json, docs/generalisation/33). Nothing is fitted or evaluated here.

    uv run scripts/export_world_models.py
"""

import json
import pickle

import yaml

from sindy_wm.models.centre_spread import FROZEN_V2, load_frozen
from sindy_wm.paths import DATA_DIR, PROJECT_ROOT
from sindy_wm.world_model import MODEL_DIR, WorldModel

FROZEN = DATA_DIR / "processed" / "final_exploration" / "generalisation_frozen.pkl"
RESULTS = PROJECT_ROOT / "docs" / "generalisation" / "04_test_results.json"
CONFIG = PROJECT_ROOT / "configs" / "generalisation_pipeline.yaml"
# G6 on the held-out set (margin R² >= 0.3, lower bound > 0), docs/generalisation/04_test_results.md
RELIABLE_HORIZON_S = {"marines": 2, "marauders": 3, "mixed": 3}
HORIZONS_S = (1, 2, 4)
V2_ROWS = FROZEN_V2.parent / "blind_rows.json"
V2_HORIZONS_S = (1, 2, 4, 8)
# v2: the longest blind-test horizon up to which margin R² >= 0.3 (G6's threshold; the blind test recorded
# no interval for R², so G6's lower-bound part cannot be applied)
V2_MIN_R2 = 0.3


def main() -> None:
    models = pickle.load(open(FROZEN, "rb"))
    results = json.loads(RESULTS.read_text())
    scenarios = yaml.safe_load(CONFIG.read_text())["scenarios"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        table = results[name]["table"]
        # health error is per side, in ten full units of the first type (evaluation.harness.horizon_metrics)
        hp = 10 * m.L.hp[m.L.types[0]]
        info = {
            "source": "docs/generalisation/06_frozen_equations.md",
            "train": f"{scenarios[name]['experiment']}/train",
            "held_out": f"{scenarios[name]['experiment']}/{scenarios[name]['held_out']}",
            "reliable_horizon_s": RELIABLE_HORIZON_S[name],
            "held_out_error": {
                "horizon_s": list(HORIZONS_S),
                "hp": [table[f"health_{h}s"]["pipeline"] * hp for h in HORIZONS_S],
                "units": [table[f"alive_{h}s"]["pipeline"] for h in HORIZONS_S],
                "distance": [table[f"distance_{h}s"]["pipeline"] for h in HORIZONS_S],
            },
        }
        path = MODEL_DIR / f"{name}.json"
        WorldModel(name, m, info).save(path)
        print(path.relative_to(PROJECT_ROOT))
    export_v2(models, scenarios)


def export_v2(models, scenarios) -> None:
    v2, rows = load_frozen(), json.loads(V2_ROWS.read_text())
    (MODEL_DIR / "v2").mkdir(exist_ok=True)
    for name, m in models.items():
        r = {row["h"]: row for row in rows if row["army"] == name and row["model"] == "v2"}
        hp = 10 * m.L.hp[m.L.types[0]]  # health error in ten full units of the first type (team view)
        reliable = 0.0
        for h in V2_HORIZONS_S:
            if r[h]["margin R²"] < V2_MIN_R2:
                break
            reliable = h
        info = {
            "source": "docs/generalisation/32_v2_blind_plan.md, 33_v2_blind.md",
            "train": f"{scenarios[name]['experiment']}/train",
            "held_out": f"exp15_v2_blind/{name}",
            "reliable_horizon_s": reliable,
            "reliable_rule": f"longest blind-test horizon with margin R² >= {V2_MIN_R2} (point estimate)",
            "held_out_error": {
                "horizon_s": list(V2_HORIZONS_S),
                "hp": [r[h]["health error"] * hp for h in V2_HORIZONS_S],
                "margin_r2": [r[h]["margin R²"] for h in V2_HORIZONS_S],
            },
        }
        path = MODEL_DIR / "v2" / f"{name}.json"
        WorldModel(name, m, info, v2[name]).save(path)
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
