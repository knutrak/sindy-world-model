# ruff: noqa: E501, E731
"""Bigger battles: v2 against the own pipeline outside the training sizes (plan: docs/generalisation/34_v2_bigger_plan.md).

Uses the blind test's evaluation (`v2_blind.one`) unchanged on exp16; frozen files checked by checksum.
uv run --no-sync python experiments/generalisation/v2_bigger.py   -> docs/generalisation/35_v2_bigger.md
"""

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
import pandas as pd  # noqa: E402
import v2_blind as V2B  # noqa: E402

SETS = {  # set -> army whose models are used
    "marines_ctrl": "marines",
    "marines_mid": "marines",
    "marines_big": "marines",
    "marauders_ctrl": "marauders",
    "marauders_big": "marauders",
}
LARGEST = {"marines": "marines_big", "marauders": "marauders_big"}
DOC = ROOT / "docs" / "generalisation" / "35_v2_bigger.md"
PLAN = "34_v2_bigger_plan.md"
PARTS = {  # second part (plan 36): mixed and three types; `v2_bigger.py mix` -> 37
    "mix": (
        {"mixed_ctrl": "mixed", "mixed_big": "mixed", "triple_ctrl": "triple", "triple_big": "triple"},
        {"mixed": "mixed_big", "triple": "triple_big"},
        ROOT / "docs" / "generalisation" / "37_v2_bigger_mix.md",
        "36_v2_bigger_mix_plan.md",
    )
}


def main():
    global SETS, LARGEST, DOC, PLAN
    if len(sys.argv) > 1:
        SETS, LARGEST, DOC, PLAN = PARTS[sys.argv[1]]
    V2B.check_frozen()
    V2B.EXP = "exp16_bigger"
    v2 = pickle.load(open(V2B.FROZEN / "frozen_v2.pkl", "rb"))
    rows = []
    for name, army in SETS.items():
        V2B.ARMIES[name] = V2B.ARMIES[army]  # same data, types and own model; the set's name is the folder
        rows += [dict(r, set=name) for r in V2B.one(name, {name: v2[army]})]
        print("done", name, flush=True)
    t = pd.DataFrame(rows)
    v = t[t.model == "v2"].set_index(["set", "h"])
    o = t[t.model == "own"].set_index(["set", "h"])
    g1 = {
        s: bool(v.loc[(s, 2.0), "margin 95%"][1] < 0 and v.loc[(s, 4.0), "margin 95%"][1] < 0)
        for s in LARGEST.values()
    }
    gain = (v["margin R²"] - o["margin R²"]).xs(4.0, level="h")
    g2 = {a: bool(gain[s] > gain[f"{a}_ctrl"]) for a, s in LARGEST.items()}
    g3 = {
        s: bool(v.loc[(s, 2.0), "health ratio"] <= 1.05 and v.loc[(s, 4.0), "health ratio"] <= 1.10)
        for s in LARGEST.values()
    }
    g4 = bool((t["not finite"] == 0).all())
    fmt = lambda x: f"[{x[0]:+.4f}, {x[1]:+.4f}]" if isinstance(x, tuple | list) else x
    for c in ("health 95%", "margin 95%"):
        t[c] = t[c].map(fmt)
    summary = pd.DataFrame(
        {
            "own margin R²": o["margin R²"],
            "v2 margin R²": v["margin R²"],
            "oracle margin R²": t[t.model == "oracle"].set_index(["set", "h"])["margin R²"],
            "own health error": o["health error"],
            "v2 health ratio": v["health ratio"],
            "own reach bias B": o["reach bias B"],
            "v2 reach bias B": v["reach bias B"],
        }
    ).reindex(list(SETS), level=0)
    pd.set_option("display.width", 250)
    lines = [
        "# Bigger battles: v2 against the own pipeline outside the training sizes: results",
        "",
        f"Plan: `{PLAN}`. Script: `experiments/generalisation/v2_bigger.py` (the blind test's evaluation).",
        "Data: exp16 (seeds 63 x00 000 +), 500 battles per set. Frozen models unchanged.",
        "",
        "## Rules",
        "",
        f"- **G1 (primary, margin better at 2 s and 4 s in the largest sets, both armies): {'met' if all(g1.values()) else 'not met'}** {json.dumps(g1)}",
        f"- **G2 (v2's margin R² gain at 4 s larger in the largest set than in control): {'met' if all(g2.values()) else 'not met'}** {json.dumps(g2)}",
        f"- **G3 (health ≤ 1.05 × own at 2 s, ≤ 1.10 × own at 4 s, largest sets): {'met' if all(g3.values()) else 'not met'}** {json.dumps(g3)}",
        f"- **G4 (stable): {'met' if g4 else 'not met'}**",
        "",
        "## Summary",
        "",
        "```",
        summary.round(3).to_string(),
        "```",
        "",
        "## All numbers",
        "",
        "```",
        t.round(4).to_string(index=False),
        "```",
        "",
    ]
    DOC.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
