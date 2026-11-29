# ruff: noqa: E501
"""Planning with pipeline v2 against the frozen pipeline (plan: docs/planning/52_v2_planning_plan.md).

uv run --no-sync python experiments/planning/v2_plan52.py smoke            2 battles per policy and scenario, timed
uv run --no-sync python experiments/planning/v2_plan52.py run S1 --n 400   one scenario, paired seeds 61 x00 000 +
uv run --no-sync python experiments/planning/v2_plan52.py analyse          -> docs/planning/53_v2_planning.md
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "planning"))
import closed34 as C34  # noqa: E402
import phase_b as PB  # noqa: E402
from analyse_phase_b import BEST_FIXED  # noqa: E402

from sindy_wm.envs.planner import CANDIDATES, CentreSpreadPlannerPolicy  # noqa: E402
from sindy_wm.models.centre_spread import FROZEN_V2 as V2  # noqa: E402
from sindy_wm.paths import PROJECT_ROOT  # noqa: E402
from sindy_wm.states.margins import margin_points  # noqa: E402

FIRST = {f"S{i + 1}": 61_000_000 + 100_000 * i for i in range(5)}
SMOKE = 19_960_000
MAIN = ("S1", "S2", "S5")
DOC = PROJECT_ROOT / "docs" / "planning" / "53_v2_planning.md"
_v2 = {}


# moved to the package (identical numbers, tests/test_centre_spread.py); the old names stay for v2_plan54.py
safe_margin_points = margin_points
V2PlannerPolicy = CentreSpreadPlannerPolicy


_planner = PB.planner


def planner(name, scen, wd):
    kind, h = name.split(":")
    if kind == "model-v2":
        if "cs" not in _v2:
            _v2["cs"] = pickle.load(open(V2, "rb"))
            _v2["base"] = pickle.load(open(PB.MODELS, "rb"))
        army = PB.MODEL_OF[scen]
        return V2PlannerPolicy(
            _v2["base"][army],
            _v2["cs"][army],
            commit_seconds=2.0,
            horizon_seconds=float(h[1:]),
            withdraw_radius=wd,
            candidates=CANDIDATES,
        )
    return _planner(name, scen, wd)


PB.planner = planner  # phase_b.play looks the planner up at call time (also in spawned workers)


def policies(scen):
    return ["model:h3", "model-v2:h3", BEST_FIXED[scen], "oracle5-h3"]


def analyse():
    rng = np.random.default_rng(0)
    rows, wins, margins = [], [], []
    for scen in FIRST:
        d = pd.read_csv(C34.A.OUT / f"v2plan52_{scen}.csv")
        wins.append(d.groupby("policy")["won"].mean().rename(scen))
        margins.append(d.groupby("policy")["margin"].mean().rename(scen))
        best = BEST_FIXED[scen]
        res = {}
        for label, a, b in (
            ("Q1", "model-v2:h3", "model:h3"),
            ("Q2", "model-v2:h3", best),
            ("frozen vs fixed", "model:h3", best),
            ("ceiling", "oracle5-h3", best),
        ):
            mean, lo, hi, read, n = C34.paired(d, a, b, rng)
            res[label] = mean
            rows.append(
                {
                    "scenario": scen,
                    "flag": "" if scen in MAIN else "flagged",
                    "rule": label,
                    "policy": a,
                    "against": b.removeprefix("fixed:"),
                    "difference": mean,
                    "95%": f"[{lo:+.3f}, {hi:+.3f}]",
                    "read-out": read,
                    "n": n,
                }
            )
        rows[-1]["v2 share of ceiling"] = res["Q2"] / res["ceiling"] if res["ceiling"] > 0 else np.nan
    t = pd.DataFrame(rows)

    def holds(rule):
        r = t[(t.rule == rule) & t.scenario.isin(MAIN)]["read-out"]
        return bool((r == "beats").any() and not (r == "loses").any())

    picks = []
    for scen in FIRST:
        d = pd.read_csv(C34.A.OUT / f"v2plan52_{scen}.csv")
        cols = [c for c in d if c.startswith("pick_")]
        picks.append(
            d[d.policy.isin(["model:h3", "model-v2:h3"])].groupby("policy")[cols].mean().assign(scenario=scen)
        )
    pd.set_option("display.width", 250)
    lines = [
        "# Planning with pipeline v2 against the frozen pipeline: results",
        "",
        "Plan: `52_v2_planning_plan.md`. Script: `experiments/planning/v2_plan52.py`. Seeds 61 x00 000 +, 400 per",
        "scenario, paired; five team-level candidates; scripted Red.",
        "",
        "## Wins",
        "",
        "```",
        pd.concat(wins, axis=1).round(3).to_string(),
        "```",
        "",
        "## Mean final margin (Blue − Red health, share of start)",
        "",
        "```",
        pd.concat(margins, axis=1).round(3).to_string(),
        "```",
        "",
        "## Paired comparisons (win rate)",
        "",
        "```",
        t.round(3).to_string(index=False),
        "```",
        "",
        f"**Q1 (v2 beats the frozen planner in at least one of S1, S2, S5 and loses in none): "
        f"{'holds' if holds('Q1') else 'does not hold'}.**",
        "",
        f"**Q2 (v2 beats the best fixed intent in at least one of S1, S2, S5 and loses in none): "
        f"{'holds' if holds('Q2') else 'does not hold'}.**",
        "",
        "## Picks (share of re-plans)",
        "",
        "```",
        pd.concat(picks).round(3).to_string(),
        "```",
        "",
    ]
    DOC.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["smoke", "run", "analyse"])
    p.add_argument("scenario", nargs="?")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.what == "analyse":
        return analyse()
    if a.what == "smoke":
        for scen in ("S1", "S2"):
            PB.run(scen, policies(scen), 2, a.workers, SMOKE, "_smoke", prefix="v2plan52_")
            d = pd.read_csv(C34.A.OUT / f"v2plan52_{scen}_smoke.csv")
            print(scen, d.groupby("policy")[["wall_s", "won"]].mean().round(2).to_string(), flush=True)
        return
    PB.run(a.scenario, policies(a.scenario), a.n, a.workers, FIRST[a.scenario], prefix="v2plan52_")


if __name__ == "__main__":
    main()
