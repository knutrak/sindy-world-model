# ruff: noqa: E501
"""Longer planning horizons and a three-type scenario, v2 against the frozen planner (plan: docs/planning/54).

uv run --no-sync python experiments/planning/v2_plan54.py smoke           2 battles per new policy (S1, S6), timed
uv run --no-sync python experiments/planning/v2_plan54.py select          S6: six fixed intents, 200 seeds 62 000 000 +
uv run --no-sync python experiments/planning/v2_plan54.py run S1          new policies on 53's seeds (S6: 62 100 000 +)
uv run --no-sync python experiments/planning/v2_plan54.py analyse         -> docs/planning/55_v2_horizon_triple.md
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
import v2_plan52 as V52  # noqa: E402  (patches phase_b's planner with the v2 planner)
from analyse_phase_b import BEST_FIXED  # noqa: E402

from sindy_wm.envs.episode_sampling import TripleMixSampler  # noqa: E402
from sindy_wm.envs.intents import INTENTS  # noqa: E402
from sindy_wm.envs.planner import CANDIDATES, OraclePlannerPolicy, PipelinePlannerPolicy  # noqa: E402
from sindy_wm.paths import DATA_DIR, PROJECT_ROOT  # noqa: E402

A = PB.A
A.SCENARIOS["S6"] = ("mixed_m_mrd_s", TripleMixSampler(), 8.0, 90, 62_100_000)  # as exp12
PB.MODEL_OF["S6"] = "triple"
TRIPLE = DATA_DIR / "processed" / "exp12_triple_typed" / "triple_model.pkl"
FIRST = {**V52.FIRST, "S6": 62_100_000}
SELECT = 62_000_000
SMOKE = 19_970_000
MAIN = ("S1", "S2", "S5", "S6")
FIXED = [f"fixed:{m}/{t}" for m, t in INTENTS]
DOC = PROJECT_ROOT / "docs" / "planning" / "55_v2_horizon_triple.md"
_c = {}

_planner52 = PB.planner


def planner(name, scen, wd):
    if scen != "S6":
        return _planner52(name, scen, wd)
    kind, h = name.split(":")
    if "triple" not in _c:
        _c["triple"] = pickle.load(open(TRIPLE, "rb"))
        _c["v2"] = pickle.load(open(V52.V2, "rb"))["triple"]
    kw = {
        "commit_seconds": 2.0,
        "horizon_seconds": float(h[1:]),
        "withdraw_radius": wd,
        "candidates": CANDIDATES,
    }
    if kind == "model":
        return PipelinePlannerPolicy(_c["triple"], **kw)
    if kind == "model-v2":
        return V52.V2PlannerPolicy(_c["triple"], _c["v2"], **kw)
    raise ValueError(name)


PB.planner = planner
_make = A.make_policy


def make_policy(name, wd):
    if name == "oracle5-h6":  # the five candidates, the planners' settings, horizon 6 s
        return OraclePlannerPolicy(commit_seconds=2.0, horizon_seconds=6.0, withdraw_radius=wd)
    return _make(name, wd)


A.make_policy = make_policy


def best_fixed(scen):
    if scen != "S6":
        return BEST_FIXED[scen]
    d = pd.read_csv(A.OUT / "v2plan54_S6_select.csv")
    return d.groupby("policy")["won"].mean().idxmax()


def policies(scen):
    new = ["model:h4", "model:h6", "model-v2:h4", "model-v2:h6", "oracle5-h6"]
    if scen == "S6":
        new += ["model:h3", "model-v2:h3", best_fixed("S6"), "oracle5-h3"]
    return new


def table(scen):
    parts = [pd.read_csv(A.OUT / f"v2plan54_{scen}.csv")]
    if scen != "S6":
        parts.append(pd.read_csv(A.OUT / f"v2plan52_{scen}.csv"))
    return pd.concat(parts, ignore_index=True)


def analyse():
    rng = np.random.default_rng(0)
    rows, wins, margins, picks = [], [], [], []
    for scen in FIRST:
        d = table(scen)
        best = best_fixed(scen)
        wins.append(d.groupby("policy")["won"].mean().rename(scen))
        margins.append(d.groupby("policy")["margin"].mean().rename(scen))
        cols = [c for c in d if c.startswith("pick_")]
        picks.append(d[d.policy.str.startswith("model")].groupby("policy")[cols].mean().assign(scenario=scen))
        res = {}
        for label, a, b in (
            ("H1", "model:h6", "model:h3"),
            ("H2", "model-v2:h6", "model:h3"),
            ("H3", "model-v2:h6", "model:h6"),
            ("H4", "model-v2:h6", best),
            ("4 s: v2 − frozen", "model-v2:h4", "model:h4"),
            ("v2 6 s − v2 3 s", "model-v2:h6", "model-v2:h3"),
            ("ceiling 6 s", "oracle5-h6", best),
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
        rows[-1]["v2 6 s share of 6 s ceiling"] = (
            res["H4"] / res["ceiling 6 s"] if res["ceiling 6 s"] > 0 else np.nan
        )
    t = pd.DataFrame(rows)

    def read(rule, need):
        r = t[(t.rule == rule) & t.scenario.isin(MAIN)]["read-out"]
        if need == "loses2":
            return bool((r == "loses").sum() >= 2)
        return bool((r == "beats").any() and not (r == "loses").any())

    sel = pd.read_csv(A.OUT / "v2plan54_S6_select.csv").groupby("policy")["won"].mean().round(3)
    pd.set_option("display.width", 250)
    lines = [
        "# Longer planning horizons and three-type armies, v2 against the frozen planner: results",
        "",
        "Plan: `54_v2_horizon_triple_plan.md`. Script: `experiments/planning/v2_plan54.py`. S1-S5 on `53`'s seeds (3 s",
        "results from `53`, paired); S6 three types, seeds 62 100 000 +, 400 battles; five team-level candidates.",
        "",
        "## S6: choice of the best fixed intent (200 battles, seeds 62 000 000 +)",
        "",
        "```",
        sel.to_string(),
        "```",
        f"Best fixed intent for S6: **{best_fixed('S6')}**.",
        "",
        "## Wins",
        "",
        "```",
        pd.concat(wins, axis=1).round(3).to_string(),
        "```",
        "",
        "## Mean final margin",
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
        f"- **H1 (frozen at 6 s loses to frozen at 3 s in at least two main scenarios): {'holds' if read('H1', 'loses2') else 'does not hold'}.**",
        f"- **H2 (primary; v2 at 6 s beats frozen at 3 s in at least one main scenario, loses in none): {'holds' if read('H2', 'beat') else 'does not hold'}.**",
        f"- **H3 (v2 at 6 s against frozen at 6 s): {'holds' if read('H3', 'beat') else 'does not hold'}.**",
        f"- **H4 (v2 at 6 s against the best fixed intent): {'holds' if read('H4', 'beat') else 'does not hold'}.**",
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
    p.add_argument("what", choices=["smoke", "select", "run", "analyse"])
    p.add_argument("scenario", nargs="?")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.what == "analyse":
        return analyse()
    if a.what == "smoke":
        for scen in ("S1", "S6"):
            pols = ["model:h6", "model-v2:h6", "oracle5-h6"] + (
                ["model:h3", "model-v2:h3", "fixed:hold/focus"] if scen == "S6" else []
            )
            PB.run(scen, pols, 2, a.workers, SMOKE, "_smoke", prefix="v2plan54_")
            d = pd.read_csv(A.OUT / f"v2plan54_{scen}_smoke.csv")
            print(scen, d.groupby("policy")[["wall_s", "won"]].mean().round(2).to_string(), flush=True)
        return
    if a.what == "select":
        return PB.run("S6", FIXED, 200, a.workers, SELECT, "_select", prefix="v2plan54_")
    PB.run(a.scenario, policies(a.scenario), a.n, a.workers, FIRST[a.scenario], prefix="v2plan54_")


if __name__ == "__main__":
    main()
