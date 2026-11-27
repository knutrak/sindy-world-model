# ruff: noqa: E501
"""Planning horizon sweep 2-8 s, frozen and v2 planners (plan: docs/planning/56_horizon_sweep_plan.md).

uv run --no-sync python experiments/planning/v2_plan56.py smoke        2 battles per new policy (S1, S6), timed
uv run --no-sync python experiments/planning/v2_plan56.py run S1       new horizons on 53/55's seeds
uv run --no-sync python experiments/planning/v2_plan56.py analyse      -> docs/planning/57_horizon_sweep.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "planning"))
import closed34 as C34  # noqa: E402
import phase_b as PB  # noqa: E402
import v2_plan54 as V54  # noqa: E402  (S6, the v2 and three-type planners, oracle5-h6)

from sindy_wm.paths import PROJECT_ROOT  # noqa: E402

A = PB.A
SCEN = ("S1", "S2", "S3", "S5", "S6")
MAIN = ("S1", "S2", "S5", "S6")
H = (2, 3, 4, 5, 6, 8)
NEW = [
    "model:h2",
    "model:h5",
    "model:h8",
    "model-v2:h2",
    "model-v2:h5",
    "model-v2:h8",
    "oracle5-h2",
    "oracle5-h8",
]
SMOKE = 19_980_000
DOC = PROJECT_ROOT / "docs" / "planning" / "57_horizon_sweep.md"

_make = A.make_policy


def make_policy(name, wd):
    if name == "oracle5-h2":  # the five candidates, the planners' settings, horizon 2 s
        return V54.OraclePlannerPolicy(commit_seconds=2.0, horizon_seconds=2.0, withdraw_radius=wd)
    return _make(name, wd)


A.make_policy = make_policy


def table(scen):
    parts = [pd.read_csv(A.OUT / f"v2plan56_{scen}.csv"), pd.read_csv(A.OUT / f"v2plan54_{scen}.csv")]
    if scen != "S6":
        parts.append(pd.read_csv(A.OUT / f"v2plan52_{scen}.csv"))
    d = pd.concat(parts, ignore_index=True)
    return d.drop_duplicates(["seed", "policy"])


def analyse():
    rng = np.random.default_rng(0)
    data = {s: table(s) for s in SCEN}
    curves, rows, mech = [], [], []
    for s, d in data.items():
        g = d.groupby("policy")
        for kind in ("model", "model-v2", "oracle5"):
            for h in H:
                p = f"{kind}:h{h}" if kind != "oracle5" else f"oracle5-h{h}"
                if p not in g.groups:
                    continue
                x = d[d.policy == p]
                curves.append(
                    {"scenario": s, "planner": kind, "h": h, "won": x.won.mean(), "margin": x.margin.mean()}
                )
                if kind != "oracle5":
                    mech.append(
                        {
                            "scenario": s,
                            "planner": kind,
                            "h": h,
                            "switches/replan": (x.switches / x.replans).mean(),
                            "near-tie": x.near_tie_share.mean(),
                            "withdraw": x["pick_withdraw/nearest"].mean(),
                        }
                    )
        for kind in ("model", "model-v2"):
            for h in H:
                if h == 3:
                    continue
                mean, lo, hi, read, n = C34.paired(d, f"{kind}:h{h}", f"{kind}:h3", rng)
                rows.append(
                    {
                        "scenario": s,
                        "comparison": f"{kind} {h} s − 3 s",
                        "kind": kind,
                        "h": h,
                        "difference": mean,
                        "95%": f"[{lo:+.3f}, {hi:+.3f}]",
                        "read-out": read,
                        "n": n,
                    }
                )
        for h in H:
            mean, lo, hi, read, n = C34.paired(d, f"model-v2:h{h}", f"model:h{h}", rng)
            rows.append(
                {
                    "scenario": s,
                    "comparison": f"v2 − frozen at {h} s",
                    "kind": "v2-frozen",
                    "h": h,
                    "difference": mean,
                    "95%": f"[{lo:+.3f}, {hi:+.3f}]",
                    "read-out": read,
                    "n": n,
                }
            )
    c = pd.DataFrame(curves)
    t = pd.DataFrame(rows)
    m = pd.DataFrame(mech)

    def common(h):
        ok = True
        for kind in ("model", "model-v2"):
            r = t[(t.kind == kind) & (t.h == h) & t.scenario.isin(MAIN)]["read-out"]
            ok &= bool((r == "beats").any() and not (r == "loses").any())
        return ok

    gains = [h for h in H if h != 3 and common(h)]
    pooled = c[c.scenario.isin(MAIN)].groupby(["planner", "h"])["won"].mean().unstack("h")
    best = pooled.drop(index="oracle5", errors="ignore").idxmax(axis=1)
    pd.set_option("display.width", 250)
    lines = [
        "# Planning horizon sweep, 2-8 s, frozen and v2 planners: results",
        "",
        "Plan: `56_horizon_sweep_plan.md`. Script: `experiments/planning/v2_plan56.py`. Seeds of `53`/`55` (already used:",
        "exploratory), 400 per scenario, paired across horizons; 3, 4, 6 s from `53`/`55`.",
        "",
        "## Win rate by horizon",
        "",
        "```",
        c.pivot_table(index=["scenario", "planner"], columns="h", values="won").round(3).to_string(),
        "```",
        "",
        "## Mean final margin by horizon",
        "",
        "```",
        c.pivot_table(index=["scenario", "planner"], columns="h", values="margin").round(3).to_string(),
        "```",
        "",
        "## Mean win rate over the main scenarios (S1, S2, S5, S6)",
        "",
        "```",
        pooled.round(3).to_string(),
        "```",
        "",
        f"Best horizon (highest mean over main scenarios): frozen **{best.get('model')} s**, v2 **{best.get('model-v2')} s**.",
        "",
        f"**Common gain (both planners beat 3 s in at least one main scenario, lose in none): {', '.join(f'{h} s' for h in gains) or 'none'}.**",
        "",
        "## Paired comparisons (win rate)",
        "",
        "```",
        t.drop(columns=["kind", "h"]).round(3).to_string(index=False),
        "```",
        "",
        "## Mechanism: switches per re-plan, near-tie share, withdraw share",
        "",
        "```",
        m.pivot_table(
            index=["scenario", "planner"], columns="h", values=["switches/replan", "near-tie", "withdraw"]
        )
        .round(3)
        .to_string(),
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
        for scen in ("S1", "S6"):
            PB.run(scen, NEW, 2, a.workers, SMOKE, "_smoke", prefix="v2plan56_")
            d = pd.read_csv(A.OUT / f"v2plan56_{scen}_smoke.csv")
            print(scen, d.groupby("policy")[["wall_s", "won"]].mean().round(2).to_string(), flush=True)
        return
    PB.run(a.scenario, NEW, a.n, a.workers, V54.FIRST[a.scenario], prefix="v2plan56_")


if __name__ == "__main__":
    main()
