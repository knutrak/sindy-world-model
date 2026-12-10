# ruff: noqa: E501
"""Spread ablation on val: is the spread state worth keeping?

The frozen one fit (physical library, fit_rates.json) is simulated from the val starts of
one_fit_rollout.py three ways: the spread stepped by its equation (as frozen), the spread held at its
start value, and the spread set to 0 (front = centre = back). Nothing is refitted; test is not read.
Scores: side health error and lead (margin) R2 at 1, 2, 4, 8 s, and contact arrival; paired bootstrap
by battle (1000 resamples) of the difference against the frozen rollout.
Run: uv run python experiments/final/spread_ablation.py [army ...]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from one_fit import ARMIES, OUT  # noqa: E402
from one_fit_rollout import EVERY_START, KMAX, per_start, score, series  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402

MODES = ("model", "hold", "zero")


def run(model, S, types, starts, mode):
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    m = OneFit(model, "physical", types, S["r_wd"])
    at = lambda name: S[name][starts]  # noqa: E731
    return m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES},
        {s: S[f"focus_{s}"][idx] for s in U.SIDES},
        KMAX,
        spread=mode,
    )


def r2(d):
    return 1 - ((d.pred - d.real) ** 2).sum() / ((d.real - d.real.mean()) ** 2).sum()


def boot(ps, mode, h, rng, n=1000):
    """Paired bootstrap by battle of mode minus model: health error and lead R2."""
    a = ps[(ps.model == "model") & (ps.h == h)].set_index(["ep", "start"])
    b = ps[(ps.model == mode) & (ps.h == h)].set_index(["ep", "start"]).loc[a.index]
    eps = a.index.get_level_values(0).unique().to_numpy()
    ga, gb = dict(list(a.groupby(level=0))), dict(list(b.groupby(level=0)))
    de, dr = [], []
    for _ in range(n):
        pick = rng.choice(eps, len(eps))
        A_ = pd.concat([ga[e] for e in pick])
        B_ = pd.concat([gb[e] for e in pick])
        de.append(B_.err.mean() - A_.err.mean())
        dr.append(r2(B_) - r2(A_))
    q = lambda x: np.percentile(x, [2.5, 97.5]).round(4).tolist()  # noqa: E731
    return q(de), q(dr)


def main():
    armies = sys.argv[1:] or list(ARMIES)
    one = json.load(open(OUT / "fit_rates.json"))
    model = {eq: one[f"{eq}|physical"] for eq in U.EQUATIONS}
    rng = np.random.default_rng(0)
    rows, arrival, intervals = [], [], []
    for army in armies:
        types = ARMIES[army]
        S = series(army)
        both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
        pos = np.arange(len(both)) - S["first"]
        starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
        parts = []
        for mode in MODES:
            out, Kp, blown = run(model, S, types, starts, mode)
            res, arr = score(S, types, starts, out, Kp)
            ps = per_start(S, types, starts, out)
            ps["model"] = mode
            parts.append(ps)
            for h, (err, r2m, n) in res.items():
                rows.append(
                    {
                        "army": army,
                        "spread": mode,
                        "h": h,
                        "health error": err,
                        "lead R2": r2m,
                        "n": n,
                        "blown": float(blown.mean()),
                    }
                )
            arrival.append(
                {
                    "army": army,
                    "spread": mode,
                    "starts": arr[0],
                    "median late (s)": arr[1],
                    "never": arr[2],
                    "median true (s)": arr[3],
                }
            )
        ps = pd.concat(parts, ignore_index=True)
        for mode in MODES[1:]:
            for h in (1.0, 2.0, 4.0, 8.0):
                e, r = boot(ps, mode, h, rng)
                intervals.append(
                    {"army": army, "spread": mode, "h": h, "Δ health error 95%": e, "Δ lead R2 95%": r}
                )
        print(army, "done", flush=True)
    df = pd.DataFrame(rows)
    tag = "_".join(armies) if sys.argv[1:] else "all"
    dest = OUT / "spread_ablation"
    dest.mkdir(exist_ok=True)
    df.to_csv(dest / f"scores_{tag}.csv", index=False)
    pd.DataFrame(intervals).to_csv(dest / f"intervals_{tag}.csv", index=False)
    pd.DataFrame(arrival).to_csv(dest / f"arrival_{tag}.csv", index=False)
    for metric in ("health error", "lead R2"):
        print(df.pivot_table(index=["army", "spread"], columns="h", values=metric).round(3))
    print(pd.DataFrame(arrival).round(2).to_string(index=False))
    print(pd.DataFrame(intervals).to_string(index=False))


if __name__ == "__main__":
    main()
