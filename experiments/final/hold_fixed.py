# ruff: noqa: E501
"""Paired pilot: hold with every army at largest reach + 2.5 (exp23) against exp17's radii, the same battles.

    uv run --no-sync python experiments/final/hold_fixed.py rows
    uv run --no-sync python experiments/final/hold_fixed.py fit [--out doc.md]

Both arms are the exp17 design with hold; only the withdraw radius differs. exp17 arm: the first 500 battles of exp17
train_0 and the first 200 of exp17 val (cached rows). exp23 arm: the same seeds replayed with radius reach + 2.5.
Each is fitted like the one fit (physical block, all four rates) on its own train and scored on its own val: one-step
R² and rollouts from every 8th step for 8 s (centre error, health error, margin R²).

Rule, fixed before the exp23 data were collected: a full collection with reach + 2.5 follows only if exp23's 8 s
centre error, averaged over the five armies, is more than 3 % below exp17's and its health error is not higher.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import radius_rule as R  # noqa: E402
from one_fit import ARMIES, r2  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, score  # noqa: E402
from order_contact_rollout import centre_error  # noqa: E402
from uniform_withdraw import load as load_paired  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402

R.SETS = {"exp17 radii": "exp17_final", "reach + 2.5": "exp23_hold_fixed25"}
N_VAL = 200


def load(arm, split):
    if arm == "exp17 radii":
        return load_paired("exp17", split)
    return R.load(arm, split)


def rollouts(model, arm, army):
    types = ARMIES[army]
    S = R.series(arm, army)
    both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
    pos = np.arange(len(both)) - S["first"]
    starts = np.flatnonzero(
        both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]) & (S["ep"] < N_VAL)
    )
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    m = OneFit(model, "physical", types, {s: S[f"r_wd_{s}"][starts] for s in U.SIDES})
    at = lambda name: S[name][starts]  # noqa: E731
    out, _, blown = m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys}, {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys}, {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES}, {s: S[f"focus_{s}"][idx] for s in U.SIDES}, KMAX,
    )  # fmt: skip
    res, _ = score(S, types, starts, out)
    return (
        res,
        centre_error(S, types, starts, m.last_c, np.ones(len(starts), bool)),
        float(blown.mean()),
        len(starts),
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        R.build_rows("reach + 2.5")
        return
    one, roll = [], []
    for arm in R.SETS:
        X, Y = load(arm, "train")
        Xv, Yv = load(arm, "val")
        model = R.fit_all(X, Y)
        for eq in U.EQUATIONS:
            y, p = Yv[U.TARGET[eq]].to_numpy(), R.predict(model, eq, Xv)
            rec = {
                "radius": arm,
                "equation": eq,
                "terms": int(np.count_nonzero(model[eq]["coef"])),
                "R² val": round(r2(y, p), 3),
            }
            for army in ARMIES:
                w = (Yv.army == army).to_numpy()
                rec[army] = round(r2(y[w], p[w]), 3)
            one.append(rec)
        del X, Y, Xv, Yv
        for army in ARMIES:
            res, ce, blown, n = rollouts(model, arm, army)
            for h in HORIZONS:
                roll.append(
                    {
                        "radius": arm,
                        "army": army,
                        "h": h,
                        "centre error": ce[h],
                        "health error": res[h][0],
                        "margin R²": res[h][1],
                        "starts": n,
                        "blown": blown,
                    }
                )
            print(f"  {arm} {army} done", flush=True)
    D = pd.DataFrame(roll)
    lines = [
        "# Hold with reach + 2.5 against exp17's radii (paired pilot)",
        "",
        __doc__.split("\n\n", 2)[2].strip(),
        "",
    ]
    lines += ["## One-step R² on own val", "", *R.md(pd.DataFrame(one)), ""]
    for metric in ("centre error", "health error", "margin R²"):
        t = D.pivot_table(index="army", columns=["h", "radius"], values=metric, sort=False).round(3)
        lines += [f"## Rollouts: {metric}", "", "```", t.to_string(), "```", ""]
    at8 = (
        D[D.h == 8.0]
        .groupby("radius", sort=False)[["centre error", "health error", "margin R²"]]
        .mean()
        .round(4)
    )
    lines += ["## Mean over the five armies at 8 s", "", "```", at8.to_string(), "```", ""]
    c17, c23 = at8.loc["exp17 radii", "centre error"], at8.loc["reach + 2.5", "centre error"]
    h17, h23 = at8.loc["exp17 radii", "health error"], at8.loc["reach + 2.5", "health error"]
    go = (c23 < 0.97 * c17) and (h23 <= h17)
    lines += [
        f"**Rule: {'met, collect at full size' if go else 'not met, no full collection'}** (centre {c23:.4f} vs {c17:.4f}, health {h23:.4f} vs {h17:.4f}).",
        "",
    ]
    lines += [f"Non-finite rollouts (largest share): {D.blown.max():.4f}", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
