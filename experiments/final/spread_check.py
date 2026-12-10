# ruff: noqa: E501
"""Spread check on fresh battles (amendment 3 of docs/final/00_protocol.md).

Builds the typed states of the new `check` split (1,000 battles per army, Red with its own intents, seeds
64 500 000 +) and evaluates the frozen one fit (fit_rates.json, unchanged) once, three ways: the spread stepped
by its equation (model, the frozen rollout), held at its measured start value (hold), and set to 0 (zero).
Scores at 1, 2, 4, 8 s: side health error, lead R2, contact arrival, and lead R2 in LTD2 terms (descriptive).
Paired bootstrap by battle (1000 resamples) of hold - model and zero - model. Refuses to run a second time.
Run: uv run python experiments/final/spread_check.py
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from one_fit import ARMIES, OUT  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, per_start, score, series  # noqa: E402
from spread_ablation import MODES, boot  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import DT  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPLIT = "check"
DEST = OUT / "spread_check"


def typed_states():
    for army, types in ARMIES.items():
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                str(ROOT / "scripts" / "build_typed_states.py"),
                f"exp17_final/{army}",
                *(t.upper() for t in types),
                SPLIT,
            ],
            check=True,
        )


def ltd2(H, A, side, types):
    """Sum over the side's types of units x sqrt(hp per unit) x dps (mean over the army's types as targets)."""
    tot = 0.0
    for t in types:
        a = np.asarray(A[(side, t)], float)
        h = np.asarray(H[(side, t)], float)
        hp_unit = np.divide(h * U.full_health(t), a, out=np.zeros_like(h), where=a > 1e-9)
        dps = np.mean([U.dps(t, e) for e in types])
        tot = tot + 10 * a * np.sqrt(np.maximum(hp_unit, 0)) * dps
    return tot


def ltd2_r2(S, types, starts, out, Apred):
    keys = [(s, t) for s in U.SIDES for t in types]
    first = S["first"][starts]
    full = {
        s: np.maximum(
            ltd2(
                {k: S[f"H_{k[0]}_{k[1]}"][first] for k in keys},
                {k: S[f"A_{k[0]}_{k[1]}"][first] for k in keys},
                s,
                types,
            ),
            1e-9,
        )
        for s in U.SIDES
    }
    true0 = {
        s: ltd2(
            {k: S[f"H_{k[0]}_{k[1]}"][starts] for k in keys},
            {k: S[f"A_{k[0]}_{k[1]}"][starts] for k in keys},
            s,
            types,
        )
        / full[s]
        for s in U.SIDES
    }
    pred0 = {s: ltd2(out[0], Apred[0], s, types) / full[s] for s in U.SIDES}
    res = {}
    for h in HORIZONS:
        kk = round(h / DT)
        ok = starts + kk <= S["last"][starts]
        idx = np.minimum(starts + kk, S["last"][starts])
        tr = {
            s: ltd2(
                {k: S[f"H_{k[0]}_{k[1]}"][idx] for k in keys},
                {k: S[f"A_{k[0]}_{k[1]}"][idx] for k in keys},
                s,
                types,
            )
            / full[s]
            for s in U.SIDES
        }
        pr = {s: ltd2(out[kk], Apred[kk], s, types) / full[s] for s in U.SIDES}
        real = ((tr["blue"] - tr["red"]) - (true0["blue"] - true0["red"]))[ok]
        pm = ((pr["blue"] - pr["red"]) - (pred0["blue"] - pred0["red"]))[ok]
        res[h] = float(1 - ((pm - real) ** 2).sum() / ((real - real.mean()) ** 2).sum())
    return res


def run(model, S, types, starts, mode):
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    m = OneFit(model, "physical", types, S["r_wd"])
    at = lambda name: S[name][starts]  # noqa: E731
    out, Kp, blown = m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES},
        {s: S[f"focus_{s}"][idx] for s in U.SIDES},
        KMAX,
        spread=mode,
    )
    return out, Kp, blown, m.last_A


def main():
    DEST.mkdir(exist_ok=True)
    done = DEST / "DONE"
    if done.exists():
        raise SystemExit(f"the check split was already evaluated ({done}); it is read once")
    typed_states()
    one = json.load(open(OUT / "fit_rates.json"))
    model = {eq: one[f"{eq}|physical"] for eq in U.EQUATIONS}
    rng = np.random.default_rng(0)
    rows, arrival, intervals = [], [], []
    for army, types in ARMIES.items():
        S = series(army, SPLIT)
        both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
        pos = np.arange(len(both)) - S["first"]
        starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
        parts = []
        for mode in MODES:
            out, Kp, blown, Apred = run(model, S, types, starts, mode)
            res, arr = score(S, types, starts, out, Kp)
            l2 = ltd2_r2(S, types, starts, out, Apred)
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
                        "LTD2 lead R2": l2[h],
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
            for h in HORIZONS:
                e, r = boot(ps, mode, h, rng)
                intervals.append(
                    {"army": army, "spread": mode, "h": h, "d health error 95%": e, "d lead R2 95%": r}
                )
        print(army, "done", len(starts), "starts", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "scores.csv", index=False)
    pd.DataFrame(intervals).to_csv(DEST / "intervals.csv", index=False)
    pd.DataFrame(arrival).to_csv(DEST / "arrival.csv", index=False)
    done.write_text("evaluated once\n")
    for metric in ("health error", "lead R2", "LTD2 lead R2"):
        t = df.pivot_table(index=["army", "spread"], columns="h", values=metric).round(3)
        print(metric, t, sep="\n")
        print(df.groupby(["spread", "h"])[metric].mean().unstack().round(3))
    print(pd.DataFrame(arrival).round(2).to_string(index=False))
    print(pd.DataFrame(intervals).to_string(index=False))


if __name__ == "__main__":
    main()
