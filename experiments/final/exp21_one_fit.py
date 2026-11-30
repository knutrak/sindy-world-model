# ruff: noqa: E501
"""The one fit on exp21 (stand instead of hold, random withdraw margin; docs/final/16_protocol_stand.md). Train and val only.

    uv run --no-sync python experiments/final/exp21_one_fit.py rows        typed states and rows of train and val
    uv run --no-sync python experiments/final/exp21_one_fit.py fit [--out doc.md]

As experiments/final/one_fit.py (three library blocks, thresholds, sign rule, every 4th step) with stand in hold's
column of the control vector and each row's own withdraw radius (largest reach + U[1, 3], recovered from the battle's
seed). Scores on exp21 val: one-step R² per rate and block, and rollouts from every 8th step for 8 s
(models.one_fit.OneFit.simulate, as one_fit_rollout.py) with the health error, margin R² and the centre error. The
exp17 one fit's numbers on exp17 val are shown beside them (one-step recomputed from its cached rows and fit_rates.json,
rollouts recomputed with the same code). The two val sets are different battles, so the comparison is of two
models each on its own design, not a paired test. The test splits are not built or read.
"""

import argparse
import json
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
sys.path.insert(0, str(ROOT / "scripts"))
from centre_spread_types import build  # noqa: E402
from collect_random_wd import side_radii  # noqa: E402
from collect_stand_final import SPLITS as SPLITS21  # noqa: E402
from one_fit import ARMIES, EVERY, fit_all, r2  # noqa: E402
from one_fit import OUT as OUT17  # noqa: E402
from one_fit import load_rows as load17  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, score  # noqa: E402
from one_fit_rollout import series as series17  # noqa: E402
from order_contact_rollout import centre_error  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.paths import DATA_DIR  # noqa: E402

EXP = "exp21_stand"
OUT = DATA_DIR / "processed" / EXP / "one_fit"
SPLITS = ("train", "val")
ROLL_BLOCKS = ("physical", "challenger")


def typed(army, split):
    st = pd.read_parquet(DATA_DIR / "processed" / EXP / f"{army}_typed" / f"{split}.parquet")
    for col in ("movement", "red_movement"):
        st[col] = st[col].replace("stand", "hold")  # stand takes hold's place in the control vector
    return add_controls(st)


def radii(army, split, st):
    """{side: radius per battle}, battles ordered as np.unique(episode ids); checks the seeds."""
    t = list(ARMIES).index(army)
    first = SPLITS21[split][1] + 20_000 * t
    seeds = st.groupby(level=0)["seed"].first()
    assert (seeds.to_numpy() == first + seeds.index.to_numpy()).all(), "seed is not first seed + episode"
    r = [side_radii(army, int(s)) for s in seeds.to_numpy()]
    return seeds.index.to_numpy(), {s: np.array([x[s] for x in r]) for s in U.SIDES}


def build_rows():
    for army, types in ARMIES.items():
        subprocess.run(
            ["uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "build_typed_states.py"),
             f"{EXP}/{army}", *(t.upper() for t in types), *SPLITS],
            check=True,
        )  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        Xs, Ys = [], []
        for army, types in ARMIES.items():
            st = typed(army, split)
            P = build(f"{EXP}/{army}", split, tuple(t.upper() for t in types))
            X, Y = U.rows(st, P, types, {"blue": 0.0, "red": 0.0})
            eps, R = radii(army, split, st)
            pos = np.searchsorted(eps, Y.ep.to_numpy())
            side = Y.side.to_numpy()
            X.r_wd = np.where(side == "blue", R["blue"][pos], R["red"][pos])
            X.r_wd_opp = np.where(side == "blue", R["red"][pos], R["blue"][pos])
            keep = (Y.step.to_numpy() % EVERY) == 0
            Y = Y[keep].reset_index(drop=True)
            Y["army"] = army
            Xs.append(X.take(keep))
            Ys.append(Y)
            print(f"  {army} {split}: {len(Y):,} rows", flush=True)
        X = {f.name: np.concatenate([getattr(x, f.name) for x in Xs]) for f in fields(U.Inputs)}
        np.savez(OUT / f"rows_{split}.npz", **X)
        pd.concat(Ys, ignore_index=True).to_parquet(OUT / f"keys_{split}.parquet")


def load21(split):
    z = np.load(OUT / f"rows_{split}.npz")
    return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
        OUT / f"keys_{split}.parquet"
    )


def predict(m, eq, block, X):
    L = U.library(eq, X, block)
    return sum(c * L[n] for n, c in zip(m["names"], m["coef"], strict=True) if c) + np.zeros(len(X))


def one_step(model, Xv, Yv, data):
    rows = []
    for eq in U.EQUATIONS:
        y = Yv[U.TARGET[eq]].to_numpy()
        for block in U.BLOCKS:
            m = model[(eq, block)]
            p = predict(m, eq, block, Xv)
            rec = {
                "data": data,
                "equation": eq,
                "block": block,
                "terms": int(np.count_nonzero(m["coef"])),
                "R² val": round(r2(y, p), 3),
            }
            for a in ARMIES:
                w = (Yv.army == a).to_numpy()
                rec[a] = round(r2(y[w], p[w]), 3)
            rows.append(rec)
    return rows


def series21(army, split="val"):
    types = ARMIES[army]
    st = typed(army, split)
    P = build(f"{EXP}/{army}", split, tuple(t.upper() for t in types)).reindex(st.index)
    ep = st.index.get_level_values(0).to_numpy()
    n = len(st)
    S = {"ep": ep}
    S["last"] = pd.Series(np.arange(n)).groupby(ep).transform("max").to_numpy()
    S["first"] = pd.Series(np.arange(n)).groupby(ep).transform("min").to_numpy()
    eps, R = radii(army, split, st)
    pos = np.searchsorted(eps, ep)
    col = lambda name: st[name].to_numpy(float) if name in st else np.zeros(n)  # noqa: E731
    for s in U.SIDES:
        p = "" if s == "blue" else "red_"
        S[f"r_wd_{s}"] = R[s][pos]
        S[f"U_{s}"] = st[[f"{p}advance", f"{p}hold", f"{p}withdraw"]].to_numpy(float)
        S[f"focus_{s}"] = st[f"{p}focus"].to_numpy(float)
        S[f"K_{s}"] = (sum(col(f"reach_{s}_{t}") for t in types) > 0).astype(float)
        for t in types:
            S[f"H_{s}_{t}"], S[f"A_{s}_{t}"] = col(f"health_{s}_{t}"), col(f"alive_{s}_{t}")
            f_, c, b = (
                P[f"{q}_{s}_{t}"].to_numpy(float) if f"{q}_{s}_{t}" in P else np.full(n, np.nan)
                for q in "fcb"
            )
            S[f"c_{s}_{t}"], S[f"s_{s}_{t}"] = c, np.maximum(b - f_, 0)
        S[f"full_{s}"] = sum(S[f"A_{s}_{t}"][S["first"]] * 10 * U.full_health(t) for t in types)
    return S


def rollouts(model_eq, block, S, types, r_wd):
    both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
    pos = np.arange(len(both)) - S["first"]
    starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    rw = {s: (r_wd[s][starts] if np.ndim(r_wd[s]) else r_wd[s]) for s in U.SIDES}
    m = OneFit(model_eq, block, types, rw)
    at = lambda name: S[name][starts]  # noqa: E731
    out, _, blown = m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys}, {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys}, {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES}, {s: S[f"focus_{s}"][idx] for s in U.SIDES}, KMAX,
    )  # fmt: skip
    res, _ = score(S, types, starts, out)
    ce = centre_error(S, types, starts, m.last_c, np.ones(len(starts), bool))
    return res, ce, float(blown.mean()), len(starts)


def md(df):
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + [
        "| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)
    ]


def eq_text(m, eq):
    exp = U.EXPECTED.get(eq, {})
    return "\n      ".join(
        f"{c:+.3f}·{n}" + (f" [exp {exp[n]:+g}]" if exp.get(n) not in (None, 0.0) else "")
        for n, c in zip(m["names"], m["coef"], strict=True) if c
    )  # fmt: skip


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        build_rows()
        return
    X, Y = load21("train")
    model21 = fit_all(X, Y)
    n_train = (len(Y), int(Y.groupby("army").ep.nunique().sum()))
    del X, Y
    json.dump({f"{e}|{b}": v for (e, b), v in model21.items()}, open(OUT / "fit_rates.json", "w"))
    one17 = json.load(open(OUT17 / "fit_rates.json"))
    model17 = {(e, b): one17[f"{e}|{b}"] for e in U.EQUATIONS for b in U.BLOCKS}
    Xv, Yv = load21("val")
    rows = one_step(model21, Xv, Yv, "exp21")
    del Xv, Yv
    Xv, Yv = load17("val")
    rows += one_step(model17, Xv, Yv, "exp17")
    del Xv, Yv
    roll = []
    for army, types in ARMIES.items():
        S21, S17 = series21(army), series17(army)
        r17 = S17["r_wd"]
        for block in ROLL_BLOCKS:
            for data, S, model, rw in (
                ("exp21", S21, model21, {s: S21[f"r_wd_{s}"] for s in U.SIDES}),
                ("exp17", S17, model17, r17),
            ):
                res, ce, blown, n = rollouts({e: model[(e, block)] for e in U.EQUATIONS}, block, S, types, rw)
                for h in HORIZONS:
                    roll.append(
                        {
                            "data": data,
                            "block": block,
                            "army": army,
                            "h": h,
                            "centre error": ce[h],
                            "health error": res[h][0],
                            "margin R²": res[h][1],
                            "starts": n,
                            "blown": blown,
                        }
                    )
        print(f"  {army} rollouts done", flush=True)
    R = pd.DataFrame(roll)
    lines = ["# The one fit on exp21 (stand, random withdraw margin) against the exp17 one fit, each on its own val", "",
             __doc__.split("\n\n", 2)[2].strip(), "", f"exp21 train: {n_train[0]:,} rows from {n_train[1]:,} battles.", ""]  # fmt: skip
    one = pd.DataFrame(rows)
    lines += [
        "## One-step R² on own val",
        "",
        *md(one.sort_values(["equation", "block", "data"], kind="stable")),
        "",
    ]
    for metric in ("centre error", "health error", "margin R²"):
        t = R.pivot_table(index=["block", "army"], columns=["h", "data"], values=metric, sort=False).round(3)
        lines += [f"## Rollouts: {metric}", "", "```", t.to_string(), "```", ""]
    at8 = (
        R[R.h == 8.0]
        .groupby(["block", "data"], sort=False)[["centre error", "health error", "margin R²"]]
        .mean()
        .round(4)
    )
    lines += ["## Mean over the five armies at 8 s", "", "```", at8.to_string(), "```", ""]
    lines += ["## exp21 physical equations", ""]
    for eq in U.EQUATIONS:
        lines += [f"**{eq}**", "", "```", f"{eq}' = {eq_text(model21[(eq, 'physical')], eq)}", "```", ""]
    lines += [f"Non-finite rollouts (largest share): {R.blown.max():.4f}", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
