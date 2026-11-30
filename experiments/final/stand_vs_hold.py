# ruff: noqa: E501
"""Paired test: hold (exp17) against stand (exp20), the same battles with every hold segment played as stand.

    uv run --no-sync python experiments/final/stand_vs_hold.py rows
    uv run --no-sync python experiments/final/stand_vs_hold.py fit [--out doc.md]

Stand takes the place of hold in the control vector (u = [advance, hold/stand, withdraw, focus]), so the library is
unchanged: walk_*_hold = hold · v · g · K. Under hold the whole side walks once in contact (physics -1); a standing unit
never walks (physics 0), so the hold terms should drop out on exp20. The control is the same 2,500 + 1,000 battles
from exp17's cached rows. Both are fitted like the one fit (physical block, all four rates, thresholds and sign rule)
and scored by one-step R² on their own val, overall, per army and on rows where a side holds or stands. Plus how the
battles change: duration, Blue wins, and the share of time with neither side in contact. Train and val only.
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
from centre_spread_types import build  # noqa: E402
from one_fit import ARMIES, EVERY, THR, r2  # noqa: E402
from uniform_withdraw import N  # noqa: E402
from uniform_withdraw import load as load_paired  # noqa: E402

from sindy_wm.io import storage  # noqa: E402
from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

EXP = "exp20_stand"
OUT = DATA_DIR / "processed" / EXP / "one_fit"
BLOCK = "physical"


def build_rows():
    for army, types in ARMIES.items():
        subprocess.run(
            ["uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "build_typed_states.py"),
             f"{EXP}/{army}", *(t.upper() for t in types), "train", "val"],
            check=True,
        )  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    for split in N:
        Xs, Ys = [], []
        for army, types in ARMIES.items():
            st = pd.read_parquet(DATA_DIR / "processed" / EXP / f"{army}_typed" / f"{split}.parquet")
            for col in ("movement", "red_movement"):
                st[col] = st[col].replace("stand", "hold")  # stand takes hold's place in the control vector
            st = add_controls(st)
            d = RAW_DIR / EXP / army / split
            P = build(f"{EXP}/{army}", split, tuple(t.upper() for t in types))
            m = json.load(open(d / "manifest.json"))["config"]
            r_wd = {
                "blue": m["policy"]["params"]["withdraw_radius"],
                "red": m["red_policy"]["params"]["withdraw_radius"],
            }
            X, Y = U.rows(st, P, types, r_wd)
            keep = (Y.step.to_numpy() % EVERY) == 0
            Y = Y[keep].reset_index(drop=True)
            Y["army"] = army
            Xs.append(X.take(keep))
            Ys.append(Y)
            print(f"  {army} {split}: {len(Y):,} rows", flush=True)
        X = {f.name: np.concatenate([getattr(x, f.name) for x in Xs]) for f in fields(U.Inputs)}
        np.savez(OUT / f"rows_{split}.npz", **X)
        pd.concat(Ys, ignore_index=True).to_parquet(OUT / f"keys_{split}.parquet")


def load(which, split):
    if which == "exp17 (hold)":
        return load_paired("exp17", split)
    z = np.load(OUT / f"rows_{split}.npz")
    return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
        OUT / f"keys_{split}.parquet"
    )


def fit(eq, X, y):
    L = U.library(eq, X, BLOCK)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    co, _ = signed_stlsq(T, y, names, THR[eq], U.SIGNS[eq])
    return dict(zip(names, co, strict=True))


def scores(eq, coef, X, Y):
    L = U.library(eq, X, BLOCK)
    p = sum(c * L[n] for n, c in coef.items() if c) + np.zeros(len(Y))
    y = Y[U.TARGET[eq]].to_numpy()
    hold = (X.U_own[:, 1] == 1) | (X.U_opp[:, 1] == 1)
    rec = {
        "terms": sum(1 for v in coef.values() if v),
        "R² val": round(r2(y, p), 3),
        "R² hold/stand rows": round(r2(y[hold], p[hold]), 3),
    }
    for a in ARMIES:
        w = (Y.army == a).to_numpy()
        rec[a] = round(r2(y[w], p[w]), 3)
    return rec


def battles(exp, split):
    """Duration, Blue wins and share of steps with no side in contact, per army (first N battles)."""
    out = {}
    for army in ARMIES:
        st = pd.read_parquet(DATA_DIR / "processed" / exp / f"{army}_typed" / f"{split}.parquet")
        st = st[st.index.get_level_values(0) < N[split]]
        reach = st[[c for c in st.columns if c.startswith("reach_")]].sum(axis=1)
        g = st.groupby(level=0)
        idx = storage.load_episode_index(
            RAW_DIR
            / exp
            / army
            / (split if exp != "exp17_final" else f"{split}_0" if split == "train" else split)
        )
        idx = idx[idx.episode_idx < N[split]]
        out[army] = {"battle s (median)": round(float(g.size().median()) / 8, 1), "Blue wins": round(float(idx.battle_won.mean()), 3),
                     "no contact (share of steps)": round(float((reach == 0).mean()), 3)}  # fmt: skip
    return out


def md(rows):
    df = pd.DataFrame(rows)
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + [
        "| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)
    ]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        build_rows()
        return
    names = ("exp17 (hold)", "exp20 (stand)")
    D = {w: (load(w, "train"), load(w, "val")) for w in names}
    lines = ["# Hold (exp17) against stand (exp20), paired battles", ""]
    brows = []
    for w, exp in zip(names, ("exp17_final", EXP), strict=True):
        for army, v in battles(exp, "val").items():
            brows.append({"data": w, "army": army, **v})
    lines += ["## The battles (val)", "", *md(brows), ""]
    rows, eqs = [], {}
    for eq in U.EQUATIONS:
        for w, ((X, Y), (Xv, Yv)) in D.items():
            c = fit(eq, X, Y[U.TARGET[eq]].to_numpy())
            eqs[(eq, w)] = c
            rows.append({"equation": eq, "data": w, **scores(eq, c, Xv, Yv)})
    lines += ["## One-step R² on own val (physical block)", "", *md(rows), ""]
    lines += ["## Centre equation (hold terms: physics -1 under hold, 0 under stand)", ""]
    for w in names:
        c = eqs[("centre", w)]
        lines += [
            f"**{w}**",
            "",
            "```",
            "c' = " + "\n     ".join(f"{v:+.3f}·{n}" for n, v in c.items() if v),
            "```",
            "",
        ]
    # how distinct the third intent is from advance: mean c'/v on rows in contact, by own movement
    drows = []
    for w, ((X, Y), _) in D.items():
        rate = Y[U.TARGET["centre"]].to_numpy() / X.v_own
        for mv, i in (("advance", 0), ("hold/stand", 1), ("withdraw", 2)):
            for k, sel in (("before contact", X.K_own < 0.5), ("in contact", X.K_own >= 0.5)):
                s = (X.U_own[:, i] == 1) & (X.U_opp[:, 0] == 1) & sel
                drows.append(
                    {
                        "data": w,
                        "own movement (enemy advances)": mv,
                        "contact": k,
                        "rows": int(s.sum()),
                        "mean c'/v": round(float(rate[s].mean()), 3),
                    }
                )
    lines += ["## How the own movement changes the centre (train, enemy advancing)", "", *md(drows), ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
