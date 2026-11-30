# ruff: noqa: E501
"""Withdraw radius drawn per battle and side (exp19): does the radius input carry information, is the withdraw gate
the right shape, and does withdrawing explain part of the spread? Train and val only.

    uv run --no-sync python experiments/final/random_withdraw.py rows
    uv run --no-sync python experiments/final/random_withdraw.py fit [--out doc.md]

A. Centre rate, physical block, with each row's true radius (one-fit thresholds and sign rule), val R² overall, per
   army and on rows where a side withdraws.
B. The same with the radius ignored: one fixed margin rho + 2 (the middle of the drawn range) for every row.
C. Gate shape: the centre fit with two extra terms walk_*_wd x (margin - 2), margin = r_wd - rho. If the gate W is the
   right shape, the walking speed does not depend on the radius and these coefficients are zero; and the fit of
   walk_own_wd in three bins of the own margin.
D. Spread: the physical spread library plus wd·v·W(1 - W) for each side (the share of a type that walks away while
   the rest stands still), signs free.
"""

import argparse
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
from collect_random_wd import SPLITS, side_radii  # noqa: E402
from one_fit import ARMIES, EVERY, THR, r2  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR  # noqa: E402

EXP = "exp19_random_wd"
OUT = DATA_DIR / "processed" / EXP / "one_fit"
BLOCK = "physical"
MID = 2.0


def build_rows():
    for army, types in ARMIES.items():
        subprocess.run(
            ["uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "build_typed_states.py"),
             f"{EXP}/{army}", *(t.upper() for t in types), *SPLITS],
            check=True,
        )  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    for split, (_, base) in SPLITS.items():
        Xs, Ys = [], []
        for t, (army, types) in enumerate(ARMIES.items()):
            st = add_controls(
                pd.read_parquet(DATA_DIR / "processed" / EXP / f"{army}_typed" / f"{split}.parquet")
            )
            first = base + 20_000 * t
            seeds = st.groupby(level=0)["seed"].first()
            assert (
                seeds.to_numpy() == first + seeds.index.to_numpy()
            ).all(), "seed is not first seed + episode"
            P = build(f"{EXP}/{army}", split, tuple(t_.upper() for t_ in types))
            X, Y = U.rows(st, P, types, {"blue": 0.0, "red": 0.0})  # radii set per row below
            rad = {ep: side_radii(army, first + ep) for ep in np.unique(Y.ep)}
            own = np.array([rad[e][s] for e, s in zip(Y.ep, Y.side, strict=True)])
            opp = np.array(
                [rad[e]["red" if s == "blue" else "blue"] for e, s in zip(Y.ep, Y.side, strict=True)]
            )
            X.r_wd, X.r_wd_opp = own, opp
            keep = (Y.step.to_numpy() % EVERY) == 0
            Y = Y[keep].reset_index(drop=True)
            Y["army"] = army
            Xs.append(X.take(keep))
            Ys.append(Y)
            print(f"  {army} {split}: {len(Y):,} rows, radius {own.min():.2f}-{own.max():.2f}", flush=True)
        X = {f.name: np.concatenate([getattr(x, f.name) for x in Xs]) for f in fields(U.Inputs)}
        np.savez(OUT / f"rows_{split}.npz", **X)
        pd.concat(Ys, ignore_index=True).to_parquet(OUT / f"keys_{split}.parquet")


def load(split):
    z = np.load(OUT / f"rows_{split}.npz")
    return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
        OUT / f"keys_{split}.parquet"
    )


def fixed(X, m=MID):
    d = dict(X.__dict__)
    d["r_wd"], d["r_wd_opp"] = X.rho + m, X.rho + m
    return U.Inputs(**d)


def library(eq, X, extra):
    L = U.library(eq, X, BLOCK)
    if extra == "gate":
        L["walk_own_wd*(m-2)"] = L["walk_own_wd"] * (X.r_wd - X.rho - MID)
        L["walk_opp_wd*(m-2)"] = L["walk_opp_wd"] * (X.r_wd_opp - X.rho - MID)
    if extra == "spread_mix":
        W = U.share_below(X, X.r_wd - X.rho)
        W_o = U.share_below(X, X.r_wd_opp - X.rho)
        L["wd*v*W(1-W)"] = X.U_own[:, 2] * X.v_own * W * (1 - W)
        L["wd_opp*v_opp*W(1-W)"] = X.U_opp[:, 2] * X.v_opp * W_o * (1 - W_o)
    return L


def fit(eq, X, y, extra=None):
    L = library(eq, X, extra)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    co, _ = signed_stlsq(T, y, names, THR[eq], U.SIGNS[eq])
    return dict(zip(names, co, strict=True))


def scores(eq, coef, X, Y, extra=None):
    L = library(eq, X, extra)
    p = sum(c * L[n] for n, c in coef.items() if c) + np.zeros(len(Y))
    y = Y[U.TARGET[eq]].to_numpy()
    wd = (X.U_own[:, 2] == 1) | (X.U_opp[:, 2] == 1)
    rec = {
        "terms": sum(1 for v in coef.values() if v),
        "R² val": round(r2(y, p), 3),
        "R² wd rows": round(r2(y[wd], p[wd]), 3),
    }
    for a in ARMIES:
        w = (Y.army == a).to_numpy()
        rec[a] = round(r2(y[w], p[w]), 3)
    return rec


def md_table(rows):
    df = pd.DataFrame(rows)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return md + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def eq_text(coef):
    return "\n     ".join(f"{v:+.3f}·{n}" for n, v in coef.items() if v)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        build_rows()
        return
    X, Y = load("train")
    Xv, Yv = load("val")
    yc, ys = Y[U.TARGET["centre"]].to_numpy(), Y[U.TARGET["spread"]].to_numpy()
    m_own = X.r_wd - X.rho
    lines = [
        "# Withdraw radius drawn per battle and side (exp19)",
        "",
        f"Train {len(Y):,} rows ({Y.groupby('army').ep.nunique().sum()} battles), val {len(Yv):,} rows. "
        f"Own margin r_wd - rho: {m_own.min():.2f}-{m_own.max():.2f}; corr(own, opp radius) = {np.corrcoef(X.r_wd, X.r_wd_opp)[0, 1]:.2f}.",
        "",
    ]
    cA = fit("centre", X, yc)
    cB = fit("centre", fixed(X), yc)
    cC = fit("centre", X, yc, "gate")
    rows = [
        {"fit": "A centre, true radius", **scores("centre", cA, Xv, Yv)},
        {"fit": "B centre, radius ignored (rho + 2)", **scores("centre", cB, fixed(Xv), Yv)},
        {"fit": "C centre, + walk_wd x (margin - 2)", **scores("centre", cC, Xv, Yv, "gate")},
    ]
    sD0 = fit("spread", X, ys)
    sD = fit("spread", X, ys, "spread_mix")
    rows += [
        {"fit": "D0 spread, physical", **scores("spread", sD0, Xv, Yv)},
        {"fit": "D spread, + wd·v·W(1-W)", **scores("spread", sD, Xv, Yv, "spread_mix")},
    ]
    lines += ["## One-step R² on val", "", *md_table(rows), ""]
    lines += ["## Equations", ""]
    for name, c in (("A centre, true radius", cA), ("C centre with the gate terms", cC), ("D spread", sD)):
        lines += [f"**{name}**", "", "```", eq_text(c), "```", ""]
    # walk_own_wd by own-margin bin (the rest of the equation refitted in each bin)
    brows = []
    for lo, hi in ((1.0, 1.67), (1.67, 2.33), (2.33, 3.0)):
        w = (m_own >= lo) & (m_own < hi + 1e-9)
        c = fit("centre", X.take(w), yc[w])
        brows.append(
            {
                "own margin": f"{lo:.2f}-{hi:.2f}",
                "rows": int(w.sum()),
                "walk_own_wd": round(c["walk_own_wd"], 3),
                "wd_in_own": round(c["wd_in_own"], 3),
                "walk_opp_wd": round(c["walk_opp_wd"], 3),
            }
        )
    lines += [
        "## walk_own_wd by own margin (centre refitted in each bin; physics predicts 1)",
        "",
        *md_table(brows),
        "",
    ]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
