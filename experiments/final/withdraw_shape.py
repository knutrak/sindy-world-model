# ruff: noqa: E501
"""Shape of the withdraw term in the centre equation: share of units inside the radius, or a step for the median unit?

    uv run --no-sync python experiments/final/withdraw_shape.py [--out doc.md]

The centre c is the median margin. The physical term walk_own_wd = wd · v · W uses W = the share of the type's units
inside the withdraw radius (margin < r_wd - rho), so c' grows in proportion to that share. But the median only moves
once the median unit walks, which suggests a step at W = 0.5: G = Phi((r_wd - rho - c) / GATE), the median unit inside
the radius, with the same width as the walking gate of advance.

1. Measured shape: on rows where the own side withdraws and the enemy holds (the enemy then stands until contact),
   the mean of c' / v by bins of W and by bins of r_wd - rho - c (how far the median unit is inside the radius).
2. Refits of the centre rate (physical block, one-fit thresholds and sign rule) with the share gate (as now), the median
   gate, and both offered; one-step R² on val. On exp17 (the one fit's rows) and exp19 (radius drawn per battle).
Train and val only.
"""

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import ARMIES, THR, r2  # noqa: E402
from one_fit import load_rows as load17  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR  # noqa: E402

EQ, BLOCK = "centre", "physical"


def load19(split):
    d = DATA_DIR / "processed" / "exp19_random_wd" / "one_fit"
    z = np.load(d / f"rows_{split}.npz")
    return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
        d / f"keys_{split}.parquet"
    )


def gates(X):
    W = U.share_below(X, X.r_wd - X.rho)
    W_o = U.share_below(X, X.r_wd_opp - X.rho)
    G = ndtr((X.r_wd - X.rho - X.c) / U.GATE)
    G_o = ndtr((X.r_wd_opp - X.rho - X.c) / U.GATE)  # enemy read off the own margins, as for W_o
    return W, W_o, G, G_o


def library(X, gate):
    L = U.library(EQ, X, BLOCK)
    W, W_o, G, G_o = gates(X)
    wd, wd_o = X.U_own[:, 2], X.U_opp[:, 2]
    if gate == "median":
        L["walk_own_wd"] = wd * X.v_own * G
        L["walk_opp_wd"] = wd_o * X.v_opp * G_o
    elif gate == "both":
        L["walk_own_wd_med"] = wd * X.v_own * G
        L["walk_opp_wd_med"] = wd_o * X.v_opp * G_o
    return L


def fit_score(X, Y, Xv, Yv, gate):
    L = library(X, gate)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    signs = dict(U.SIGNS[EQ])
    if gate == "both":
        signs.update({"walk_own_wd_med": 1, "walk_opp_wd_med": 1})
    co, _ = signed_stlsq(T, Y[U.TARGET[EQ]].to_numpy(), names, THR[EQ], signs)
    del T, L
    coef = dict(zip(names, co, strict=True))
    Lv = library(Xv, gate)
    p = sum(c * Lv[n] for n, c in coef.items() if c) + np.zeros(len(Yv))
    y = Yv[U.TARGET[EQ]].to_numpy()
    wd = (Xv.U_own[:, 2] == 1) | (Xv.U_opp[:, 2] == 1)
    rec = {
        "gate": gate,
        "terms": sum(1 for v in coef.values() if v),
        "R² val": round(r2(y, p), 3),
        "R² wd rows": round(r2(y[wd], p[wd]), 3),
    }
    for a in ARMIES:
        w = (Yv.army == a).to_numpy()
        rec[a] = round(r2(y[w], p[w]), 3)
    for n in ("walk_own_wd", "walk_opp_wd", "walk_own_wd_med", "walk_opp_wd_med", "wd_in_own", "wd_in_opp"):
        if n in coef:
            rec[n] = round(float(coef[n]), 3)
    return rec


def measured(X, Y):
    sel = (X.U_own[:, 2] == 1) & (X.U_opp[:, 1] == 1)
    W, _, _, _ = gates(X)
    inside = (X.r_wd - X.rho - X.c)[sel]
    d = pd.DataFrame({"W": W[sel], "inside": inside, "rate": Y[U.TARGET[EQ]].to_numpy()[sel] / X.v_own[sel]})
    out = []
    for col, edges in (
        ("W", [0, 0.01, 0.2, 0.4, 0.6, 0.8, 0.99, 1.0001]),
        ("inside", [-9, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2, 9]),
    ):
        g = d.groupby(pd.cut(d[col], edges, include_lowest=True), observed=True)["rate"]
        t = pd.DataFrame(
            {"rows": g.size(), "mean c'/v": g.mean().round(3), "median c'/v": g.median().round(3)}
        )
        t.index = t.index.astype(str)
        out.append((col, t))
    return int(sel.sum()), out


def md(df, index_name):
    df = df.reset_index().rename(columns={"index": index_name})
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    args = a.parse_args()
    lines = ["# Shape of the withdraw term in the centre equation", ""]
    for name, loader in (("exp17 (one fit's rows)", load17), ("exp19 (radius drawn per battle)", load19)):
        X, Y = loader("train")
        Xv, Yv = loader("val")
        n, tabs = measured(X, Y)
        lines += [
            f"## {name}",
            "",
            f"Measured on train rows where the own side withdraws and the enemy holds ({n:,} rows); physics: c'/v = 1 while walking away, 0 standing.",
            "",
        ]
        for col, t in tabs:
            label = (
                "W (share inside radius)"
                if col == "W"
                else "r_wd - rho - c (median unit inside radius if > 0)"
            )
            lines += [f"By {label}:", "", *md(t, col), ""]
        rows = [fit_score(X, Y, Xv, Yv, g) for g in ("share", "median", "both")]
        df = pd.DataFrame(rows).fillna("")
        lines += [
            "Centre refits, one-step R² on val:",
            "",
            "| " + " | ".join(df.columns) + " |",
            "|" + "---|" * len(df.columns),
        ]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)] + [""]
        print("\n".join(lines[-12:]), flush=True)
        del X, Y, Xv, Yv
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
