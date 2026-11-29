# ruff: noqa: E501
"""Walking gate on the centre (median) against per unit (share of units not yet in reach): the walking
coefficient fitted on subsets of train, and the centre equation's one-step R² on val (docs/final/01_development_log.md).

    uv run --no-sync python experiments/final/walk_gate.py      (needs the rows of experiments/final/one_fit.py)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import THR, load_rows, r2  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402

SHOW = ("walk_own_adv", "walk_opp_adv", "walk_own_adv*K", "walk_own_hold", "walk_own_wd", "wd_in_own", "1")


def fit(X, y, w, walk, block="physical"):
    C = U.library("centre", X.take(w), block, walk=walk)
    names = list(C)
    T = np.column_stack([C[n] for n in names])
    co, _ = signed_stlsq(T, y[w], names, THR["centre"], U.SIGNS["centre"])
    return names, co, r2(y[w], T @ co)


def main():
    X, Y = load_rows("train")
    Xv, Yv = load_rows("val")
    y, yv = Y.dc.to_numpy(), Yv.dc.to_numpy()
    nowd = (X.U_own[:, 2] == 0) & (X.U_opp[:, 2] == 0)
    noK = (X.K_own == 0) & (X.K_opp == 0)
    quiet = (np.abs(X.D_own) < 0.02) & (np.abs(X.D_opp) < 0.02)
    subsets = (
        ("clean: no withdraw, no contact, no deaths", nowd & noK & quiet),
        ("+ deaths", nowd & noK),
        ("+ contact", nowd),
        ("all rows", np.ones(len(y), bool)),
    )
    grp = (Yv.army + "/" + Yv.type).to_numpy()
    for walk in U.WALKS:
        print(f"\n=== walking gate: {walk}")
        for lab, w in subsets:
            names, co, rr = fit(X, y, w, walk)
            cf = dict(zip(names, co, strict=True))
            print(
                f"  {lab:44s} share {w.mean():.2f}  R² train {rr:.3f}   "
                + "  ".join(f"{cf[n]:+.3f}·{n}" for n in SHOW)
            )
        for block in ("physical", "challenger"):
            names, co, _ = fit(X, y, np.ones(len(y), bool), walk, block)
            C = U.library("centre", Xv, block, walk=walk)
            p = sum(c * C[n] for n, c in zip(names, co, strict=True) if c)
            per = "  ".join(f"{g} {r2(yv[grp == g], p[grp == g]):.3f}" for g in sorted(set(grp)))
            gen = sum(1 for n, c in zip(names, co, strict=True) if c and n.startswith("gen:"))
            print(
                f"  val R² {block:10s} {r2(yv, p):.3f} ({int(np.count_nonzero(co))} terms, {gen} generic)   {per}"
            )


if __name__ == "__main__":
    main()
