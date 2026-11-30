# ruff: noqa: E501
"""One withdraw margin for every army instead of the radius each army was collected with (exp17, train and val only).

    uv run --no-sync python experiments/final/withdraw_radius.py [--out doc.md]

The radius enters only the centre equation, through the withdraw gate W = share of units with margin < r_wd - rho.
Here r_wd is replaced by rho + m with one m for every army and both sides, and the centre rate is refitted
(physical block, same threshold and sign rule as experiments/final/one_fit.py). Compared with the fit on the true
radii (7 marines, 8.67 marauders, 8.83 stalkers, 8 mixed and three types), by one-step R² on val, overall and per army.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import THR, load_rows, r2  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402

EQ, BLOCK = "centre", "physical"
MARGINS = (0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
SHOW = ("walk_own_wd", "walk_opp_wd", "wd_in_own", "wd_in_opp")


def with_radius(X, m):
    """Copy of the rows with r_wd = rho + m on both sides (None keeps the radii of the data)."""
    if m is None:
        return X
    d = dict(X.__dict__)
    d["r_wd"] = X.rho + m
    d["r_wd_opp"] = X.rho + m
    return U.Inputs(**d)


def fit_score(Xtr, ytr, Xva, yva, grp):
    L = U.library(EQ, Xtr, BLOCK)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    co, _ = signed_stlsq(T, ytr, names, THR[EQ], U.SIGNS[EQ])
    r2tr = r2(ytr, T @ co)
    del T, L
    Lv = U.library(EQ, Xva, BLOCK)
    p = sum(c * Lv[n] for n, c in zip(names, co, strict=True) if c) + np.zeros(len(yva))
    rec = {"R² train": round(r2tr, 4), "R² val": round(r2(yva, p), 4), "terms": int(np.count_nonzero(co))}
    for a in sorted(grp.unique()):
        w = (grp == a).to_numpy()
        rec[a] = round(r2(yva[w], p[w]), 4)
    coef = dict(zip(names, co, strict=True))
    for n in SHOW:
        rec[n] = round(float(coef.get(n, 0.0)), 3)
    return rec


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    args = a.parse_args()
    Xtr, Ytr = load_rows("train")
    Xva, Yva = load_rows("val")
    ytr, yva = Ytr[U.TARGET[EQ]].to_numpy(), Yva[U.TARGET[EQ]].to_numpy()
    grp = Yva.army
    rows = []
    for m in (None, *MARGINS):
        rec = {"radius": "per army (data)" if m is None else f"rho + {m:g}"}
        rec.update(fit_score(with_radius(Xtr, m), ytr, with_radius(Xva, m), yva, grp))
        rows.append(rec)
        print(rec, flush=True)
    df = pd.DataFrame(rows)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    margin_data = {"marines": 7 - 5.75, "marauders": 8.67 - 6, "stalkers": 8.83 - 6, "mixed/triple": 8 - 6}
    text = "\n".join(
        [
            "# One withdraw margin for every army (centre equation, physical block)",
            "",
            "r_wd replaced by rho + m on both sides, for every army; centre rate refitted on train, scored on val. "
            "Margins in the data (r_wd - reach): "
            + ", ".join(f"{k} {v:.2f}" for k, v in margin_data.items())
            + ".",
            "",
            *md,
            "",
        ]
    )
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
