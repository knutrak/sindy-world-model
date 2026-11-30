# ruff: noqa: E501
"""Contact at the order limit: the scripts' hold switches to walking when any unit can be ordered to attack, which the
game allows within 6 map units (centre to centre), not at the reach (5.75 for marines). Train and val only.

    uv run --no-sync python experiments/final/order_contact.py [--out doc.md]

The rows' team contact K is measured from the reach (any unit of the side with an enemy inside its attack reach).
Here K is replaced by the scripts' contact, K = front_distance <= 6 (the closest pair, from the typed states; the same
for both sides). The centre rate is refitted (physical block, one-fit thresholds and sign rule) with
  reach  K from the reach (as in the one fit),
  order  K at the order limit in every term that uses it (walk_*_adv*K, walk_*_hold),
  hold   K at the order limit only in the hold terms, the jam terms keep the reach,
and scored by one-step R² on val, on exp17 (the one fit's rows) and exp19. Then the withdraw plateau again: c'/v on
rows where the own side withdraws, the enemy holds, every unit is inside the radius and the enemy is not in contact.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import ARMIES, THR, r2  # noqa: E402
from one_fit import load_rows as load17  # noqa: E402
from withdraw_shape import load19  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR  # noqa: E402

EQ, BLOCK = "centre", "physical"
ORDER_LIMIT = 6.0
HOLD_TERMS = ("walk_own_hold", "walk_opp_hold")


def order_contact(exp, split, Y):
    """K at the order limit for every row of Y (keys army, ep, step)."""
    K = np.full(len(Y), np.nan)
    for army in ARMIES:
        st = pd.read_parquet(
            DATA_DIR / "processed" / exp / f"{army}_typed" / f"{split}.parquet", columns=["front_distance"]
        )
        fd = st["front_distance"]
        w = (Y.army == army).to_numpy()
        idx = pd.MultiIndex.from_arrays([Y.ep.to_numpy()[w], Y.step.to_numpy()[w]])
        K[w] = (fd.reindex(idx).to_numpy() <= ORDER_LIMIT).astype(float)
    assert np.isfinite(K).all()
    return K


def library(X, K, variant):
    if variant == "reach":
        return U.library(EQ, X, BLOCK)
    d = dict(X.__dict__)
    d["K_own"], d["K_opp"] = K, K
    L = U.library(EQ, U.Inputs(**d), BLOCK)
    if variant == "hold":
        L0 = U.library(EQ, X, BLOCK)
        L = {n: (L[n] if n in HOLD_TERMS else L0[n]) for n in L0}
    return L


def fit_score(X, Y, K, Xv, Yv, Kv, variant):
    L = library(X, K, variant)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    co, _ = signed_stlsq(T, Y[U.TARGET[EQ]].to_numpy(), names, THR[EQ], U.SIGNS[EQ])
    del T, L
    coef = dict(zip(names, co, strict=True))
    Lv = library(Xv, Kv, variant)
    p = sum(c * Lv[n] for n, c in coef.items() if c) + np.zeros(len(Yv))
    y = Yv[U.TARGET[EQ]].to_numpy()
    wd = (Xv.U_own[:, 2] == 1) | (Xv.U_opp[:, 2] == 1)
    hold = (Xv.U_own[:, 1] == 1) | (Xv.U_opp[:, 1] == 1)
    rec = {"K": variant, "terms": sum(1 for v in coef.values() if v), "R² val": round(r2(y, p), 3),
           "R² wd rows": round(r2(y[wd], p[wd]), 3), "R² hold rows": round(r2(y[hold], p[hold]), 3)}  # fmt: skip
    for a in ARMIES:
        w = (Yv.army == a).to_numpy()
        rec[a] = round(r2(y[w], p[w]), 3)
    for n in (
        "walk_own_hold",
        "walk_opp_hold",
        "walk_own_wd",
        "walk_opp_wd",
        "walk_own_adv*K",
        "walk_opp_adv*K",
    ):
        rec[n] = round(float(coef.get(n, 0.0)), 3)
    return rec


def plateau(X, Y, K):
    W = U.share_below(X, X.r_wd - X.rho)
    base = (X.U_own[:, 2] == 1) & (X.U_opp[:, 1] == 1) & (W > 0.99)
    rate = Y[U.TARGET[EQ]].to_numpy() / X.v_own
    out = {}
    for name, nc in (("reach K", X.K_opp < 0.05), ("order K", K < 0.5)):
        s = base & nc
        out[name] = pd.Series(rate[s]).groupby(Y.army.to_numpy()[s]).mean().round(3)
        out[f"rows ({name})"] = pd.Series(rate[s]).groupby(Y.army.to_numpy()[s]).size()
    return pd.DataFrame(out)


def md(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    args = a.parse_args()
    lines = ["# Contact at the order limit (6) instead of the reach", ""]
    for name, exp, loader in (
        ("exp17 (one fit's rows)", "exp17_final", load17),
        ("exp19 (radius drawn per battle)", "exp19_random_wd", load19),
    ):
        X, Y = loader("train")
        Xv, Yv = loader("val")
        K, Kv = order_contact(exp, "train", Y), order_contact(exp, "val", Yv)
        agree = float((K == X.K_own).mean())
        rows = [fit_score(X, Y, K, Xv, Yv, Kv, v) for v in ("reach", "order", "hold")]
        P = plateau(X, Y, K).reset_index().rename(columns={"index": "army"})
        lines += [f"## {name}", "", f"K at the order limit equals K from the reach on {agree:.1%} of the train rows.", "",
                  "Centre refits, one-step R² on val:", "", *md(pd.DataFrame(rows)), "",
                  "Withdraw plateau c'/v (own side withdraws, enemy holds, W = 1, enemy not in contact by each K):", "", *md(P), ""]  # fmt: skip
        print("\n".join(lines), flush=True)
        del X, Y, Xv, Yv
    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
