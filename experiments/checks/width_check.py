# ruff: noqa: E501, E731
"""Does formation shape (depth along the line between the armies, width across it) explain what v2 misses? (val only)

A. Spread rate s': residual of the frozen v2 spread equation (fitted on train) on val, against log(depth/width)
   now and at the start; and the held-out R² gain (2-fold by battle on val) of adding ct·s·r, ct·r, s·r.
B. Health (single-type armies): damage-taken rate against enemy units in reach (a·reach), residual against
   log(enemy width / own width) and own log(depth/width); held-out R² gain of adding reach·r terms.

uv run --no-sync python experiments/checks/width_check.py   -> docs/checks/width_check.md
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
import centre_spread_types as CST  # noqa: E402
from centre_spread import contact, lib_s  # noqa: E402

from sindy_wm.models.intent_model import DT, add_controls, stlsq  # noqa: E402
from sindy_wm.models.pipeline import SIDES  # noqa: E402
from sindy_wm.paths import DATA_DIR, PROJECT_ROOT  # noqa: E402

V2 = pickle.load(open(DATA_DIR / "processed" / "v2_blind" / "frozen_v2.pkl", "rb"))
DOC = PROJECT_ROOT / "docs" / "checks" / "width_check.md"
SG, FLOOR = CST.SG, 0.25
OTHER = CST.OTHER
lnrate = lambda a: -savgol_filter(np.log(np.maximum(a, 1e-3)), SG, 2, deriv=1, delta=DT)
ratio = lambda d, w: np.log((d + FLOOR) / (w + FLOOR))


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def heldout(Th, y, ep, sparse=True):
    """2-fold by battle (even / odd episode), refit on one half, R² on the other; mean over both folds."""
    out = []
    for f in (0, 1):
        tr, te = (ep % 2) != f, (ep % 2) == f
        co = stlsq(Th[tr], y[tr], CST.THR) if sparse else np.linalg.lstsq(Th[tr], y[tr], rcond=None)[0]
        out.append(r2(y[te], Th[te] @ co))
    return float(np.mean(out))


def spread_rows(army, va, P):
    types = CST.ARMIES[army][1]
    cs = V2[army]
    L = [(s, t.lower()) for s in SIDES for t in types]
    rows = {k: [] for k in L}
    for ep, g in va.groupby(level=0, sort=False):
        if len(g) < SG + 2 or ep not in P:
            continue
        Pm = P[ep]
        A = {k: g[f"alive_{k[0]}_{k[1]}"].to_numpy(float) for k in L}
        tot = {s: sum(A[(s, t.lower())] for t in types) for s in SIDES}
        both = (tot["blue"] > 0) & (tot["red"] > 0)
        okb = np.convolve(~both, np.ones(SG), "same") == 0
        okb[: SG // 2] = okb[-(SG // 2) :] = False
        Dt = {s: lnrate(tot[s]) for s in SIDES}
        U = g[["advance", "hold", "withdraw"]].to_numpy(float)
        geo = {s: ratio(g[f"depth_{s}"].to_numpy(float), g[f"width_{s}"].to_numpy(float)) for s in SIDES}
        for k in L:
            f, c, s = CST.series(Pm, COLS, k)
            ok = (
                okb
                & ~np.convolve(A[k] <= 0, np.ones(SG), "same").astype(bool)
                & np.isfinite(c)
                & np.isfinite(s)
            )
            if ok.sum() < 3:
                continue
            rs = savgol_filter(np.nan_to_num(s), SG, 2, deriv=1, delta=DT)
            r = geo[k[0]]
            rows[k].append(
                np.column_stack(
                    [
                        np.full(len(c), ep),
                        c,
                        s,
                        U,
                        lnrate(A[k]),
                        Dt[OTHER[k[0]]],
                        rs,
                        r,
                        np.full(len(c), r[0]),
                    ]
                )[ok]
            )
    res = []
    for k in L:
        R = np.concatenate(rows[k])
        ep, c, s, U, Do, Dp, rs, r, r0 = (
            R[:, 0],
            R[:, 1],
            R[:, 2],
            R[:, 3:6],
            R[:, 6],
            R[:, 7],
            R[:, 8],
            R[:, 9],
            R[:, 10],
        )
        alpha = cs["alpha"][k]
        ct = contact(c - alpha * s)
        Lb = lib_s(s, U, ct, Do, Dp)
        names, co, _ = cs["eqs"][k]["s"]
        Th = np.column_stack([Lb[n] for n in names])
        resid = rs - Th @ co
        incon = ct > 0.5
        line = {"army": army, "key": f"{k[0]} {k[1]}", "rows": len(rs), "frozen R²": r2(rs, Th @ co)}
        line["ρ(resid, r) all"] = spearmanr(resid, r).statistic
        line["ρ(resid, r) contact"] = (
            spearmanr(resid[incon], r[incon]).statistic if incon.sum() > 30 else np.nan
        )
        line["ρ(resid, r0) all"] = spearmanr(resid, r0).statistic
        base = heldout(Th, rs, ep)
        for lab, rr in (("r", r), ("r0", r0)):
            rz = (rr - rr.mean()) / (rr.std() + 1e-9)
            Ta = np.column_stack([Th, ct * s * rz, ct * rz, s * rz])
            line[f"held-out ΔR² +{lab}"] = heldout(Ta, rs, ep) - base
        line["held-out R² base"] = base
        res.append(line)
    return res


def health_rows(army, va):
    t = CST.ARMIES[army][1][0].lower()
    res = []
    for side in SIDES:
        en = OTHER[side]
        Y, X, Rw, Rd, E = [], [], [], [], []
        for ep, g in va.groupby(level=0, sort=False):
            if len(g) < SG + 2:
                continue
            h = g[f"health_{side}_{t}"].to_numpy(float)
            A = g[f"alive_{side}_{t}"].to_numpy(float) * g[f"alive_{en}_{t}"].to_numpy(float)
            ok = np.convolve(A <= 0, np.ones(SG), "same") == 0
            ok[: SG // 2] = ok[-(SG // 2) :] = False
            x = g[f"reach_{en}_{t}"].to_numpy(float)
            ok &= x > 0.05
            if ok.sum() < 3:
                continue
            y = -savgol_filter(h, SG, 2, deriv=1, delta=DT)
            Y.append(y[ok])
            X.append(x[ok])
            Rw.append(
                np.log(
                    (g[f"width_{en}"].to_numpy(float) + FLOOR) / (g[f"width_{side}"].to_numpy(float) + FLOOR)
                )[ok]
            )
            Rd.append(ratio(g[f"depth_{en}"].to_numpy(float), g[f"width_{en}"].to_numpy(float))[ok])
            E.append(np.full(ok.sum(), ep))
        y, x, rw, rd, ep = map(np.concatenate, (Y, X, Rw, Rd, E))
        a = (x @ y) / (x @ x)
        resid = y - a * x
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        base = heldout(x[:, None], y, ep, sparse=False)
        res.append(
            {
                "army": army,
                "side (damage taken)": side,
                "rows": len(y),
                "R² a·reach": r2(y, a * x),
                "ρ(resid, enemy/own width)": spearmanr(resid, rw).statistic,
                "ρ(resid, enemy depth/width)": spearmanr(resid, rd).statistic,
                "held-out ΔR² +width ratio": heldout(np.column_stack([x, x * z(rw)]), y, ep, sparse=False)
                - base,
                "held-out ΔR² +enemy depth/width": heldout(
                    np.column_stack([x, x * z(rd)]), y, ep, sparse=False
                )
                - base,
            }
        )
    return res


COLS = None


def main():
    global COLS
    A, B, geo = [], [], []
    for army, (exp, types, _) in CST.ARMIES.items():
        va = add_controls(pd.read_parquet(DATA_DIR / "processed" / f"{exp}_typed" / "val.parquet"))
        Pva = CST.build(exp, "val", types)
        COLS = {c: j for j, c in enumerate(Pva.columns)}
        P = {
            ep: g.ffill().bfill().to_numpy(float)
            for ep, g in Pva.reindex(va.index).groupby(level=0, sort=False)
        }
        A += spread_rows(army, va, P)
        if len(types) == 1:
            B += health_rows(army, va)
        s0 = va.groupby(level=0).first()
        geo.append(
            {
                "army": army,
                "battles": len(s0),
                "start depth (median)": np.median(s0[["depth_blue", "depth_red"]].to_numpy()),
                "start width (median)": np.median(s0[["width_blue", "width_red"]].to_numpy()),
                "start log(depth/width) IQR": np.subtract(
                    *np.percentile(ratio(s0.depth_blue, s0.width_blue), [75, 25])
                ),
            }
        )
        print(army, "done", flush=True)
    pd.set_option("display.width", 250)
    lines = [
        "# Width check: does formation shape explain what v2 misses? (val, exploratory)",
        "",
        "Script: `experiments/checks/width_check.py`. Depth and width: standard deviation of a side's alive units along",
        "and across the line between the two centroids (`states/geometry.py`). r = log((depth + 0.25)/(width + 0.25)):",
        "positive = column, negative = line. Held-out: 2-fold by battle on val, refit on one half, R² on the other.",
        "",
        "## Formations at the start",
        "",
        "```",
        pd.DataFrame(geo).round(2).to_string(index=False),
        "```",
        "",
        "## A. Spread rate s' (frozen v2 equation from train; residual on val)",
        "",
        "```",
        pd.DataFrame(A).round(3).to_string(index=False),
        "```",
        "",
        "## B. Health: damage taken against enemy units in reach (single-type armies)",
        "",
        "```",
        pd.DataFrame(B).round(3).to_string(index=False),
        "```",
        "",
    ]
    DOC.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
