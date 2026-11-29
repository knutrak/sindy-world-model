# ruff: noqa: E501, E731
"""Bootstrap stability of v2's centre and spread equations, train only (plan 38).

uv run --no-sync python experiments/generalisation/v2_stability.py [army ...] [--n N] [--summary]
Refits `centre_spread_types.fit` (WALK=scaled, threshold 0.05) on resamples of the training battles.
Output: data/processed/generalisation/v2_stability/<army>.pkl (all refits) and summary.txt.
"""

import os
import pickle
import sys
import time
from pathlib import Path

os.environ["WALK"] = "scaled"
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from centre_spread import contact, lib_s  # noqa: E402
from centre_spread_types import (  # noqa: E402
    ARMIES,
    GEN,
    OTHER,
    PROC,
    SG,
    build,
    keys,
    lib_c_walk,
    series,
    speeds,
)
from scipy.signal import savgol_filter  # noqa: E402

from sindy_wm.models.intent_model import DT, add_controls, stlsq  # noqa: E402
from sindy_wm.models.pipeline import SIDES  # noqa: E402

OUT = PROC / "generalisation" / "v2_stability"
FROZEN = PROC / "v2_blind" / "frozen_v2.pkl"
THRS = (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10)


def parts(L, states, arr, cols):
    """Per battle and (side, type): the rows `fit` concatenates, and the α points (as in `fit`)."""
    rows, apts = {}, {}
    for ep, g in states.groupby(level=0, sort=False):
        if ep not in arr:
            continue
        Pm = arr[ep]
        apts[ep] = {}
        for k in keys(L):
            f_, c_, b_ = (Pm[:, cols[f"{q}_{k[0]}_{k[1]}"]] for q in "fcb")
            w = b_ - f_
            okw = np.isfinite(w) & (w > 0.05)
            apts[ep][k] = (c_[okw] - f_[okw]) / w[okw]
        if len(g) < SG + 2:
            continue
        A = {k: g[f"alive_{k[0]}_{k[1]}"].to_numpy(float) for k in keys(L)}
        tot = {s: sum(A[(s, t)] for t in L.types) for s in SIDES}
        both = (tot["blue"] > 0) & (tot["red"] > 0)
        okb = np.convolve(~both, np.ones(SG), "same") == 0
        okb[: SG // 2] = okb[-(SG // 2) :] = False
        lnrate = lambda a: -savgol_filter(np.log(np.maximum(a, 1e-3)), SG, 2, deriv=1, delta=DT)
        Dt = {s: lnrate(tot[s]) for s in SIDES}
        U = g[["advance", "hold", "withdraw"]].to_numpy(float)
        rows[ep] = {}
        for k in keys(L):
            f, c, s = series(Pm, cols, k)
            ok = (
                okb
                & np.convolve(A[k] <= 0, np.ones(SG), "same").astype(bool).__invert__()
                & np.isfinite(c)
                & np.isfinite(s)
            )
            if ok.sum() < 3:
                continue
            rc = savgol_filter(np.nan_to_num(c), SG, 2, deriv=1, delta=DT)
            rs = savgol_filter(np.nan_to_num(s), SG, 2, deriv=1, delta=DT)
            rows[ep][k] = np.column_stack([c, s, U, lnrate(A[k]), Dt[OTHER[k[0]]], rc, rs, speeds(L, A, k)])[
                ok
            ]
    return rows, apts


def refit(L, rows, apts, eps, thrs):
    """α and both equations per (side, type) on the battles `eps` (repeats allowed), for each threshold."""
    out = {thr: {} for thr in thrs}
    for k in keys(L):
        R = np.concatenate([rows[e][k] for e in eps if e in rows and k in rows[e]])
        alpha = float(np.median(np.concatenate([apts[e][k] for e in eps])))
        c, s, U, Do, Dp, rc, rs, V = (
            R[:, 0],
            R[:, 1],
            R[:, 2:5],
            R[:, 5],
            R[:, 6],
            R[:, 7],
            R[:, 8],
            R[:, 9:12],
        )
        ct = contact(c - alpha * s)
        libs = {"c": (lib_c_walk(c, U, ct, Do, Dp, V), rc), "s": (lib_s(s, U, ct, Do, Dp), rs)}
        for thr in thrs:
            eq = {}
            for q, (Lb, y) in libs.items():
                Th = np.column_stack(list(Lb.values()))
                co = stlsq(Th, y, thr)
                eq[q] = (list(Lb), co, float(1 - ((y - Th @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
            out[thr][k] = (alpha, eq)
    return out


def run(army, n):
    exp, types, src = ARMIES[army]
    base = pickle.load(open(GEN, "rb"))[src[1]] if src[0] == "gen" else pickle.load(open(PROC / src[1], "rb"))
    L = base.L
    t0 = time.time()
    tr = add_controls(pd.read_parquet(PROC / f"{exp}_typed" / "train.parquet"))
    P = build(exp, "train", types)
    cols = {c: j for j, c in enumerate(P.columns)}
    arr = {
        ep: g.ffill().bfill().to_numpy(float) for ep, g in P.reindex(tr.index).groupby(level=0, sort=False)
    }
    rows, apts = parts(L, tr, arr, cols)
    eps = np.array(list(apts))
    print(f"{army}: {len(eps)} battles, points {time.time() - t0:.0f} s", flush=True)

    frozen = pickle.load(open(FROZEN, "rb"))[army]
    full = refit(L, rows, apts, eps, THRS)
    diff = max(
        float(np.abs(full[0.05][k][1][q][1] - frozen["eqs"][k][q][1]).max()) for k in keys(L) for q in "cs"
    )
    diff = max(diff, max(abs(full[0.05][k][0] - frozen["alpha"][k]) for k in keys(L)))
    print(f"   full train vs frozen: max difference {diff:.2e}", flush=True)
    if diff > 1e-9:
        raise SystemExit("the refit does not reproduce the frozen v2")

    rng = np.random.default_rng(38)
    res = {"full": full, "frozen": frozen, "n_battles": len(eps), "boot": [], "sub1000": [], "sub300": []}
    for _ in range(n):
        res["boot"].append(refit(L, rows, apts, rng.choice(eps, len(eps)), THRS))
    for size in (1000, 300):
        for _ in range(n):
            res[f"sub{size}"].append(refit(L, rows, apts, rng.choice(eps, size, replace=False), (0.05,)))
    print(f"   {army} done in {time.time() - t0:.0f} s", flush=True)
    return res


# ------------------------------------------------------------------ summary
def kept(eq):
    names, co, _ = eq
    return frozenset(nm for nm, v in zip(names, co, strict=True) if v)


def summary(army, res):
    fr = res["frozen"]
    ks = list(fr["eqs"])
    lines = [f"## {army} ({res['n_battles']} train battles)", ""]
    sets = {
        "boot": [r[0.05] for r in res["boot"]],
        "sub1000": [r[0.05] for r in res["sub1000"]],
        "sub300": [r[0.05] for r in res["sub300"]],
    }
    allmatch = {
        nm: np.mean([all(kept(r[k][1][q]) == kept(fr["eqs"][k][q]) for k in ks for q in "cs") for r in rs])
        for nm, rs in sets.items()
    }
    lines.append(
        "all equations of the army = frozen term set: "
        + ", ".join(f"{nm} {v:.0%}" for nm, v in allmatch.items())
    )
    lines.append("")
    rows = []
    for k in ks:
        for q in "cs":
            names, fco, fr2 = fr["eqs"][k][q]
            fset = kept(fr["eqs"][k][q])
            for j, nm in enumerate(names):
                row = {"side": k[0], "type": k[1], "eq": q + "'", "term": nm, "frozen": fco[j]}
                for lab, rs in sets.items():
                    co = np.array([r[k][1][q][1][j] for r in rs])
                    row[f"in {lab}"] = float((co != 0).mean())
                    if lab == "boot":
                        nz = co[co != 0]
                        row["boot 2.5%"] = float(np.quantile(nz, 0.025)) if len(nz) else np.nan
                        row["boot median"] = float(np.median(nz)) if len(nz) else np.nan
                        row["boot 97.5%"] = float(np.quantile(nz, 0.975)) if len(nz) else np.nan
                rows.append(row)
            ex = {lab: np.mean([kept(r[k][1][q]) == fset for r in rs]) for lab, rs in sets.items()}
            r2 = [r[k][1][q][2] for r in sets["boot"]]
            al = [r[k][0] for r in sets["boot"]]
            lines.append(
                f"{k[0]} {k[1]} {q}': frozen {len(fset)} terms, R² {fr2:.3f} (boot {np.quantile(r2, 0.025):.3f}-{np.quantile(r2, 0.975):.3f}); "
                f"exact frozen set: boot {ex['boot']:.0%}, 1000 {ex['sub1000']:.0%}, 300 {ex['sub300']:.0%}"
                + (
                    f"; α {fr['alpha'][k]:.3f} (boot {np.quantile(al, 0.025):.3f}-{np.quantile(al, 0.975):.3f})"
                    if q == "c"
                    else ""
                )
            )
    t = pd.DataFrame(rows)
    lines += ["", "```", t.round(3).to_string(index=False), "```", ""]
    # threshold sweep: full-data term counts, and bootstrap exact-frozen share per threshold
    sw = []
    for thr in THRS:
        row = {"threshold": thr}
        for k in ks:
            for q in "cs":
                f = res["full"][thr][k][1][q]
                row[f"{k[0][0].upper()} {k[1]} {q}'"] = (
                    f"{len(kept(f))}{'' if kept(f) == kept(fr['eqs'][k][q]) else '*'}"
                )
        row["boot all = frozen"] = (
            f"{np.mean([all(kept(r[thr][k][1][q]) == kept(fr['eqs'][k][q]) for k in ks for q in 'cs') for r in res['boot']]):.0%}"
        )
        sw.append(row)
    lines += [
        "threshold sweep (full train: number of terms, * = term set differs from frozen):",
        "",
        "```",
        pd.DataFrame(sw).to_string(index=False),
        "```",
        "",
    ]
    # what changes along the sweep
    for k in ks:
        for q in "cs":
            fset = kept(fr["eqs"][k][q])
            ch = []
            for thr in THRS:
                s = kept(res["full"][thr][k][1][q])
                if s != fset:
                    ch.append(
                        f"{thr}: "
                        + " ".join([f"+{x}" for x in sorted(s - fset)] + [f"−{x}" for x in sorted(fset - s)])
                    )
            if ch:
                lines.append(f"   {k[0]} {k[1]} {q}': " + "; ".join(ch))
    return lines, t


def main():
    args = sys.argv[1:]
    n = 100
    if "--n" in args:
        i = args.index("--n")
        n = int(args[i + 1])
        args = args[:i] + args[i + 2 :]
    OUT.mkdir(parents=True, exist_ok=True)
    allines, tabs = [], []
    again = "--summary" in args  # rebuild the summary from the saved refits, no refitting
    args = [a for a in args if a != "--summary"]
    for army in args or list(ARMIES):
        if again:
            res = pickle.load(open(OUT / f"{army}.pkl", "rb"))
        else:
            res = run(army, n)
            pickle.dump(res, open(OUT / f"{army}.pkl", "wb"))
        lines, t = summary(army, res)
        t.insert(0, "army", army)
        tabs.append(t)
        allines += lines + [""]
        print("\n".join(lines), flush=True)
    if n >= 100:
        (OUT / "summary.txt").write_text("\n".join(allines))
        pd.concat(tabs).to_csv(OUT / "terms.csv", index=False)


if __name__ == "__main__":
    main()
