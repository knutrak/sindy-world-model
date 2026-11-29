# ruff: noqa: E501
"""Bootstrap by battle for the one fit (train and val only).

    uv run --no-sync python experiments/final/bootstrap.py eval [--out doc.md]   intervals of the val rollout scores
    uv run --no-sync python experiments/final/bootstrap.py fit  [--out doc.md]   stability of the fitted terms

eval: the val battles are resampled with replacement (1000 times, within each army) and the scores recomputed from
the per-start predictions of experiments/final/one_fit_rollout.py: 95 % intervals of health error and margin R², and
of the paired difference of every model against the one fit's physical library (same resampled battles).
fit: the train battles are resampled within each army (30 times) and the physical and challenger libraries refitted
(same thresholds and sign rule as experiments/final/one_fit.py): how often each term is kept, and the 2.5-97.5 %
range of its coefficient.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import OUT, THR, load_rows  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402

REF = "one fit, physical"
B_EVAL, B_FIT = 1000, 30


def scores(d, w):
    """Health error and margin R² of rows d with battle weights w (multiplicities of the resample)."""
    err = np.average(d.err.to_numpy(), weights=w)
    real, pred = d.real.to_numpy(), d.pred.to_numpy()
    m = np.average(real, weights=w)
    r2 = 1 - np.sum(w * (pred - real) ** 2) / np.sum(w * (real - m) ** 2)
    return err, r2


def eval_boot():
    P = pd.read_parquet(OUT / "rollout_val_starts.parquet")
    rows = []
    for (army, h), g in P.groupby(["army", "h"]):
        eps = np.sort(g.ep.unique())
        pos = {e: i for i, e in enumerate(eps)}
        rng = np.random.default_rng(0)
        draws = [np.bincount(rng.integers(0, len(eps), len(eps)), minlength=len(eps)) for _ in range(B_EVAL)]
        by = {m: (gm, np.array([pos[e] for e in gm.ep])) for m, gm in g.groupby("model")}
        ref, ref_i = by[REF]
        ref_s = np.array([scores(ref, c[ref_i]) for c in draws])
        for m, (gm, gi) in by.items():
            point = scores(gm, np.ones(len(gm)))
            bs = np.array([scores(gm, c[gi]) for c in draws])
            # paired with the reference: the same starts exist for every model (same starts, same horizon)
            diff = bs - ref_s
            rows.append(
                {
                    "army": army,
                    "h": h,
                    "model": m,
                    "health error": point[0],
                    "err lo": np.quantile(bs[:, 0], 0.025),
                    "err hi": np.quantile(bs[:, 0], 0.975),
                    "margin R²": point[1],
                    "R² lo": np.quantile(bs[:, 1], 0.025),
                    "R² hi": np.quantile(bs[:, 1], 0.975),
                    "ΔR² vs ref lo": np.quantile(diff[:, 1], 0.025),
                    "ΔR² vs ref hi": np.quantile(diff[:, 1], 0.975),
                    "Δerr vs ref lo": np.quantile(diff[:, 0], 0.025),
                    "Δerr vs ref hi": np.quantile(diff[:, 0], 0.975),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bootstrap_eval.csv", index=False)
    lines = [
        "# Bootstrap of the val rollout scores (by battle, 1000 resamples)",
        "",
        f"Reference for the paired differences: {REF}. A difference interval that excludes 0 is a difference the "
        "resampling of battles does not explain.",
        "",
    ]
    for h in (2.0, 4.0, 8.0):
        t = df[df.h == h].copy()
        t["margin R² [95 %]"] = t.apply(
            lambda r: f"{r['margin R²']:.3f} [{r['R² lo']:.3f}, {r['R² hi']:.3f}]", axis=1
        )
        t["ΔR² vs ref [95 %]"] = t.apply(
            lambda r: "-" if r.model == REF else f"[{r['ΔR² vs ref lo']:+.3f}, {r['ΔR² vs ref hi']:+.3f}]",
            axis=1,
        )
        t["health error [95 %]"] = t.apply(
            lambda r: f"{r['health error']:.3f} [{r['err lo']:.3f}, {r['err hi']:.3f}]", axis=1
        )
        t["Δerr vs ref [95 %]"] = t.apply(
            lambda r: "-" if r.model == REF else f"[{r['Δerr vs ref lo']:+.3f}, {r['Δerr vs ref hi']:+.3f}]",
            axis=1,
        )
        lines += [
            f"## {h:g} s",
            "",
            "```",
            t[
                [
                    "army",
                    "model",
                    "health error [95 %]",
                    "Δerr vs ref [95 %]",
                    "margin R² [95 %]",
                    "ΔR² vs ref [95 %]",
                ]
            ].to_string(index=False),
            "```",
            "",
        ]
    return "\n".join(lines)


def fit_boot():
    X, Y = load_rows("train")
    # battle id unique across armies; resample battles within each army
    bid = (Y.army + ":" + Y.ep.astype(str)).to_numpy()
    codes, uniq = pd.factorize(bid)
    army_of = pd.Series(Y.army.to_numpy()).groupby(codes).first().to_numpy()
    rows_of = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.asarray).to_list()
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(B_FIT):
        pick = np.concatenate(
            [rng.choice(np.flatnonzero(army_of == a), (army_of == a).sum()) for a in np.unique(army_of)]
        )
        draws.append(np.concatenate([rows_of[i] for i in pick]))
    out = []
    for eq in U.EQUATIONS:
        y = Y[U.TARGET[eq]].to_numpy()
        for block in ("physical", "challenger"):
            L = U.library(eq, X, block)
            names = list(L)
            T = np.column_stack([L[n] for n in names])
            del L
            full, _ = signed_stlsq(T, y, names, THR[eq], U.SIGNS[eq])
            C = np.array([signed_stlsq(T[r], y[r], names, THR[eq], U.SIGNS[eq])[0] for r in draws])
            del T
            for j, n in enumerate(names):
                if full[j] or (C[:, j] != 0).any():
                    out.append(
                        {
                            "equation": eq,
                            "library": block,
                            "term": n,
                            "full fit": full[j],
                            "kept": (C[:, j] != 0).mean(),
                            "lo": np.quantile(C[:, j], 0.025),
                            "hi": np.quantile(C[:, j], 0.975),
                        }
                    )
            print(f"  {eq} {block}: {B_FIT} refits done", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "bootstrap_fit.csv", index=False)
    lines = [
        f"# Bootstrap of the fitted terms (train battles resampled within each army, {B_FIT} refits)",
        "",
        "kept: share of refits that keep the term; lo-hi: 2.5-97.5 % of its coefficient over the refits (0 when dropped).",
        "",
    ]
    for (eq, block), g in df.groupby(["equation", "library"], sort=False):
        g = g.sort_values("kept", ascending=False)
        lines += [
            f"## {eq}, {block}",
            "",
            "```",
            g[["term", "full fit", "kept", "lo", "hi"]].round(3).to_string(index=False),
            "```",
            "",
        ]
    return "\n".join(lines)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["eval", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    text = eval_boot() if args.what == "eval" else fit_boot()
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
