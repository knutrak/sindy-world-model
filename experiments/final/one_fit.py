# ruff: noqa: E501
"""One fit across all army types, unit types and both sides (final dataset exp17, train and val only).

    uv run --no-sync python experiments/final/one_fit.py rows train val     build and cache the rows
    uv run --no-sync python experiments/final/one_fit.py fit [--out doc.md] fit the three blocks on train, score on val

The rates of health, alive, centre and spread, fitted per equation by STLSQ on the rows of every army, unit type and
side at once (`models.universal`), for three libraries: physical, challenger (physical + generic block) and generic.
Thresholds as before (health and alive 0.15, centre and spread 0.05, standardised), the sign rule on the physical
terms. Rows: every 4th step (the rates are smoothed over 9 steps, so neighbouring steps carry little new).
Scores: one-step R² of each rate on val, overall and per army and unit type. No rollouts yet.
"""

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
from centre_spread_types import build  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

ARMIES = {
    "marines": ("marine",),
    "marauders": ("marauder",),
    "stalkers": ("stalker",),
    "mixed": ("marine", "marauder"),
    "triple": ("marine", "marauder", "stalker"),
}
OUT = DATA_DIR / "processed" / "exp17_final" / "one_fit"
EVERY = 4
THR = {"health": 0.15, "alive": 0.15, "centre": 0.05, "spread": 0.05}
TEST = ("test", "test_0", "test_1", "test_game_red")


def shard_dirs(army, split):
    base = RAW_DIR / "exp17_final" / army
    return [base / split] if (base / split).exists() else sorted(base.glob(f"{split}_*"))


def build_rows(split):
    if split.startswith("test"):
        raise SystemExit("test splits are not used during development")
    Xs, Ys = [], []
    for army, types in ARMIES.items():
        st_all = pd.read_parquet(
            DATA_DIR / "processed" / "exp17_final" / f"{army}_typed" / f"{split}.parquet"
        )
        eps = st_all.index.get_level_values(0)
        for d in shard_dirs(army, split):
            k = int(d.name.split("_")[1]) if d.name != split else 0
            st = add_controls(st_all[(eps >= 1000 * k) & (eps < 1000 * (k + 1))])
            P = build(f"exp17_final/{army}", d.name, tuple(t.upper() for t in types))
            P.index = P.index.set_levels(P.index.levels[0] + 1000 * k, level=0)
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
            print(f"  {army} {d.name}: {len(Y):,} rows", flush=True)
    X = {f.name: np.concatenate([getattr(x, f.name) for x in Xs]) for f in fields(U.Inputs)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"rows_{split}.npz", **X)
    pd.concat(Ys, ignore_index=True).to_parquet(OUT / f"keys_{split}.parquet")


def load_rows(split):
    z = np.load(OUT / f"rows_{split}.npz")
    return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
        OUT / f"keys_{split}.parquet"
    )


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fit_all(Xtr, Ytr):
    model = {}
    for eq in U.EQUATIONS:
        y = Ytr[U.TARGET[eq]].to_numpy()
        for block in U.BLOCKS:
            L = U.library(eq, Xtr, block)
            names = list(L)
            T = np.column_stack([L[n] for n in names])
            signs = U.SIGNS[eq] if block != "generic" else {}
            co, dropped = signed_stlsq(T, y, names, THR[eq], signs)
            model[(eq, block)] = {
                "names": names,
                "coef": co.tolist(),
                "dropped": dropped,
                "r2_train": r2(y, T @ co),
            }
            del T, L
            print(f"  fitted {eq} {block}: {int(np.count_nonzero(co))} of {len(names)} terms", flush=True)
    return model


def predict(m, eq, block, X):
    L = U.library(eq, X, block)
    co = np.array(m["coef"])
    return sum(c * L[n] for n, c in zip(m["names"], co, strict=True) if c)


def equation_text(m, eq):
    exp = U.EXPECTED.get(eq, {})
    parts = []
    for n, c in zip(m["names"], m["coef"], strict=True):
        if c:
            e = exp.get(n)
            parts.append(f"{c:+.3f}·{n}" + (f" [exp {e:+g}]" if e not in (None, 0.0) else ""))
    return "\n      ".join(parts) if parts else "(no term)"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("splits", nargs="*")
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        for s in args.splits:
            print("rows", s, flush=True)
            build_rows(s)
        return
    Xtr, Ytr = load_rows("train")
    Xva, Yva = load_rows("val")
    model = fit_all(Xtr, Ytr)
    lines = [
        "# One fit across all armies: rates on train, one-step R² on val",
        "",
        f"Rows (every {EVERY}th step, both sides, every unit type): train {len(Ytr):,}, val {len(Yva):,}. "
        "Thresholds health/alive 0.15, centre/spread 0.05 (standardised); sign rule on the physical terms. "
        "[exp] is the coefficient the physics in the term predicts.",
        "",
    ]
    rows = []
    grp = Yva.army + "/" + Yva.type
    for eq in U.EQUATIONS:
        y = Yva[U.TARGET[eq]].to_numpy()
        lines += [f"## {eq}", ""]
        for block in U.BLOCKS:
            m = model[(eq, block)]
            p = predict(m, eq, block, Xva)
            k = int(np.count_nonzero(m["coef"]))
            gen = [n for n, c in zip(m["names"], m["coef"], strict=True) if c and n.startswith("gen:")]
            rec = {
                "equation": eq,
                "library": block,
                "terms": k,
                "of": len(m["names"]),
                "R² train": round(m["r2_train"], 3),
                "R² val": round(r2(y, p), 3),
            }
            for gname in sorted(grp.unique()):
                w = (grp == gname).to_numpy()
                rec[gname] = round(r2(y[w], p[w]), 3)
            rows.append(rec)
            if block != "generic":
                lines += [
                    f"**{block}** ({k} of {len(m['names'])} terms; val R² {rec['R² val']:.3f}"
                    + (f"; generic terms kept: {len(gen)}" if block == "challenger" else "")
                    + (f"; dropped by the sign rule: {', '.join(m['dropped'])}" if m["dropped"] else "")
                    + ")",
                    "",
                    "```",
                    f"{eq}' = {equation_text(m, eq)}",
                    "```",
                    "",
                ]
            else:
                top = sorted(
                    (
                        (abs(c) * np.std(U.library(eq, Xva, "generic")[n]), n, c)
                        for n, c in zip(m["names"], m["coef"], strict=True)
                        if c
                    ),
                    reverse=True,
                )[:8]
                lines += [
                    f"**generic** ({k} of {len(m['names'])} terms; val R² {rec['R² val']:.3f}); largest effects: "
                    + ", ".join(f"{c:+.3f}·{n}" for _, n, c in top),
                    "",
                ]
    df = pd.DataFrame(rows)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    lines += ["## One-step R² on val, by army and unit type", "", *md, ""]
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({f"{e}|{b}": v for (e, b), v in model.items()}, open(OUT / "fit_rates.json", "w"))
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
