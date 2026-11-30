# ruff: noqa: E501
"""Paired test of the withdraw radius: exp17 (radius scaled by weapon reach) against exp18 (reach + 1.25 for every army).

    uv run --no-sync python experiments/final/uniform_withdraw.py rows          typed states and rows of exp18
    uv run --no-sync python experiments/final/uniform_withdraw.py fit [--out doc.md]

exp18 replays the first 500 battles of exp17 train_0 and the first 200 of exp17 val with the same seeds, changing only
the withdraw radius (scripts/collect_uniform_wd.py). The control is the same battles taken from exp17's cached rows.
Both are fitted the same way as the one fit (physical block, all four rates, same thresholds and sign rule) and scored
by one-step R² on their own val. The centre fit is also bootstrapped by battle. On exp18 the radius is also replaced
by the fixed rule rho + 1.25, which needs no radius input. Train and val only.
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
from one_fit import load_rows as load_rows17  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

EXP = "exp18_uniform_wd"
OUT = DATA_DIR / "processed" / EXP / "one_fit"
N = {"train": 500, "val": 200}  # exp18 battles per army; exp17 control: episodes 0..N-1 of train_0 / val
BLOCK = "physical"
SHOW = ("walk_own_wd", "walk_opp_wd", "wd_in_own", "wd_in_opp")
BOOT = 30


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
            st = add_controls(
                pd.read_parquet(DATA_DIR / "processed" / EXP / f"{army}_typed" / f"{split}.parquet")
            )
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
            print(f"  {army} {split}: {len(Y):,} rows (radius {r_wd['blue']})", flush=True)
        X = {f.name: np.concatenate([getattr(x, f.name) for x in Xs]) for f in fields(U.Inputs)}
        np.savez(OUT / f"rows_{split}.npz", **X)
        pd.concat(Ys, ignore_index=True).to_parquet(OUT / f"keys_{split}.parquet")


def take(X, mask):
    return U.Inputs(**{f.name: getattr(X, f.name)[mask] for f in fields(U.Inputs)})


def load(which, split):
    if which == "exp18":
        z = np.load(OUT / f"rows_{split}.npz")
        return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
            OUT / f"keys_{split}.parquet"
        )
    X, Y = load_rows17(split)
    mask = (Y.ep < N[split]).to_numpy()
    return take(X, mask), Y[mask].reset_index(drop=True)


def fixed_rule(X, m=1.25):
    d = dict(X.__dict__)
    d["r_wd"], d["r_wd_opp"] = X.rho + m, X.rho + m
    return U.Inputs(**d)


def fit(eq, X, y):
    L = U.library(eq, X, BLOCK)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    co, _ = signed_stlsq(T, y, names, THR[eq], U.SIGNS[eq])
    return dict(zip(names, co, strict=True))


def predict(eq, coef, X):
    L = U.library(eq, X, BLOCK)
    return sum(c * L[n] for n, c in coef.items() if c) + np.zeros(len(X.H))


def scores(eq, coef, X, Y):
    y = Y[U.TARGET[eq]].to_numpy()
    p = predict(eq, coef, X)
    rec = {"R² val": round(r2(y, p), 3)}
    for a in ARMIES:
        w = (Y.army == a).to_numpy()
        rec[a] = round(r2(y[w], p[w]), 3)
    return rec


def boot_centre(X, Y, Xv, Yv, seed=0):
    """Centre fit on battles resampled with replacement (by army and battle), scored on the full val."""
    rng = np.random.default_rng(seed)
    key = Y.army + ":" + Y.ep.astype(str)
    groups = pd.Series(np.arange(len(Y))).groupby(key.to_numpy()).apply(np.asarray)
    by_army = {a: [g for k, g in groups.items() if k.startswith(a + ":")] for a in ARMIES}
    yv = Yv[U.TARGET["centre"]].to_numpy()
    out = []
    for _ in range(BOOT):
        idx = np.concatenate(
            [
                g
                for a in ARMIES
                for g in (by_army[a][i] for i in rng.integers(0, len(by_army[a]), len(by_army[a])))
            ]
        )
        Xb = take(X, idx)
        c = fit("centre", Xb, Y[U.TARGET["centre"]].to_numpy()[idx])
        out.append(
            {
                "R² val": r2(yv, predict("centre", c, Xv)),
                "terms": sum(1 for v in c.values() if v),
                **{n: c.get(n, 0.0) for n in SHOW},
            }
        )
    return pd.DataFrame(out)


def md_table(rows):
    df = pd.DataFrame(rows)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return md + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        build_rows()
        return
    D = {w: (load(w, "train"), load(w, "val")) for w in ("exp17", "exp18")}
    lines = ["# Paired withdraw-radius test: exp17 (radius from weapon reach) vs exp18 (reach + 1.25)", ""]
    for w, ((X, Y), (_Xv, Yv)) in D.items():
        lines.append(
            f"- {w}: train {len(Y):,} rows ({Y.groupby('army').ep.nunique().sum()} battles), val {len(Yv):,} rows; radii {sorted(set(np.round(np.unique(X.r_wd), 2)))}"
        )
    # pairing check: marines have radius 7.0 in both, so their rows must match
    (_, Y17), (_, Y18) = D["exp17"][1], D["exp18"][1]
    m17, m18 = Y17[Y17.army == "marines"], Y18[Y18.army == "marines"]
    same = len(m17) == len(m18) and np.allclose(m17.dc.to_numpy(), m18.dc.to_numpy())
    lines += [f"- Pairing check (marines, same radius in both): rows identical = {same}", ""]

    rows, eqs = [], {}
    for eq in U.EQUATIONS:
        for w, ((X, Y), (Xv, Yv)) in D.items():
            c = fit(eq, X, Y[U.TARGET[eq]].to_numpy())
            eqs[(eq, w)] = c
            rows.append(
                {
                    "equation": eq,
                    "data": w,
                    "gate": "radius of the data",
                    "terms": sum(1 for v in c.values() if v),
                    **scores(eq, c, Xv, Yv),
                }
            )
        if eq == "centre":
            (X, Y), (Xv, Yv) = D["exp18"]
            c = fit(eq, fixed_rule(X), Y[U.TARGET[eq]].to_numpy())
            eqs[(eq, "exp18 rho+1.25")] = c
            rows.append(
                {
                    "equation": eq,
                    "data": "exp18",
                    "gate": "rho + 1.25 (no radius input)",
                    "terms": sum(1 for v in c.values() if v),
                    **scores(eq, c, fixed_rule(Xv), Yv),
                }
            )
    lines += ["## One-step R² on own val (physical block)", "", *md_table(rows), ""]

    lines += ["## Centre equation", ""]
    for k, c in eqs.items():
        if k[0] == "centre":
            lines += [
                f"**{k[1]}**",
                "",
                "```",
                "c' = " + "\n     ".join(f"{v:+.3f}·{n}" for n, v in c.items() if v),
                "```",
                "",
            ]

    lines += [
        f"## Centre, bootstrap by battle ({BOOT} resamples of train, scored on the full own val): median [5 %, 95 %]",
        "",
    ]
    brows = []
    for w, ((X, Y), (Xv, Yv)) in D.items():
        B = boot_centre(X, Y, Xv, Yv)
        brows.append(
            {
                "data": w,
                **{
                    col: f"{B[col].median():.3f} [{B[col].quantile(0.05):.3f}, {B[col].quantile(0.95):.3f}]"
                    for col in B.columns
                },
            }
        )
    lines += md_table(brows) + [""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
