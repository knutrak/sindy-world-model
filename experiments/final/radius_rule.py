# ruff: noqa: E501
"""Which withdraw-radius rule for exp21 (stand instead of hold)? Paired test on the exp17 seeds. Train and val only.

    uv run --no-sync python experiments/final/radius_rule.py rows
    uv run --no-sync python experiments/final/radius_rule.py fit [--out doc.md]

Three datasets with stand in place of hold, the same battles (seeds of the first 500 of exp17 train_0 and the first
200 of exp17 val per army):
  per army   exp20: exp17's radii (7 / 8.67 / 8.83 / 8)
  fixed      exp22: largest reach + 2.5 for every army
  random     exp22: largest reach + U[1, 3] per battle and side
Each is fitted like the one fit (physical block, all four rates, thresholds and sign rule; stand in hold's column) on
its own train and scored on its own val: one-step R², and rollouts from every 8th step for 8 s with both sides' real
intents (models.one_fit.OneFit.simulate) with the side health error, margin R² and the centre error.

Decision rule (fixed before the data were collected, docs/final/16_protocol_stand.md amendment 1): the rule with the
lower 8 s rollout centre error averaged over the five armies, then the lower health error; if fixed and random are
within 3 % on the centre error, random, because it also supports a planner that varies the radius.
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
sys.path.insert(0, str(ROOT / "scripts"))
from centre_spread_types import build  # noqa: E402
from collect_final import SPLITS as SPLITS17  # noqa: E402
from collect_random_wd import side_radii  # noqa: E402
from one_fit import ARMIES, EVERY, THR, r2  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, score  # noqa: E402
from order_contact_rollout import centre_error  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

BLOCK = "physical"
SETS = {"per army": "exp20_stand", "fixed": "exp22_stand_fixed", "random": "exp22_stand_random"}
SPLITS = ("train", "val")


def typed(exp, army, split):
    st = pd.read_parquet(DATA_DIR / "processed" / exp / f"{army}_typed" / f"{split}.parquet")
    for col in ("movement", "red_movement"):
        st[col] = st[col].replace("stand", "hold")  # stand takes hold's place in the control vector
    return add_controls(st)


def radii(rule, exp, army, split, eps):
    """{side: radius per battle in eps} for the rule."""
    if rule == "random":
        t = list(ARMIES).index(army)
        first = SPLITS17[split][1] + 20_000 * t
        r = [side_radii(army, first + int(e)) for e in eps]
        return {s: np.array([x[s] for x in r]) for s in U.SIDES}
    m = json.load(open(RAW_DIR / exp / army / split / "manifest.json"))["config"]
    return {"blue": np.full(len(eps), m["policy"]["params"]["withdraw_radius"], float),
            "red": np.full(len(eps), m["red_policy"]["params"]["withdraw_radius"], float)}  # fmt: skip


def build_rows(rule):
    exp = SETS[rule]
    out = DATA_DIR / "processed" / exp / "one_fit"
    if (out / "rows_val.npz").exists():
        print(f"  rows of {exp} exist", flush=True)
        return
    for army, types in ARMIES.items():
        subprocess.run(
            ["uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "build_typed_states.py"),
             f"{exp}/{army}", *(t.upper() for t in types), *SPLITS],
            check=True,
        )  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        Xs, Ys = [], []
        for army, types in ARMIES.items():
            st = typed(exp, army, split)
            P = build(f"{exp}/{army}", split, tuple(t.upper() for t in types))
            X, Y = U.rows(st, P, types, {"blue": 0.0, "red": 0.0})
            eps = np.unique(Y.ep)
            R = radii(rule, exp, army, split, eps)
            pos = np.searchsorted(eps, Y.ep.to_numpy())
            side = Y.side.to_numpy()
            X.r_wd = np.where(side == "blue", R["blue"][pos], R["red"][pos])
            X.r_wd_opp = np.where(side == "blue", R["red"][pos], R["blue"][pos])
            keep = (Y.step.to_numpy() % EVERY) == 0
            Y = Y[keep].reset_index(drop=True)
            Y["army"] = army
            Xs.append(X.take(keep))
            Ys.append(Y)
            print(f"  {exp} {army} {split}: {len(Y):,} rows", flush=True)
        X = {f.name: np.concatenate([getattr(x, f.name) for x in Xs]) for f in fields(U.Inputs)}
        np.savez(out / f"rows_{split}.npz", **X)
        pd.concat(Ys, ignore_index=True).to_parquet(out / f"keys_{split}.parquet")


def load(rule, split):
    d = DATA_DIR / "processed" / SETS[rule] / "one_fit"
    z = np.load(d / f"rows_{split}.npz")
    return U.Inputs(**{f.name: z[f.name] for f in fields(U.Inputs)}), pd.read_parquet(
        d / f"keys_{split}.parquet"
    )


def fit_all(X, Y):
    model = {}
    for eq in U.EQUATIONS:
        L = U.library(eq, X, BLOCK)
        names = list(L)
        T = np.column_stack([L[n] for n in names])
        co, _ = signed_stlsq(T, Y[U.TARGET[eq]].to_numpy(), names, THR[eq], U.SIGNS[eq])
        model[eq] = {"names": names, "coef": co.tolist()}
        del T, L
    return model


def predict(model, eq, X):
    m = model[eq]
    L = U.library(eq, X, BLOCK)
    return sum(c * L[n] for n, c in zip(m["names"], m["coef"], strict=True) if c) + np.zeros(len(X))


def series(rule, army, split="val"):
    """Per-step arrays of one army's val battles, as one_fit_rollout.series, with a radius per step."""
    exp, types = SETS[rule], ARMIES[army]
    st = typed(exp, army, split)
    P = build(f"{exp}/{army}", split, tuple(t.upper() for t in types)).reindex(st.index)
    ep = st.index.get_level_values(0).to_numpy()
    n = len(st)
    S = {"ep": ep}
    S["last"] = pd.Series(np.arange(n)).groupby(ep).transform("max").to_numpy()
    S["first"] = pd.Series(np.arange(n)).groupby(ep).transform("min").to_numpy()
    eps = np.unique(ep)
    R = radii(rule, exp, army, split, eps)
    pos = np.searchsorted(eps, ep)
    col = lambda name: st[name].to_numpy(float) if name in st else np.zeros(n)  # noqa: E731
    for s in U.SIDES:
        p = "" if s == "blue" else "red_"
        S[f"r_wd_{s}"] = R[s][pos]
        S[f"U_{s}"] = st[[f"{p}advance", f"{p}hold", f"{p}withdraw"]].to_numpy(float)
        S[f"focus_{s}"] = st[f"{p}focus"].to_numpy(float)
        S[f"K_{s}"] = (sum(col(f"reach_{s}_{t}") for t in types) > 0).astype(float)
        for t in types:
            S[f"H_{s}_{t}"], S[f"A_{s}_{t}"] = col(f"health_{s}_{t}"), col(f"alive_{s}_{t}")
            f_, c, b = (
                P[f"{q}_{s}_{t}"].to_numpy(float) if f"{q}_{s}_{t}" in P else np.full(n, np.nan)
                for q in "fcb"
            )
            S[f"c_{s}_{t}"], S[f"s_{s}_{t}"] = c, np.maximum(b - f_, 0)
        S[f"full_{s}"] = sum(S[f"A_{s}_{t}"][S["first"]] * 10 * U.full_health(t) for t in types)
    return S


def rollouts(model, rule, army):
    types = ARMIES[army]
    S = series(rule, army)
    both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
    pos = np.arange(len(both)) - S["first"]
    starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    m = OneFit(model, BLOCK, types, {s: S[f"r_wd_{s}"][starts] for s in U.SIDES})
    at = lambda name: S[name][starts]  # noqa: E731
    out, _, blown = m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys}, {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys}, {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES}, {s: S[f"focus_{s}"][idx] for s in U.SIDES}, KMAX,
    )  # fmt: skip
    res, _ = score(S, types, starts, out)
    ce = centre_error(S, types, starts, m.last_c, np.ones(len(starts), bool))
    return res, ce, float(blown.mean()), len(starts)


def md(df):
    return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + [
        "| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)
    ]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["rows", "fit"])
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "rows":
        for rule in SETS:
            build_rows(rule)
        return
    one, roll, models = [], [], {}
    for rule in SETS:
        X, Y = load(rule, "train")
        Xv, Yv = load(rule, "val")
        model = fit_all(X, Y)
        models[rule] = model
        for eq in U.EQUATIONS:
            y, p = Yv[U.TARGET[eq]].to_numpy(), predict(model, eq, Xv)
            rec = {
                "rule": rule,
                "equation": eq,
                "terms": int(np.count_nonzero(model[eq]["coef"])),
                "R² val": round(r2(y, p), 3),
            }
            for army in ARMIES:
                w = (Yv.army == army).to_numpy()
                rec[army] = round(r2(y[w], p[w]), 3)
            one.append(rec)
        del X, Y, Xv, Yv
        for army in ARMIES:
            res, ce, blown, n = rollouts(model, rule, army)
            for h in HORIZONS:
                roll.append(
                    {
                        "rule": rule,
                        "army": army,
                        "h": h,
                        "centre error": ce[h],
                        "health error": res[h][0],
                        "margin R²": res[h][1],
                        "starts": n,
                        "blown": blown,
                    }
                )
            print(f"  {rule} {army} rollouts done", flush=True)
    R = pd.DataFrame(roll)
    lines = ["# Withdraw-radius rule under stand: paired test", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    lines += ["## One-step R² on own val", "", *md(pd.DataFrame(one)), ""]
    for metric in ("centre error", "health error", "margin R²"):
        t = R.pivot_table(index="army", columns=["h", "rule"], values=metric, sort=False).round(3)
        lines += [f"## Rollouts: {metric}", "", "```", t.to_string(), "```", ""]
    at8 = (
        R[R.h == 8.0]
        .groupby("rule", sort=False)[["centre error", "health error", "margin R²"]]
        .mean()
        .round(4)
    )
    lines += ["## Mean over the five armies at 8 s", "", "```", at8.to_string(), "```", ""]
    f_, r_ = at8.loc["fixed", "centre error"], at8.loc["random", "centre error"]
    if abs(f_ - r_) <= 0.03 * min(f_, r_):
        choice = "random (fixed and random within 3 % on the centre error)"
    else:
        best = at8["centre error"].idxmin()
        choice = f"{best} (lowest 8 s centre error)"
    lines += [
        f"**Rule chosen by the decision rule: {choice}.** (per army is shown for reference; it is not a candidate.)",
        "",
    ]
    lines += [f"Non-finite rollouts (largest share): {R.blown.max():.4f}", ""]
    text = "\n".join(lines)
    print(text)
    json.dump(
        {r: m for r, m in models.items()},
        open(DATA_DIR / "processed" / "exp22_stand_random" / "radius_rule_models.json", "w"),
    )
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
