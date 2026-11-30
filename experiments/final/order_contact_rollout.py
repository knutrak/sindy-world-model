# ruff: noqa: E501
"""Rollouts on val with the scripts' contact for hold (the order limit, 6 map units) instead of the reach.

    uv run --no-sync python experiments/final/order_contact_rollout.py [--out doc.md]

Same starts and rollout as experiments/final/one_fit_rollout.py (every 8th step, 8 s, both sides' real intents), for
  current      the one fit (physical block), team contact K from the units in reach,
  rule only    the same coefficients, K from the units that can be ordered to attack (margin < 6 - rho),
  rule + refit as rule only, with the centre rate refitted on train with K at the order limit (front_distance <= 6,
               experiments/final/order_contact.py); the other rates are the one fit's.
Scores per army and horizon: side health error and margin R² (as one_fit_rollout.py), and the centre error (mean
absolute error of the predicted centre of every (side, type), map units), on all starts and on starts where one side
withdraws and the other holds. Marauders and stalkers are the control: reach = order limit, so nothing should change.
Train and val only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import ARMIES, OUT, THR, load_rows  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, score, series  # noqa: E402
from order_contact import order_contact  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import DT  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402

BLOCK = "physical"


def refit_centre(X, Y, K):
    d = dict(X.__dict__)
    d["K_own"], d["K_opp"] = K, K
    L = U.library("centre", U.Inputs(**d), BLOCK)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    co, _ = signed_stlsq(T, Y[U.TARGET["centre"]].to_numpy(), names, THR["centre"], U.SIGNS["centre"])
    return {"names": names, "coef": co.tolist()}


def run(model, S, types, starts, contact_at):
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    m = OneFit(model, BLOCK, types, S["r_wd"])
    at = lambda name: S[name][starts]  # noqa: E731
    out, Kp, blown = m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES},
        {s: S[f"focus_{s}"][idx] for s in U.SIDES},
        KMAX,
        contact_at=contact_at,
    )
    return out, m.last_c, blown


def centre_error(S, types, starts, C, sel):
    keys = [(s, t) for s in U.SIDES for t in types]
    res = {}
    for h in HORIZONS:
        kk = round(h / DT)
        ok = (starts + kk <= S["last"][starts]) & sel
        errs = []
        for k in keys:
            true = S[f"c_{k[0]}_{k[1]}"][np.minimum(starts + kk, S["last"][starts])]
            good = (
                ok
                & np.isfinite(true)
                & (S[f"A_{k[0]}_{k[1]}"][np.minimum(starts + kk, S["last"][starts])] > 0)
            )
            errs.append(np.abs(C[kk][k] - true)[good])
        res[h] = float(np.concatenate(errs).mean()) if errs else np.nan
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    args = a.parse_args()
    one = json.load(open(OUT / "fit_rates.json"))
    base = {eq: one[f"{eq}|{BLOCK}"] for eq in U.EQUATIONS}
    X, Y = load_rows("train")
    K = order_contact("exp17_final", "train", Y)
    refit = dict(base, centre=refit_centre(X, Y, K))
    del X, Y
    variants = {"current": (base, "reach"), "rule only": (base, "order"), "rule + refit": (refit, "order")}
    rows = []
    for army, types in ARMIES.items():
        S = series(army)
        both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
        pos = np.arange(len(both)) - S["first"]
        starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
        Ub, Ur = S["U_blue"][starts], S["U_red"][starts]
        wd_hold = ((Ub[:, 2] == 1) & (Ur[:, 1] == 1)) | ((Ur[:, 2] == 1) & (Ub[:, 1] == 1))
        for name, (model, contact_at) in variants.items():
            out, C, blown = run(model, S, types, starts, contact_at)
            res, _ = score(S, types, starts, out)
            ce_all = centre_error(S, types, starts, C, np.ones(len(starts), bool))
            ce_wh = centre_error(S, types, starts, C, wd_hold)
            for h in HORIZONS:
                rows.append({"army": army, "variant": name, "h": h, "health error": res[h][0], "margin R²": res[h][1],
                             "centre error": ce_all[h], "centre error, wd vs hold starts": ce_wh[h],
                             "starts": res[h][2], "wd vs hold starts": int(wd_hold.sum()), "blown": float(blown.mean())})  # fmt: skip
            print(f"  {army}: {name} done", flush=True)
    df = pd.DataFrame(rows)
    lines = [
        "# Rollouts on val with hold's contact at the order limit",
        "",
        __doc__.split("\n\n", 2)[2].strip(),
        "",
    ]
    coef = dict(zip(refit["centre"]["names"], refit["centre"]["coef"], strict=True))
    lines += ["Refitted centre: " + ", ".join(f"{v:+.3f}·{n}" for n, v in coef.items() if v), ""]
    for metric in ("health error", "margin R²", "centre error", "centre error, wd vs hold starts"):
        t = df.pivot_table(index=["army", "variant"], columns="h", values=metric, sort=False).round(3)
        lines += [f"## {metric}", "", "```", t.to_string(), "```", ""]
    lines += [f"Starts per army (all, wd vs hold): {df.groupby('army')[['starts', 'wd vs hold starts']].max().to_dict('index')}",
              f"Non-finite rollouts (largest share): {df.blown.max():.4f}", ""]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
