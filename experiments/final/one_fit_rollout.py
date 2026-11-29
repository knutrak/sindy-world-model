# ruff: noqa: E501
"""Rollouts of the one fit (experiments/final/one_fit.py) on val, against per-army fits of the same library.

    uv run --no-sync python experiments/final/one_fit_rollout.py [--out doc.md]

From every 8th step where both sides are alive, health, alive, centre and spread of every (side, type) are stepped
forward together (Euler, 0.125 s) for 8 s, with both sides' real intents from the data. Units in reach: A times the
share read off the centre and spread (front c - s/2, back c + s/2, `centre_spread.interp_share`). Target choice:
each attacker splits its fire over the enemy types by their units in reach (by units alive if none is in reach), no
fitted numbers. A withdrawing side does not fire (in the game a withdrawing unit walks away instead of shooting while
an enemy is within the withdraw radius; measured, it deals about 1 % of the fire): the attackers' fire is multiplied
by 1 - their withdraw share. Team contact K = min(1, units in reach). No start offset on the reach.

Variants: the one fit with the physical, challenger and generic libraries; per-army fits of the physical library
(same code, train rows of the army only); the one fit's physical library with the measured centre and spread
(oracle); the one fit's physical library without the withdraw factor on the fire (as before 29 Nov); persistence. Scores per army: side health error (share of the side's full health at the battle start),
margin R² (change of Blue's minus Red's health share), and contact arrival (starts with neither side in contact:
predicted minus true time of the first contact).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from centre_spread_types import build  # noqa: E402
from one_fit import ARMIES, OUT, THR, load_rows  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.centre_spread import interp_share  # noqa: E402
from sindy_wm.models.intent_model import DT, add_controls  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

HORIZONS = (1.0, 2.0, 4.0, 8.0)
KMAX = round(max(HORIZONS) / DT)
EVERY_START = 8


# ------------------------------------------------------------------ data
def series(army, split="val"):
    """Flat per-step arrays of one army's battles (concatenated), with the last index of each battle."""
    types = ARMIES[army]
    st = add_controls(
        pd.read_parquet(DATA_DIR / "processed" / "exp17_final" / f"{army}_typed" / f"{split}.parquet")
    )
    P = build(f"exp17_final/{army}", split, tuple(t.upper() for t in types)).reindex(st.index)
    m = json.load(open(RAW_DIR / "exp17_final" / army / split / "manifest.json"))["config"]
    S = {
        "r_wd": {
            "blue": m["policy"]["params"]["withdraw_radius"],
            "red": m["red_policy"]["params"]["withdraw_radius"],
        }
    }
    ep = st.index.get_level_values(0).to_numpy()
    n = len(st)
    last = pd.Series(np.arange(n)).groupby(ep).transform("max").to_numpy()
    first = pd.Series(np.arange(n)).groupby(ep).transform("min").to_numpy()
    S.update(ep=ep, last=last, first=first)
    col = lambda name: st[name].to_numpy(float) if name in st else np.zeros(n)  # noqa: E731
    for s in U.SIDES:
        p = "" if s == "blue" else "red_"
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
        # the side's full health at the battle start, in hp
        S[f"full_{s}"] = sum(S[f"A_{s}_{t}"][first] * 10 * U.full_health(t) for t in types)
    return S


def hp_share(S, H, s, types):
    return sum(H[(s, t)] * 10 * U.full_health(t) for t in types)


# ------------------------------------------------------------------ fitting the per-army reference
def fit_block(X, Y, block="physical"):
    model = {}
    for eq in U.EQUATIONS:
        L = U.library(eq, X, block)
        names = list(L)
        T = np.column_stack([L[q] for q in names])
        co, _ = signed_stlsq(
            T, Y[U.TARGET[eq]].to_numpy(), names, THR[eq], U.SIGNS[eq] if block != "generic" else {}
        )
        model[eq] = {"names": names, "coef": co.tolist()}
    return model


def rate(model, eq, X, block):
    m = model[eq]
    L = U.library(eq, X, block)
    return sum(c * L[q] for q, c in zip(m["names"], m["coef"], strict=True) if c) + np.zeros(len(X))


# ------------------------------------------------------------------ rollout
def rollout(model, block, S, types, starts, oracle=False, wd_fire=False):
    keys = [(s, t) for s in U.SIDES for t in types]
    last = S["last"][starts]
    N = len(starts)
    H = {k: S[f"H_{k[0]}_{k[1]}"][starts].copy() for k in keys}
    A = {k: S[f"A_{k[0]}_{k[1]}"][starts].copy() for k in keys}
    H0, A0 = dict(H), dict(A)
    c = {k: np.nan_to_num(S[f"c_{k[0]}_{k[1]}"][starts], nan=20.0) for k in keys}
    sp = {k: np.nan_to_num(S[f"s_{k[0]}_{k[1]}"][starts]) for k in keys}
    Aprev = {k: A[k].copy() for k in keys}
    out = {0: {k: H[k].copy() for k in keys}}
    Kpred = np.zeros((KMAX, N), bool)
    blown = np.zeros(N, bool)
    for j in range(KMAX):
        idx = np.minimum(starts + j, last)
        if oracle:
            c = {k: np.nan_to_num(S[f"c_{k[0]}_{k[1]}"][idx], nan=20.0) for k in keys}
            sp = {k: np.nan_to_num(S[f"s_{k[0]}_{k[1]}"][idx]) for k in keys}
        Atot = {s: sum(A[(s, t)] for t in types) for s in U.SIDES}
        Htot = {s: sum(H[(s, t)] for t in types) for s in U.SIDES}
        R = {
            k: A[k] * interp_share(c[k] - U.ALPHA * sp[k], c[k], c[k] + (1 - U.ALPHA) * sp[k], 10 * A[k])
            for k in keys
        }
        Rtot = {s: sum(R[(s, t)] for t in types) for s in U.SIDES}
        K = {s: np.minimum(1.0, 10 * Rtot[s]) for s in U.SIDES}
        Kpred[j] = (K["blue"] >= 0.5) | (K["red"] >= 0.5)
        sigma = {}
        for s in U.SIDES:  # share of the enemy's fire on each own type
            for t in types:
                by_alive = np.divide(A[(s, t)], Atot[s], out=np.zeros(N), where=Atot[s] > 1e-9)
                sigma[(s, t)] = np.where(
                    Rtot[s] > 1e-9,
                    np.divide(R[(s, t)], Rtot[s], out=np.zeros(N), where=Rtot[s] > 1e-9),
                    by_alive,
                )
        D = {k: -(np.log(np.maximum(A[k], 1e-3)) - np.log(np.maximum(Aprev[k], 1e-3))) / DT for k in keys}
        Dside = {
            s: -(
                np.log(np.maximum(Atot[s], 1e-3))
                - np.log(np.maximum(sum(Aprev[(s, t)] for t in types), 1e-3))
            )
            / DT
            for s in U.SIDES
        }
        new = {}
        for k in keys:
            s, t = k
            o = U.OPP[s]
            wA = np.maximum(Atot[o], 1e-9)
            share_o = {b: A[(o, b)] / wA for b in types}
            hp = U.full_health(t)
            own_share = np.divide(A[k], Atot[s], out=np.zeros(N), where=Atot[s] > 1e-9)
            X = U.Inputs(
                H=H[k],
                A=A[k],
                H_opp=Htot[o],
                A_opp=Atot[o],
                c=c[k],
                s=sp[k],
                U_own=S[f"U_{s}"][idx],
                focus_own=S[f"focus_{s}"][idx],
                U_opp=S[f"U_{o}"][idx],
                focus_opp=S[f"focus_{o}"][idx],
                v_own=np.full(N, U.speed(t)),
                v_opp=sum(share_o[b] * U.speed(b) for b in types),
                l_own=np.full(N, U.spacing(t)),
                l_opp=sum(share_o[b] * U.spacing(b) for b in types),
                rho=sum(share_o[b] * U.reach(t, b) for b in types),
                r_wd=np.full(N, float(S["r_wd"][s])),
                r_wd_opp=np.full(N, float(S["r_wd"][o])),
                D_own=D[k],
                D_side=Dside[s],
                D_opp=Dside[o],
                # a withdrawing side walks away instead of shooting (wd_fire: the old rollout, it fires)
                fire=sum(U.dps(a, t) * R[(o, a)] for a in types)
                * sigma[k]
                / hp
                * (1.0 if wd_fire else 1 - S[f"U_{o}"][idx][:, 2]),
                fire_alive=sum(U.dps(a, t) * A[(o, a)] for a in types) * own_share / hp,
                H_rate=np.zeros(N),
                K_own=K[s],
                K_opp=K[o],
            )
            dH = rate(model, "health", X, block)
            X.H_rate = dH
            dA = rate(model, "alive", X, block)
            dc = rate(model, "centre", X, block)
            ds = rate(model, "spread", X, block)
            alive = A[k] > 1e-9
            Hn = np.clip(H[k] + DT * dH, 0, H0[k]) * alive
            An = np.where(Hn > 0, np.clip(A[k] + DT * dA, 0, A0[k]), 0.0)
            cn, sn = c[k] + DT * dc, np.maximum(sp[k] + DT * ds, 0)
            blown |= ~(np.isfinite(Hn) & np.isfinite(cn) & np.isfinite(sn))
            new[k] = (
                np.nan_to_num(Hn),
                np.nan_to_num(An),
                np.nan_to_num(np.clip(cn, -10, 40), nan=20.0),
                np.nan_to_num(np.clip(sn, 0, 30)),
            )
        Aprev = {k: A[k].copy() for k in keys}
        for k in keys:
            H[k], A[k], c[k], sp[k] = new[k]
        out[j + 1] = {k: H[k].copy() for k in keys}
    return out, Kpred, blown


def score(S, types, starts, out, Kpred=None):
    res = {}
    full = {s: np.maximum(S[f"full_{s}"][starts], 1e-9) for s in U.SIDES}
    keys = [(s, t) for s in U.SIDES for t in types]
    true0 = {
        s: hp_share(S, {k: S[f"H_{k[0]}_{k[1]}"][starts] for k in keys}, s, types) / full[s] for s in U.SIDES
    }
    pred0 = {s: hp_share(S, out[0], s, types) / full[s] for s in U.SIDES}
    for h in HORIZONS:
        kk = round(h / DT)
        ok = starts + kk <= S["last"][starts]
        tr = {
            s: hp_share(
                S,
                {k: S[f"H_{k[0]}_{k[1]}"][np.minimum(starts + kk, S["last"][starts])] for k in keys},
                s,
                types,
            )
            / full[s]
            for s in U.SIDES
        }
        pr = {s: hp_share(S, out[kk], s, types) / full[s] for s in U.SIDES}
        err = np.mean([np.abs(pr[s] - tr[s])[ok].mean() for s in U.SIDES])
        real = ((tr["blue"] - tr["red"]) - (true0["blue"] - true0["red"]))[ok]
        pm = ((pr["blue"] - pr["red"]) - (pred0["blue"] - pred0["red"]))[ok]
        res[h] = (err, float(1 - ((pm - real) ** 2).sum() / ((real - real.mean()) ** 2).sum()), int(ok.sum()))
    arr = None
    if Kpred is not None:  # contact arrival for starts with neither side in contact
        Ktrue = np.stack(
            [
                (
                    S["K_blue"][np.minimum(starts + j, S["last"][starts])]
                    + S["K_red"][np.minimum(starts + j, S["last"][starts])]
                )
                > 0
                for j in range(KMAX)
            ]
        )
        far = ~Ktrue[0] & Ktrue.any(0)
        tt = Ktrue.argmax(0) * DT
        tp = np.where(Kpred.any(0), Kpred.argmax(0) * DT, np.inf)
        d = (tp - tt)[far]
        arr = (
            int(far.sum()),
            float(np.median(d[np.isfinite(d)])) if np.isfinite(d).any() else np.nan,
            float(np.mean(~np.isfinite(d))),
            float(np.median(tt[far])),
        )
    return res, arr


def per_start(S, types, starts, out):
    """Per start and horizon: the side health error (mean over sides) and the true and predicted margin change,
    for the bootstrap by battle (experiments/final/bootstrap.py)."""
    full = {s: np.maximum(S[f"full_{s}"][starts], 1e-9) for s in U.SIDES}
    keys = [(s, t) for s in U.SIDES for t in types]
    true0 = {
        s: hp_share(S, {k: S[f"H_{k[0]}_{k[1]}"][starts] for k in keys}, s, types) / full[s] for s in U.SIDES
    }
    pred0 = {s: hp_share(S, out[0], s, types) / full[s] for s in U.SIDES}
    parts = []
    for h in HORIZONS:
        kk = round(h / DT)
        ok = starts + kk <= S["last"][starts]
        idx = np.minimum(starts + kk, S["last"][starts])
        tr = {
            s: hp_share(S, {k: S[f"H_{k[0]}_{k[1]}"][idx] for k in keys}, s, types) / full[s] for s in U.SIDES
        }
        pr = {s: hp_share(S, out[kk], s, types) / full[s] for s in U.SIDES}
        parts.append(
            pd.DataFrame(
                {
                    "ep": S["ep"][starts],
                    "start": starts,
                    "h": h,
                    "err": (np.abs(pr["blue"] - tr["blue"]) + np.abs(pr["red"] - tr["red"])) / 2,
                    "real": (tr["blue"] - tr["red"]) - (true0["blue"] - true0["red"]),
                    "pred": (pr["blue"] - pr["red"]) - (pred0["blue"] - pred0["red"]),
                }
            )[ok]
        )
    return pd.concat(parts, ignore_index=True)


def persistence(S, types, starts):
    keys = [(s, t) for s in U.SIDES for t in types]
    H = {k: S[f"H_{k[0]}_{k[1]}"][starts] for k in keys}
    return {j: H for j in range(KMAX + 1)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    args = a.parse_args()
    one = json.load(open(OUT / "fit_rates.json"))
    models = {b: {eq: one[f"{eq}|{b}"] for eq in U.EQUATIONS} for b in U.BLOCKS}
    Xtr, Ytr = load_rows("train")
    rows, arrival, starts_out = [], [], []
    for army, types in ARMIES.items():
        S = series(army)
        both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
        pos = np.arange(len(both)) - S["first"]
        starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
        w = (Ytr.army == army).to_numpy()
        per_army = fit_block(Xtr.take(w), Ytr[w].reset_index(drop=True))
        variants = {
            "one fit, physical": (models["physical"], "physical", False),
            "one fit, physical, withdrawing side fires (old)": (models["physical"], "physical", False, True),
            "one fit, challenger": (models["challenger"], "challenger", False),
            "one fit, generic": (models["generic"], "generic", False),
            "per-army fit, physical": (per_army, "physical", False),
            "one fit, physical, measured c and s (oracle)": (models["physical"], "physical", True),
        }
        for name, (mod, block, orc, *old) in variants.items():
            out, Kp, blown = rollout(mod, block, S, types, starts, oracle=orc, wd_fire=bool(old))
            res, arr = score(S, types, starts, out, None if orc else Kp)
            ps = per_start(S, types, starts, out)
            ps["army"], ps["model"] = army, name
            starts_out.append(ps)
            for h, (err, r2m, n) in res.items():
                rows.append(
                    {
                        "army": army,
                        "model": name,
                        "h": h,
                        "health error": err,
                        "margin R²": r2m,
                        "starts": n,
                        "blown": float(blown.mean()),
                    }
                )
            if arr:
                arrival.append(
                    {
                        "army": army,
                        "model": name,
                        "far starts": arr[0],
                        "true time to contact (median s)": arr[3],
                        "predicted - true (median s)": arr[1],
                        "never in 8 s": arr[2],
                    }
                )
            print(f"  {army}: {name} done", flush=True)
        pers = persistence(S, types, starts)
        res, _ = score(S, types, starts, pers)
        ps = per_start(S, types, starts, pers)
        ps["army"], ps["model"] = army, "persistence"
        starts_out.append(ps)
        for h, (err, r2m, n) in res.items():
            rows.append(
                {
                    "army": army,
                    "model": "persistence",
                    "h": h,
                    "health error": err,
                    "margin R²": r2m,
                    "starts": n,
                    "blown": 0.0,
                }
            )
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    lines = ["# One fit: rollouts on val", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    for metric in ("health error", "margin R²"):
        t = df.pivot_table(index=["army", "model"], columns="h", values=metric).round(3)
        lines += [f"## {metric}", "", "```", t.to_string(), "```", ""]
    lines += [
        "## Contact arrival (starts with neither side in contact that reach contact within 8 s)",
        "",
        "```",
        pd.DataFrame(arrival).round(2).to_string(index=False),
        "```",
        "",
    ]
    blown = df.groupby("model").blown.max()
    lines += [f"Rollouts with a non-finite state (largest share over armies): {blown.round(4).to_dict()}", ""]
    text = "\n".join(lines)
    print(text)
    df.to_csv(OUT / "rollout_val.csv", index=False)
    pd.concat(starts_out, ignore_index=True).to_parquet(OUT / "rollout_val_starts.parquet")
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
