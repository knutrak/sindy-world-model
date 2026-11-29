# ruff: noqa: E501, B023, E731
"""v2 on own models whose alive equation is selected by STLSQ (alive="stlsq"), val only (plan 39).

uv run --no-sync python experiments/generalisation/v2_alive_selected.py [army ...]
Fits own (selected) on train rows, rolls out own (law), v2 (law), own (selected), v2 (selected) on val.
Output: data/processed/generalisation/v2_alive_selected/ (models.pkl, rows.json, equations.txt);
with THR_ALIVE=0.10 (supplementary): .../v2_alive_selected/thr_0.10/.
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ["WALK"] = "scaled"
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
sys.path.insert(0, str(ROOT / "experiments" / "checks"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from centre_spread_types import ARMIES, GEN, PROC, TypedCS, build, true_reach  # noqa: E402
from share_physical import boot  # noqa: E402

import sindy_wm.models.pipeline as pipeline_module  # noqa: E402
from sindy_wm.models.intent_model import DT, add_controls  # noqa: E402
from sindy_wm.models.pipeline import Pipeline  # noqa: E402

# supplementary (doc 39, after the main run): THR_ALIVE=0.10 lowers the alive selection threshold (default 0.15)
THR_ALIVE = os.environ.get("THR_ALIVE")
if THR_ALIVE:
    pipeline_module.THR_ALIVE = float(THR_ALIVE)
OUT = PROC / "generalisation" / "v2_alive_selected" / (f"thr_{THR_ALIVE}" if THR_ALIVE else "")
FROZEN = PROC / "v2_blind" / "frozen_v2.pkl"
HORIZONS = (1.0, 2.0, 4.0, 8.0)
SPEC = ("withdraw", "alloc", "thr_health", "thr_distance", "max_reach", "movement_wd", "withdraw_radius")


def own_model(army):
    exp, types, src = ARMIES[army]
    return pickle.load(open(GEN, "rb"))[src[1]] if src[0] == "gen" else pickle.load(open(PROC / src[1], "rb"))


def refit(army, own):
    """Same configuration and train rows, alive="stlsq"; check that only the alive equation can differ."""
    exp, types, _ = ARMIES[army]
    rows = pd.read_parquet(PROC / f"{exp}_typed" / "rates_train_w9.parquet")
    sel = Pipeline(types, alive="stlsq", **{k: getattr(own, k) for k in SPEC}).fit(rows)
    d = 0.0
    for k in own.coef:
        d = max(d, max(abs(own.coef[k][n] - sel.coef[k][n]) for n in own.coef[k]))
        d = max(d, float(np.max(np.abs(np.subtract(own.p[k], sel.p[k])))))
    d = max(d, float(np.max(np.abs(own.dist_coef - sel.dist_coef))))
    for k in own.share:
        d = max(d, float(np.max(np.abs(np.subtract(own.share[k], sel.share[k])))))
    lines = [
        f"## {army}: health, p, share and distance equations vs frozen own model: max difference {d:.2e}"
    ]
    for (s, t), (names, ca, dropped) in sel.alive_eq.items():
        p, pf = own.p[(s, t)]
        law = f"{p:.4f}·law" + (f" {pf:+.4f}·law*focus" if pf else "")
        new = " ".join(f"{v:+.4f}·{n}" for n, v in zip(names, ca, strict=True) if v)
        lines.append(
            f"   {s} {t}: law (frozen) {law}  |  selected {new}"
            + (f"  (dropped for sign: {dropped})" if dropped else "")
        )
    return sel, d, lines


def evaluate(army, own, sel, v2):
    exp, types, _ = ARMIES[army]
    L = own.L
    va = add_controls(pd.read_parquet(PROC / f"{exp}_typed" / "val.parquet"))
    P = build(exp, "val", types)
    cols = {c: j for j, c in enumerate(P.columns)}
    arr = {
        ep: g.ffill().bfill().to_numpy(float) for ep, g in P.reindex(va.index).groupby(level=0, sort=False)
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        B = L.batch(va, horizon=round(max(HORIZONS) / DT))
    H = B["U"].shape[1] + 1
    B["pts0"] = np.array([arr[e][k] for e, k in zip(B["ep"], B["k0"], strict=True)])
    B["pts_traj"] = np.array(
        [
            np.vstack([arr[e][k : k + H], np.repeat(arr[e][k : k + H][-1:], H - len(arr[e][k : k + H]), 0)])
            for e, k in zip(B["ep"], B["k0"], strict=True)
        ]
    )
    TR, TY, ep = true_reach(va, L, B, H - 1), B["team"]["Y"], B["ep"]
    models = {
        "own (law)": TypedCS.make(own, "own"),
        "v2 (law)": TypedCS.make(own, "fit", v2[army], cols),
        "own (selected)": TypedCS.make(sel, "own"),
        "v2 (selected)": TypedCS.make(sel, "fit", v2[army], cols),
    }
    res = {}
    for name, mod in models.items():
        with np.errstate(all="ignore"):
            res[name] = (L.team_view(mod.rollout(B)), mod.R_log, mod.blown.copy())
    ref = {"own (selected)": "own (law)", "v2 (selected)": "v2 (law)"}
    rng = np.random.default_rng(0)
    rows = []
    for name, (Y, R, blown) in res.items():
        for h in HORIZONS:
            k = round(h / DT)
            ok = ~np.isnan(TY[:, k, 0]) & ~np.isnan(TR[:, k - 1, 0])
            real = TY[ok, k, 0] - TY[ok, k, 1] - (TY[ok, 0, 0] - TY[ok, 0, 1])

            def errs(Y):
                pred = Y[ok, k, 0] - Y[ok, k, 1] - (Y[ok, 0, 0] - Y[ok, 0, 1])
                return (
                    np.abs(Y[ok, k, :2] - TY[ok, k, :2]).mean(1),
                    np.abs(pred - real),
                    pred,
                    np.abs(Y[ok, k, 2:4] - TY[ok, k, 2:4]).mean(1),
                )

            he, me, pred, ae = errs(Y)
            bias = 10 * (R[ok, k - 1] - TR[ok, k - 1]).mean(0)
            row = {
                "army": army,
                "model": name,
                "h": h,
                "battles": len(np.unique(ep[ok])),
                "starts": int(ok.sum()),
                "health error": float(he.mean()),
                "margin R²": float(1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum()),
                "alive error": float(ae.mean()),
                "reach bias B": float(bias[0]),
                "reach bias R": float(bias[1]),
                "not finite": float(blown.mean()),
            }
            if name in ref:
                hf, mf, predf, af = errs(res[ref[name]][0])
                row["health ratio"] = float(he.mean() / hf.mean())
                row["health 95%"] = boot(he - hf, ep[ok], rng)
                row["margin 95%"] = boot(me - mf, ep[ok], rng)
                row["alive 95%"] = boot(ae - af, ep[ok], rng)
                row["max |Δ margin pred|"] = float(np.max(np.abs(pred - predf)))
            rows.append(row)
    return rows


def main(armies):
    OUT.mkdir(parents=True, exist_ok=True)
    v2 = pickle.load(open(FROZEN, "rb"))
    lines, rows, sels = [], [], {}
    for army in armies:
        t0 = time.time()
        own = own_model(army)
        sel, d, ln = refit(army, own)
        if d > 1e-9:
            raise SystemExit(f"{army}: the refit changes more than the alive equation ({d:.2e})")
        sels[army] = sel
        lines += ln + [""]
        print("\n".join(ln), f"\n   refit {time.time() - t0:.0f} s", flush=True)
        if army == "marines":
            continue
        r = evaluate(army, own, sel, v2)
        rows += r
        fmt = lambda x: f"[{x[0]:+.4f}, {x[1]:+.4f}]" if isinstance(x, tuple | list) else x
        t = pd.DataFrame(r)
        for c in ("health 95%", "margin 95%", "alive 95%"):
            t[c] = t[c].map(fmt)
        with pd.option_context("display.width", 300, "display.max_columns", 30):
            print(t.round(4).to_string(index=False), f"\n   {army} {time.time() - t0:.0f} s", flush=True)
    (OUT / "equations.txt").write_text("\n".join(lines) + "\n")
    json.dump(rows, open(OUT / "rows.json", "w"), indent=1, default=float)
    pickle.dump(sels, open(OUT / "models.pkl", "wb"))


if __name__ == "__main__":
    main(sys.argv[1:] or ["marines", "marauders", "stalkers", "mixed", "triple"])
