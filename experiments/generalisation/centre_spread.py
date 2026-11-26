# ruff: noqa: E501, B023, E731
"""Centre and spread of the nearest-enemy margins as states instead of the share-in-reach closure (marines).

Plan: docs/generalisation/28_centre_spread_plan.md (exploratory, 26 Nov). Uses the point tables and the dead-zone model
of `three_points.py` (run that first: data/processed/generalisation/three_points/eqs.pkl). Run from the repository root:
uv run --no-sync python experiments/generalisation/centre_spread.py
"""

import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from share_physical import boot, true_reach  # noqa: E402
from three_distances import interp_share  # noqa: E402
from three_points import MOVES, ThreePoint, aligned, build  # noqa: E402

from sindy_wm.models.intent_model import DT, add_controls, stlsq  # noqa: E402
from sindy_wm.models.pipeline import SIDES  # noqa: E402
from sindy_wm.models.reach_state import ReachStatePipeline  # noqa: E402
from sindy_wm.paths import DATA_DIR  # noqa: E402

FROZEN = DATA_DIR / "processed" / "final_exploration" / "generalisation_frozen.pkl"
TP = DATA_DIR / "processed" / "generalisation" / "three_points" / "eqs.pkl"
OUT = DATA_DIR / "processed" / "generalisation" / "centre_spread"
THR, SG, HORIZONS = 0.05, 9, (1.0, 2.0, 4.0, 8.0)
COL = {
    "blue": (1, 2),
    "red": (3, 4),
}  # centre, back columns in the point table (f, c_blue, b_blue, c_red, b_red)
OTHER = {"blue": "red", "red": "blue"}


def contact(front):
    return ndtr(-front / 0.3)


def lib_c(c, U, ct, D_own, D_opp, gates) -> dict:
    L = {}
    for u, i in MOVES:
        m0, w = gates[u]
        L[f"{u}*in"] = U[:, i] * ndtr((c - m0) / w) * (c > 0)
    L["contact"], L["contact*c"] = ct, ct * c
    m0, w = gates["wd"]
    L["wd*out"] = U[:, 2] * (1 - ndtr((c - m0) / w))
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


def lib_s(s, U, ct, D_own, D_opp) -> dict:
    L = {"contact": ct, "contact*s": ct * s, "s": s, "1": np.ones_like(s)}
    for u, i in MOVES:
        L[f"{u}*contact"] = U[:, i] * ct
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


def fit(states, arr, alpha, gates):
    rows = {(s, q): ([], []) for s in SIDES for q in ("c", "s")}
    for ep, g in states.groupby(level=0, sort=False):
        if len(g) < SG + 2:
            continue
        Pm = arr[ep]
        A = {s: g[f"alive_{s}_marine"].to_numpy(float) for s in SIDES}
        both = (A["blue"] > 0) & (A["red"] > 0)
        ok = np.convolve(~both, np.ones(SG), "same") == 0
        ok[: SG // 2] = ok[-(SG // 2) :] = False
        ok &= np.isfinite(Pm).all(1)
        if not ok.any():
            continue
        D = {s: -savgol_filter(np.log(np.maximum(A[s], 1e-3)), SG, 2, deriv=1, delta=DT) for s in SIDES}
        U = g[["advance", "hold", "withdraw"]].to_numpy(float)
        rate = lambda v: savgol_filter(v, SG, 2, deriv=1, delta=DT)
        for side in SIDES:
            jc, jb = COL[side]
            c, s = Pm[:, jc], np.maximum(Pm[:, jb] - Pm[:, 0], 0)
            ct = contact(c - alpha[side] * s)
            for q, L, y in (
                ("c", lib_c(c, U, ct, D[side], D[OTHER[side]], gates[side]), rate(c)),
                ("s", lib_s(s, U, ct, D[side], D[OTHER[side]]), rate(s)),
            ):
                rows[(side, q)][0].append(np.column_stack(list(L.values()))[ok])
                rows[(side, q)][1].append(y[ok])
    names = {
        "c": list(lib_c(np.ones(1), np.zeros((1, 3)), np.zeros(1), np.zeros(1), np.zeros(1), gates["blue"])),
        "s": list(lib_s(np.ones(1), np.zeros((1, 3)), np.zeros(1), np.zeros(1), np.zeros(1))),
    }
    eqs = {}
    for (side, q), (Th, y) in rows.items():
        Th, y = np.concatenate(Th), np.concatenate(y)
        c = stlsq(Th, y, THR)
        eqs[(side, q)] = (
            names[q],
            c,
            float(1 - ((y - Th @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            len(y),
        )
    return eqs


class CentreSpread(ReachStatePipeline):
    @classmethod
    def make(cls, model, mode, eqs, alpha, gates, start_offset=False):
        m = cls.from_frozen(model, None)
        m.mode, m.ceqs, m.alpha, m.gates, m.start_offset = mode, eqs, alpha, gates, start_offset
        return m

    def _reach(self, n, X, S, F, u, sh, offset, B):
        L = self.L
        if self.mode == "oracle":
            P = B["pts_traj"][:, min(n, B["pts_traj"].shape[1] - 1)]
            Z = np.column_stack(
                [P[:, 1], np.maximum(P[:, 2] - P[:, 0], 0), P[:, 3], np.maximum(P[:, 4] - P[:, 0], 0)]
            )
        else:
            if n == 0:
                P = B["pts0"]
                self._Z = np.column_stack(
                    [P[:, 1], np.maximum(P[:, 2] - P[:, 0], 0), P[:, 3], np.maximum(P[:, 4] - P[:, 0], 0)]
                )
            else:
                Xp, up = self._prev
                D = {
                    s: -(
                        np.log(np.maximum(X[:, L.idx("alive", s, "marine")], 1e-3))
                        - np.log(np.maximum(Xp[:, L.idx("alive", s, "marine")], 1e-3))
                    )
                    / DT
                    for s in SIDES
                }
                Z = self._Z.copy()
                for k, side in enumerate(SIDES):
                    c, s = self._Z[:, 2 * k], self._Z[:, 2 * k + 1]
                    ct = contact(c - self.alpha[side] * s)
                    Lc = lib_c(c, up, ct, D[side], D[OTHER[side]], self.gates[side])
                    Ls = lib_s(s, up, ct, D[side], D[OTHER[side]])
                    nc, cc = self.ceqs[(side, "c")][:2]
                    ns, cs = self.ceqs[(side, "s")][:2]
                    Z[:, 2 * k] = c + DT * sum(v * Lc[q] for q, v in zip(nc, cc, strict=True) if v)
                    Z[:, 2 * k + 1] = np.maximum(
                        s + DT * sum(v * Ls[q] for q, v in zip(ns, cs, strict=True) if v), 0
                    )
                self.blown |= ~np.isfinite(Z).all(1)
                self._Z = np.nan_to_num(Z, nan=20.0)
            Z = self._Z
        R = {}
        for k, side in enumerate(SIDES):
            c, s, a = Z[:, 2 * k], Z[:, 2 * k + 1], self.alpha[side]
            A = X[:, L.idx("alive", side, "marine")]
            share = interp_share(c - a * s, c, c + (1 - a) * s, 10 * A)
            if self.start_offset:  # the frozen pipeline's rule: the measured start error fades in 1 s
                if n == 0:
                    meas = np.divide(
                        B["reach0"][:, L.pos(side, "marine")], A, out=np.zeros_like(A), where=A > 1e-9
                    )
                    if side == SIDES[0]:
                        self._off = {}
                    self._off[side] = np.where(A > 1e-9, meas - share, 0.0)
                share = np.clip(share + self._off[side] * np.exp(-n * DT), 0, 1)
            R[(side, "marine")] = A * share
        self._prev = (X.copy(), u.copy())
        self._log.append(np.column_stack([R[(s, "marine")] for s in SIDES]))
        return R


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pickle.load(open(FROZEN, "rb"))["marines"]
    TPE = pickle.load(open(TP, "rb"))
    gates = {s: TPE["sparse"][f"c_{s}"][4] for s in SIDES}
    t0 = time.time()
    tr = add_controls(pd.read_parquet(DATA_DIR / "processed" / "exp06_intents_typed" / "train.parquet"))
    va = add_controls(pd.read_parquet(DATA_DIR / "processed" / "exp06_intents_typed" / "val.parquet"))
    Ptr, Pva = build([f"train_{i}" for i in range(6)]), build(["val"])
    atr = aligned(tr, Ptr)
    alpha = {}
    for side in SIDES:
        jc, jb = COL[side]
        allp = np.concatenate(list(atr.values()))
        w = allp[:, jb] - allp[:, 0]
        ok = np.isfinite(w) & (w > 0.05)
        alpha[side] = float(np.median((allp[ok, jc] - allp[ok, 0]) / w[ok]))
    print(f"points built in {time.time() - t0:.0f} s; alpha {alpha}", flush=True)
    eqs = fit(tr, atr, alpha, gates)
    lines = [
        f"alpha (centre position between front and back): Blue {alpha['blue']:.3f}, Red {alpha['red']:.3f}"
    ]
    for (side, q), (names, c, r2, nr) in eqs.items():
        lines.append(
            f"{q}_{side}' = "
            + " ".join(f"{v:+.3f}·{k}" for k, v in zip(names, c, strict=True) if v)
            + f"   [R² {r2:.3f}, {int(np.count_nonzero(c))} terms, {nr} rows]"
        )
        if q == "s":
            nm = dict(zip(names, c, strict=True))
            if nm["contact*s"] + nm["s"] < 0:
                lines.append(
                    f"      in contact the spread relaxes towards {-(nm['contact'] + nm['1']) / (nm['contact*s'] + nm['s']):.2f} with time constant {-1 / (nm['contact*s'] + nm['s']):.2f} s (advance and hold terms aside)"
                )
    print("\n".join(lines), flush=True)
    arr = aligned(va, Pva)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = m.L.batch(va, horizon=round(max(HORIZONS) / DT))
    H = B["U"].shape[1] + 1
    B["pts0"] = np.array([arr[e][k] for e, k in zip(B["ep"], B["k0"], strict=True)])
    traj = []
    for e, k in zip(B["ep"], B["k0"], strict=True):
        x = arr[e][k : k + H]
        traj.append(np.vstack([x, np.repeat(x[-1:], H - len(x), 0)]))
    B["pts_traj"] = np.array(traj)
    TR, TY, ep = true_reach(va, m.L, B, H - 1), B["team"]["Y"], B["ep"]
    models = {
        "frozen": ThreePoint.make(m, "frozen"),
        "three-point dead zone": ThreePoint.make(m, "fit", TPE["dead"], sparse="dead"),
        "centre + spread": CentreSpread.make(m, "fit", eqs, alpha, gates),
        "centre + spread + start offset": CentreSpread.make(m, "fit", eqs, alpha, gates, start_offset=True),
        "centre + spread oracle": CentreSpread.make(m, "oracle", eqs, alpha, gates),
    }
    out = {}
    for name, mod in models.items():
        with np.errstate(all="ignore"):
            Y = mod.L.team_view(mod.rollout(B))
        out[name] = (Y, mod.R_log, mod.blown.copy())
    rng = np.random.default_rng(0)
    res = []
    fY, fR, _ = out["frozen"]
    for name, (Y, R, blown) in out.items():
        for h in HORIZONS:
            k = round(h / DT)
            ok = ~np.isnan(TY[:, k, 0]) & ~np.isnan(TR[:, k - 1, 0])
            real = TY[ok, k, 0] - TY[ok, k, 1] - (TY[ok, 0, 0] - TY[ok, 0, 1])

            def errs(Y, R):
                pred = Y[ok, k, 0] - Y[ok, k, 1] - (Y[ok, 0, 0] - Y[ok, 0, 1])
                return (
                    10 * np.abs(R[ok, k - 1] - TR[ok, k - 1]).sum(1),
                    np.abs(Y[ok, k, :2] - TY[ok, k, :2]).mean(1),
                    np.abs(pred - real),
                    pred,
                )

            re, he, me, pred = errs(Y, R)
            rf, hf, mf, _ = errs(fY, fR)
            bias = 10 * (R[ok, k - 1] - TR[ok, k - 1]).mean(0)
            row = {
                "model": name,
                "h": h,
                "reach error": re.mean(),
                "health error": he.mean(),
                "margin R²": 1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum(),
                "reach bias B/R": f"{bias[0]:+.2f}/{bias[1]:+.2f}",
                "not finite": float(blown.mean()),
            }
            if name != "frozen":
                for lab, a_, b_ in (("reach", re, rf), ("health", he, hf), ("margin", me, mf)):
                    lo, hi = boot(a_ - b_, ep[ok], rng)
                    row[f"{lab} − frozen 95%"] = f"[{lo:+.4f}, {hi:+.4f}]"
            res.append(row)
    print(f"done in {time.time() - t0:.0f} s")
    with pd.option_context("display.width", 260):
        print(pd.DataFrame(res).round(4).to_string(index=False))
    (OUT / "equations.txt").write_text("\n".join(lines) + "\n")
    json.dump(res, open(OUT / "val.json", "w"), indent=1, default=float)
    pickle.dump({"eqs": eqs, "alpha": alpha, "gates": gates}, open(OUT / "model.pkl", "wb"))


if __name__ == "__main__":
    main()
