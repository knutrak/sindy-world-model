# ruff: noqa: E501, B023, E731
"""Front, centre and back margins as states instead of the share-in-reach closure (marines).

Plan: docs/generalisation/26_three_points_plan.md (exploratory, 26 Nov). Run from the repository root:
uv run --no-sync python experiments/generalisation/three_points.py [n_train_battles_per_shard]
Dense gate library (plan 26) and the sparse walking law (amendment 1) are both fitted and rolled out.
"""

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from share_physical import boot, true_reach  # noqa: E402
from three_distances import interp_share, points  # noqa: E402

from sindy_wm.io import storage  # noqa: E402
from sindy_wm.models.intent_model import DT, add_controls, stlsq  # noqa: E402
from sindy_wm.models.pipeline import SIDES, Pipeline  # noqa: E402
from sindy_wm.models.reach_state import ReachStatePipeline  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

FROZEN = DATA_DIR / "processed" / "final_exploration" / "generalisation_frozen.pkl"
OUT = DATA_DIR / "processed" / "generalisation" / "three_points"
PTS = ("f", "c_blue", "b_blue", "c_red", "b_red")
MOVES = (("adv", 0), ("hold", 1), ("wd", 2))
GATES = (0.0, 1.0, 2.0, 3.0)
THR = 0.05
HORIZONS = (1.0, 2.0, 4.0, 8.0)
SG = 9


def library(m, U, D_own, D_opp, own_name="own", opp_name="opp") -> dict:
    """Candidates for one point's rate (plan 26)."""
    L = {}
    for u, i in MOVES:
        c = U[:, i]
        L[f"{u}"] = c.astype(float)
        L[f"{u}*m"] = c * m
        for k in GATES:
            L[f"{u}*gate{k:g}"] = c * ndtr((m - k) / 0.5)
    L[f"D_{own_name}"] = D_own
    L[f"D_{opp_name}"] = D_opp
    return L


def sparse_library(m, U, D_own, D_opp, gates) -> dict:
    """Amendment 1: one gate per movement, gates[u] = (m0, w): walking in u*Phi, moving apart u*(1 - Phi)."""
    L = {}
    for u, i in MOVES:
        m0, w = gates[u]
        g = ndtr((m - m0) / w)
        L[f"{u}*in"] = U[:, i] * g
        L[f"{u}*apart"] = U[:, i] * (1 - g)
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


def dead_library(m, U, D_own, D_opp, gates) -> dict:
    """Amendment 2: dead zone. A point in reach (m <= 0) does not walk; withdraw still moves it apart."""
    L = {}
    out = m > 0
    for u, i in MOVES:
        m0, w = gates[u]
        L[f"{u}*in"] = U[:, i] * ndtr((m - m0) / w) * out
    m0, w = gates["wd"]
    L["wd*out"] = U[:, 2] * (1 - ndtr((m - m0) / w))
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


def point_args(j):
    """(own side, other side) for the deaths of point j: f uses Blue and Red."""
    p = PTS[j]
    if p == "f":
        return "blue", "red"
    s = p.split("_")[1]
    return s, "red" if s == "blue" else "blue"


# ------------------------------------------------------------------ point tables
def build_one(job):
    d, ids, offset = job
    snaps = storage.load_snapshots(d, ids)
    parts = []
    for ep, g in snaps.groupby("episode_idx"):
        t = points(g)
        t = pd.DataFrame(
            {
                "f": t["front_blue"],
                "c_blue": t["centre_blue"],
                "b_blue": t["back_blue"],
                "c_red": t["centre_red"],
                "b_red": t["back_red"],
            },
            index=t.index,
        )
        t["episode_idx"] = ep + offset
        parts.append(t.reset_index().set_index(["episode_idx", "step"]))
    return pd.concat(parts)


def build(names, n=None) -> pd.DataFrame:
    jobs = []
    for name in names:
        d = RAW_DIR / "exp06_intents" / name
        ids = storage.load_episode_index(d)["episode_idx"].tolist()[:n]
        off = int(name.split("_")[-1]) * 1000 if name.startswith("train_") else 0
        jobs += [(d, c.tolist(), off) for c in np.array_split(np.asarray(ids), 8) if len(c)]
    with Pool(8) as pool:
        return pd.concat(pool.map(build_one, jobs))


def aligned(states: pd.DataFrame, P: pd.DataFrame) -> dict:
    """Per battle: the five points on the typed rows, carried forward over steps where a side is dead."""
    J = P.reindex(states.index)
    return {ep: g.ffill().bfill().to_numpy(float) for ep, g in J.groupby(level=0, sort=False)}


# ------------------------------------------------------------------ fit
def fit(states, arr):
    rows = {j: ([], []) for j in range(len(PTS))}
    raw = {j: [] for j in range(len(PTS))}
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
        for j in range(len(PTS)):
            m = Pm[:, j]
            own, opp = point_args(j)
            L = library(m, U, D[own], D[opp])
            rate = savgol_filter(m, SG, 2, deriv=1, delta=DT)
            rows[j][0].append(np.column_stack(list(L.values()))[ok])
            rows[j][1].append(rate[ok])
            raw[j].append(np.column_stack([m, U, D[own], D[opp], rate])[ok])
    eqs = {}
    names = list(library(np.zeros(1), np.zeros((1, 3)), np.zeros(1), np.zeros(1)))
    for j, (Th, y) in rows.items():
        Th, y = np.concatenate(Th), np.concatenate(y)
        c = stlsq(Th, y, THR)
        r2 = 1 - ((y - Th @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        eqs[PTS[j]] = (names, c, float(r2), len(y))
    sparse, dead = {}, {}
    for j in range(len(PTS)):
        Rw = np.concatenate(raw[j])
        m, U, Do, Dp, y = Rw[:, 0], Rw[:, 1:4], Rw[:, 4], Rw[:, 5], Rw[:, 6]
        gates, fitted = {}, {}
        for u, i in MOVES:
            k = U[:, i] == 1
            f = lambda x, a, b, m0, w: -a * ndtr((x - m0) / w) + b * (1 - ndtr((x - m0) / w))
            p, _ = curve_fit(
                f,
                m[k],
                y[k],
                p0=(5.0, 0.3, 0.5, 0.5),
                bounds=([-20, -20, -5, 0.05], [20, 20, 10, 5]),
                maxfev=20000,
            )
            gates[u], fitted[u] = (float(p[2]), float(p[3])), tuple(float(x) for x in p)
        L = sparse_library(m, U, Do, Dp, gates)
        names = list(L)
        Th = np.column_stack(list(L.values()))
        c = stlsq(Th, y, THR)
        r2 = 1 - ((y - Th @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        sparse[PTS[j]] = (names, c, float(r2), len(y), gates, fitted)
        Ld = dead_library(m, U, Do, Dp, gates)
        Thd = np.column_stack(list(Ld.values()))
        cd = stlsq(Thd, y, THR)
        r2d = 1 - ((y - Thd @ cd) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        dead[PTS[j]] = (list(Ld), cd, float(r2d), len(y), gates, fitted)
    return eqs, sparse, dead


# ------------------------------------------------------------------ model
class ThreePoint(ReachStatePipeline):
    """Frozen pipeline; the share in reach from the five margin points (fitted dynamics or measured)."""

    @classmethod
    def make(cls, model, mode, eqs=None, sparse=False):
        m = cls.from_frozen(model, None)
        m.mode, m.peqs, m.sparse = mode, eqs, sparse
        return m

    def _reach(self, n, X, S, F, u, sh, offset, B):
        L = self.L
        if self.mode == "frozen":
            R = Pipeline._reach(self, n, X, S, F, u, sh, offset, B)
        else:
            if self.mode == "oracle":
                P = B["pts_traj"][:, min(n, B["pts_traj"].shape[1] - 1)]
            else:
                if n == 0:
                    self._P = B["pts0"].copy()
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
                    new = self._P.copy()
                    for j, p in enumerate(PTS):
                        names, c = self.peqs[p][:2]
                        own, opp = point_args(j)
                        if self.sparse == "dead":
                            Lb = dead_library(self._P[:, j], up, D[own], D[opp], self.peqs[p][4])
                        elif self.sparse:
                            Lb = sparse_library(self._P[:, j], up, D[own], D[opp], self.peqs[p][4])
                        else:
                            Lb = library(self._P[:, j], up, D[own], D[opp])
                        new[:, j] = self._P[:, j] + DT * sum(
                            ci * Lb[k] for k, ci in zip(names, c, strict=True) if ci
                        )
                    new[:, 1] = np.maximum(new[:, 1], new[:, 0])
                    new[:, 2] = np.maximum(new[:, 2], new[:, 1])
                    new[:, 3] = np.maximum(new[:, 3], new[:, 0])
                    new[:, 4] = np.maximum(new[:, 4], new[:, 3])
                    self.blown |= ~np.isfinite(new).all(1)
                    self._P = np.nan_to_num(new, nan=20.0)
                P = self._P
            R = {}
            for s, (jc, jb) in (("blue", (1, 2)), ("red", (3, 4))):
                A = X[:, L.idx("alive", s, "marine")]
                R[(s, "marine")] = A * interp_share(P[:, 0], P[:, jc], P[:, jb], 10 * A)
        self._prev = (X.copy(), u.copy())
        self._log.append(np.column_stack([R[(s, "marine")] for s in SIDES]))
        return R


def main(n=None):
    OUT.mkdir(parents=True, exist_ok=True)
    m = pickle.load(open(FROZEN, "rb"))["marines"]
    t0 = time.time()
    tr = add_controls(pd.read_parquet(DATA_DIR / "processed" / "exp06_intents_typed" / "train.parquet"))
    va = add_controls(pd.read_parquet(DATA_DIR / "processed" / "exp06_intents_typed" / "val.parquet"))
    shards = [f"train_{i}" for i in range(6)]
    Ptr, Pva = build(shards, n), build(["val"], None if n is None else max(n, 100))
    if n is not None:
        tr = tr.loc[tr.index.get_level_values(0).isin(Ptr.index.get_level_values(0).unique())]
        va = va.loc[va.index.get_level_values(0).isin(Pva.index.get_level_values(0).unique())]
    print(f"points built in {time.time() - t0:.0f} s ({len(Ptr)} train, {len(Pva)} val rows)", flush=True)
    t0 = time.time()
    eqs, sparse, dead = fit(tr, aligned(tr, Ptr))
    lines = ["dense gate library (plan 26):"]
    for p, (names, c, r2, nr) in eqs.items():
        lines.append(
            f"{p}' = "
            + " ".join(f"{v:+.3f}·{k}" for k, v in zip(names, c, strict=True) if v)
            + f"   [R² {r2:.3f}, {nr} rows]"
        )
    lines.append("\nsparse walking law (amendment 1); gates (m0, w) and the curve fit's (a, b) per movement:")
    for p, (names, c, r2, _nr, gates, fitted) in sparse.items():
        lines.append(
            f"{p}' = "
            + " ".join(f"{v:+.3f}·{k}" for k, v in zip(names, c, strict=True) if v)
            + f"   [R² {r2:.3f}, {int(np.count_nonzero(c))} terms]"
        )
        lines.append(
            "      "
            + "; ".join(
                f"{u}: stop m0 {g[0]:.2f}, w {g[1]:.2f}, a {fitted[u][0]:.2f}, b {fitted[u][1]:.2f}"
                for u, g in gates.items()
            )
        )
    lines.append("\ndead zone (amendment 2):")
    for p, (names, c, r2, _nr, _g, _f) in dead.items():
        lines.append(
            f"{p}' = "
            + " ".join(f"{v:+.3f}·{k}" for k, v in zip(names, c, strict=True) if v)
            + f"   [R² {r2:.3f}, {int(np.count_nonzero(c))} terms]"
        )
    print("\n".join(lines), f"\nfitted in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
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
        "three-point dense": ThreePoint.make(m, "fit", eqs),
        "three-point sparse": ThreePoint.make(m, "fit", sparse, sparse=True),
        "three-point dead zone": ThreePoint.make(m, "fit", dead, sparse="dead"),
        "three-point oracle": ThreePoint.make(m, "oracle"),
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
            row = {
                "model": name,
                "h": h,
                "starts": int(ok.sum()),
                "reach error (units)": re.mean(),
                "health error": he.mean(),
                "margin R²": 1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum(),
                "not finite": float(blown.mean()),
            }
            if name != "frozen":
                for lab, a_, b_ in (("reach", re, rf), ("health", he, hf), ("margin", me, mf)):
                    lo, hi = boot(a_ - b_, ep[ok], rng)
                    row[f"{lab} − frozen 95%"] = f"[{lo:+.4f}, {hi:+.4f}]"
            res.append(row)
    print(f"rolled out in {time.time() - t0:.0f} s")
    t = pd.DataFrame(res)
    with pd.option_context("display.width", 250):
        print(t.round(4).to_string(index=False))
    if n is None:
        (OUT / "equations.txt").write_text("\n".join(lines) + "\n")
        json.dump(res, open(OUT / "val.json", "w"), indent=1, default=float)
        pickle.dump({"dense": eqs, "sparse": sparse, "dead": dead}, open(OUT / "eqs.pkl", "wb"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
