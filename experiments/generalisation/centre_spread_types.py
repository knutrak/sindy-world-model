# ruff: noqa: E501, B023, E731
"""Centre and spread of the margins per side and unit type, for every army (plan 30, exploratory, 26 Nov).

uv run --no-sync python experiments/generalisation/centre_spread_types.py [army ...]
Armies: marines marauders stalkers mixed triple (default: all). Train fit, val rollouts against the army's own model.
"""

import json
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from centre_spread import contact, lib_c, lib_s  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from share_physical import boot  # noqa: E402
from three_distances import interp_share  # noqa: E402
from three_points import MOVES  # noqa: E402

from sindy_wm.io import storage  # noqa: E402
from sindy_wm.models.intent_model import DT, add_controls, stlsq  # noqa: E402
from sindy_wm.models.pipeline import SIDES  # noqa: E402
from sindy_wm.models.reach_state import ReachStatePipeline  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402
from sindy_wm.states.typed import pair_reach, unit_stats  # noqa: E402

PROC = DATA_DIR / "processed"
OUT = PROC / "generalisation" / "centre_spread_types" / os.environ.get("WALK", "fitted")
GEN = PROC / "final_exploration" / "generalisation_frozen.pkl"
ARMIES = {
    "marines": ("exp06_intents", ("MARINE",), ("gen", "marines")),
    "marauders": ("exp09_marauders", ("MARAUDER",), ("gen", "marauders")),
    "stalkers": ("exp07_stalkers", ("STALKER",), ("file", "exp07_stalkers_typed/stalker_model.pkl")),
    "mixed": ("exp08_mixed", ("MARINE", "MARAUDER"), ("gen", "mixed")),
    "triple": (
        "exp12_triple",
        ("MARINE", "MARAUDER", "STALKER"),
        ("file", "exp12_triple_typed/triple_model.pkl"),
    ),
}
THR, SG, HORIZONS = 0.05, 9, (1.0, 2.0, 4.0, 8.0)
WALK = os.environ.get("WALK", "fitted")  # amendment 1: "fixed" or "scaled" use the game's walking speeds


def speeds(L, A, k):
    """Closing speeds (n, 3) for advance, hold, withdraw of key k = (side, type), from alive arrays A[(side, type)]."""
    v = {t: unit_stats(t.upper())["speed"] for t in L.types}
    vbar = {}
    for s in SIDES:
        tot = sum(A[(s, t)] for t in L.types)
        vbar[s] = np.divide(
            sum(A[(s, t)] * v[t] for t in L.types),
            tot,
            out=np.full_like(tot, v[L.types[0]]),
            where=tot > 1e-9,
        )
    side, t = k
    if side == "blue":
        return np.column_stack([v[t] + vbar["red"], vbar["red"], vbar["red"]])
    return np.column_stack(
        [v[t] + vbar["blue"], np.full_like(vbar["blue"], v[t]), np.full_like(vbar["blue"], v[t])]
    )


def lib_c_walk(c, U, ct, D_own, D_opp, V) -> dict:
    """Amendment 1: walking at the game's speed until the centre is in reach (fixed gate at 0, width 0.3)."""
    g = ndtr(c / 0.3)
    L = {f"walk_{u}": U[:, i] * V[:, i] * g for u, i in MOVES}
    L["contact"], L["contact*c"] = ct, ct * c
    L["wd*out"] = U[:, 2] * (1 - g)
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


OTHER = {"blue": "red", "red": "blue"}


# ------------------------------------------------------------------ margins per side and type
def margin_points(snapshots, types) -> pd.DataFrame:
    steps = pd.Index(sorted(snapshots["step"].unique()), name="step")
    alive = snapshots[snapshots["alive"]]
    pos, kind = {}, {}
    for side in SIDES:
        u = snapshots[snapshots["team"] == side]
        ids = np.sort(u["unit_id"].unique())
        kind[side] = u.groupby("unit_id")["unit_type"].first().reindex(ids).to_numpy()
        a = alive[alive["team"] == side]
        pos[side] = np.stack(
            [
                a.pivot(index="step", columns="unit_id", values=c)
                .reindex(index=steps, columns=ids)
                .to_numpy()
                for c in "xy"
            ],
            axis=-1,
        )
    gap = np.linalg.norm(pos["blue"][:, :, None, :] - pos["red"][:, None, :, :], axis=-1)
    out = {}
    for side, g in (("blue", gap), ("red", gap.transpose(0, 2, 1))):
        r = np.array([[min(pair_reach(a, t), 6.0) for t in kind[OTHER[side]]] for a in kind[side]])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmin(g - r[None], axis=2)
            for t in types:
                mt = m[:, kind[side] == t]
                k = f"{side}_{t.lower()}"
                out[f"f_{k}"], out[f"c_{k}"], out[f"b_{k}"] = (
                    np.nanmin(mt, 1),
                    np.nanmedian(mt, 1),
                    np.nanmax(mt, 1),
                )
                out[f"in_{k}"] = (mt <= 0).sum(1)
    return pd.DataFrame(out, index=steps)


def _job(job):
    d, ids, off, types = job
    snaps = storage.load_snapshots(d, ids)
    parts = []
    for ep, g in snaps.groupby("episode_idx"):
        t = margin_points(g, types)
        t["episode_idx"] = ep + off
        parts.append(t.reset_index().set_index(["episode_idx", "step"]))
    return pd.concat(parts)


def build(exp, split, types) -> pd.DataFrame:
    raw = RAW_DIR / exp
    dirs = [raw / split] if (raw / split).exists() else sorted(raw.glob(f"{split}_*"))
    jobs = []
    for d in dirs:
        ids = storage.load_episode_index(d)["episode_idx"].tolist()
        off = int(d.name.split("_")[-1]) * 1000 if d.name != split else 0
        jobs += [(d, c.tolist(), off, types) for c in np.array_split(np.asarray(ids), 8) if len(c)]
    with Pool(8) as pool:
        return pd.concat(pool.map(_job, jobs))


# ------------------------------------------------------------------ fit
def keys(L):
    return [(s, t) for s in SIDES for t in L.types]


def series(Pm, cols, k):
    f, c, b = (Pm[:, cols[f"{q}_{k[0]}_{k[1]}"]] for q in "fcb")
    return f, c, np.maximum(b - f, 0)


def fit(L, states, arr, cols):
    raw = {k: [] for k in keys(L)}
    for ep, g in states.groupby(level=0, sort=False):
        if len(g) < SG + 2 or ep not in arr:
            continue
        Pm = arr[ep]
        A = {k: g[f"alive_{k[0]}_{k[1]}"].to_numpy(float) for k in keys(L)}
        tot = {s: sum(A[(s, t)] for t in L.types) for s in SIDES}
        both = (tot["blue"] > 0) & (tot["red"] > 0)
        okb = np.convolve(~both, np.ones(SG), "same") == 0
        okb[: SG // 2] = okb[-(SG // 2) :] = False
        lnrate = lambda a: -savgol_filter(np.log(np.maximum(a, 1e-3)), SG, 2, deriv=1, delta=DT)
        Dt = {s: lnrate(tot[s]) for s in SIDES}
        U = g[["advance", "hold", "withdraw"]].to_numpy(float)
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
            rc, rs = (
                savgol_filter(np.nan_to_num(c), SG, 2, deriv=1, delta=DT),
                savgol_filter(np.nan_to_num(s), SG, 2, deriv=1, delta=DT),
            )
            raw[k].append(
                np.column_stack([c, s, U, lnrate(A[k]), Dt[OTHER[k[0]]], rc, rs, speeds(L, A, k)])[ok]
            )
    model = {"alpha": {}, "gates": {}, "eqs": {}}
    for k, parts in raw.items():
        R = np.concatenate(parts)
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
        Pall = np.concatenate([arr[e] for e in arr])
        f_, c_, b_ = (Pall[:, cols[f"{q}_{k[0]}_{k[1]}"]] for q in "fcb")
        w = b_ - f_
        okw = np.isfinite(w) & (w > 0.05)
        alpha = float(np.median((c_[okw] - f_[okw]) / w[okw]))
        gates = {}
        for u, i in MOVES:
            mk = U[:, i] == 1
            fn = lambda x, a, bb, m0, ww: -a * ndtr((x - m0) / ww) + bb * (1 - ndtr((x - m0) / ww))
            p, _ = curve_fit(
                fn,
                c[mk],
                rc[mk],
                p0=(5.0, 0.3, 0.5, 0.5),
                bounds=([-20, -20, -5, 0.05], [20, 20, 10, 5]),
                maxfev=20000,
            )
            gates[u] = (float(p[2]), float(p[3]))
        ct = contact(c - alpha * s)
        out = {}
        Lc = lib_c(c, U, ct, Do, Dp, gates) if WALK == "fitted" else lib_c_walk(c, U, ct, Do, Dp, V)
        for q, Lb, y in (("c", Lc, rc), ("s", lib_s(s, U, ct, Do, Dp), rs)):
            names = list(Lb)
            Th = np.column_stack(list(Lb.values()))
            if (
                q == "c" and WALK == "fixed"
            ):  # walking known: coefficient -1 on every walk term, the rest by STLSQ
                wk = np.array([n.startswith("walk_") for n in names])
                co = np.zeros(len(names))
                co[wk] = -1.0
                co[~wk] = stlsq(Th[:, ~wk], y - Th[:, wk] @ co[wk], THR)
            else:
                co = stlsq(Th, y, THR)
            out[q] = (names, co, float(1 - ((y - Th @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        model["alpha"][k], model["gates"][k], model["eqs"][k] = alpha, gates, out
    model["walk"] = WALK
    return model


# ------------------------------------------------------------------ rollout
class TypedCS(ReachStatePipeline):
    @classmethod
    def make(cls, base, mode, cs=None, cols=None):
        m = cls.from_frozen(base, None)
        m.mode, m.cs, m.cols = mode, cs, cols
        return m

    def _state_from(self, P):
        return {k: series(P, self.cols, k)[1:] for k in keys(self.L)}

    def _reach(self, n, X, S, F, u, sh, offset, B):
        L = self.L
        if self.mode == "own":
            R = super(ReachStatePipeline, self)._reach(n, X, S, F, u, sh, offset, B)
        else:
            if self.mode == "oracle":
                Z = self._state_from(B["pts_traj"][:, min(n, B["pts_traj"].shape[1] - 1)])
            elif n == 0:
                self._Z = Z = self._state_from(B["pts0"])
            else:
                Xp, up = self._prev
                al = lambda XX, k: np.maximum(XX[:, L.idx("alive", *k)], 1e-3)
                tot = lambda XX, s: np.maximum(sum(XX[:, L.idx("alive", s, t)] for t in L.types), 1e-3)
                Z = {}
                for k in keys(L):
                    c, s = self._Z[k]
                    Do = -(np.log(al(X, k)) - np.log(al(Xp, k))) / DT
                    Dp = -(np.log(tot(X, OTHER[k[0]])) - np.log(tot(Xp, OTHER[k[0]]))) / DT
                    ct = contact(c - self.cs["alpha"][k] * s)
                    if self.cs.get("walk", "fitted") == "fitted":
                        Lc = lib_c(c, up, ct, Do, Dp, self.cs["gates"][k])
                    else:
                        Aall = {kk: Xp[:, L.idx("alive", *kk)] for kk in keys(L)}
                        Lc = lib_c_walk(c, up, ct, Do, Dp, speeds(L, Aall, k))
                    Ls = lib_s(s, up, ct, Do, Dp)
                    (nc, cc, _), (ns, cs_, _) = self.cs["eqs"][k]["c"], self.cs["eqs"][k]["s"]
                    c1 = c + DT * sum(v * Lc[q] for q, v in zip(nc, cc, strict=True) if v)
                    s1 = np.maximum(s + DT * sum(v * Ls[q] for q, v in zip(ns, cs_, strict=True) if v), 0)
                    self.blown |= ~(np.isfinite(c1) & np.isfinite(s1))
                    Z[k] = (np.nan_to_num(c1, nan=20.0), np.nan_to_num(s1))
                self._Z = Z
            R = {}
            if n == 0 and self.mode == "fit":
                self._off = {}
            for k in keys(L):
                c, s = Z[k]
                a = self.cs["alpha"][k]
                A = X[:, L.idx("alive", *k)]
                share = interp_share(c - a * s, c, c + (1 - a) * s, 10 * A)
                if self.mode == "fit":  # the pipelines' start offset, fading in 1 s
                    if n == 0:
                        meas = np.divide(B["reach0"][:, L.pos(*k)], A, out=np.zeros_like(A), where=A > 1e-9)
                        self._off[k] = np.where(A > 1e-9, meas - share, 0.0)
                    share = np.clip(share + self._off[k] * np.exp(-n * DT), 0, 1)
                R[k] = A * share
        self._prev = (X.copy(), u.copy())
        self._log.append(np.column_stack([sum(R[(s, t)] for t in L.types) for s in SIDES]))
        return R


def true_reach(states, L, B, steps):
    arr = {
        ep: np.column_stack(
            [g[[f"reach_{s}_{t}" for t in L.types]].sum(axis=1).to_numpy(float) for s in SIDES]
        )
        for ep, g in states.groupby(level=0, sort=False)
    }
    out = np.full((len(B["ep"]), steps + 1, 2), np.nan)
    for i, (ep, k0) in enumerate(zip(B["ep"], B["k0"], strict=True)):
        v = arr[ep][k0 : k0 + steps + 1]
        out[i, : len(v)] = v
    return out


def run(army):
    exp, types, src = ARMIES[army]
    base = pickle.load(open(GEN, "rb"))[src[1]] if src[0] == "gen" else pickle.load(open(PROC / src[1], "rb"))
    L = base.L
    t0 = time.time()
    tr = add_controls(pd.read_parquet(PROC / f"{exp}_typed" / "train.parquet"))
    va = add_controls(pd.read_parquet(PROC / f"{exp}_typed" / "val.parquet"))
    Ptr, Pva = build(exp, "train", types), build(exp, "val", types)
    cols = {c: j for j, c in enumerate(Ptr.columns)}
    check = max(
        float(
            np.abs(
                Ptr[f"in_{s}_{t}"].reindex(tr.index).dropna() / 10
                - tr[f"reach_{s}_{t}"]
                .reindex(Ptr.index)
                .dropna()
                .reindex(Ptr[f"in_{s}_{t}"].reindex(tr.index).dropna().index)
            ).max()
        )
        for s in SIDES
        for t in L.types
    )
    al = lambda st, P: {
        ep: g.ffill().bfill().to_numpy(float) for ep, g in P.reindex(st.index).groupby(level=0, sort=False)
    }
    atr, ava = al(tr, Ptr), al(va, Pva)
    cs = fit(L, tr, atr, cols)
    lines = [
        f"## {army} ({types}), walking: {WALK}; margin count check {check:.3f}; points + fit {time.time() - t0:.0f} s"
    ]
    for k in keys(L):
        lines.append(
            f"{k[0]} {k[1]}: α {cs['alpha'][k]:.3f}; gates "
            + ", ".join(f"{u} m0 {g[0]:.2f} w {g[1]:.2f}" for u, g in cs["gates"][k].items())
        )
        for q in ("c", "s"):
            names, co, r2 = cs["eqs"][k][q]
            lines.append(
                f"   {q}' = "
                + " ".join(f"{v:+.3f}·{nm}" for nm, v in zip(names, co, strict=True) if v)
                + f"   [R² {r2:.2f}, {int(np.count_nonzero(co))} terms]"
            )
            if q == "s":
                d = dict(zip(names, co, strict=True))
                rate = d["contact*s"] + d["s"]
                if rate < 0:
                    lines.append(
                        f"      spread in contact → {-(d['contact'] + d['1']) / rate:.2f}, time constant {-1 / rate:.2f} s"
                    )
    print("\n".join(lines), flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = L.batch(va, horizon=round(max(HORIZONS) / DT))
    H = B["U"].shape[1] + 1
    B["pts0"] = np.array([ava[e][k] for e, k in zip(B["ep"], B["k0"], strict=True)])
    B["pts_traj"] = np.array(
        [
            np.vstack([ava[e][k : k + H], np.repeat(ava[e][k : k + H][-1:], H - len(ava[e][k : k + H]), 0)])
            for e, k in zip(B["ep"], B["k0"], strict=True)
        ]
    )
    TR, TY, ep = true_reach(va, L, B, H - 1), B["team"]["Y"], B["ep"]
    models = {
        "own model": TypedCS.make(base, "own"),
        "centre + spread": TypedCS.make(base, "fit", cs, cols),
        "oracle": TypedCS.make(base, "oracle", cs, cols),
    }
    out = {}
    for name, mod in models.items():
        with np.errstate(all="ignore"):
            out[name] = (L.team_view(mod.rollout(B)), mod.R_log, mod.blown.copy())
    rng = np.random.default_rng(0)
    rows = []
    fY, fR, _ = out["own model"]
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
                "army": army,
                "model": name,
                "h": h,
                "starts": int(ok.sum()),
                "health error": he.mean(),
                "margin R²": 1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum(),
                "reach error": re.mean(),
                "reach bias B/R": f"{bias[0]:+.2f}/{bias[1]:+.2f}",
                "not finite": float(blown.mean()),
            }
            if name != "own model":
                row["health vs own"] = f"{he.mean() / hf.mean() - 1:+.1%}"
                for lab, a_, b_ in (("health", he, hf), ("margin", me, mf)):
                    lo, hi = boot(a_ - b_, ep[ok], rng)
                    row[f"{lab} − own 95%"] = f"[{lo:+.4f}, {hi:+.4f}]"
            rows.append(row)
    return lines, rows, cs


def main(armies):
    OUT.mkdir(parents=True, exist_ok=True)
    all_lines, all_rows, models = [], [], {}
    for a in armies:
        lines, rows, cs = run(a)
        all_lines += lines + [""]
        all_rows += rows
        models[a] = cs
        with pd.option_context("display.width", 260):
            print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    (OUT / "equations.txt").write_text("\n".join(all_lines) + "\n")
    json.dump(all_rows, open(OUT / "val.json", "w"), indent=1, default=float)
    pickle.dump(models, open(OUT / "models.pkl", "wb"))


if __name__ == "__main__":
    main(sys.argv[1:] or list(ARMIES))
