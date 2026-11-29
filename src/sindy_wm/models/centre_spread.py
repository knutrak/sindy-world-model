# ruff: noqa: E731
"""Pipeline v2: the centre and spread of each side's nearest-enemy margins as states (report chapter 5).

The frozen pipeline (`models.pipeline`) with its share-in-reach closure replaced. For each side s and unit
type t the margins of the alive units (distance to the nearest enemy minus the pair reach,
`states.margins.margin_points`) are summarised by their median c and spread s = back - front. They follow

    c' = sum xi_c * lib_c(c, u, contact, D_own, D_opp [, walking speeds])
    s' = sum xi_s * lib_s(s, u, contact, D_own, D_opp)

with contact = Phi(-(c - alpha s) / 0.3) and D the rates of loss of alive units. The share in reach is read
off the front, centre and back points by `interp_share` (no fitted numbers), and reach R = A * share feeds the
frozen health, alive and distance equations unchanged.

Moved here unchanged from `experiments/generalisation/centre_spread_types.py` (`speeds`, `lib_c_walk`, `fit`,
`TypedCS`), `experiments/generalisation/centre_spread.py` (`contact`, `lib_c`, `lib_s`) and
`experiments/checks/three_distances.py` (`interp_share`). Those scripts are kept byte-identical because their
checksums are part of the frozen v2 files (data/processed/v2_blind/frozen.sha256);
`tests/test_centre_spread.py` checks that both give the same numbers.

The frozen v2 models: `load_frozen()` (data/processed/v2_blind/frozen_v2.pkl, one dict per army), each used on
top of the army's own pipeline model (`base_model`).
"""

from __future__ import annotations

import pickle

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.special import ndtr

from sindy_wm.models.intent_model import DT, stlsq
from sindy_wm.models.pipeline import SIDES
from sindy_wm.models.reach_state import ReachStatePipeline
from sindy_wm.paths import DATA_DIR
from sindy_wm.states.typed import unit_stats

PROC = DATA_DIR / "processed"
FROZEN_V2 = PROC / "v2_blind" / "frozen_v2.pkl"
GENERALISATION = PROC / "final_exploration" / "generalisation_frozen.pkl"
# each army's own pipeline model, on which its v2 model is built
BASE_MODELS = {
    "marines": (GENERALISATION, "marines"),
    "marauders": (GENERALISATION, "marauders"),
    "mixed": (GENERALISATION, "mixed"),
    "stalkers": (PROC / "exp07_stalkers_typed" / "stalker_model.pkl", None),
    "triple": (PROC / "exp12_triple_typed" / "triple_model.pkl", None),
}
MOVES = (("adv", 0), ("hold", 1), ("wd", 2))
OTHER = {"blue": "red", "red": "blue"}
THR, SG = 0.05, 9
WALKS = ("fitted", "fixed", "scaled")  # the frozen models use "scaled" (the game's walking speeds as input)


# ------------------------------------------------------------------ the libraries
def contact(front):
    return ndtr(-front / 0.3)


def lib_c(c, U, ct, D_own, D_opp, gates) -> dict:
    """Centre library with fitted movement gates (the first v2 variant, walk "fitted")."""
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
    """Spread library."""
    L = {"contact": ct, "contact*s": ct * s, "s": s, "1": np.ones_like(s)}
    for u, i in MOVES:
        L[f"{u}*contact"] = U[:, i] * ct
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


def lib_c_walk(c, U, ct, D_own, D_opp, V) -> dict:
    """Centre library with walking at the game's speed V until the centre is in reach (fixed gate at 0, width
    0.3); the frozen models use it."""
    g = ndtr(c / 0.3)
    L = {f"walk_{u}": U[:, i] * V[:, i] * g for u, i in MOVES}
    L["contact"], L["contact*c"] = ct, ct * c
    L["wd*out"] = U[:, 2] * (1 - g)
    L["D_own"], L["D_opp"] = D_own, D_opp
    return L


def speeds(L, A, k):
    """Closing speeds (n, 3) for advance, hold, withdraw of key k = (side, type), from alive arrays A[(side,
    type)]."""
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


def interp_share(f, c, b, n):
    """Fraction of units with margin <= 0 from three points: the front unit at 0, the median at 0.5, the back
    unit at 1 (piecewise linear between them). No fitted numbers."""
    with np.errstate(all="ignore"):
        lo = np.where(c > f, 0.5 * (0 - f) / (c - f), 0.5)
        hi = np.where(b > c, 0.5 + 0.5 * (0 - c) / (b - c), 1.0)
        s = np.where(0 < f, 0.0, np.where(0 >= b, 1.0, np.where(0 <= c, lo, hi)))
    # with n units, the front unit itself is in reach when f <= 0: at least 1/n
    s = np.where(f <= 0, np.maximum(s, 1 / np.maximum(n, 1)), s)
    return np.clip(np.nan_to_num(s), 0, 1)


# ------------------------------------------------------------------ states from the point table
def keys(L):
    return [(s, t) for s in SIDES for t in L.types]


def series(Pm, cols, k):
    """Front, centre and spread of key k from a point array (steps, columns of `margin_points`)."""
    f, c, b = (Pm[:, cols[f"{q}_{k[0]}_{k[1]}"]] for q in "fcb")
    return f, c, np.maximum(b - f, 0)


# ------------------------------------------------------------------ fit (train only)
def fit(L, states, arr, cols, walk: str = "fitted", thr: float = THR, sg: int = SG) -> dict:
    """Fit alpha, the movement gates and the c and s equations for every (side, type).

    `states`: typed states with controls (`add_controls`); `arr[ep]`: the point table of battle ep aligned to
    its steps; `cols`: column name -> index in it. `walk`: "fitted" (lib_c with fitted gates), "fixed"
    (lib_c_walk with coefficient -1 on every walk term) or "scaled" (lib_c_walk, all by STLSQ; the frozen
    models)."""
    if walk not in WALKS:
        raise ValueError(f"walk must be one of {WALKS}")
    raw = {k: [] for k in keys(L)}
    for ep, g in states.groupby(level=0, sort=False):
        if len(g) < sg + 2 or ep not in arr:
            continue
        Pm = arr[ep]
        A = {k: g[f"alive_{k[0]}_{k[1]}"].to_numpy(float) for k in keys(L)}
        tot = {s: sum(A[(s, t)] for t in L.types) for s in SIDES}
        both = (tot["blue"] > 0) & (tot["red"] > 0)
        okb = np.convolve(~both, np.ones(sg), "same") == 0
        okb[: sg // 2] = okb[-(sg // 2) :] = False
        lnrate = lambda a: -savgol_filter(np.log(np.maximum(a, 1e-3)), sg, 2, deriv=1, delta=DT)
        Dt = {s: lnrate(tot[s]) for s in SIDES}
        U = g[["advance", "hold", "withdraw"]].to_numpy(float)
        for k in keys(L):
            f, c, s = series(Pm, cols, k)
            ok = (
                okb
                & np.convolve(A[k] <= 0, np.ones(sg), "same").astype(bool).__invert__()
                & np.isfinite(c)
                & np.isfinite(s)
            )
            if ok.sum() < 3:
                continue
            rc, rs = (
                savgol_filter(np.nan_to_num(c), sg, 2, deriv=1, delta=DT),
                savgol_filter(np.nan_to_num(s), sg, 2, deriv=1, delta=DT),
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
        Lc = lib_c(c, U, ct, Do, Dp, gates) if walk == "fitted" else lib_c_walk(c, U, ct, Do, Dp, V)
        for q, Lb, y in (("c", Lc, rc), ("s", lib_s(s, U, ct, Do, Dp), rs)):
            names = list(Lb)
            Th = np.column_stack(list(Lb.values()))
            # walking known: coefficient -1 on every walk term, the rest by STLSQ
            if q == "c" and walk == "fixed":
                wk = np.array([n.startswith("walk_") for n in names])
                co = np.zeros(len(names))
                co[wk] = -1.0
                co[~wk] = stlsq(Th[:, ~wk], y - Th[:, wk] @ co[wk], thr)
            else:
                co = stlsq(Th, y, thr)
            out[q] = (names, co, float(1 - ((y - Th @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        model["alpha"][k], model["gates"][k], model["eqs"][k] = alpha, gates, out
    model["walk"] = walk
    return model


# ------------------------------------------------------------------ rollout
class CentreSpreadPipeline(ReachStatePipeline):
    """The frozen pipeline with reach from the centre and spread states.

    `mode`: "fit" (v2: c and s rolled out from `B["pts0"]`, with the pipelines' start offset fading in 1 s),
    "oracle" (the measured points `B["pts_traj"]` at every step) or "own" (the base model's closure, same
    logging). `cs`: one army's v2 model (`fit` or `load_frozen()[army]`); `cols`: column -> index of the point
    table."""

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


TypedCS = CentreSpreadPipeline  # the name in the experiment scripts


def start_points(P, n: int) -> tuple[np.ndarray, dict]:
    """`B["pts0"]` for `n` rollouts from the first row of a point table (`margin_points`), and its column map.
    A type with no alive unit on a side has NaN points; they become 20 (far out of reach), as in the
    planner."""
    cols = {c: j for j, c in enumerate(P.columns)}
    return np.repeat(np.nan_to_num(P.iloc[0].to_numpy(float), nan=20.0)[None], n, 0), cols


# ------------------------------------------------------------------ the frozen files
def load_frozen(path=FROZEN_V2) -> dict:
    """The frozen v2 models, {army: {"alpha", "gates", "eqs", "walk"}} (docs/generalisation/32)."""
    with open(path, "rb") as f:
        return pickle.load(f)


def base_model(army: str):
    """The army's own pipeline model, on which its v2 model runs."""
    path, key = BASE_MODELS[army]
    with open(path, "rb") as f:
        m = pickle.load(f)
    return m[key] if key is not None else m
