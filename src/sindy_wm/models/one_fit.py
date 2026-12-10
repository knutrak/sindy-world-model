"""The one fit as a world model: Euler rollout of the fitted rates of `models.universal` (docs/final/).

One set of equations for every army, unit type and side. State per (side, type): health H, alive A (ten full
units = 1), centre c and spread s of the nearest-enemy margins. Inputs per side and step: the movement shares
(advance, hold, withdraw) and focus of its intent. Units in reach: A times the share read off c and s (front
c - s/2, back c + s/2, `centre_spread.interp_share`). Target choice: each attacker splits its fire over the
enemy types by their units in reach (by units alive if none is in reach). A withdrawing side does not fire (in
the game a withdrawing unit walks away instead of shooting; measured, it deals about 1 % of the fire). Team
contact K = min(1, units in reach).

`OneFit.simulate` is used by the val rollouts (experiments/final/one_fit_rollout.py) and by the planner
(`envs.planner.OneFitPlannerPolicy`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from sindy_wm.models import universal as U
from sindy_wm.models.centre_spread import interp_share
from sindy_wm.models.intent_model import DT

MOVE_INDEX = {"advance": 0, "hold": 1, "withdraw": 2}


def intent_inputs(movement: str, target: str) -> tuple[np.ndarray, float]:
    """Movement shares (advance, hold, withdraw) and focus of one intent."""
    u = np.zeros(3)
    u[MOVE_INDEX[movement]] = 1.0
    return u, float(target == "focus")


@dataclass
class OneFit:
    """Fitted rates {equation: {"names", "coef"}} of one library block, for a battle of `types`.

    r_wd: withdraw radius per side (the intents' `withdraw_radius`): a number, or one per start in `simulate`.
    """

    model: dict
    block: str
    types: tuple
    r_wd: dict

    @classmethod
    def load(cls, path, types, r_wd, block="physical"):
        """From experiments/final/one_fit.py's fit_rates.json (keys "equation|block")."""
        one = json.load(open(path))
        return cls({eq: one[f"{eq}|{block}"] for eq in U.EQUATIONS}, block, tuple(types), dict(r_wd))

    def rate(self, eq, X):
        m = self.model[eq]
        L = U.library(eq, X, self.block)
        return sum(c * L[q] for q, c in zip(m["names"], m["coef"], strict=True) if c) + np.zeros(len(X.H))

    def simulate(
        self,
        H0,
        A0,
        c0,
        s0,
        U_in,
        focus,
        steps,
        oracle=None,
        wd_fire=False,
        contact_at="reach",
        spread="model",
    ):
        """Roll forward `steps` steps of DT from N start states.

        H0, A0, c0, s0: {(side, type): (N,)}; c0 NaN (no enemy) is read as far apart (20), s0 NaN as 0.
        U_in: {side: (steps, N, 3)} movement shares; focus: {side: (steps, N)}.
        oracle: optional {"c": {k: (steps, N)}, "s": ...}, the measured centre and spread replacing the
            predicted ones at every step.
        wd_fire: True gives the old rollout, in which a withdrawing side fires as if it held.
        contact_at: "reach" (default): team contact K from the units in reach; "order": K from the units that
            can be ordered to attack, margin < MAX_REACH - rho (the contact of hold, 6 map units centre to
            centre; differs from the reach only for marines). Fire always uses the units in reach.
        spread: "model" (default) steps the spread with its equation; "hold" keeps each start spread;
            "zero" sets the spread to 0 (front = centre = back). Spread ablation, docs/final/26.
        The predicted units alive are kept in `self.last_A` like the centres.
        The predicted centres are kept in `self.last_c` ({j: {k: (N,)}}, j = 0..steps).
        Returns (H: {j: {k: (N,)}} for j = 0..steps, contact predicted (steps, N), blown (N,)).
        """
        types = self.types
        keys = [(s, t) for s in U.SIDES for t in types]
        H = {k: np.asarray(H0[k], float).copy() for k in keys}
        A = {k: np.asarray(A0[k], float).copy() for k in keys}
        N = len(H[keys[0]])
        Hmax, Amax = dict(H), dict(A)
        c = {k: np.nan_to_num(np.asarray(c0[k], float), nan=20.0) for k in keys}
        sp = {k: np.nan_to_num(np.asarray(s0[k], float)) for k in keys}
        if spread == "zero":
            sp = {k: np.zeros_like(sp[k]) for k in keys}
        Aprev = {k: A[k].copy() for k in keys}
        out = {0: {k: H[k].copy() for k in keys}}
        self.last_c = {0: {k: c[k].copy() for k in keys}}
        self.last_A = {0: {k: A[k].copy() for k in keys}}
        Kpred = np.zeros((steps, N), bool)
        blown = np.zeros(N, bool)
        for j in range(steps):
            if oracle is not None:
                c = {k: np.nan_to_num(oracle["c"][k][j], nan=20.0) for k in keys}
                sp = {k: np.nan_to_num(oracle["s"][k][j]) for k in keys}
            Atot = {s: sum(A[(s, t)] for t in types) for s in U.SIDES}
            Htot = {s: sum(H[(s, t)] for t in types) for s in U.SIDES}
            R = {
                k: A[k] * interp_share(c[k] - U.ALPHA * sp[k], c[k], c[k] + (1 - U.ALPHA) * sp[k], 10 * A[k])
                for k in keys
            }
            Rtot = {s: sum(R[(s, t)] for t in types) for s in U.SIDES}
            if contact_at == "order":
                Rord = {}
                for k in keys:
                    o = U.OPP[k[0]]
                    wA = np.maximum(Atot[o], 1e-9)
                    m = U.MAX_REACH - sum(A[(o, b)] / wA * U.reach(k[1], b) for b in types)
                    f_, b_ = c[k] - U.ALPHA * sp[k], c[k] + (1 - U.ALPHA) * sp[k]
                    Rord[k] = A[k] * interp_share(f_ - m, c[k] - m, b_ - m, 10 * A[k])
                K = {s: np.minimum(1.0, 10 * sum(Rord[(s, t)] for t in types)) for s in U.SIDES}
            elif contact_at == "reach":
                K = {s: np.minimum(1.0, 10 * Rtot[s]) for s in U.SIDES}
            else:
                raise ValueError(f"contact_at must be 'reach' or 'order', got {contact_at!r}")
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
                    U_own=U_in[s][j],
                    focus_own=focus[s][j],
                    U_opp=U_in[o][j],
                    focus_opp=focus[o][j],
                    v_own=np.full(N, U.speed(t)),
                    v_opp=sum(share_o[b] * U.speed(b) for b in types),
                    l_own=np.full(N, U.spacing(t)),
                    l_opp=sum(share_o[b] * U.spacing(b) for b in types),
                    rho=sum(share_o[b] * U.reach(t, b) for b in types),
                    r_wd=np.broadcast_to(np.asarray(self.r_wd[s], float), (N,)).copy(),
                    r_wd_opp=np.broadcast_to(np.asarray(self.r_wd[o], float), (N,)).copy(),
                    D_own=D[k],
                    D_side=Dside[s],
                    D_opp=Dside[o],
                    # a withdrawing side walks away instead of shooting (wd_fire: the old rollout, it fires)
                    fire=sum(U.dps(a, t) * R[(o, a)] for a in types)
                    * sigma[k]
                    / hp
                    * (1.0 if wd_fire else 1 - U_in[o][j][:, 2]),
                    fire_alive=sum(U.dps(a, t) * A[(o, a)] for a in types) * own_share / hp,
                    H_rate=np.zeros(N),
                    K_own=K[s],
                    K_opp=K[o],
                )
                dH = self.rate("health", X)
                X.H_rate = dH
                dA = self.rate("alive", X)
                dc = self.rate("centre", X)
                ds = self.rate("spread", X)
                alive = A[k] > 1e-9
                Hn = np.clip(H[k] + DT * dH, 0, Hmax[k]) * alive
                An = np.where(Hn > 0, np.clip(A[k] + DT * dA, 0, Amax[k]), 0.0)
                cn, sn = c[k] + DT * dc, np.maximum(sp[k] + DT * ds, 0)
                if spread != "model":
                    sn = sp[k]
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
            self.last_c[j + 1] = {k: c[k].copy() for k in keys}
            self.last_A[j + 1] = {k: A[k].copy() for k in keys}
        return out, Kpred, blown

    def hp(self, H, side):
        """Health of a side in hp (H is a share of ten full units)."""
        return sum(H[(side, t)] * 10 * U.full_health(t) for t in self.types)
