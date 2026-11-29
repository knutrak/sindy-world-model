"""Candidate libraries for one fit across all army types, unit types and both sides (final dataset, exp17).

One row per step, side s and unit type t. Every coefficient is shared by all unit types, armies and both
sides; what differs between unit types enters through the game's stats, written into the terms (speed, damage
per second, full health, reach, unit size). Each side's equations take its own intents and the enemy's.

Three libraries per equation (`library(eq, X, block)`):

    "physical"     the hand-made terms, each with an expected coefficient (`EXPECTED`) to compare against;
    "challenger"   the physical terms plus a generic block: the states H, A, H_opp, A_opp, c, s, all their
                   products of degree <= 2, exp(-c) and exp(-s) (names "gen:..."), so STLSQ can choose
                   generic terms over the physical ones;
    "generic"      a degree-2 polynomial in the same states and both sides' intents, no physical terms (the
                   baseline: what SINDy finds without the hand-made structure).

The four equations, in table units (health: ten full units of the type = 1; alive: units / 10; c, s: map
units):

    health   H_st'   incoming fire as damage per second / full health (measured target allocation)
    alive    A_st'   units die in step with health (the law A H'/H), under the enemy's focus fire
    centre   c_st'   walking at the game's speeds until the centre is in reach (gate Phi(c/GATE)), holding
                     units only once their side is in contact; withdrawing per unit, the share of units
                     whose nearest enemy is inside the withdraw radius; jumps when units die (unit size)
    spread   s_st'   the front stops in contact while the back walks; relaxation; deaths at the front

Fixed parts, not fitted: the contact gate Phi(-(c - ALPHA s)/GATE), the walking gate Phi(c/GATE), ALPHA = 0.5.
`rows` builds the inputs and the smoothed rates from typed states (`scripts/build_typed_states.py`) and margin
points (`states.margins.margin_points`). Assumption: stalkers' shield regeneration is not modelled
(docs/checks/shield_regen.md).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.special import ndtr

from sindy_wm.envs import units as unit_types
from sindy_wm.models.centre_spread import interp_share
from sindy_wm.models.intent_model import DT
from sindy_wm.states.typed import pair_reach, unit_stats

TYPES = ("marine", "marauder", "stalker")
SIDES = ("blue", "red")
OPP = {"blue": "red", "red": "blue"}
MOVES = ("adv", "hold", "wd")
EQUATIONS = ("health", "alive", "centre", "spread")
BLOCKS = ("physical", "challenger", "generic")
ALPHA, GATE, MAX_REACH, SG = 0.5, 0.3, 6.0, 9
WALKS = ("unit", "median")
WALK = "median"  # the walking gate until the per-unit gate is tested (docs/final/01_development_log.md)
LAW_FLOOR = 0.1  # alive law: health per alive unit taken as at least a tenth of a full unit


# ------------------------------------------------------------------ game stats
def speed(t: str) -> float:
    return unit_stats(t.upper())["speed"]


def full_health(t: str) -> float:
    s = unit_stats(t.upper())
    return s["hp"] + s["shield"]


def spacing(t: str) -> float:
    """Unit diameter (map units): how far the nearest enemy moves back when the front unit dies."""
    return 2 * unit_stats(t.upper())["radius"]


def dps(attacker: str, target: str) -> float:
    """Damage per second of one attacker on one target, as SMAClite deals it (`Unit.deal_damage`,
    `take_damage`): damage plus the attacker's bonus against the target's attributes (marauders +10 and
    stalkers +5 against armoured), times the attacks per hit; shields take it in full, hp take it minus the
    armour. Averaged over a full unit's shield and hp, per cooldown."""
    a, t = unit_types.stats(attacker.upper()), unit_types.stats(target.upper())
    hit = a.damage + sum(v for k, v in (a.bonuses or {}).items() if k in t.attributes)
    hp, sh = float(t.hp), float(getattr(t, "shield", 0) or 0)
    per_hit = (sh * hit + hp * max(hit - t.armor, 0.5)) / (hp + sh)
    return getattr(a, "attacks", 1) * per_hit / a.cooldown


def reach(attacker: str, target: str) -> float:
    return min(pair_reach(attacker.upper(), target.upper()), MAX_REACH)


# ------------------------------------------------------------------ inputs
@dataclass
class Inputs:
    """One row per (step, side, type); all arrays of the same length n (U_* are (n, 3): adv, hold, wd)."""

    H: np.ndarray  # own type's health
    A: np.ndarray  # own type's units alive / 10
    H_opp: np.ndarray  # enemy side's health, summed over types
    A_opp: np.ndarray  # enemy side's units alive / 10
    c: np.ndarray  # centre (median) of the own type's nearest-enemy margins
    s: np.ndarray  # spread (back - front) of those margins
    U_own: np.ndarray
    focus_own: np.ndarray
    U_opp: np.ndarray
    focus_opp: np.ndarray
    v_own: np.ndarray  # own type's speed
    v_opp: np.ndarray  # enemy side's mean speed (weighted by units alive)
    l_own: np.ndarray  # own unit size
    l_opp: np.ndarray  # enemy side's mean unit size
    rho: np.ndarray  # own type's reach on the enemy side (mean over its types, weighted by units alive)
    r_wd: np.ndarray  # withdraw radius of the own side's script
    r_wd_opp: np.ndarray  # the enemy side's
    D_own: np.ndarray  # -d ln A / dt of the own type
    D_side: np.ndarray  # the same for the own side
    D_opp: np.ndarray  # the same for the enemy side
    fire: np.ndarray  # incoming damage per second / full health, from the measured target allocation
    fire_alive: np.ndarray  # the same if every alive enemy fired, split by the type's share of its side
    H_rate: np.ndarray  # health rate used by the alive law (measured when fitting, the model's in rollouts)
    K_own: np.ndarray  # team contact: any unit of the own side has an enemy in reach (0 / 1, or a chance)
    K_opp: np.ndarray  # the same for the enemy side

    def __len__(self) -> int:
        return len(self.H)

    def take(self, mask) -> Inputs:
        return Inputs(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})


def contact(X: Inputs) -> np.ndarray:
    return ndtr(-(X.c - ALPHA * X.s) / GATE)


def walking(X: Inputs) -> np.ndarray:
    return ndtr(X.c / GATE)


def share_below(X: Inputs, m) -> np.ndarray:
    """Share of the type's units with margin <= m, from the front, centre and back points (front c - ALPHA s,
    back c + (1 - ALPHA) s), interpolated as for the share in reach (`centre_spread.interp_share`)."""
    f, b = X.c - ALPHA * X.s, X.c + (1 - ALPHA) * X.s
    return interp_share(f - m, X.c - m, b - m, 10 * X.A)


# ------------------------------------------------------------------ physical libraries
# expected coefficient of each physical term if the physics in the term is right (None: no prediction, only
# a sign or nothing); terms not listed here have no expectation
EXPECTED = {
    "health": {"damage": 1.0, "damage*wd_opp": -1.0, "damage_alive": 0.0, "1": 0.0},
    "alive": {"law": None, "law*focus_opp": None, "A_own": 0.0, "1": 0.0},
    "centre": {
        "walk_own_adv": -1.0,
        "walk_own_hold": -1.0,
        "walk_own_wd": 1.0,
        "walk_opp_adv": -1.0,
        "walk_opp_hold": -1.0,
        "walk_opp_wd": 1.0,
        "wd_in_own": 0.0,
        "wd_in_opp": 0.0,
        "1": 0.0,
    },
    "spread": {"1": 0.0},
}
# sign rule: physical terms whose sign is fixed by the physics (generic terms are free)
SIGNS = {
    "health": {"damage": 1},
    "alive": {"law": 1},
    "centre": {
        "walk_own_adv": -1,
        "walk_own_hold": -1,
        "walk_own_wd": 1,
        "walk_opp_adv": -1,
        "walk_opp_hold": -1,
        "walk_opp_wd": 1,
        "walk_own_adv*K": 1,
        "walk_opp_adv*K": 1,
        "D_own*l": 1,
        "D_opp*l": 1,
    },
    "spread": {"contact*v": 1, "s": -1},
}


def physical(eq: str, X: Inputs, walk: str = WALK) -> dict:
    one = np.ones(len(X))
    adv, hold, wd = X.U_own.T
    adv_o, hold_o, wd_o = X.U_opp.T
    if eq == "health":
        dmg = -X.fire
        return {
            "damage": dmg,
            "damage*focus_opp": dmg * X.focus_opp,
            "damage*hold_opp": dmg * hold_o,
            "damage*wd_opp": dmg * wd_o,
            "damage_alive": -X.fire_alive,
            "1": one,
        }
    if eq == "alive":
        # health per unit floored at LAW_FLOOR of a full unit: a type down to almost no health would make
        # H'/H explode (a handful of rows to -2000 swamped the fit, docs/final/02_one_fit_rates.md)
        Hf = np.maximum(X.H, LAW_FLOOR * X.A)
        law = np.divide(X.H_rate * X.A, Hf, out=np.zeros(len(X)), where=Hf > 1e-9)
        return {"law": law, "law*focus_opp": law * X.focus_opp, "A_own": -X.A, "1": one}
    ct = contact(X)
    if eq == "centre":
        # walking gate: "unit" = the share of the type's units not yet in reach (each unit walks until its own
        # nearest enemy is in reach, as the scripts do); "median" = Phi(c / GATE) on the centre (frozen v2)
        if walk == "unit":
            g = 1 - share_below(X, 0.0)
        elif walk == "median":
            g = walking(X)
        else:
            raise ValueError(f"walk must be one of {WALKS}")
        # withdraw is decided per unit (`IntentPolicy._intent_action`): a unit walks away while its nearest
        # enemy is inside the withdraw radius, distance < r_wd, i.e. margin < r_wd - rho, in reach or not. The
        # enemy's withdrawing units are read off the own margins (nearest-enemy distances of the two sides
        # are close), with the enemy's radius.
        W = share_below(X, X.r_wd - X.rho)
        W_o = share_below(X, X.r_wd_opp - X.rho)
        return {
            "walk_own_adv": adv * X.v_own * g,
            # jam: walking slows once the own side is in contact (the units behind are blocked by the front)
            "walk_own_adv*K": adv * X.v_own * g * X.K_own,
            # hold walks like advance once any unit of the side has a target in range, else stands
            "walk_own_hold": hold * X.v_own * g * X.K_own,
            "walk_own_wd": wd * X.v_own * W,
            "walk_opp_adv": adv_o * X.v_opp * g,
            "walk_opp_adv*K": adv_o * X.v_opp * g * X.K_opp,
            "walk_opp_hold": hold_o * X.v_opp * g * X.K_opp,
            "walk_opp_wd": wd_o * X.v_opp * W_o,
            # extra speed when withdrawing from inside reach (0 if the per-unit rule says it all)
            "wd_in_own": wd * X.v_own * (1 - g),
            "wd_in_opp": wd_o * X.v_opp * (1 - g),
            "contact": ct,
            "contact*c": ct * X.c,
            "D_own*l": X.D_own * X.l_own,
            "D_side*l": X.D_side * X.l_own,
            "D_opp*l": X.D_opp * X.l_opp,
            "1": one,
        }
    if eq == "spread":
        return {
            "contact*v": ct * X.v_own,
            "contact*s": ct * X.s,
            "s": X.s,
            # hold is the reference: adv + hold + wd = 1, so a hold term would repeat contact*v
            "adv*contact*v": adv * ct * X.v_own,
            "wd*contact*v": wd * ct * X.v_own,
            "adv_opp*contact*v": adv_o * ct * X.v_opp,
            "wd_opp*contact*v": wd_o * ct * X.v_opp,
            "D_own*l": X.D_own * X.l_own,
            "D_opp*l": X.D_opp * X.l_opp,
            "1": one,
        }
    raise ValueError(f"eq must be one of {EQUATIONS}")


# ------------------------------------------------------------------ challenger and generic
def _states(X: Inputs) -> dict:
    return {"H": X.H, "A": X.A, "H_opp": X.H_opp, "A_opp": X.A_opp, "c": X.c, "s": X.s}


def _monomials(V: dict, binary=frozenset(), exclusive=()) -> dict:
    """Degree 1 and 2 monomials of the variables V (name -> array). Squares of binary variables (= the
    variable) and products of mutually exclusive indicators (= 0) are left out."""
    out = dict(V)
    for a, b in combinations_with_replacement(V, 2):
        if a == b and a in binary:
            continue
        if any(a in grp and b in grp for grp in exclusive) and a != b:
            continue
        out[f"{a}^2" if a == b else f"{a}*{b}"] = V[a] * V[b]
    return out


def challenger(X: Inputs) -> dict:
    """The generic block offered next to the physical terms (names "gen:..."): the six states, their degree-2
    products, exp(-c) and exp(-s). The same block in every equation."""
    G = _monomials(_states(X))
    G["exp(-c)"] = np.exp(-np.clip(X.c, -20, 20))
    G["exp(-s)"] = np.exp(-np.clip(X.s, -20, 20))
    return {f"gen:{k}": v for k, v in G.items()}


def generic(X: Inputs) -> dict:
    """The baseline: a constant and a degree-2 polynomial in the six states and both sides' intents (own and
    enemy advance, withdraw, focus; hold is the reference, since adv + hold + wd = 1 would repeat the
    constant), without the physical terms."""
    V = _states(X)
    ctrl = {}
    for who, U, f in (("own", X.U_own, X.focus_own), ("opp", X.U_opp, X.focus_opp)):
        ctrl[f"adv_{who}"], ctrl[f"wd_{who}"] = U[:, 0], U[:, 2]
        ctrl[f"focus_{who}"] = f
    exclusive = [{f"adv_{who}", f"wd_{who}"} for who in ("own", "opp")]
    G = _monomials(V | ctrl, binary=frozenset(ctrl), exclusive=exclusive)
    return {"1": np.ones(len(X)), **G}


REPEATS = {"alive": ("gen:A",), "spread": ("gen:s",)}


def library(eq: str, X: Inputs, block: str = "physical", walk: str = WALK) -> dict:
    """Candidate terms (name -> array) of one equation. `block`: "physical", "challenger" (physical + the
    generic block) or "generic" (the polynomial baseline alone)."""
    if eq not in EQUATIONS:
        raise ValueError(f"eq must be one of {EQUATIONS}")
    if block == "physical":
        return physical(eq, X, walk)
    if block == "challenger":  # without generic copies of a physical term (A_own = -A, s)
        gen = {k: v for k, v in challenger(X).items() if k not in REPEATS.get(eq, ())}
        return physical(eq, X, walk) | gen
    if block == "generic":
        return generic(X)
    raise ValueError(f"block must be one of {BLOCKS}")


# ------------------------------------------------------------------ rows from typed states
def _intents(g: pd.DataFrame, side: str) -> tuple[np.ndarray, np.ndarray]:
    p = "" if side == "blue" else "red_"
    U = g[[f"{p}advance", f"{p}hold", f"{p}withdraw"]].to_numpy(float)
    return U, g[f"{p}focus"].to_numpy(float)


def _col(g: pd.DataFrame, name: str) -> np.ndarray:
    return g[name].to_numpy(float) if name in g else np.zeros(len(g))


def rows(states: pd.DataFrame, points: pd.DataFrame, types, r_wd: dict, sg: int = SG):
    """Inputs and smoothed rates for every (step, side, type) where both sides and the own type are alive
    through the smoothing window and the margin points are finite.

    `states`: typed states with both sides' controls (`intent_model.add_controls`); `points`: margin points
    (`f_`, `c_`, `b_<side>_<type>`) on the same index; `types`: the army's unit types (lower case);
    `r_wd`: withdraw radius per side. Returns (Inputs, targets DataFrame with dH, dA, dc, ds and the keys ep,
    side, type)."""
    types = tuple(t.lower() for t in types)
    pts = points.reindex(states.index)

    def d(x):
        return savgol_filter(np.nan_to_num(x), sg, 2, deriv=1, delta=DT)

    def lnrate(a):
        return -savgol_filter(np.log(np.maximum(a, 1e-3)), sg, 2, deriv=1, delta=DT)

    parts, keys = [], []
    for ep, g in states.groupby(level=0, sort=False):
        if len(g) < sg + 2:
            continue
        p = pts.loc[g.index]
        A = {(s, t): _col(g, f"alive_{s}_{t}") for s in SIDES for t in types}
        H = {(s, t): _col(g, f"health_{s}_{t}") for s in SIDES for t in types}
        Atot = {s: sum(A[(s, t)] for t in types) for s in SIDES}
        Htot = {s: sum(H[(s, t)] for t in types) for s in SIDES}
        both = (Atot["blue"] > 0) & (Atot["red"] > 0)
        okb = np.convolve(~both, np.ones(sg), "same") == 0
        okb[: sg // 2] = okb[-(sg // 2) :] = False
        D = {s: lnrate(Atot[s]) for s in SIDES}
        U = {s: _intents(g, s) for s in SIDES}
        n = len(g)
        for s in SIDES:
            o = OPP[s]
            wA = np.maximum(Atot[o], 1e-9)
            share_o = {b: A[(o, b)] / wA for b in types}
            v_opp = sum(share_o[b] * speed(b) for b in types)
            l_opp = sum(share_o[b] * spacing(b) for b in types)
            for t in types:
                c = p[f"c_{s}_{t}"].to_numpy(float) if f"c_{s}_{t}" in p else np.full(n, np.nan)
                f_ = p[f"f_{s}_{t}"].to_numpy(float) if f"f_{s}_{t}" in p else np.full(n, np.nan)
                b_ = p[f"b_{s}_{t}"].to_numpy(float) if f"b_{s}_{t}" in p else np.full(n, np.nan)
                sp = np.maximum(b_ - f_, 0)
                own_alive = np.convolve(A[(s, t)] <= 0, np.ones(sg), "same") == 0
                # finite points through the whole window, so the smoothed rates do not see filled gaps
                fin = np.convolve(~(np.isfinite(c) & np.isfinite(b_ - f_)), np.ones(sg), "same") == 0
                ok = okb & own_alive & fin
                if ok.sum() < 3:
                    continue
                hp = full_health(t)
                fire = sum(dps(a, t) * _col(g, f"fire_{o}_{a}_{t}") for a in types) / hp
                own_share = np.divide(A[(s, t)], Atot[s], out=np.zeros(n), where=Atot[s] > 0)
                fire_alive = sum(dps(a, t) * A[(o, a)] for a in types) * own_share / hp
                rho = sum(share_o[b] * reach(t, b) for b in types)
                dH = d(H[(s, t)])
                K = {q: (sum(_col(g, f"reach_{q}_{b}") for b in types) > 0).astype(float) for q in SIDES}
                X = Inputs(
                    H=H[(s, t)],
                    A=A[(s, t)],
                    H_opp=Htot[o],
                    A_opp=Atot[o],
                    c=c,
                    s=sp,
                    U_own=U[s][0],
                    focus_own=U[s][1],
                    U_opp=U[o][0],
                    focus_opp=U[o][1],
                    v_own=np.full(n, speed(t)),
                    v_opp=v_opp,
                    l_own=np.full(n, spacing(t)),
                    l_opp=l_opp,
                    rho=rho,
                    r_wd=np.full(n, float(r_wd[s])),
                    r_wd_opp=np.full(n, float(r_wd[o])),
                    D_own=lnrate(A[(s, t)]),
                    D_side=D[s],
                    D_opp=D[o],
                    fire=fire,
                    fire_alive=fire_alive,
                    H_rate=dH,
                    K_own=K[s],
                    K_opp=K[o],
                )
                parts.append(X.take(ok))
                keys.append(
                    pd.DataFrame(
                        {
                            "ep": ep,
                            "step": g.index.get_level_values(-1),
                            "side": s,
                            "type": t,
                            "dH": dH,
                            "dA": d(A[(s, t)]),
                            "dc": d(c),
                            "ds": d(sp),
                        }
                    )[ok]
                )
    if not parts:
        raise ValueError("no rows: no step with both sides and the type alive and finite margin points")
    X = Inputs(**{f.name: np.concatenate([getattr(x, f.name) for x in parts]) for f in fields(Inputs)})
    return X, pd.concat(keys, ignore_index=True)


TARGET = {"health": "dH", "alive": "dA", "centre": "dc", "spread": "ds"}
