"""One-fit candidate libraries (`models.universal`): physical, challenger block, generic baseline, rows."""

import numpy as np
import pandas as pd
import pytest

from sindy_wm.models import universal as U


def _inputs(n=50, seed=0):
    r = np.random.default_rng(seed)
    mv = np.eye(3)[r.integers(0, 3, n)]
    mv_o = np.eye(3)[r.integers(0, 3, n)]
    return U.Inputs(
        H=r.uniform(0.2, 1, n),
        A=r.uniform(0.2, 1, n),
        H_opp=r.uniform(0.2, 1, n),
        A_opp=r.uniform(0.2, 1, n),
        c=r.uniform(-1, 5, n),
        s=r.uniform(0, 3, n),
        U_own=mv,
        focus_own=r.integers(0, 2, n).astype(float),
        U_opp=mv_o,
        focus_opp=r.integers(0, 2, n).astype(float),
        v_own=np.full(n, 3.15),
        v_opp=np.full(n, 4.13),
        l_own=np.full(n, 0.75),
        l_opp=np.full(n, 1.25),
        rho=np.full(n, 5.75),
        r_wd=np.full(n, 7.0),
        r_wd_opp=np.full(n, 7.0),
        D_own=r.uniform(0, 0.3, n),
        D_side=r.uniform(0, 0.3, n),
        D_opp=r.uniform(0, 0.3, n),
        fire=r.uniform(0, 0.2, n),
        fire_alive=r.uniform(0, 0.3, n),
        H_rate=-r.uniform(0, 0.2, n),
        K_own=r.integers(0, 2, n).astype(float),
        K_opp=r.integers(0, 2, n).astype(float),
    )


def test_game_stats():
    assert U.dps("marine", "marine") == pytest.approx(6 / 0.61)
    assert U.dps("marine", "marauder") == pytest.approx(5 / 0.61)  # marauder armour 1
    assert U.dps("marauder", "marine") == pytest.approx(10 / 1.07)  # marines are light: no bonus
    assert U.dps("marauder", "marauder") == pytest.approx(19 / 1.07)  # +10 against armoured, armour 1
    # shields take the hit without armour
    assert U.dps("stalker", "stalker") == pytest.approx((80 * 18 + 80 * 17) / 160 / 1.34)
    assert U.full_health("stalker") == 160
    assert U.spacing("marauder") == pytest.approx(1.125)
    assert U.reach("marine", "marine") == pytest.approx(5.75)
    assert U.reach("stalker", "stalker") == 6.0  # capped


def test_physical_terms_match_their_formulas():
    X = _inputs()
    C = U.library("centre", X)
    g = U.walking(X)
    assert np.allclose(C["walk_own_adv"], X.U_own[:, 0] * 3.15 * g)
    assert np.allclose(C["walk_opp_wd"], X.U_opp[:, 2] * 4.13 * U.share_below(X, X.r_wd_opp - X.rho))
    assert np.allclose(C["walk_own_hold"], X.U_own[:, 1] * 3.15 * g * X.K_own)  # hold walks in contact only
    H = U.library("health", X)
    assert np.allclose(H["damage"], -X.fire)
    A = U.library("alive", X)
    assert np.allclose(A["law"], X.H_rate * X.A / np.maximum(X.H, U.LAW_FLOOR * X.A))
    Xb = _inputs(n=2000)
    for eq in U.EQUATIONS:
        L = U.library(eq, X)
        assert set(U.EXPECTED[eq]) <= set(L) and set(U.SIGNS[eq]) <= set(L)
        assert all(v.shape == (len(X),) and np.isfinite(v).all() for v in L.values())
        T = np.column_stack(list(U.library(eq, Xb).values()))
        assert np.linalg.matrix_rank(T) == T.shape[1], eq  # no term repeats a combination of others


def test_withdraw_stops_at_the_radius():
    X = _inputs()
    X.U_own[:] = [0, 0, 1]
    # all units at one margin (no spread): inside / beyond r_wd - rho = 1.25, in reach or not
    X.s[:] = 0
    X.c[:] = np.r_[np.full(20, -0.5), np.full(15, 0.6), np.full(15, 2.5)]
    w = U.library("centre", X)["walk_own_wd"]
    assert np.allclose(w[:35], 3.15) and np.allclose(w[35:], 0)
    # with a spread, the share of units still inside the radius walks: half of them at the centre
    X.s[:], X.c[:] = 2.0, 1.25
    assert np.allclose(U.library("centre", X)["walk_own_wd"], 3.15 * 0.5)


def test_challenger_adds_the_generic_block_to_every_equation():
    X = _inputs()
    G = U.challenger(X)
    assert len(G) == 6 + 21 + 2
    assert np.allclose(G["gen:H*A"], X.H * X.A) and np.allclose(G["gen:H^2"], X.H**2)
    for eq in U.EQUATIONS:
        L = U.library(eq, X, "challenger")
        assert set(U.library(eq, X)) < set(L) and "gen:H" in L


def test_generic_baseline_has_no_redundant_terms():
    X = _inputs(n=2000)
    G = U.library("health", X, "generic")
    # 6 states + 6 intent indicators (adv, wd, focus per side; hold the reference): a constant, 12 linear,
    # 21 state products, 6 x 6 state x intent, intent pairs without squares and without adv*wd of one side
    # (15 - 2)
    assert len(G) == 1 + 12 + 21 + 36 + 13
    assert "adv_own^2" not in G and "adv_own*wd_own" not in G and "adv_own*adv_opp" in G
    assert not any("hold" in n for n in G)
    T = np.column_stack(list(G.values()))
    assert np.linalg.matrix_rank(T) == T.shape[1]  # no column is a copy or combination of others
    assert not any(n.startswith("walk") or n == "damage" for n in G)


def _battle(n=40):
    """Two sides of marines approaching each other; Red loses a unit at step 25."""
    idx = pd.MultiIndex.from_product([[0], range(n)], names=["episode_idx", "step"])
    t = np.arange(n)
    st = pd.DataFrame(index=idx)
    for s in ("blue", "red"):
        st[f"health_{s}_marine"] = 1.0 - 0.01 * t
        st[f"alive_{s}_marine"] = 1.0 if s == "blue" else np.where(t < 25, 1.0, 0.9)
        st[f"fire_{s}_marine_marine"] = 0.5
    for p in ("", "red_"):
        st[f"{p}advance"], st[f"{p}hold"], st[f"{p}withdraw"], st[f"{p}focus"] = 1.0, 0.0, 0.0, 0.0
    pts = pd.DataFrame(index=idx)
    for s in ("blue", "red"):
        pts[f"c_{s}_marine"] = 5.0 - 0.1 * t
        pts[f"f_{s}_marine"] = 4.0 - 0.1 * t
        pts[f"b_{s}_marine"] = 6.0 - 0.1 * t
    return st, pts


def test_rows_from_typed_states():
    st, pts = _battle()
    X, Y = U.rows(st, pts, ("MARINE",), {"blue": 7.0, "red": 7.0})
    assert set(Y.side) == {"blue", "red"} and len(X) == len(Y)
    assert np.allclose(Y.dc, -0.1 / U.DT * np.ones(len(Y)), atol=1e-6)  # centre falls 0.1 per step
    assert np.allclose(X.s, 2.0) and np.allclose(X.v_own, 3.15)
    # incoming fire: 5 marines (0.5 x 10) at 6 / 0.61 dps on a full health of 45, in ten-unit table scale
    assert np.allclose(X.fire, 6 / 0.61 * 0.5 / 45)
    # Red's losses show in Red's own rate and in Blue's enemy rate around step 25
    red = Y.side.to_numpy() == "red"
    assert X.D_own[red].max() > 0.1 and X.D_opp[~red].max() > 0.1
    for eq in U.EQUATIONS:
        for b in U.BLOCKS:
            assert all(np.isfinite(v).all() for v in U.library(eq, X, b).values())


def test_no_library_has_a_repeated_term():
    X = _inputs(n=3000, seed=1)
    for eq in U.EQUATIONS:
        for b in U.BLOCKS:
            T = np.column_stack(list(U.library(eq, X, b).values()))
            assert np.linalg.matrix_rank(T) == T.shape[1], (eq, b)
