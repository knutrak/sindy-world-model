"""The alive="stlsq" option of the pipeline (docs/generalisation/25): the alive equation selected by STLSQ."""

import pickle

import numpy as np
import pandas as pd
import pytest

from sindy_wm.models.intent_model import add_controls
from sindy_wm.models.pipeline import ALIVE_SIGNS, LIT_TERMS, Pipeline, alive_library, prepare, signed_stlsq
from sindy_wm.paths import DATA_DIR

TRAIN = DATA_DIR / "processed" / "exp06_intents_typed" / "train.parquet"
VAL = DATA_DIR / "processed" / "exp06_intents_typed" / "val.parquet"
FROZEN = DATA_DIR / "processed" / "final_exploration" / "generalisation_frozen.pkl"
KW = {"withdraw": "rule", "alloc": "rule", "thr_health": 0.15, "thr_distance": 0.05, "max_reach": 6.0}


def test_signed_stlsq_drops_a_wrong_sign_and_refits():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (5000, 2))
    y = 0.5 * x[:, 0] + 0.3 * x[:, 1] + rng.normal(0, 0.01, 5000)
    c, dropped = signed_stlsq(x, y, ["a", "b"], 0.05, {"a": 1, "b": -1})
    assert dropped == ["b"] and c[1] == 0 and c[0] > 0


def test_alive_library_law_is_the_frozen_form():
    A, H, rate = np.array([0.5, 0.8]), np.array([0.4, 0.0]), np.array([-0.2, -0.1])
    F = alive_library(rate, A, H, np.zeros(2), np.ones(2), np.ones(2), "red")
    assert np.allclose(F["law"], [-0.25, 0.0])  # A H'/H, zero where health is zero
    assert set(F) == {"law", "law*focus", "A_opp", "R_opp", "A_own", "1"}
    assert "law*focus" not in alive_library(rate, A, H, np.zeros(2), A, A, "blue")


def test_literature_terms():
    """Lanchester's linear law and Helmbold's W = 1/2 (docs/generalisation/40); the old library unchanged."""
    A, H, rate = np.array([0.5, 0.8]), np.array([0.4, 0.6]), np.array([-0.2, -0.1])
    Ao, Ro = np.array([0.6, 0.2]), np.array([0.3, 0.0])
    old = alive_library(rate, A, H, np.zeros(2), Ao, Ro, "blue")
    F = alive_library(rate, A, H, np.zeros(2), Ao, Ro, "blue", literature=True)
    assert set(F) == set(old) | set(LIT_TERMS)
    for k in old:
        np.testing.assert_array_equal(F[k], old[k])
    np.testing.assert_allclose(F["A_own*A_opp"], A * Ao)
    np.testing.assert_allclose(F["sqrt(A_own*R_opp)"], [np.sqrt(0.15), 0.0])
    assert all(ALIVE_SIGNS[k] == -1 for k in LIT_TERMS)


def test_unknown_alive_option_is_refused():
    with pytest.raises(ValueError):
        Pipeline(("MARINE",), alive="spline")


@pytest.mark.skipif(not TRAIN.exists(), reason="marine typed states not built")
def test_stlsq_selects_the_law_on_marines_and_predicts_like_it():
    d = pd.read_parquet(TRAIN)
    # the selection is settled from 1,500 battles (at 600, enemy in reach is borderline for Blue)
    d = d.loc[d.index.get_level_values(0).unique()[:1500]]
    rows = prepare(d, Pipeline(("MARINE",)).L)
    law = Pipeline(("MARINE",), movement_wd="rule", withdraw_radius=7.0, **KW).fit(rows)
    sel = Pipeline(("MARINE",), movement_wd="rule", withdraw_radius=7.0, alive="stlsq", **KW).fit(rows)
    assert law.alive_eq == {}
    for key, (names, ca, _) in sel.alive_eq.items():
        kept = {k for k, v in zip(names, ca, strict=True) if v}
        assert "law" in kept and kept <= {"law", "law*focus"}
        assert ca[names.index("law")] == pytest.approx(sel.p[key][0], rel=0.05)
    v = pd.read_parquet(VAL)
    v = add_controls(v.loc[v.index.get_level_values(0).unique()[:100]])
    with np.errstate(all="ignore"):
        B = law.L.batch(v, horizon=32)
        a, b = law.rollout(B), sel.rollout(B)
    n = law.L.idx("health", "blue", "marine")
    assert np.nanmax(np.abs(a[:, :, n] - b[:, :, n])) < 0.02


@pytest.mark.skipif(not (FROZEN.exists() and VAL.exists()), reason="frozen models not built")
def test_frozen_models_without_the_option_roll_out_as_before():
    m = pickle.load(open(FROZEN, "rb"))["marines"]
    assert not getattr(m, "alive_eq", None)  # pickled before the option existed: the law is used
    assert m.complexity()["terms"] == 10
