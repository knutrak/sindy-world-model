"""Pipeline v2 in the package (`models.centre_spread`, `states.margins.margin_points`) gives exactly the
numbers of the frozen experiment scripts it was moved from, and the empty-type guard works."""

import sys

import numpy as np
import pandas as pd
import pytest

from sindy_wm.io import storage
from sindy_wm.models import centre_spread as CS
from sindy_wm.models.intent_model import DT, add_controls
from sindy_wm.paths import DATA_DIR, PROJECT_ROOT, RAW_DIR
from sindy_wm.states.margins import margin_points

PROC = DATA_DIR / "processed"
ARMIES = {  # army: (experiment, types); val battles only (not spent)
    "marines": ("exp06_intents", ("MARINE",)),
    "stalkers": ("exp07_stalkers", ("STALKER",)),
    "mixed": ("exp08_mixed", ("MARINE", "MARAUDER")),
    "triple": ("exp12_triple", ("MARINE", "MARAUDER", "STALKER")),
}
EPISODES = range(6)
HORIZON = round(4.0 / DT)


def _have(army):
    exp = ARMIES[army][0]
    files = [CS.FROZEN_V2, CS.BASE_MODELS[army][0], PROC / f"{exp}_typed" / "val.parquet"]
    files.append(RAW_DIR / exp / "val")
    return all(f.exists() for f in files)


def _scripts():
    """The frozen scripts (byte-identical, checksummed in data/processed/v2_blind/frozen.sha256)."""
    for d in ("generalisation", "checks"):
        p = str(PROJECT_ROOT / "experiments" / d)
        if p not in sys.path:
            sys.path.insert(0, p)
    import centre_spread_types as CST

    return CST


def _val(army):
    """Typed val states and per-battle point tables of the first battles."""
    exp, types = ARMIES[army]
    va = add_controls(pd.read_parquet(PROC / f"{exp}_typed" / "val.parquet"))
    va = va[va.index.get_level_values(0).isin(EPISODES)]
    snaps = storage.load_snapshots(RAW_DIR / exp / "val", list(EPISODES))
    return va, {ep: g for ep, g in snaps.groupby("episode_idx")}, types


@pytest.mark.parametrize("army", list(ARMIES))
def test_margin_points_match_the_script_and_the_typed_reach_counts(army):
    if not _have(army):
        pytest.skip("frozen v2 files or val data not here")
    CST = _scripts()
    va, snaps, types = _val(army)
    for ep, g in snaps.items():
        P = margin_points(g, types)
        pd.testing.assert_frame_equal(P, CST.margin_points(g, types))
        st = va.loc[ep]
        for side in ("blue", "red"):
            for t in types:
                k = f"{side}_{t.lower()}"
                np.testing.assert_allclose(
                    P[f"in_{k}"].reindex(st.index) / 10, st[f"reach_{k}"], rtol=0, atol=1e-12
                )


@pytest.mark.parametrize("army", list(ARMIES))
def test_rollout_is_the_frozen_v2_rollout(army):
    """Package and script, frozen v2 equations, same val start points: bitwise-equal rollouts, all modes."""
    if not _have(army):
        pytest.skip("frozen v2 files or val data not here")
    CST = _scripts()
    va, snaps, types = _val(army)
    P = pd.concat({ep: margin_points(g, types) for ep, g in snaps.items()}, names=["episode_idx"])
    cols = {c: j for j, c in enumerate(P.columns)}
    aligned = P.reindex(va.index).groupby(level=0, sort=False)
    arr = {ep: g.ffill().bfill().to_numpy(float) for ep, g in aligned}
    base, cs = CS.base_model(army), CS.load_frozen()[army]
    with np.errstate(invalid="ignore", divide="ignore"):
        B = base.L.batch(va, horizon=HORIZON)
    H = B["U"].shape[1] + 1
    B["pts0"] = np.array([arr[e][k] for e, k in zip(B["ep"], B["k0"], strict=True)])
    B["pts_traj"] = np.array(
        [
            np.vstack([arr[e][k : k + H], np.repeat(arr[e][k : k + H][-1:], H - len(arr[e][k : k + H]), 0)])
            for e, k in zip(B["ep"], B["k0"], strict=True)
        ]
    )
    assert len(B["X0"]) >= 10
    for mode in ("fit", "oracle", "own"):
        new = CS.CentreSpreadPipeline.make(base, mode, cs, cols)
        old = CST.TypedCS.make(base, mode, cs, cols)
        with np.errstate(all="ignore"):
            Yn, Yo = new.rollout(B), old.rollout(B)
        np.testing.assert_array_equal(Yn, Yo)
        np.testing.assert_array_equal(new.R_log, old.R_log)
        np.testing.assert_array_equal(new.blown, old.blown)
        assert np.isfinite(Yn).all() and not new.blown.any()
    assert cs["walk"] == "scaled"


def _units(blue, red):
    rows = [
        {"team": side, "unit_id": i, "unit_type": t, "x": x + 0.8 * i, "y": 10.0 + i, "alive": True}
        for side, kinds, x in (("blue", blue, 10.0), ("red", red, 14.0))
        for i, t in enumerate(kinds)
    ]
    return pd.DataFrame(rows).assign(step=0)


def test_guard_for_a_side_without_a_unit_type():
    """Blue has no marauder: NaN points and 0 in reach for it (the script raises); the rest as the script."""
    CST = _scripts()
    types = ("MARINE", "MARAUDER")
    u = _units(["MARINE"] * 3, ["MARINE", "MARAUDER", "MARAUDER"])
    P = margin_points(u, types)
    assert P[["f_blue_marauder", "c_blue_marauder", "b_blue_marauder"]].isna().all().all()
    assert P["in_blue_marauder"].iloc[0] == 0
    with pytest.raises(ValueError):
        CST.margin_points(u, types)
    full = _units(["MARINE", "MARINE", "MARAUDER"], ["MARINE", "MARAUDER", "MARAUDER"])
    pd.testing.assert_frame_equal(margin_points(full, types), CST.margin_points(full, types))
    # every unit of a type dead: the same as the type missing
    dead = _units(["MARINE"] * 3 + ["MARAUDER"], ["MARINE", "MARAUDER", "MARAUDER"])
    dead.loc[(dead.team == "blue") & (dead.unit_type == "MARAUDER"), "alive"] = False
    pd.testing.assert_frame_equal(margin_points(dead, types), P)
    # a start point from it: far out of reach, finite
    pts0, cols = CS.start_points(P, 3)
    assert pts0.shape == (3, len(P.columns)) and np.isfinite(pts0).all()
    assert pts0[0, cols["c_blue_marauder"]] == 20.0


def test_every_enemy_dead():
    u = _units(["MARINE"] * 2, ["MARINE"] * 2)
    u.loc[u.team == "red", "alive"] = False
    P = margin_points(u, ("MARINE",))
    assert P[["f_blue_marine", "c_blue_marine", "b_blue_marine"]].isna().all().all()
    assert P["in_blue_marine"].iloc[0] == 0 and P["in_red_marine"].iloc[0] == 0


def test_interp_share():
    f, c, b = np.array([1.0, -2.0, -2.0, -2.0]), np.array([2.0, -1.0, 0.0, 1.0]), np.array([3.0, -0.5, 2, 3])
    np.testing.assert_allclose(CS.interp_share(f, c, b, np.full(4, 10)), [0.0, 1.0, 0.5, 1 / 3])
    # the front unit alone is in reach: at least one of n
    assert CS.interp_share(np.array([-0.01]), np.array([5.0]), np.array([6.0]), np.array([4]))[0] == 0.25


def test_fit_refuses_unknown_walk():
    with pytest.raises(ValueError, match="walk must be one of"):
        CS.fit(None, None, {}, {}, walk="guessed")
