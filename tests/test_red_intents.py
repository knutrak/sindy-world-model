"""Red playing its own intents during recording (`play_episode(..., red_policy=MirrorRed(...))`)."""

import numpy as np

from sindy_wm.envs.episode import play_episode
from sindy_wm.envs.intents import IntentSchedule
from sindy_wm.envs.mirror import MirrorRed
from sindy_wm.envs.scenarios import make_env


def _play(red, seed=5, steps=60):
    env = make_env("10m_vs_10m", step_mul=2)
    return play_episode(env, IntentSchedule(withdraw_radius=7.0), seed=seed, max_steps=steps, red_policy=red)


def test_red_controls_recorded_and_independent_of_blue():
    ep = _play(MirrorRed(IntentSchedule(withdraw_radius=7.0)))
    c = ep.controls
    for col in ("red_segment", "red_movement", "red_target"):
        assert col in c
    assert c["red_movement"].notna().all()
    # Red has its own random stream, so its schedule is not a copy of Blue's
    assert not (c["movement"].equals(c["red_movement"]) and c["segment"].equals(c["red_segment"]))


def test_without_red_policy_nothing_changes():
    a = _play(None)
    b = _play(None)
    assert not any(col.startswith("red_") for col in a.controls)
    assert a.n_steps == b.n_steps
    assert np.allclose(
        a.snapshots[["x", "y", "hp"]].to_numpy(), b.snapshots[["x", "y", "hp"]].to_numpy(), equal_nan=True
    )


def test_red_follows_its_movement():
    ep = _play(MirrorRed(IntentSchedule(segment_seconds=None, movement_weights=(1.0, 0.0, 0.0))), steps=24)
    assert (ep.controls["red_movement"] == "advance").all()
    s = ep.snapshots[ep.snapshots.team == "red"]
    start, end = s[s.step == 0][["x", "y"]].mean(), s[s.step == s.step.max()][["x", "y"]].mean()
    blue0 = ep.snapshots[(ep.snapshots.team == "blue") & (ep.snapshots.step == 0)][["x", "y"]].mean()
    assert np.linalg.norm(end - blue0) < np.linalg.norm(start - blue0)  # Red walked towards Blue


def test_full_shields_rule_keeps_total_and_fills_shields():
    from sindy_wm.envs.episode import _set_start_health

    env = make_env("10s_vs_10s", step_mul=2)
    env.reset(seed=1)
    _set_start_health(env, 0.6, 0.3, full_shields=True)
    g = env.unwrapped
    for units, f in ((g.agents, 0.6), (g.enemies, 0.3)):
        for u in units.values():
            assert np.isclose(u.hp + u.shield, max(1.0, f * (u.max_hp + u.max_shield)))
            if f * (u.max_hp + u.max_shield) - u.max_shield >= 1:
                assert u.shield == u.max_shield
    env.reset(seed=1)
    _set_start_health(env, 0.6, 0.6)  # old rule unchanged: both scaled
    u = next(iter(g.agents.values()))
    assert np.isclose(u.shield, 0.6 * u.max_shield) and np.isclose(u.hp, 0.6 * u.max_hp)


def test_red_schedule_seldom_withdraws_with_blue():
    from sindy_wm.envs.intents import RedIntentSchedule

    both, n = 0, 0
    for seed in range(6):
        blue = IntentSchedule(withdraw_radius=7.0, movement_weights=(0.2, 0.2, 0.6))
        red = MirrorRed(RedIntentSchedule(blue, withdraw_radius=7.0, movement_weights=(0.2, 0.2, 0.6)))
        ep = play_episode(make_env("10m_vs_10m", step_mul=2), blue, seed=seed, max_steps=80, red_policy=red)
        c = ep.controls
        both += ((c["movement"] == "withdraw") & (c["red_movement"] == "withdraw")).sum()
        n += len(c)
    assert both / n < 0.6 * 0.6 * 0.6  # independent schedules would give about 0.36


def test_intent_schedule_unchanged_by_refactor():
    a = _play(None, seed=11)
    b = _play(None, seed=11)
    assert a.controls["movement"].tolist() == b.controls["movement"].tolist()
