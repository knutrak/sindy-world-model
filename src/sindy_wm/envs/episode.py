"""Playing complete episodes in SMAClite and recording what happens."""

from dataclasses import dataclass

import gymnasium as gym
import pandas as pd

from sindy_wm.envs.policies import Policy
from sindy_wm.envs.smaclite_snapshot import SnapshotLogger

RED_SEED_OFFSET = 1_000_000_007  # Red's random stream: seed + this (independent of Blue's schedule)


@dataclass
class Episode:
    """Everything recorded from one episode.

    Attributes:
        snapshots: Per-unit table, one snapshot per step (steps 0..n_steps).
        actions: Blue actions, one row per unit per step. The action at step t
            is chosen from the snapshot at step t and leads to step t + 1.
        seed: Seed used for both the environment and the policy.
        n_steps: Number of env.step calls made.
        battle_won: True if all Red units were killed.
        truncated: True if the episode was stopped by max_steps.
        controls: The policy's setting at every step (`Policy.setting()`), one
            row per step: the control input a model with control would use. With a
            Red policy, Red's setting is added in columns prefixed `red_`.
    """

    snapshots: pd.DataFrame
    actions: pd.DataFrame
    seed: int
    n_steps: int
    battle_won: bool
    truncated: bool
    controls: pd.DataFrame | None = None


def play_episode(
    env: gym.Env,
    policy: Policy,
    seed: int,
    max_steps: int = 200,
    start_health: tuple[float, float] | None = None,
    red_policy=None,
    full_shields: bool = False,
) -> Episode:
    """Play one episode with the given policy and record it.

    SMAClite has no time limit of its own, so max_steps stops episodes that
    would otherwise run forever (e.g. if Blue keeps retreating).

    Args:
        env: Environment, from `make_env`.
        policy: Policy choosing Blue's actions.
        seed: Seed for both the environment and the policy.
        max_steps: Episodes are truncated after this many env.step calls.
        start_health: (Blue, Red) fraction of full health (hp and shield) that
            every unit of that side starts with, e.g. (1.0, 0.6) for a damaged
            Red side. Applied right after reset, so the step-0 snapshot shows it.
        full_shields: If True, the start health is taken from hp first and shields start full (see
            `_set_start_health`); the default False keeps the old rule, which scales both.
        red_policy: Optional `MirrorRed` (envs/mirror.py) that plays Red. It is reset with its own
            random stream, seed + RED_SEED_OFFSET, so a random Red schedule is independent of Blue's,
            and it sets Red's commands just before every env.step. None keeps the game's scripted Red.
    """
    env.reset(seed=seed)
    if start_health is not None:
        _set_start_health(env, *start_health, full_shields=full_shields)
    policy.reset(seed)
    if red_policy is not None:
        red_policy.reset(seed + RED_SEED_OFFSET)
    logger = SnapshotLogger(env)
    frames = [logger.start_episode()]
    # SMAClite expects actions ordered by Blue unit id 0, 1, ..., n_agents - 1
    blue_ids = sorted(uid for team, uid in logger.roster if team == "blue")

    action_rows, control_rows = [], []
    battle_won = terminated = truncated = False
    step = 0

    while not (terminated or truncated):
        if step >= max_steps:
            truncated = True
            break
        actions = policy.act(env)
        row = {"step": step, **policy.setting()}
        if red_policy is not None:
            red_policy.apply(env)
            row |= {f"red_{k}": v for k, v in red_policy.policy.setting().items()}
        control_rows.append(row)
        action_rows += [
            {"step": step, "unit_id": uid, "action": a} for uid, a in zip(blue_ids, actions, strict=True)
        ]
        _, _, terminated, env_truncated, info = env.step(actions)
        step += 1
        frames.append(logger.snapshot(step=step))
        battle_won = info.get("battle_won", False)
        truncated = env_truncated

    return Episode(
        snapshots=pd.concat(frames, ignore_index=True),
        actions=pd.DataFrame(action_rows, columns=["step", "unit_id", "action"]),
        seed=seed,
        n_steps=step,
        battle_won=battle_won,
        truncated=truncated,
        controls=pd.DataFrame(control_rows),
    )


def _set_start_health(env: gym.Env, blue: float, red: float, full_shields: bool = False) -> None:
    """Give every unit a fraction of its full health (hp + shield), at least 1 hp so it is alive.

    Old rule (default): hp and shield are both scaled by the fraction, so a damaged stalker refills its
    shield while the sides approach (docs/checks/shield_regen.md). With `full_shields`, the same total is
    taken from hp first: the shield stays full and hp = fraction * (max_hp + max_shield) - max_shield; only
    if that would leave less than 1 hp is the shield lowered too (docs/final/00_protocol.md).
    """
    for fraction in (blue, red):
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"start_health fractions must be in (0, 1], got {fraction}")
    game = env.unwrapped
    for units, fraction in ((game.agents, blue), (game.enemies, red)):
        for unit in units.values():
            if not full_shields or unit.max_shield <= 0:
                unit.hp = max(1.0, fraction * unit.max_hp)
                unit.shield = fraction * unit.max_shield
                continue
            total = fraction * (unit.max_hp + unit.max_shield)
            unit.hp = max(1.0, total - unit.max_shield)
            unit.shield = min(unit.max_shield, max(0.0, total - unit.hp))
