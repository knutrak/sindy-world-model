"""Collecting datasets of episodes: play episodes with a policy and save them."""

from pathlib import Path

import numpy as np

from sindy_wm.envs.episode import play_episode
from sindy_wm.envs.episode_sampling import EpisodeSampler
from sindy_wm.envs.policies import Policy
from sindy_wm.envs.scenarios import load_map_info, make_env, seconds_per_step, walkable_bounds
from sindy_wm.envs.spawn_sampling import sample_opposing_spawns
from sindy_wm.io import storage
from sindy_wm.paths import SCENARIO_DIR
from sindy_wm.provenance import file_sha256


def collect(
    dataset_dir: Path,
    policy: Policy,
    description: str,
    scenario: str = "5m_vs_5m",
    step_mul: int = 8,
    max_steps: int = 200,
    n_episodes: int = 100,
    first_seed: int = 0,
    allow_dirty: bool = False,
    randomize_spawn: bool = False,
    spawn_distance_range: tuple[float, float] = (8.0, 16.0),
    sampler: EpisodeSampler | None = None,
    red_policy=None,
    full_shields: bool = False,
) -> None:
    """Play n_episodes with consecutive seeds and save them as a new dataset in dataset_dir.

    Args:
        dataset_dir: Folder to create the dataset in.
        policy: Policy choosing Blue's actions.
        description: Free text: why this dataset was collected.
        scenario: Name of a built-in map, or one of configs/scenarios/.
        step_mul: Game ticks per env.step (see `envs.scenarios.make_env`).
        max_steps: Episodes are truncated after this many env.step calls.
        n_episodes: Number of episodes to play.
        first_seed: Seeds used are first_seed, first_seed + 1, ...
        allow_dirty: Passed to `storage.create_dataset`.
        randomize_spawn: If True, sample each episode's ally/enemy starting
            positions instead of using the scenario's fixed ones (see
            `envs.spawn_sampling.sample_opposing_spawns`), using the same seed
            as the env and the policy. Both teams keep their own formation;
            only the distance and bearing between them vary. Needs a scenario
            with exactly one ALLY and one ENEMY group. The realized positions
            end up in each episode's step-0 snapshot, so nothing extra needs
            to be recorded per episode.
        spawn_distance_range: (min, max) distance sampled between the two
            group centers, in map units, when randomize_spawn is True.
        sampler: If given, every episode draws its own unit counts, starting
            health and spawn from it (see `envs.episode_sampling`), and the
            draws are added to its line in the episode index. Replaces
            `randomize_spawn`/`spawn_distance_range`, which must be left at
            their defaults. Same scenario requirement as `randomize_spawn`.
        full_shields: Start shields full and take the start health from hp first (see
            `envs.episode._set_start_health`); recorded in the manifest.
        red_policy: Optional `MirrorRed` that plays Red with its own intents (see
            `envs.episode.play_episode`); None keeps the game's scripted Red.
    """
    if sampler is not None and randomize_spawn:
        raise ValueError("Pass either sampler or randomize_spawn: the sampler draws the spawn itself.")
    seeds = list(range(first_seed, first_seed + n_episodes))
    per_episode_env = randomize_spawn or sampler is not None
    env = None if per_episode_env else make_env(scenario, step_mul=step_mul)
    bounds = walkable_bounds(load_map_info(scenario)) if per_episode_env else None

    config = dataset_config(
        scenario, step_mul, policy, seeds, max_steps, randomize_spawn, spawn_distance_range, sampler
    )
    rule = "full shields, health from hp first" if full_shields else "hp and shield scaled"
    config["start_health_rule"] = rule
    if red_policy is not None:
        from sindy_wm.envs.episode import RED_SEED_OFFSET

        config["red_policy"] = {
            **red_policy.policy.config(),
            "played_by": "MirrorRed (envs/mirror.py)",
            "seed": f"episode seed + {RED_SEED_OFFSET}",
        }
    storage.create_dataset(dataset_dir, config=config, description=description, allow_dirty=allow_dirty)
    for idx, seed in enumerate(seeds):
        if sampler is not None:
            settings = sampler.sample(seed, bounds)
            types = getattr(settings, "unit_types", None)
            episode_env = make_env(
                scenario,
                step_mul=step_mul,
                spawn=settings.spawn,
                unit_counts=None if types is not None else settings.unit_counts,
                unit_types=types,
            )
            episode = play_episode(
                episode_env,
                policy,
                seed=seed,
                max_steps=max_steps,
                start_health=settings.start_health,
                red_policy=red_policy,
                full_shields=full_shields,
            )
            storage.save_episode(dataset_dir, idx, episode, extra=settings.record())
            continue
        if randomize_spawn:
            # Same seed as the env and the policy, so one number still describes
            # the whole episode (see the docstring above).
            spawn = sample_opposing_spawns(np.random.default_rng(seed), bounds, *spawn_distance_range)
            episode_env = make_env(scenario, step_mul=step_mul, spawn=spawn)
        else:
            episode_env = env
        episode = play_episode(episode_env, policy, seed=seed, max_steps=max_steps, red_policy=red_policy)
        storage.save_episode(dataset_dir, idx, episode)
    storage.finalize_dataset(dataset_dir)


def dataset_config(
    scenario,
    step_mul,
    policy,
    seeds,
    max_steps,
    randomize_spawn: bool = False,
    spawn_distance_range: tuple[float, float] | None = None,
    sampler: EpisodeSampler | None = None,
) -> dict:
    """Everything needed to regenerate a dataset, for its manifest."""
    scenario_info = {"name": scenario}
    scenario_file = SCENARIO_DIR / f"{scenario}.json"
    if scenario_file.exists():  # custom scenario: record its contents
        scenario_info["sha256"] = file_sha256(scenario_file)
    if randomize_spawn:
        scenario_info["spawn_randomization"] = {
            "distance_range": list(spawn_distance_range),
            "note": (
                "ally/enemy group centers resampled per episode from "
                "np.random.default_rng(seed), the same seed as the env and the "
                "policy; realized positions are in each episode's step-0 snapshot"
            ),
        }
    if sampler is not None:
        scenario_info["episode_sampler"] = {
            **sampler.config(),
            "note": (
                "unit counts, starting health and spawn drawn per episode from "
                "np.random.default_rng([seed, 2]); each episode's draws are in episodes.jsonl"
            ),
        }
    return {
        "scenario": scenario_info,
        "env": {
            "step_mul": step_mul,
            "seconds_per_step": seconds_per_step(step_mul),
            "max_steps": max_steps,
            "use_cpp_rvo2": False,
        },
        "policy": policy.config(),
        "seeds": {"first": seeds[0], "last": seeds[-1]},
    }
