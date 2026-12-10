# ruff: noqa: E501
"""Collect the final dataset (exp17): five army types, Red with its own intents, full shields (docs/final/00_protocol.md).

    uv run scripts/collect_final.py plan                      list every job (type, split, shard, seeds) and stop
    uv run scripts/collect_final.py run pilot                 one split for all types, 8 processes
    uv run scripts/collect_final.py run train val test test_game_red
    uv run scripts/collect_final.py one marines train 3       one shard

Data: data/raw/exp17_final/<type>/<split>[_<shard>]. Large splits are written in shards of 1,000 battles
(train_0 ... train_5), which `scripts/build_typed_states.py` merges (episode id = shard * 1000 + episode).
Seeds 64 x00 000 + (never used before): split base + 20,000 × type + 1,000 × shard.
Committed code only (collection refuses a dirty working tree).
"""

import argparse
from multiprocessing import Pool

from sindy_wm.envs.episode_sampling import CloseBattleSampler, MixedBattleSampler, TripleMixSampler
from sindy_wm.envs.intents import IntentSchedule
from sindy_wm.envs.mirror import MirrorRed
from sindy_wm.io.collect import collect
from sindy_wm.paths import RAW_DIR

RAW = RAW_DIR / "exp17_final"
RED_UNITS = (6, 18)  # Blue 0.75-1.33 x Red, at most 24: inside the map's limit of 25 for the larger units
TYPES = {  # scenario, sampler, withdraw radius (the earlier values for each army type)
    "marines": ("10m_vs_10m", CloseBattleSampler(red_units=RED_UNITS), 7.0),
    "marauders": (
        "10mrd_vs_10mrd",
        CloseBattleSampler(red_units=RED_UNITS, unit_size=1.125),
        7 * 7.125 / 5.75,
    ),
    "stalkers": ("10s_vs_10s", CloseBattleSampler(red_units=RED_UNITS, unit_size=1.25), 7 * 7.25 / 5.75),
    "mixed": ("mixed_m_mrd", MixedBattleSampler(red_units=RED_UNITS), 8.0),
    "triple": ("mixed_m_mrd_s", TripleMixSampler(red_units=RED_UNITS), 8.0),
}
SPLITS = {  # battles per type, seed base, Red played by its own intents (False: the game's scripted Red)
    "pilot": (100, 64_000_000, True),
    "train": (6000, 64_100_000, True),
    "val": (1000, 64_200_000, True),
    "test": (2000, 64_300_000, True),
    "test_game_red": (1000, 64_400_000, False),
    "check": (1000, 64_500_000, True),  # spread check, amendment 3 (docs/final/00_protocol.md)
    "test2": (2000, 64_600_000, True),  # second test, amendment 5
    "test2_game_red": (1000, 64_700_000, False),  # second test, amendment 5
}
SHARD = 1000


def jobs(splits):
    out = []
    for split in splits:
        n, base, red = SPLITS[split]
        for t, army in enumerate(TYPES):
            shards = max(1, n // SHARD)
            for k in range(shards):
                name = split if shards == 1 else f"{split}_{k}"
                out.append((army, split, name, base + 20_000 * t + SHARD * k, min(n, SHARD), red))
    return out


def one(job):
    army, split, name, first, n, red = job
    scenario, sampler, wr = TYPES[army]
    blue = IntentSchedule(withdraw_radius=wr)
    # Red draws its own intents independently, from the same schedule as Blue (amendment 1 of the protocol)
    red_policy = MirrorRed(IntentSchedule(withdraw_radius=wr)) if red else None
    collect(
        dataset_dir=RAW / army / name,
        policy=blue,
        description=(
            f"exp17 final dataset, {army}, {split}: Red {'with its own random intents' if red else 'scripted by the game'}, "
            "shields start full, Red 6-18 units (docs/final/00_protocol.md)."
        ),
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=n,
        first_seed=first,
        allow_dirty=False,
        sampler=sampler,
        red_policy=red_policy,
        full_shields=True,
    )
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["plan", "run", "one"])
    p.add_argument("args", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.what == "plan":
        js = jobs(a.args or list(SPLITS))
        for j in js:
            print(
                f"{j[0]:<9} {j[2]:<14} seeds {j[3]:,}-{j[3] + j[4] - 1:,}  Red {'intents' if j[5] else 'game script'}"
            )
        print(f"{len(js)} jobs, {sum(j[4] for j in js):,} battles")
        return
    if a.what == "one":
        army, split, k = a.args[0], a.args[1], int(a.args[2]) if len(a.args) > 2 else 0
        return one(
            next(j for j in jobs([split]) if j[0] == army and (j[2] == split or j[2] == f"{split}_{k}"))
        )
    todo = [j for j in jobs(a.args) if not (RAW / j[0] / j[2]).exists()]
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(todo, key=lambda j: -j[4])):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
