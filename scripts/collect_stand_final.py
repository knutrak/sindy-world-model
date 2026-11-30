# ruff: noqa: E501
"""Collect exp21: the exp17 design with stand instead of hold and one withdraw rule (docs/final/16_protocol_stand.md).

    uv run scripts/collect_stand_final.py plan                      list every job and stop
    uv run scripts/collect_stand_final.py run train val test test_game_red

Data: data/raw/exp21_stand/<type>/<split>[_<shard>], shards of 1,000 battles as exp17. Seeds: split base + 20,000 ×
type + 1,000 × shard, new bases 67 x00 000. Committed code only (collection refuses a dirty working tree).
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import TYPES as TYPES17  # noqa: E402
from collect_stand import StandSchedule  # noqa: E402

from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.io.collect import collect  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

RAW = RAW_DIR / "exp21_stand"
MARGIN = 1.25
REACH = {
    "marines": 5.75,
    "marauders": 6.0,
    "stalkers": 6.0,
    "mixed": 6.0,
    "triple": 6.0,
}  # the army's largest reach
RADIUS = {a: r + MARGIN for a, r in REACH.items()}
SPLITS = {  # battles per type, seed base, Red played by its own intents (False: the game's scripted Red)
    "train": (6000, 67_100_000, True),
    "val": (1000, 67_200_000, True),
    "test": (2000, 67_300_000, True),
    "test_game_red": (1000, 67_400_000, False),
}
SHARD = 1000


def jobs(splits):
    out = []
    for split in splits:
        n, base, red = SPLITS[split]
        for t, army in enumerate(TYPES17):
            shards = max(1, n // SHARD)
            for k in range(shards):
                name = split if shards == 1 else f"{split}_{k}"
                out.append((army, split, name, base + 20_000 * t + SHARD * k, min(n, SHARD), red))
    return out


def one(job):
    army, split, name, first, n, red = job
    scenario, sampler, _ = TYPES17[army]
    wr = RADIUS[army]
    collect(
        dataset_dir=RAW / army / name,
        policy=StandSchedule(withdraw_radius=wr),
        description=(
            f"exp21 stand for hold, {army}, {split}: exp17 design with every hold segment played as stand and withdraw "
            f"radius {wr} (largest reach + {MARGIN}); Red {'with its own random intents' if red else 'scripted by the game'} "
            "(docs/final/16_protocol_stand.md)."
        ),
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=n,
        first_seed=first,
        allow_dirty=False,
        sampler=sampler,
        red_policy=MirrorRed(StandSchedule(withdraw_radius=wr)) if red else None,
        full_shields=True,
    )
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["plan", "run"])
    p.add_argument("args", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    todo = [j for j in jobs(a.args or list(SPLITS)) if not (RAW / j[0] / j[2]).exists()]
    if a.what == "plan":
        for j in todo:
            print(
                f"{j[0]:<9} {j[2]:<16} seeds {j[3]:,}-{j[3] + j[4] - 1:,}  radius {RADIUS[j[0]]}  Red {'intents' if j[5] else 'game script'}"
            )
        print(f"{len(todo)} jobs, {sum(j[4] for j in todo):,} battles")
        return
    order = {"stalkers": 0, "triple": 1, "marauders": 2, "mixed": 3, "marines": 4}  # slowest first
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(todo, key=lambda j: (order[j[0]], -j[4]))):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
