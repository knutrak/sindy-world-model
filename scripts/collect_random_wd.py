# ruff: noqa: E501
"""Small dataset (exp19) with the withdraw radius drawn per battle and side (docs/final/11_random_withdraw.md).

    uv run scripts/collect_random_wd.py plan
    uv run scripts/collect_random_wd.py run

As exp17 (same samplers, scenarios, intent schedule, Red with its own intents, full shields), but each side's
withdraw radius is its reach + a margin drawn from U[MARGIN] for every battle, independently of the army and of the
other side, so the radius is no longer tied to the army type. The margin comes from default_rng([seed, 7]), a stream
the schedule does not use; Red's seed is the battle's seed + RED_SEED_OFFSET (envs.episode), so `radius(army, seed)`
recovers both sides' radii. New seed bases (66 000 000 train, 66 100 000 val); no test split.

Data: data/raw/exp19_random_wd/<army>/<split>.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import TYPES as TYPES17  # noqa: E402

from sindy_wm.envs.episode import RED_SEED_OFFSET  # noqa: E402
from sindy_wm.envs.intents import IntentSchedule  # noqa: E402
from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.io.collect import collect  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

RAW = RAW_DIR / "exp19_random_wd"
MARGIN = (1.0, 3.0)
REACH = {"marines": 5.75, "marauders": 6.0, "stalkers": 6.0, "mixed": 6.0, "triple": 6.0}
SPLITS = {"train": (400, 66_000_000), "val": (150, 66_100_000)}


def radius(army: str, seed: int) -> float:
    """Withdraw radius of the side whose policy is reset with `seed`."""
    return REACH[army] + float(np.random.default_rng([seed, 7]).uniform(*MARGIN))


def side_radii(army: str, battle_seed: int) -> dict:
    return {"blue": radius(army, battle_seed), "red": radius(army, battle_seed + RED_SEED_OFFSET)}


class RandomRadiusSchedule(IntentSchedule):
    """IntentSchedule whose withdraw radius is drawn at every reset (before the first intent is made)."""

    def __init__(self, army: str):
        super().__init__(withdraw_radius=radius(army, 0))
        self.army = army

    def params(self) -> dict:
        return {
            **super().params(),
            "withdraw_radius": f"reach {REACH[self.army]} + U{list(MARGIN)}, default_rng([seed, 7]) per battle and side",
        }

    def reset(self, seed=None):
        self.withdraw_radius = radius(self.army, seed)
        super().reset(seed)


def jobs():
    return [
        (army, split, base + 20_000 * t, n)
        for split, (n, base) in SPLITS.items()
        for t, army in enumerate(TYPES17)
    ]


def one(job):
    army, split, first, n = job
    scenario, sampler, _ = TYPES17[army]
    collect(
        dataset_dir=RAW / army / split,
        policy=RandomRadiusSchedule(army),
        description=(
            f"exp19 random withdraw radius, {army}, {split}: exp17 setup with each side's radius = reach + "
            f"U{list(MARGIN)} per battle (docs/final/11_random_withdraw.md)."
        ),
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=n,
        first_seed=first,
        allow_dirty=False,
        sampler=sampler,
        red_policy=MirrorRed(RandomRadiusSchedule(army)),
        full_shields=True,
    )
    return f"{army}/{split}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["plan", "run"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    js = [j for j in jobs() if not (RAW / j[0] / j[1]).exists()]
    if a.what == "plan":
        for j in js:
            r = [round(side_radii(j[0], j[2] + i)["blue"], 2) for i in range(3)]
            print(f"{j[0]:<9} {j[1]:<6} seeds {j[2]:,}-{j[2] + j[3] - 1:,}  first Blue radii {r}")
        print(f"{len(js)} jobs, {sum(j[3] for j in js):,} battles")
        return
    order = {"stalkers": 0, "triple": 1, "marauders": 2, "mixed": 3, "marines": 4}  # slowest first
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(js, key=lambda j: (order[j[0]], -j[3]))):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
