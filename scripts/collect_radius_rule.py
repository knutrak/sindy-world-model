# ruff: noqa: E501
"""Paired test of the withdraw-radius rule under stand (exp22), to choose the rule for exp21 (docs/final/17_radius_rule.md).

    uv run scripts/collect_radius_rule.py plan
    uv run scripts/collect_radius_rule.py run

Two small datasets on the exp17 seeds (first 500 battles of train_0, first 200 of val; the seeds of exp18 and exp20),
both with stand in place of hold on both sides:
  fixed    every army withdraws at its largest reach + 2.5 (8.25 for marines, 8.5 for the rest)
  random   each side's radius is its largest reach + U[1, 3], drawn per battle (default_rng([seed, 7]), as exp19)
exp20 (stand, exp17's radii per army) is the third arm on the same seeds.

Data: data/raw/exp22_stand_<rule>/<army>/<split>.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import SPLITS as SPLITS17  # noqa: E402
from collect_final import TYPES as TYPES17  # noqa: E402
from collect_random_wd import REACH, radius  # noqa: E402
from collect_stand import StandSchedule  # noqa: E402

from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.io.collect import collect  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

FIXED_MARGIN = 2.5
RULES = ("fixed", "random")
SPLITS = {"train": 500, "val": 200}  # battles per army; seeds from exp17's train_0 and val


def raw(rule):
    return RAW_DIR / f"exp22_stand_{rule}"


class RandomStandSchedule(StandSchedule):
    """Stand for hold, with the withdraw radius drawn at every reset (reach + U[1, 3], as exp19)."""

    def __init__(self, army: str):
        super().__init__(withdraw_radius=radius(army, 0))
        self.army = army

    def params(self) -> dict:
        return {
            **super().params(),
            "withdraw_radius": f"reach {REACH[self.army]} + U[1, 3], default_rng([seed, 7]) per battle and side",
        }

    def reset(self, seed=None):
        self.withdraw_radius = radius(self.army, seed)
        super().reset(seed)


def policy(rule, army):
    if rule == "fixed":
        return StandSchedule(withdraw_radius=REACH[army] + FIXED_MARGIN)
    return RandomStandSchedule(army)


def jobs():
    return [
        (rule, army, split, SPLITS17[split][1] + 20_000 * t, n)
        for rule in RULES
        for split, n in SPLITS.items()
        for t, army in enumerate(TYPES17)
    ]


def one(job):
    rule, army, split, first, n = job
    scenario, sampler, _ = TYPES17[army]
    collect(
        dataset_dir=raw(rule) / army / split,
        policy=policy(rule, army),
        description=f"exp22 stand + {rule} withdraw radius, {army}, {split}: exp17 battles (same seeds) (docs/final/17_radius_rule.md).",
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=n,
        first_seed=first,
        allow_dirty=False,
        sampler=sampler,
        red_policy=MirrorRed(policy(rule, army)),
        full_shields=True,
    )
    return f"{rule}/{army}/{split}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["plan", "run"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    js = [j for j in jobs() if not (raw(j[0]) / j[1] / j[2]).exists()]
    if a.what == "plan":
        for j in js:
            print(f"{j[0]:<7} {j[1]:<9} {j[2]:<6} seeds {j[3]:,}-{j[3] + j[4] - 1:,}")
        print(f"{len(js)} jobs, {sum(j[4] for j in js):,} battles")
        return
    order = {"stalkers": 0, "triple": 1, "marauders": 2, "mixed": 3, "marines": 4}  # slowest first
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(js, key=lambda j: (order[j[1]], -j[4]))):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
