# ruff: noqa: E501
"""Paired pilot (exp23): the exp17 battles with hold, as in exp17, but every army withdrawing at its largest reach + 2.5
(docs/final/20_hold_fixed25.md).

    uv run scripts/collect_hold_fixed.py plan
    uv run scripts/collect_hold_fixed.py run

Everything is exp17 (samplers, scenarios, hold, Red with its own intents, full shields) except the withdraw radius:
8.25 for marines, 8.5 for marauders, stalkers, mixed and three types (exp17: 7 / 8.67 / 8.83 / 8 / 8). Seeds of the
first 500 battles of exp17 train_0 and the first 200 of exp17 val, so the battles are paired with exp17. A full
collection follows only if the pilot meets the rule in docs/final/20_hold_fixed25.md.

Data: data/raw/exp23_hold_fixed25/<army>/<split>.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import SPLITS as SPLITS17  # noqa: E402
from collect_final import TYPES as TYPES17  # noqa: E402
from collect_random_wd import REACH  # noqa: E402

from sindy_wm.envs.intents import IntentSchedule  # noqa: E402
from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.io.collect import collect  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

RAW = RAW_DIR / "exp23_hold_fixed25"
MARGIN = 2.5
SPLITS = {"train": 500, "val": 200}


def jobs():
    return [
        (army, split, SPLITS17[split][1] + 20_000 * t, n)
        for split, n in SPLITS.items()
        for t, army in enumerate(TYPES17)
    ]


def one(job):
    army, split, first, n = job
    scenario, sampler, _ = TYPES17[army]
    wr = REACH[army] + MARGIN
    collect(
        dataset_dir=RAW / army / split,
        policy=IntentSchedule(withdraw_radius=wr),
        description=f"exp23 hold with withdraw radius {wr} (largest reach + {MARGIN}), {army}, {split}: exp17 battles (same seeds) (docs/final/20_hold_fixed25.md).",
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=n,
        first_seed=first,
        allow_dirty=False,
        sampler=sampler,
        red_policy=MirrorRed(IntentSchedule(withdraw_radius=wr)),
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
            print(f"{j[0]:<9} {j[1]:<6} seeds {j[2]:,}-{j[2] + j[3] - 1:,}  radius {REACH[j[0]] + MARGIN}")
        print(f"{len(js)} jobs, {sum(j[3] for j in js):,} battles")
        return
    order = {"stalkers": 0, "triple": 1, "marauders": 2, "mixed": 3, "marines": 4}
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(js, key=lambda j: (order[j[0]], -j[3]))):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
