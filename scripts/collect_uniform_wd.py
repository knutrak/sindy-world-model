# ruff: noqa: E501
"""Small paired dataset (exp18): the exp17 battles with one withdraw rule for every army (docs/final/10_uniform_withdraw.md).

    uv run scripts/collect_uniform_wd.py plan
    uv run scripts/collect_uniform_wd.py run

In exp17 the withdraw radius was scaled by the weapon reach (7, 8.67, 8.83, 8), although the cap of 6 sets the reach
of marauders and stalkers. Here every army withdraws at its reach + 1.25, the margin the marines had: 7.0 for
marines, 7.25 for the rest (reach 6). Everything else is exp17: same samplers, same scenarios, and the same seeds as
the first 500 battles of exp17 train_0 and the first 200 of exp17 val, so the two datasets differ only in the radius
(paired battles). No test seeds are used.

Data: data/raw/exp18_uniform_wd/<army>/<split>.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import SPLITS as SPLITS17  # noqa: E402
from collect_final import TYPES as TYPES17  # noqa: E402

from sindy_wm.envs.intents import IntentSchedule  # noqa: E402
from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.io.collect import collect  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

RAW = RAW_DIR / "exp18_uniform_wd"
MARGIN = 1.25  # marines in exp17: 7 - 5.75
REACH = {"marines": 5.75, "marauders": 6.0, "stalkers": 6.0, "mixed": 6.0, "triple": 6.0}
RADIUS = {a: r + MARGIN for a, r in REACH.items()}
SPLITS = {"train": 500, "val": 200}  # battles per army; seeds from exp17's train_0 and val


def jobs():
    out = []
    for split, n in SPLITS.items():
        base = SPLITS17[split][1]
        for t, army in enumerate(TYPES17):
            out.append((army, split, base + 20_000 * t, n))  # exp17: base + 20,000 x type + 1,000 x shard (0)
    return out


def one(job):
    army, split, first, n = job
    scenario, sampler, _ = TYPES17[army]
    wr = RADIUS[army]
    collect(
        dataset_dir=RAW / army / split,
        policy=IntentSchedule(withdraw_radius=wr),
        description=(
            f"exp18 uniform withdraw, {army}, {split}: exp17 battles (same seeds) with withdraw radius {wr} "
            f"= reach + {MARGIN} for every army (docs/final/10_uniform_withdraw.md)."
        ),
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
            print(f"{j[0]:<9} {j[1]:<6} seeds {j[2]:,}-{j[2] + j[3] - 1:,}  radius {RADIUS[j[0]]}")
        print(f"{len(js)} jobs, {sum(j[3] for j in js):,} battles")
        return
    order = {"stalkers": 0, "triple": 1, "marauders": 2, "mixed": 3, "marines": 4}  # slowest first
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(js, key=lambda j: (order[j[0]], -j[3]))):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
