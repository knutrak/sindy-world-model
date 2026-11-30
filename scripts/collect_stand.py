# ruff: noqa: E501
"""Small paired dataset (exp20): the exp17 battles with stand in place of hold (docs/final/15_stand_vs_hold.md).

    uv run scripts/collect_stand.py plan
    uv run scripts/collect_stand.py run

Hold differs from advance only before contact: once any unit of the side can be ordered to attack, the whole side
walks and chases like advance. Stand (envs.intents, added for the planning experiments) never walks: a unit attacks an
enemy inside its own attack reach, otherwise it stands still. Here every segment that exp17 drew as hold is played as
stand, on both sides; everything else is exp17 (samplers, scenarios, withdraw radii, Red with its own intents, full
shields) and the seeds are those of the first 500 battles of exp17 train_0 and the first 200 of exp17 val, so the
schedule of segments is the same (paired battles). No test seeds are used.

Data: data/raw/exp20_stand/<army>/<split>. The controls record the movement as "stand".
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import SPLITS as SPLITS17  # noqa: E402
from collect_final import TYPES as TYPES17  # noqa: E402

from sindy_wm.envs.intents import IntentPolicy, IntentSchedule  # noqa: E402
from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.io.collect import collect  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

RAW = RAW_DIR / "exp20_stand"
SPLITS = {"train": 500, "val": 200}  # battles per army; seeds from exp17's train_0 and val


class StandSchedule(IntentSchedule):
    """IntentSchedule that plays every hold segment as stand (same random draws, so the same segments)."""

    def params(self) -> dict:
        return {**super().params(), "hold_played_as": "stand"}

    def _advance(self, env) -> None:
        super()._advance(env)
        if self._current is not None and self._current.movement == "hold":
            self._current = IntentPolicy("stand", self._current.target, withdraw_radius=self.withdraw_radius)


def jobs():
    out = []
    for split, n in SPLITS.items():
        base = SPLITS17[split][1]
        for t, army in enumerate(TYPES17):
            out.append((army, split, base + 20_000 * t, n))
    return out


def one(job):
    army, split, first, n = job
    scenario, sampler, wr = TYPES17[army]
    collect(
        dataset_dir=RAW / army / split,
        policy=StandSchedule(withdraw_radius=wr),
        description=(
            f"exp20 stand for hold, {army}, {split}: exp17 battles (same seeds, withdraw radius {wr:.3f}) with every "
            "hold segment played as stand, both sides (docs/final/15_stand_vs_hold.md)."
        ),
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=n,
        first_seed=first,
        allow_dirty=False,
        sampler=sampler,
        red_policy=MirrorRed(StandSchedule(withdraw_radius=wr)),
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
            print(f"{j[0]:<9} {j[1]:<6} seeds {j[2]:,}-{j[2] + j[3] - 1:,}")
        print(f"{len(js)} jobs, {sum(j[3] for j in js):,} battles")
        return
    order = {"stalkers": 0, "triple": 1, "marauders": 2, "mixed": 3, "marines": 4}  # slowest first
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(one, sorted(js, key=lambda j: (order[j[0]], -j[3]))):
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
