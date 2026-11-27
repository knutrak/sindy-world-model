# ruff: noqa: E501
"""Collect exp16: bigger battles, outside the training sizes (docs/generalisation/34_v2_bigger_plan.md).

Seeds 63 x00 000 + (never used before), 500 battles per set, the training samplers and withdraw radii; only Red's
unit count range changes.

uv run scripts/collect_bigger.py marines_big
"""

import argparse

from sindy_wm.envs.episode_sampling import CloseBattleSampler, MixedBattleSampler, TripleMixSampler
from sindy_wm.envs.intents import IntentSchedule
from sindy_wm.io.collect import collect
from sindy_wm.paths import RAW_DIR

RAW = RAW_DIR / "exp16_bigger"
MRD = 7 * 7.125 / 5.75
SETS = {  # scenario, sampler, withdraw radius, first seed
    "marines_ctrl": ("10m_vs_10m", CloseBattleSampler(red_units=(6, 14)), 7.0, 63_000_000),
    "marines_mid": ("10m_vs_10m", CloseBattleSampler(red_units=(20, 28)), 7.0, 63_100_000),
    "marines_big": ("10m_vs_10m", CloseBattleSampler(red_units=(36, 44)), 7.0, 63_200_000),
    "marauders_ctrl": (
        "10mrd_vs_10mrd",
        CloseBattleSampler(red_units=(6, 14), unit_size=1.125),
        MRD,
        63_300_000,
    ),
    "marauders_big": (
        "10mrd_vs_10mrd",
        CloseBattleSampler(red_units=(15, 18), unit_size=1.125),
        MRD,
        63_400_000,
    ),
    # second part (docs/generalisation/36_v2_bigger_mix_plan.md): mixed and three types, the map allows 25 per side
    "mixed_ctrl": ("mixed_m_mrd", MixedBattleSampler(red_units=(6, 14)), 8.0, 63_500_000),
    "mixed_big": ("mixed_m_mrd", MixedBattleSampler(red_units=(15, 18)), 8.0, 63_600_000),
    "triple_ctrl": ("mixed_m_mrd_s", TripleMixSampler(red_units=(6, 14)), 8.0, 63_700_000),
    "triple_big": ("mixed_m_mrd_s", TripleMixSampler(red_units=(15, 18)), 8.0, 63_800_000),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=list(SETS))
    what = parser.parse_args().what
    scenario, sampler, wr, seed = SETS[what]
    collect(
        dataset_dir=RAW / what,
        policy=IntentSchedule(withdraw_radius=wr),
        description=f"exp16 {what}: bigger battles, v2 outside the training sizes, withdraw radius {wr:.2f}.",
        scenario=scenario,
        step_mul=2,
        max_steps=90 * 16 // 2,
        n_episodes=500,
        first_seed=seed,
        allow_dirty=False,
        sampler=sampler,
    )


if __name__ == "__main__":
    main()
