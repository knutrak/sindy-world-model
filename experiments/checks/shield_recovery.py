# ruff: noqa: E501
"""How much stalker shield recovers, before and after a unit's first hit (val only) -> docs/checks/shield_regen.md.

The game (smaclite/env/units/unit.py): a hit sets a 10 s shield cooldown; once it is 0 the shield recovers 2 per second.
uv run --no-sync python experiments/checks/shield_recovery.py
"""

import numpy as np

from sindy_wm.io import storage
from sindy_wm.paths import PROJECT_ROOT, RAW_DIR

DOC = PROJECT_ROOT / "docs" / "checks" / "shield_regen.md"
KEY = ["episode_idx", "team", "unit_id"]  # unit ids repeat across the two teams


def one(exp):
    d = RAW_DIR / exp / "val"
    s = storage.load_snapshots(d, storage.load_episode_index(d)["episode_idx"].tolist())
    s = s[s.unit_type == "STALKER"].sort_values([*KEY, "step"])
    g = s.groupby(KEY)
    ds = g["shield"].diff()
    dmg = -(ds.clip(upper=0) + g["hp"].diff().clip(upper=0))
    hit_before = (
        dmg.gt(0).groupby([s[k] for k in KEY]).transform(lambda x: x.cumsum().shift(fill_value=0) > 0)
    )
    gain, total = ds.clip(lower=0), dmg.sum()
    start = s[s.step == 0]
    return (
        f"| {exp} | {s.episode_idx.nunique()} | {np.median(start.shield / start.max_shield):.2f} | "
        f"{gain[~hit_before].sum() / total:.1%} | {gain[hit_before].sum() / total:.1%} |"
    )


def main():
    lines = [
        "# Shield recovery of stalkers (val, 27 Nov)",
        "",
        "Script: `experiments/checks/shield_recovery.py`. Recovered shield as a share of all damage dealt to stalkers"
        " (shield + hp lost), split by whether the unit had been hit before.",
        "",
        "| data | battles | start shield / max (median) | recovered before first hit | recovered after a hit |",
        "|---|---|---|---|---|",
        *(one(e) for e in ("exp07_stalkers", "exp12_triple")),
        "",
        "Reading: recovery during combat is small. The larger part is shield refilling during the approach, because the"
        " sampler's start health fraction lowers the shield too and an unhit unit has no cooldown running. No equation of"
        " the model lets health rise. Reported as a limitation (report, section Limitations); not modelled.",
        "",
    ]
    DOC.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
