# ruff: noqa: E501
"""Checks of one collected split of the final dataset (exp17): provenance, Red's intents, sizes, shields, margins.

    uv run --no-sync python experiments/final/check_split.py pilot
Needs the typed states (`scripts/build_typed_states.py exp17_final/<type> <TYPES> <split>`).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
from centre_spread_types import build  # noqa: E402

from sindy_wm.io import storage  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

TYPES = {
    "marines": ("MARINE",),
    "marauders": ("MARAUDER",),
    "stalkers": ("STALKER",),
    "mixed": ("MARINE", "MARAUDER"),
    "triple": ("MARINE", "MARAUDER", "STALKER"),
}


def dirs(army, split):
    base = RAW_DIR / "exp17_final" / army
    return [base / split] if (base / split).exists() else sorted(base.glob(f"{split}_*"))


def one(army, split):
    types = TYPES[army]
    ds = dirs(army, split)
    man = [json.load(open(d / "manifest.json")) for d in ds]
    idx = pd.concat([storage.load_episode_index(d) for d in ds])
    st = add_controls(
        pd.read_parquet(DATA_DIR / "processed" / "exp17_final" / f"{army}_typed" / f"{split}.parquet")
    )
    sh = []
    for d in ds:
        s = storage.load_snapshots(d, storage.load_episode_index(d)["episode_idx"].tolist())
        s0 = s[(s.step == 0) & (s.max_shield > 0)]
        sh.append((s0.shield / s0.max_shield).to_numpy())
    sh = np.concatenate(sh)
    P = build(f"exp17_final/{army}", split, types).reindex(st.index)
    diff = max(
        float((P[f"in_{sd}_{t.lower()}"] / 10 - st[f"reach_{sd}_{t.lower()}"]).abs().max())
        for sd in ("blue", "red")
        for t in types
    )
    red = "red_movement" in st
    w = idx.battle_won.to_numpy(float)
    bs = [w[np.random.default_rng(i).integers(0, len(w), len(w))].mean() for i in range(1000)]
    return {
        "army": army,
        "battles": len(idx),
        "clean tree": all(not m["code"]["git_dirty"] for m in man),
        "commit": ",".join(sorted({m["code"]["git_commit"][:7] for m in man})),
        "Red": "intents" if red else "game",
        "Blue wins [95%]": f"{w.mean():.3f} [{np.quantile(bs, 0.025):.3f}, {np.quantile(bs, 0.975):.3f}]",
        "time limit": int(idx.truncated.sum()) if "truncated" in idx else 0,
        "length s": round(idx.n_steps.mean() / 8, 1),
        "Red units": f"{idx.n_red.min()}-{idx.n_red.max()}",
        "Blue max": int(idx.n_blue.max()),
        "both withdraw": round(float(((st.withdraw == 1) & (st.red_withdraw == 1)).mean()), 3)
        if red
        else None,
        "shield start": f"{np.median(sh):.2f} (min {sh.min():.2f})" if len(sh) else "-",
        "margin count diff": round(diff, 3),
    }


def main():
    split = sys.argv[1]
    pd.set_option("display.width", 250)
    print(pd.DataFrame([one(a, split) for a in TYPES]).to_string(index=False))


if __name__ == "__main__":
    main()
