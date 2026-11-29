# ruff: noqa: E501
"""Do the one-fit library's physical terms behave as their physics says? (train only, no model fitted)

    uv run --no-sync python experiments/final/physics_check.py [shard]     default: train_0 of every army

Clean cases where one mechanism should act alone, measured rate against the expected value:
    health    dH' against the incoming damage term (-fire): slope through the origin, expected 1
    centre    far apart (c > 1.5, front out of reach), no deaths, neither side changing movement within the smoothing window: mean c' against -(own walking speed)
              - (enemy walking speed), withdrawing with +; enemy within the withdraw radius
    withdraw  own side withdraws, enemy holds, any distance: slope of c' on the per-unit term walk_own_wd, expected 1
    hold      both hold: slope on walk_own_hold when the own side is in contact (expected -1), mean c' without
              contact (expected 0)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
from centre_spread_types import build  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

TYPES = {
    "marines": ("marine",),
    "marauders": ("marauder",),
    "stalkers": ("stalker",),
    "mixed": ("marine", "marauder"),
    "triple": ("marine", "marauder", "stalker"),
}
MV = {"adv": 0, "hold": 1, "wd": 2}


def army_rows(army, shard):
    types = TYPES[army]
    st = pd.read_parquet(DATA_DIR / "processed" / "exp17_final" / f"{army}_typed" / "train.parquet")
    k = int(shard.split("_")[1])
    eps = st.index.get_level_values(0)
    st = add_controls(st[(eps >= 1000 * k) & (eps < 1000 * (k + 1))])
    P = build(f"exp17_final/{army}", shard, tuple(t.upper() for t in types))
    P.index = P.index.set_levels(P.index.levels[0] + 1000 * k, level=0)
    m = json.load(open(RAW_DIR / "exp17_final" / army / shard / "manifest.json"))["config"]
    r_wd = {
        "blue": m["policy"]["params"]["withdraw_radius"],
        "red": m["red_policy"]["params"]["withdraw_radius"],
    }
    X, Y = U.rows(st, P, types, r_wd)
    # steady: neither side changes movement within the smoothing window (+-4 steps), so the smoothed rate
    # sees one intent pair only
    ch = pd.Series(False, index=st.index)
    for col in ("movement", "red_movement"):
        m = st[col]
        ch |= m.ne(m.groupby(level=0).shift()).astype(bool) & m.groupby(level=0).shift().notna()
    steady = ~ch.groupby(level=0).transform(
        lambda x: x.rolling(U.SG, center=True, min_periods=1).max().astype(bool)
    )
    Y["steady"] = steady.reindex(pd.MultiIndex.from_arrays([Y.ep, Y.step])).to_numpy()
    return X, Y


def checks(army, X, Y):
    out = []
    key = Y.type.to_numpy()
    for t in np.unique(key):
        w = key == t
        x, dH = -X.fire[w], Y.dH.to_numpy()[w]
        hit = x < 0
        out.append(
            {
                "army": army,
                "type": t,
                "check": "health: slope on -fire",
                "n": int(hit.sum()),
                "measured": float(x[hit] @ dH[hit] / (x[hit] @ x[hit])),
                "expected": 1.0,
            }
        )
    dc = Y.dc.to_numpy()
    quiet = (np.abs(X.D_own) < 0.02) & (np.abs(X.D_opp) < 0.02)
    far = (X.c > 1.5) & quiet & Y.steady.to_numpy() & (U.contact(X) < 0.02)  # nobody of the type in reach
    own = X.U_own.argmax(1)
    opp = X.U_opp.argmax(1)
    sign = {"adv": -1, "hold": 0, "wd": 1}
    for a in ("adv", "hold"):
        for b in ("adv", "hold"):
            w = far & (own == MV[a]) & (opp == MV[b])
            if w.sum() < 50:
                continue
            exp = sign[a] * X.v_own[w] + sign[b] * X.v_opp[w]
            out.append(
                {
                    "army": army,
                    "type": "all",
                    "check": f"far: own {a}, enemy {b}",
                    "n": int(w.sum()),
                    "measured": float(dc[w].mean()),
                    "expected": float(exp.mean()),
                }
            )
    steady = Y.steady.to_numpy()
    C = U.library("centre", X)

    def fit2(terms, w):
        T = np.column_stack([C[q][w] for q in terms])
        return np.linalg.lstsq(T, dc[w], rcond=None)[0]

    # c' on two terms at once, no intercept (no deaths, steady intents, any distance): the enemy's hold
    # walks after a withdrawing side once the enemy is in contact
    for a, b, terms, exp in (
        ("wd", "hold", ("walk_own_wd", "walk_opp_hold"), (1.0, -1.0)),
        ("hold", "hold", ("walk_own_hold", "walk_opp_hold"), (-1.0, -1.0)),
        ("wd", "adv", ("walk_own_wd", "walk_opp_adv"), (1.0, -1.0)),
    ):
        w = quiet & steady & (own == MV[a]) & (opp == MV[b])
        if w.sum() < 50:
            continue
        co = fit2(terms, w)
        for q, v, e in zip(terms, co, exp, strict=True):
            out.append(
                {
                    "army": army,
                    "type": "all",
                    "check": f"own {a}, enemy {b}: {q}",
                    "n": int(w.sum()),
                    "measured": float(v),
                    "expected": e,
                }
            )
    w = quiet & steady & (own == 1) & (opp == 1) & (X.K_own == 0) & (X.K_opp == 0)
    out.append(
        {
            "army": army,
            "type": "all",
            "check": "both hold, no contact: mean c'",
            "n": int(w.sum()),
            "measured": float(dc[w].mean()),
            "expected": 0.0,
        }
    )
    return out


def main():
    shard = sys.argv[1] if len(sys.argv) > 1 else "train_0"
    res = []
    for army in TYPES:
        X, Y = army_rows(army, shard)
        res += checks(army, X, Y)
    df = pd.DataFrame(res)
    df["ratio"] = df.measured / df.expected.replace(0, np.nan)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
