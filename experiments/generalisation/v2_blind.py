# ruff: noqa: E501, B023, E731
"""Blind test of pipeline v2 (centre + spread of the margins, walking speed as input): read once.

Plan: docs/generalisation/32_v2_blind_plan.md (frozen and committed before any exp15 battle was collected).
uv run --no-sync python experiments/generalisation/v2_blind.py
Refuses to run if the result file exists, or if a frozen file's checksum differs from data/processed/v2_blind/frozen.sha256.
"""

import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from build_typed_states import build_one  # noqa: E402
from centre_spread_types import ARMIES, GEN, PROC, TypedCS, build, true_reach  # noqa: E402
from share_physical import boot  # noqa: E402

from sindy_wm.models.intent_model import DT, add_controls  # noqa: E402

FROZEN = PROC / "v2_blind"
DOC = ROOT / "docs" / "generalisation" / "33_v2_blind.md"
EXP = "exp15_v2_blind"
HORIZONS = (1.0, 2.0, 4.0, 8.0)


def check_frozen():
    for line in (FROZEN / "frozen.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"frozen file changed: {path}")


def one(army, v2):
    exp, types, src = ARMIES[army]
    own = pickle.load(open(GEN, "rb"))[src[1]] if src[0] == "gen" else pickle.load(open(PROC / src[1], "rb"))
    L = own.L
    out_dir = PROC / f"{EXP}_typed"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{army}.parquet"
    if not f.exists():
        build_one((EXP, army, types)).to_parquet(f)
    te = add_controls(pd.read_parquet(f))
    P = build(EXP, army, types)
    cols = {c: j for j, c in enumerate(P.columns)}
    arr = {
        ep: g.ffill().bfill().to_numpy(float) for ep, g in P.reindex(te.index).groupby(level=0, sort=False)
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        B = L.batch(te, horizon=round(max(HORIZONS) / DT))
    H = B["U"].shape[1] + 1
    B["pts0"] = np.array([arr[e][k] for e, k in zip(B["ep"], B["k0"], strict=True)])
    B["pts_traj"] = np.array(
        [
            np.vstack([arr[e][k : k + H], np.repeat(arr[e][k : k + H][-1:], H - len(arr[e][k : k + H]), 0)])
            for e, k in zip(B["ep"], B["k0"], strict=True)
        ]
    )
    TR, TY, ep = true_reach(te, L, B, H - 1), B["team"]["Y"], B["ep"]
    models = {
        "own": TypedCS.make(own, "own"),
        "v2": TypedCS.make(own, "fit", v2[army], cols),
        "oracle": TypedCS.make(own, "oracle", v2[army], cols),
    }
    res = {}
    for name, mod in models.items():
        with np.errstate(all="ignore"):
            res[name] = (L.team_view(mod.rollout(B)), mod.R_log, mod.blown.copy())
    rng = np.random.default_rng(0)
    rows = []
    fY, fR, _ = res["own"]
    for name, (Y, R, blown) in res.items():
        for h in HORIZONS:
            k = round(h / DT)
            ok = ~np.isnan(TY[:, k, 0]) & ~np.isnan(TR[:, k - 1, 0])
            real = TY[ok, k, 0] - TY[ok, k, 1] - (TY[ok, 0, 0] - TY[ok, 0, 1])

            def errs(Y, R):
                pred = Y[ok, k, 0] - Y[ok, k, 1] - (Y[ok, 0, 0] - Y[ok, 0, 1])
                return np.abs(Y[ok, k, :2] - TY[ok, k, :2]).mean(1), np.abs(pred - real), pred

            he, me, pred = errs(Y, R)
            hf, mf, _ = errs(fY, fR)
            bias = 10 * (R[ok, k - 1] - TR[ok, k - 1]).mean(0)
            row = {
                "army": army,
                "model": name,
                "h": h,
                "battles": len(np.unique(ep[ok])),
                "starts": int(ok.sum()),
                "health error": float(he.mean()),
                "margin R²": float(1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum()),
                "reach bias B": float(bias[0]),
                "reach bias R": float(bias[1]),
                "not finite": float(blown.mean()),
            }
            if name != "own":
                row["health ratio"] = float(he.mean() / hf.mean())
                row["health 95%"] = boot(he - hf, ep[ok], rng)
                row["margin 95%"] = boot(me - mf, ep[ok], rng)
            rows.append(row)
    return rows


def verdict(rows):
    t = pd.DataFrame(rows)
    v = t[t.model == "v2"].set_index(["army", "h"])
    b1 = {
        a: bool(v.loc[(a, 2.0), "margin 95%"][1] < 0 and v.loc[(a, 4.0), "margin 95%"][1] < 0) for a in ARMIES
    }
    b2 = {
        a: bool(v.loc[(a, 2.0), "health ratio"] <= 1.05 and v.loc[(a, 4.0), "health ratio"] <= 1.10)
        for a in ARMIES
    }
    b3 = bool((t["not finite"] == 0).all())
    return {
        "B1 margin (primary, ≥ 4 of 5)": (sum(b1.values()) >= 4, b1),
        "B2 health (all 5)": (all(b2.values()), b2),
        "B3 stable": (b3, {}),
    }


def main():
    if DOC.exists():
        raise SystemExit(f"{DOC} exists: the blind test is read once")
    check_frozen()
    v2 = pickle.load(open(FROZEN / "frozen_v2.pkl", "rb"))
    rows = []
    for army in ARMIES:
        rows += one(army, v2)
        print("done", army, flush=True)
    V = verdict(rows)
    t = pd.DataFrame(rows)
    fmt = lambda x: f"[{x[0]:+.4f}, {x[1]:+.4f}]" if isinstance(x, tuple | list) else x
    for c in ("health 95%", "margin 95%"):
        t[c] = t[c].map(fmt)
    lines = [
        "# Blind test of pipeline v2: results",
        "",
        "Plan: `32_v2_blind_plan.md`. Script: `experiments/generalisation/v2_blind.py`, run once. Data: exp15 (seeds 60 x00 000 +).",
        "",
        "## Verdict",
        "",
    ]
    for rule, (passed, detail) in V.items():
        lines.append(f"- **{rule}: {'met' if passed else 'not met'}** {json.dumps(detail) if detail else ''}")
    lines += ["", "## All numbers", "", "```", t.round(4).to_string(index=False), "```", ""]
    DOC.write_text("\n".join(lines))
    json.dump(rows, open(FROZEN / "blind_rows.json", "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
