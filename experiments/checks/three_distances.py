# ruff: noqa: E501, E731, B023
"""Front, centre and back distances per side: can they carry the share in reach, and do they move simply?

Descriptive, exploratory, 26 Nov 2026. Each alive unit's reach margin (distance to its nearest enemy minus the pair
reach, `states.margins`); per side and step: front = smallest, centre = median, back = largest margin. Marine train
battles (exp06 train_0, the first 1,000). Output: docs/checks/three_distances.md, figures/three_distances.png.
uv run --no-sync python experiments/checks/three_distances.py
"""

import os
import warnings
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from sindy_wm.io import storage
from sindy_wm.models.intent_model import add_controls
from sindy_wm.paths import DATA_DIR, PROJECT_ROOT, RAW_DIR
from sindy_wm.states.typed import pair_reach

OUT = PROJECT_ROOT / "docs" / "checks"
SIDES = ("blue", "red")
N = 1000


def points(snapshots: pd.DataFrame) -> pd.DataFrame:
    steps = pd.Index(sorted(snapshots["step"].unique()), name="step")
    alive = snapshots[snapshots["alive"]]
    pos = {}
    for side in SIDES:
        ids = np.sort(snapshots.loc[snapshots["team"] == side, "unit_id"].unique())
        a = alive[alive["team"] == side]
        pos[side] = np.stack(
            [
                a.pivot(index="step", columns="unit_id", values=c)
                .reindex(index=steps, columns=ids)
                .to_numpy()
                for c in "xy"
            ],
            axis=-1,
        )
    gap = np.linalg.norm(pos["blue"][:, :, None, :] - pos["red"][:, None, :, :], axis=-1)
    r = min(pair_reach("MARINE", "MARINE"), 6.0)
    out = {}
    for side, g in (("blue", gap), ("red", gap.transpose(0, 2, 1))):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmin(g, axis=2) - r
            out[f"front_{side}"] = np.nanmin(m, 1)
            out[f"centre_{side}"] = np.nanmedian(m, 1)
            out[f"back_{side}"] = np.nanmax(m, 1)
            out[f"n_{side}"] = (~np.isnan(m)).sum(1)
            out[f"in_{side}"] = (m <= 0).sum(1)
    return pd.DataFrame(out, index=steps)


def build_one(job):
    d, ids = job
    snaps = storage.load_snapshots(d, ids)
    parts = []
    for ep, g in snaps.groupby("episode_idx"):
        t = points(g)
        t["episode_idx"] = ep
        parts.append(t.reset_index().set_index(["episode_idx", "step"]))
    return pd.concat(parts)


def interp_share(f, c, b, n):
    """Fraction of units with margin <= 0 from three points: the front unit at 0, the median at 0.5, the back
    unit at 1 (piecewise linear between them). No fitted numbers."""
    with np.errstate(all="ignore"):
        lo = np.where(c > f, 0.5 * (0 - f) / (c - f), 0.5)
        hi = np.where(b > c, 0.5 + 0.5 * (0 - c) / (b - c), 1.0)
        s = np.where(0 < f, 0.0, np.where(0 >= b, 1.0, np.where(0 <= c, lo, hi)))
    # with n units, the front unit itself is in reach when f <= 0: at least 1/n
    s = np.where(f <= 0, np.maximum(s, 1 / np.maximum(n, 1)), s)
    return np.clip(np.nan_to_num(s), 0, 1)


def binned_r2(tr, te, cols, bins, y="share"):
    ktr, kte = [], []
    for c, b in zip(cols, bins, strict=True):
        e = np.unique(np.quantile(tr[c], np.linspace(0, 1, b + 1)))
        ktr.append(np.clip(np.searchsorted(e, tr[c]) - 1, 0, len(e) - 2))
        kte.append(np.clip(np.searchsorted(e, te[c]) - 1, 0, len(e) - 2))
    med = pd.Series(tr[y].to_numpy()).groupby(pd.Series(list(zip(*ktr, strict=True)))).mean()
    p = pd.Series(list(zip(*kte, strict=True))).map(med).fillna(tr[y].mean()).to_numpy()
    yy = te[y].to_numpy()
    return 1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()


def main():
    d = RAW_DIR / "exp06_intents" / "train_0"
    ids = storage.load_episode_index(d)["episode_idx"].tolist()[:N]
    with Pool(8) as pool:
        P = pd.concat(
            pool.map(build_one, [(d, c.tolist()) for c in np.array_split(np.asarray(ids), 16) if len(c)])
        )
    typed = add_controls(pd.read_parquet(DATA_DIR / "processed" / "exp06_intents_typed" / "train.parquet"))
    J = P.join(
        typed[
            [
                "alive_blue_marine",
                "alive_red_marine",
                "reach_blue_marine",
                "reach_red_marine",
                "distance",
                "depth_blue",
                "depth_red",
                "movement",
            ]
        ],
        how="inner",
    )
    J = J[(J["n_blue"] > 0) & (J["n_red"] > 0)]
    check = max(float(np.abs(J[f"in_{s}"] / 10 - J[f"reach_{s}_marine"]).max()) for s in SIDES)
    rows, frames = [], []
    for side in SIDES:
        T = pd.DataFrame(
            {
                "battle": J.index.get_level_values(0),
                "share": J[f"in_{side}"] / J[f"n_{side}"],
                "front": J[f"front_{side}"],
                "centre": J[f"centre_{side}"],
                "back": J[f"back_{side}"],
                "n": J[f"n_{side}"],
                "d": J["distance"],
                "depth": J[f"depth_{side}"],
                "movement": J["movement"].to_numpy(),
            }
        ).reset_index(drop=True)
        b = T["battle"].unique()
        tr, te = T[T["battle"].isin(b[::2])], T[~T["battle"].isin(b[::2])]
        y = te["share"].to_numpy()
        r2 = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append(
            {
                "side": side,
                "steps": len(T),
                "centroid distance d (binned)": binned_r2(tr, te, ["d"], [40]),
                "centre margin only (binned)": binned_r2(tr, te, ["centre"], [40]),
                "front, centre, back: interpolated, no fit": r2(
                    interp_share(te["front"].values, te["centre"].values, te["back"].values, te["n"].values)
                ),
                "front, centre, back: binned 3-D map": binned_r2(
                    tr, te, ["front", "centre", "back"], [12, 12, 12]
                ),
            }
        )
        # dynamics: SG rates of the three points per battle, by movement
        for _, g in J.groupby(level=0):
            if len(g) < 11:
                continue
            for p in ("front", "centre", "back"):
                v = g[f"{p}_{side}"].to_numpy()
                ok = np.isfinite(v)
                if ok.sum() < 11:
                    continue
                rate = np.full(len(v), np.nan)
                rate[ok] = savgol_filter(v[ok], 9, 2, deriv=1, delta=0.125)
                frames.append(
                    pd.DataFrame(
                        {"side": side, "point": p, "m": v, "rate": rate, "movement": g["movement"].to_numpy()}
                    )
                )
    R = pd.DataFrame(rows).set_index("side").T
    F = pd.concat(frames, ignore_index=True).dropna()
    F["zone"] = pd.cut(
        F["m"],
        [-99, -1, 0, 1, 3, 99],
        labels=["< −1 (deep in reach)", "−1 to 0", "0 to 1", "1 to 3", "> 3 (far)"],
    )
    D = F.groupby(["side", "movement", "point", "zone"], observed=True)["rate"].agg(["median", "size"])
    D = D[D["size"] > 300]["median"].unstack("zone").round(2)
    # figure: rate vs margin per point, advance and withdraw, Blue and Red
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
    for i, side in enumerate(SIDES):
        for j, mv in enumerate(("advance", "hold", "withdraw")):
            a = ax[i, j]
            for p, col in (("front", "#c0392b"), ("centre", "#444"), ("back", "#2f5bd3")):
                u = F[(F.side == side) & (F.movement == mv) & (F.point == p)]
                mb = u.groupby((u["m"].clip(-3, 10) * 2).round() / 2)["rate"].agg(["median", "size"])
                mb = mb[mb["size"] > 200]
                a.plot(mb.index, mb["median"], color=col, label=p)
            a.axhline(0, color="k", lw=0.5)
            a.axvline(0, color="k", lw=0.5, ls="--")
            a.axhline(-6.3, color="#999", lw=0.5, ls=":")
            a.set_title(f"{side.capitalize()}, Blue {mv}")
            a.set_xlabel("margin (distance to nearest enemy − reach)")
            if j == 0:
                a.set_ylabel("rate of the margin (map units / s)")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "three_distances.png", dpi=95)
    md = lambda x: "```\n" + x.to_string() + "\n```"
    text = [
        "# Front, centre and back distances (descriptive, 26 Nov 2026)",
        "",
        "Script: `experiments/checks/three_distances.py`. Marine train battles (exp06 train_0, first 1,000). Each alive unit's "
        "reach margin = distance to its nearest enemy − 5.75; per side and step front = smallest, centre = median, back = "
        f"largest margin. Counted units with margin ≤ 0 equal the typed reach column (largest difference {check:.3f}). Fitted "
        "maps on half the battles, R² on the other half.",
        "",
        "## Share in reach from the points (R²)",
        "",
        md(R.round(3)),
        "",
        "Reference (all 6,000 battles, `reach_shape.md`): frozen closure 0.882 (Blue), 0.799 (Red).",
        "",
        "## How the points move: median rate of the margin (map units per second) by margin zone",
        "",
        "Two walking speeds (both sides closing) = −6.3; one = −3.15.",
        "",
        md(D),
        "",
        "Figure: `figures/three_distances.png`.",
    ]
    (OUT / "three_distances.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
