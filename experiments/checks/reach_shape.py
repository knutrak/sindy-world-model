# ruff: noqa: E501, E731
"""What the share in reach looks like against distance and formation, and which simple variable explains it.

Descriptive, exploratory, 26 Nov 2026. Marine train battles (exp06), steps with both sides alive. Scores: R² of a binned
map (40 quantile bins; 2-D: 25 x 8) fitted on half the battles, tested on the other half.
uv run --no-sync python experiments/checks/reach_shape.py
"""

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sindy_wm.models.intent_model import derived_share
from sindy_wm.paths import DATA_DIR, PROJECT_ROOT

OUT = PROJECT_ROOT / "docs" / "checks"
FIG = OUT / "figures"
RHO = 5.75
FROZEN = DATA_DIR / "processed" / "final_exploration" / "generalisation_frozen.pkl"


def table() -> pd.DataFrame:
    d = pd.read_parquet(DATA_DIR / "processed" / "exp06_intents_typed" / "train.parquet")
    d["vd"] = d.groupby(level=0)["distance"].diff().fillna(0) / 0.125
    m = pickle.load(open(FROZEN, "rb"))["marines"]
    rows = []
    for side, opp in (("blue", "red"), ("red", "blue")):
        A, Ao = d[f"alive_{side}_marine"], d[f"alive_{opp}_marine"]
        ok = (A > 0) & (Ao > 0)
        x = d.loc[ok]
        t = pd.DataFrame(
            {
                "side": side,
                "battle": x.index.get_level_values(0),
                "share": (x[f"reach_{side}_marine"] / x[f"alive_{side}_marine"]).to_numpy(),
                "d": (x["distance"] - x[f"front_{side}_marine"].fillna(0)).to_numpy(),
                "dep_own": x[f"depth_{side}"].to_numpy(),
                "dep_opp": x[f"depth_{opp}"].to_numpy(),
                "wid_own": x[f"width_{side}"].to_numpy(),
                "wid_opp": x[f"width_{opp}"].to_numpy(),
                "n_opp": (10 * x[f"alive_{opp}_marine"]).to_numpy(),
                "vd": x["vd"].to_numpy(),
                "movement": x["movement"].to_numpy(),
            }
        )
        lam, beta, g = m.share[(side, "marine")]
        n = np.sqrt(2 * np.log(np.maximum(t["n_opp"], 1)))
        deff = np.sqrt(t["d"] ** 2 + lam * (t["wid_own"] - t["wid_opp"]) ** 2)
        t["z closure"] = (RHO - deff + beta * t["dep_opp"] * n) / np.sqrt(
            0.05**2 + (g * t["dep_own"]) ** 2 + 1e-4
        )
        t["closure"] = derived_share(
            t["d"], t["dep_own"], t["dep_opp"], t["wid_own"], t["wid_opp"], t["n_opp"], lam, beta, g, rho=RHO
        )
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    dep = np.maximum(t["dep_own"], 0.3)
    t["d"] = t["d"]
    t["(d-rho)/depth_own"] = (t["d"] - RHO) / dep
    t["(d-rho-depth_opp)/depth_own"] = (t["d"] - RHO - t["dep_opp"]) / dep
    t["(d-rho)/(depth_own+depth_opp)"] = (t["d"] - RHO) / np.maximum(t["dep_own"] + t["dep_opp"], 0.3)
    return t


def binned_r2(train, test, cols, bins):
    """Median share per quantile bin of `cols` (on train), scored on test."""
    keys_tr, keys_te = [], []
    for c, b in zip(cols, bins, strict=True):
        edges = np.unique(np.quantile(train[c], np.linspace(0, 1, b + 1)))
        keys_tr.append(np.clip(np.searchsorted(edges, train[c]) - 1, 0, len(edges) - 2))
        keys_te.append(np.clip(np.searchsorted(edges, test[c]) - 1, 0, len(edges) - 2))
    ktr = pd.Series(list(zip(*keys_tr, strict=True)))
    kte = pd.Series(list(zip(*keys_te, strict=True)))
    med = pd.Series(train["share"].to_numpy()).groupby(ktr).mean()
    p = kte.map(med).fillna(train["share"].mean()).to_numpy()
    y = test["share"].to_numpy()
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    t = table()
    out = []
    for side in ("blue", "red"):
        s = t[t["side"] == side]
        b = s["battle"].unique()
        tr, te = s[s["battle"].isin(b[::2])], s[~s["battle"].isin(b[::2])]
        y = te["share"].to_numpy()
        row = {"side": side, "steps": len(s)}
        for c in (
            "d",
            "(d-rho)/depth_own",
            "(d-rho-depth_opp)/depth_own",
            "(d-rho)/(depth_own+depth_opp)",
            "z closure",
        ):
            row[c] = binned_r2(tr, te, [c], [40])
        row["2-D (d, depth_own)"] = binned_r2(tr, te, ["d", "dep_own"], [25, 8])
        row["3-D (d, depth_own, depth_opp)"] = binned_r2(tr, te, ["d", "dep_own", "dep_opp"], [20, 6, 6])
        row["closure itself"] = 1 - ((y - te["closure"]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out.append(row)
    R = pd.DataFrame(out).set_index("side").T
    # hysteresis: share at the same distance and depth, approaching (vd < -0.5) vs moving apart (vd > 0.5)
    hy = []
    for side in ("blue", "red"):
        s = t[(t["side"] == side) & (t["d"].between(3, 9))].copy()
        s["dbin"] = (s["d"] * 2).round() / 2
        s["dep"] = pd.qcut(s["dep_own"], 3, labels=["shallow", "middle", "deep"])
        s["dir"] = np.select([s["vd"] < -0.5, s["vd"] > 0.5], ["approaching", "moving apart"], "still")
        g = (
            s[s["dir"] != "still"]
            .groupby(["dep", "dbin", "dir"], observed=True)["share"]
            .agg(["mean", "size"])
            .unstack("dir")
        )
        g = g[(g[("size", "approaching")] > 200) & (g[("size", "moving apart")] > 200)]
        diff = g[("mean", "moving apart")] - g[("mean", "approaching")]
        hy.append(
            {
                "side": side,
                "cells": len(diff),
                "mean gap (apart − approaching)": diff.mean(),
                "largest gap": diff.abs().max(),
            }
        )
    Hy = pd.DataFrame(hy).set_index("side")
    # figures
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for i, side in enumerate(("blue", "red")):
        s = t[t["side"] == side].sample(60000, random_state=0)
        a = ax[i, 0]
        for lab, col in (("shallow", "#2f5bd3"), ("middle", "#7f8c8d"), ("deep", "#c0392b")):
            q = s["dep_own"].quantile(
                {"shallow": (0, 1 / 3), "middle": (1 / 3, 2 / 3), "deep": (2 / 3, 1)}[lab]
            )
            u = s[s["dep_own"].between(*q)]
            mb = u.groupby((u["d"] * 4).round() / 4)["share"].agg(["mean", "size"])
            mb = mb[mb["size"] > 50]
            a.plot(
                mb.index, mb["mean"], color=col, label=f"own depth {lab} ({q.iloc[0]:.1f}-{q.iloc[1]:.1f})"
            )
        a.axvline(RHO, color="k", lw=0.6, ls="--")
        a.set_xlim(2, 11)
        a.set_xlabel("distance to own front's target group d")
        a.set_ylabel("share in reach")
        a.set_title(f"{side.capitalize()}: share vs distance by own depth")
        a.legend(fontsize=7)
        a = ax[i, 1]
        a.hexbin(s["(d-rho)/depth_own"].clip(-6, 8), s["share"], gridsize=45, bins="log", cmap="Greys")
        mb = s.groupby((s["(d-rho)/depth_own"].clip(-6, 8) * 2).round() / 2)["share"].mean()
        a.plot(mb.index, mb.values, color="#c0392b")
        a.set_xlabel("(d − ρ) / own depth")
        a.set_title(f"R² {R.loc['(d-rho)/depth_own', side]:.2f}")
        a = ax[i, 2]
        s2 = t[(t["side"] == side) & t["d"].between(3, 9)].copy()
        for lab, m_, col in (
            ("approaching", s2["vd"] < -0.5, "#2f5bd3"),
            ("moving apart", s2["vd"] > 0.5, "#c0392b"),
        ):
            u = s2[m_]
            mb = u.groupby((u["d"] * 4).round() / 4)["share"].agg(["mean", "size"])
            mb = mb[mb["size"] > 100]
            a.plot(mb.index, mb["mean"], color=col, label=lab)
        a.set_xlabel("d")
        a.set_title(f"{side.capitalize()}: approaching vs moving apart")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "reach_shape.png", dpi=95)
    md = lambda x: "```\n" + x.round(3).to_string() + "\n```"
    text = [
        "# What the share in reach looks like (descriptive, 26 Nov 2026)",
        "",
        f"Script: `experiments/checks/reach_shape.py`. Marine train battles (exp06), {len(t)} side-steps with both sides alive. "
        "R² of a binned map of the share fitted on half the battles, tested on the other half; ρ = 5.75; d is the distance "
        "to the type's front (centroid distance minus front offset). Reference: the frozen closure's formula.",
        "",
        "## How much each variable explains",
        "",
        md(R),
        "",
        "## Hysteresis: the share at the same distance (0.5 bins, 3-9) and own depth (tertiles), moving apart minus approaching",
        "",
        md(Hy),
        "",
        "Figure: `figures/reach_shape.png`.",
    ]
    (OUT / "reach_shape.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
