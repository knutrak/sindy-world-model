# ruff: noqa: E501
"""Figures for chapter 6 of the report (the one fit, exp17 val and the planning battles).

    uv run --no-sync python experiments/final/report_figures.py

res_one_fit_horizon.pdf   margin R² and health error against the prediction horizon, per army (val rollouts,
                          data/processed/exp17_final/one_fit/rollout_val.csv), with persistence for the health error
res_one_fit_planning.pdf  final margin per army for Blue's random intents, the best fixed intent, the planner (Red's
                          intent assumed kept) and the planner with the game as its model (Red with its own intents)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "exp17_final"
FIG = ROOT / "report" / "figures"
ARMIES = ["marines", "marauders", "stalkers", "mixed", "triple"]
NAMES = {
    "marines": "Marines",
    "marauders": "Marauders",
    "stalkers": "Stalkers",
    "mixed": "Mixed",
    "triple": "Three types",
}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5, fixed order
MUTED = "0.45"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 10,
    }
)


def horizon():
    d = pd.read_csv(DATA / "one_fit" / "rollout_val.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for army, col in zip(ARMIES, SERIES, strict=True):
        g = d[(d.army == army) & (d.model == "one fit, physical")].sort_values("h")
        a.plot(g.h, g["margin R²"], color=col, lw=2, marker="o", ms=5, label=NAMES[army])
        b.plot(g.h, g["health error"], color=col, lw=2, marker="o", ms=5, label=NAMES[army])
    p = d[d.model == "persistence"].groupby("h")["health error"].mean()
    b.plot(p.index, p.values, color=MUTED, lw=1.5, ls="--", label="no change (persistence)")
    b.annotate(
        "no change",
        (p.index[-1], p.values[-1]),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=8,
    )
    for ax in (a, b):
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("prediction horizon (s)")
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.set_ylim(0, None)
    a.set_title("(a) Share of the change in Blue's lead predicted")
    a.set_ylabel("lead $R^2$")
    a.set_ylim(0, 0.7)
    b.set_title("(b) Error in each side's health")
    b.set_ylabel("share of the side's start health")
    a.legend(frameon=False, fontsize=8, loc="lower right", ncols=2)
    fig.tight_layout()
    fig.savefig(FIG / "res_one_fit_horizon.pdf")


def planning():
    d = pd.concat([pd.read_csv(DATA / "planning" / f"{a}_intents.csv") for a in ARMIES], ignore_index=True)
    rows = []
    for army in ARMIES:
        g = d[d.army == army]
        m = g.groupby("policy").margin.mean()
        fixed = m[m.index.str.startswith("fixed:")]
        rows.append(
            {
                "army": army,
                "Random intents": m["random"],
                "Best fixed intent": fixed.max(),
                "Planner with the shared model": m["plan-keep:h4"],
                "Planner with the game as model": m["oracle:h4"],
            }
        )
    t = pd.DataFrame(rows).set_index("army")
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    y = range(len(ARMIES))
    for (col, c), dy in zip(zip(t.columns, SERIES, strict=False), (-0.21, -0.07, 0.07, 0.21), strict=True):
        ax.scatter(
            t[col], [i + dy for i in y], color=c, s=40, zorder=3, label=col, edgecolors="white", linewidths=1
        )
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_yticks(list(y), [NAMES[a] for a in ARMIES])
    ax.invert_yaxis()
    ax.set_xlabel("final lead (Blue's health share minus Red's)")
    ax.grid(axis="x", color="0.9", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "res_one_fit_planning.pdf")
    print(t.round(3))


# ------------------------------------------------------------------ baselines (experiments/final/baselines.py)
BASE = DATA / "baselines"
MODELS = [
    "one fit",
    "neural network",
    "Lanchester (game)",
    "Lanchester (fitted)",
    "dense SINDy (generic)",
    "dense SINDy (challenger)",
]
LABEL = {"one fit": "Shared model (SINDy)", "neural network": "Neural network", "Lanchester (game)": "Lanchester, game's rates",
         "Lanchester (fitted)": "Lanchester, fitted", "dense SINDy (generic)": "SINDy generic, no threshold",
         "dense SINDy (challenger)": "SINDy challenger, no threshold"}  # fmt: skip
SIX = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]


def baselines():
    R = pd.read_csv(BASE / "rollout.csv")
    m = R.groupby(["model", "h"])[["margin R²", "health error"]].mean().reset_index()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for name, col in zip(MODELS, SIX, strict=True):
        g = m[m.model == name]
        a.plot(g.h, g["margin R²"], color=col, lw=2, marker="o", ms=5, label=LABEL[name])
        b.plot(g.h, g["health error"], color=col, lw=2, marker="o", ms=5)
    p = m[m.model == "persistence"]
    b.plot(p.h, p["health error"], color=MUTED, lw=1.5, ls="--")
    b.annotate(
        "no change",
        (p.h.iloc[-1], p["health error"].iloc[-1]),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=8,
    )
    for ax in (a, b):
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("prediction horizon (s)")
        ax.grid(axis="y", color="0.9", lw=0.8)
    a.axhline(0, color="0.6", lw=0.8)
    a.set_ylim(-0.25, 0.7)
    lg = m[m.model == "Lanchester (game)"]
    a.annotate(
        f"Lanchester, game's rates: {lg['margin R²'].max():.1f} to {lg['margin R²'].min():.1f} (below the axis)",
        (1, -0.22),
        fontsize=8,
        color=SIX[2],
    )
    a.set_title("(a) Share of the change in Blue's lead predicted")
    a.set_ylabel("lead $R^2$ (mean over armies)")
    b.set_title("(b) Error in each side's health")
    b.set_ylabel("share of start health (mean over armies)")
    b.set_ylim(0, None)
    fig.legend(
        *a.get_legend_handles_labels(),
        frameon=False,
        fontsize=8,
        loc="lower center",
        ncols=3,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "res_baselines.pdf")


def sparsity():
    sw = pd.read_csv(BASE / "sweep.csv")
    one = pd.read_csv(BASE / "one_step.csv")
    nn = one[one.model == "neural network"].set_index("equation")["R² val"]
    chosen = {"health": 0.15, "alive": 0.15, "centre": 0.05, "spread": 0.05}
    titles = {
        "health": "(a) Health",
        "alive": "(b) Units alive",
        "centre": "(c) Centre of the margins",
        "spread": "(d) Spread of the margins",
    }
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0))
    for ax, eq in zip(axes, ["health", "alive", "centre", "spread"], strict=True):
        for block, col, lab in (
            ("physical", SERIES[0], "physical library"),
            ("generic", SERIES[1], "generic library"),
        ):
            g = sw[(sw.block == block) & (sw.equation == eq) & (sw.terms > 0)].sort_values("terms")
            ax.plot(g.terms, g["R² val"], color=col, lw=2, marker="o", ms=4, label=lab)
            c = g[np.isclose(g.threshold, chosen[eq])]
            if block == "physical":
                ax.scatter(
                    c.terms,
                    c["R² val"],
                    s=110,
                    facecolors="none",
                    edgecolors="0.15",
                    lw=1.4,
                    zorder=4,
                    label="chosen threshold",
                )
        ax.axhline(nn[eq], color=MUTED, lw=1.3, ls="--", label="neural network")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(0.8, 120)
        ax.set_title(titles[eq])
        ax.set_xlabel("terms kept")
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.set_ylim(min(0, ax.get_ylim()[0]), None)
    axes[0].set_ylabel("one-step $R^2$ (validation)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncols=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "res_sparsity.pdf")


def example_battle(army="mixed", ep=None):
    T = pd.read_parquet(BASE / "trajectories.parquet")
    T = T[T.army == army]
    game = T[T.model == "game"]
    if ep is None:  # the longest of the first 20 val battles
        ep = int(game.groupby("ep").start.max().idxmax())
    g = game[game.ep == ep].sort_values("start")
    show = ["one fit", "Lanchester (game)", "neural network"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
    for ax, name, col in zip(axes, show, (SIX[0], SIX[2], SIX[1]), strict=True):
        ax.plot(g.start / 8, g.margin, color="0.15", lw=1.8, label="game")
        p = T[(T.model == name) & (T.ep == ep)]
        for k, (st, q) in enumerate(p.groupby("start")):
            if st % 16:  # a prediction every 2 s
                continue
            q = q[(q.j <= 32) & (st + q.j <= g.start.max())].sort_values("j")
            ax.plot(
                (st + q.j) / 8,
                q.margin,
                color=col,
                lw=1.6,
                alpha=0.9,
                label=f"{LABEL[name]}, 4 s ahead" if k == 0 else None,
            )
            ax.plot(st / 8, q.margin.iloc[0], "o", color=col, ms=3)
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set_title(LABEL[name])
        ax.set_xlabel("time in the battle (s)")
        ax.grid(axis="y", color="0.9", lw=0.8)
    axes[0].set_ylabel("Blue's lead (health share minus Red's)")
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(
        h0[:1],
        ["the real battle (game)"],
        frameon=False,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "res_example_battle.pdf")
    print("example battle:", army, ep)


if __name__ == "__main__":
    import sys as _sys

    which = _sys.argv[1:] or ["horizon", "planning", "baselines", "sparsity", "example"]
    for w in which:
        {
            "horizon": horizon,
            "planning": planning,
            "baselines": baselines,
            "sparsity": sparsity,
            "example": example_battle,
        }[w]()
