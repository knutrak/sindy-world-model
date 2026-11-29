"""Figures for chapter 6 of the report, from results already on disk (nothing is refitted or re-scored).

- res_horizon.pdf: margin R² and health error against horizon on the v2 blind test (exp15, spent; read from
  data/processed/v2_blind/blind_rows.json, written by experiments/generalisation/v2_blind.py).
- res_planning.pdf: share of battles won per scenario, best fixed intent, the closure-model and v2
  planners at 3 and 6 s, and the perfect model (data/processed/planning/v2plan52_*.csv and v2plan54_*.csv).
- res_complexity.pdf: health error at 4 s against number of terms, marine 5-fold cross-validation of 18 Nov
  (docs/final_exploration/results.csv), as in notebooks/06_research_questions/rq1_identification.

Usage: python experiments/report/results_figures.py [output dir, default report/figures]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sindy_wm.paths import DATA_DIR, PROJECT_ROOT  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "report" / "figures"
PROC = DATA_DIR / "processed"
BLUE, ORANGE, AQUA, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b"
WIDTH = 6.3  # inches, the report's text width

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "savefig.bbox": "tight",
    }
)

ARMIES = {
    "marines": "Marines",
    "marauders": "Marauders",
    "stalkers": "Stalkers",
    "mixed": "Mixed",
    "triple": "Three types",
}
MODELS = {
    "own": ("closure model", GREY, "o"),
    "v2": ("v2", BLUE, "s"),
    "oracle": ("v2, measured centre and spread", AQUA, "^"),
}


def horizon():
    d = pd.DataFrame(json.loads((PROC / "v2_blind" / "blind_rows.json").read_text()))
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH, 3.0), sharex=True, sharey="row")
    for j, (army, title) in enumerate(ARMIES.items()):
        for model, (label, colour, marker) in MODELS.items():
            r = d[(d.army == army) & (d.model == model)].sort_values("h")
            dash = ":" if model == "oracle" else "-"
            for i, col in enumerate(("margin R²", "health error")):
                axes[i, j].plot(r.h, r[col], dash, color=colour, marker=marker, ms=3, label=label)
        axes[0, j].set_title(title)
        axes[0, j].axhline(0, color=INK, lw=0.6)
        axes[0, j].axhline(0.3, color=INK, lw=0.6, ls="--")
        axes[1, j].set_xlabel("horizon (s)")
        axes[1, j].set_xticks([1, 2, 4, 8])
    axes[0, 0].set_ylabel(r"margin $R^2$")
    axes[1, 0].set_ylabel("health error")
    axes[0, 0].set_ylim(-1.1, 0.75)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06), handlelength=2.2)
    fig.align_ylabels(axes[:, 0])
    fig.savefig(OUT / "res_horizon.pdf")
    plt.close(fig)


def win_ci(won: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = won.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return x.mean(), *np.percentile(boot, [2.5, 97.5])


def planning():
    plan = PROC / "planning"
    rows = []
    for s in ("S1", "S2", "S3", "S4", "S5", "S6"):
        parts = [pd.read_csv(plan / f"v2plan54_{s}.csv")]
        if (plan / f"v2plan52_{s}.csv").exists():
            parts.append(pd.read_csv(plan / f"v2plan52_{s}.csv"))
        d = pd.concat(parts)
        for policy, g in d.groupby("policy"):
            rows.append((s, policy, *win_ci(g.won)))
    t = pd.DataFrame(rows, columns=["scenario", "policy", "won", "lo", "hi"])
    t.loc[t.policy.str.startswith("fixed:"), "policy"] = "fixed"
    show = [
        ("fixed", "best fixed intent", INK, "D"),
        ("model:h3", "closure model, 3 s", GREY, "o"),
        ("model:h6", "closure model, 6 s", GREY, "s"),
        ("model-v2:h3", "v2, 3 s", BLUE, "o"),
        ("model-v2:h6", "v2, 6 s", BLUE, "s"),
        ("oracle5-h3", "perfect model, 3 s", AQUA, "o"),
        ("oracle5-h6", "perfect model, 6 s", AQUA, "s"),
    ]
    names = {
        "S1": "S1 marines",
        "S2": "S2 mixed",
        "S3": "S3 range*",
        "S4": "S4 underdog*",
        "S5": "S5 uneven",
        "S6": "S6 three types",
    }
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    for k, (policy, label, colour, marker) in enumerate(show):
        r = t[t.policy == policy].set_index("scenario").reindex(list(names))
        x = np.arange(len(names)) + (k - 3) * 0.1
        ax.errorbar(
            x,
            r.won,
            yerr=[r.won - r.lo, r.hi - r.won],
            fmt=marker,
            color=colour,
            ms=3.5,
            lw=0.8,
            mfc="white" if policy.endswith("h3") else colour,
            label=label,
        )
    ax.set_xticks(np.arange(len(names)), list(names.values()))
    ax.set_ylabel("share of battles won")
    ax.set_ylim(0, 1.02)
    h, lab = ax.get_legend_handles_labels()
    blank = plt.Line2D([], [], color="none")
    order = [0, None, 1, 2, 3, 4, 5, 6]  # column by column: row 1 the 3 s planners, row 2 the 6 s planners
    ax.legend(
        [h[i] if i is not None else blank for i in order],
        [lab[i] if i is not None else "" for i in order],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.28),
    )
    fig.savefig(OUT / "res_planning.pdf")
    plt.close(fig)
    return t


def complexity():
    r = pd.read_csv(PROJECT_ROOT / "docs" / "final_exploration" / "results.csv")
    cv = (
        r[r.split == "cv"].groupby("experiment").agg(health=("health_4s", "mean"), terms=("n_terms", "first"))
    )

    def kind(e):
        if e.startswith("J/"):
            return "neural network"
        if "lanchester" in e or "persistence" in e or "no-control" in e:
            return "baseline"
        return "SINDy variant"

    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.4))
    for k, c in (("SINDy variant", BLUE), ("baseline", GREY), ("neural network", ORANGE)):
        d = cv[[kind(e) == k for e in cv.index]]
        ax.scatter(np.maximum(d.terms, 0.7), d.health, s=14, color=c, label=k, edgecolor="white", lw=0.5)
    for e, text, dx, dy in (
        ("ref/persistence", "persistence (0 terms)", 0.12, -0.012),
        ("ref/lanchester-square", "Lanchester", 0.12, 0.0),
        ("ref/no-control", "no intents", 0.12, 0.004),
        ("J/mlp", "neural networks", -0.3, 0.008),
    ):
        x = max(cv.terms[e], 0.7)
        ax.annotate(text, (x * 10**dx, cv.health[e] + dy), fontsize=6.5, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("number of terms or weights (log scale)")
    ax.set_ylabel("health error at 4 s")
    ax.legend()
    fig.savefig(OUT / "res_complexity.pdf")
    plt.close(fig)
    return cv


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    horizon()
    t = planning()
    print(t.pivot(index="policy", columns="scenario", values="won").round(3).to_string())
    cv = complexity()
    print(cv.sort_values("terms").round(4).to_string())
