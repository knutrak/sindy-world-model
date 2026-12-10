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
        "font.size": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 9,
    }
)


def final_val():
    """The final model (spread held, docs/final/26-28) on val: spread_ablation scores, mode hold."""
    f = DATA / "one_fit" / "spread_ablation"
    d = pd.concat([pd.read_csv(f / f"scores_{a}.csv") for a in ARMIES])
    return d[d.spread == "hold"].rename(columns={"lead R2": "margin R²"})


def horizon():
    d = pd.read_csv(DATA / "one_fit" / "rollout_val.csv")
    fin = final_val()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.30, 3.09))
    for army, col in zip(ARMIES, SERIES, strict=True):
        g = fin[fin.army == army].sort_values("h")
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
    fig, ax = plt.subplots(figsize=(6.30, 3.51))
    y = range(len(ARMIES))
    for (col, c), dy in zip(zip(t.columns, SERIES, strict=False), (-0.21, -0.07, 0.07, 0.21), strict=True):
        ax.scatter(
            t[col], [i + dy for i in y], color=c, s=60, zorder=3, label=col, edgecolors="white", linewidths=1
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.30, 3.6))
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
        f"Lanchester, game's rates: {lg['margin R²'].max():.1f} to {lg['margin R²'].min():.1f} off scale",
        (1, -0.22),
        fontsize=8,
        color=SIX[2],
    )
    a.set_title("(a) Change in Blue's lead predicted")
    a.set_ylabel("lead $R^2$ (mean over armies)")
    b.set_title("(b) Error in each side's health")
    b.set_ylabel("share of start health")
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
    fig, axes = plt.subplots(2, 2, figsize=(6.30, 4.8))
    axes = axes.ravel()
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
    axes[2].set_ylabel("one-step $R^2$ (validation)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="lower center", ncols=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "res_sparsity.pdf")


def example_battle(army="mixed", ep=None):
    T = pd.read_parquet(BASE / "trajectories.parquet")
    T = T[T.army == army]
    game = T[T.model == "game"]
    if ep is None:  # the longest of the first 20 val battles
        ep = int(game.groupby("ep").start.max().idxmax())
    g = game[game.ep == ep].sort_values("start")
    show = ["one fit", "Lanchester (game)", "neural network"]
    fig, axes = plt.subplots(1, 3, figsize=(6.30, 2.9), sharey=True)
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
    axes[0].set_ylabel("Blue's lead")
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


# ------------------------------------------------------------------ test against validation (test_eval.py)
def val_test():
    V = final_val().assign(split="val")
    T = pd.read_csv(DATA / "test2_eval" / "rollout_test2.csv")
    T = T[T.model == "main model (spread held)"].replace(
        {"split": {"test2": "test", "test2_game_red": "test_game_red"}}
    )
    D = pd.concat([V[["split", "army", "h", "lead R²" if "lead R²" in V else "margin R²"]].rename(columns={"margin R²": "lead R²"}),
                   T[["split", "army", "h", "lead R²"]]])  # fmt: skip
    sets = [
        ("val", "validation", SERIES[0], "o"),
        ("test", "second test", SERIES[1], "s"),
        ("test_game_red", "second test, the game's Red", SERIES[2], "D"),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.30, 3.09), gridspec_kw={"width_ratios": [1, 1.25]})
    for split, lab, col, mk in sets:
        g = D[D.split == split].groupby("h")["lead R²"].mean()
        a.plot(g.index, g.values, color=col, lw=2, marker=mk, ms=5, label=lab)
    a.set_xticks([1, 2, 4, 8])
    a.set_xlabel("prediction horizon (s)")
    a.set_ylabel("lead $R^2$ (mean over armies)")
    a.set_title("(a) Over the horizon")
    a.set_ylim(-0.05, 0.7)
    a.axhline(0, color="0.6", lw=0.8)
    a.grid(axis="y", color="0.9", lw=0.8)
    a.legend(frameon=False, fontsize=8, loc="lower left")
    for k, (split, _lab, col, mk) in enumerate(sets):
        g = D[(D.split == split) & (D.h == 4.0)].set_index("army")["lead R²"].reindex(ARMIES)
        b.scatter(
            g.values,
            [i + (k - 1) * 0.18 for i in range(len(ARMIES))],
            color=col,
            marker=mk,
            s=40,
            zorder=3,
            edgecolors="white",
            linewidths=0.8,
        )
    b.set_yticks(range(len(ARMIES)), [NAMES[x] for x in ARMIES])
    b.invert_yaxis()
    b.set_xlabel("lead $R^2$ at 4 s")
    b.set_xlim(0, 0.7)
    b.set_title("(b) By army, at 4 s")
    b.grid(axis="x", color="0.9", lw=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "res_val_test.pdf")


# ------------------------------------------------------------------ one battle as the model sees it (fig. 4.4)
SIDE = {"blue": "#2a78d6", "red": "#e34948"}  # categorical slots 1 and 8
MOVE = {"advance": "#eda100", "hold": "#1baf7a", "withdraw": "#6250d6"}


def example_states(army="marines"):
    import sys as _sys

    _sys.path.insert(0, str(ROOT / "experiments" / "final"))
    from one_fit_rollout import series

    S = series(army, "val")
    ep = pd.Series(S["ep"])
    length = ep.value_counts().sort_index()
    U_b, U_r = S["U_blue"], S["U_red"]
    ok = []
    for e in length.index:
        w = S["ep"] == e
        if all(U_b[w, i].any() for i in range(3)) and all(U_r[w, i].any() for i in range(3)):
            ok.append(e)
    med = length.loc[ok].median()
    e = int((length.loc[ok] - med).abs().idxmin())
    w = np.flatnonzero(S["ep"] == e)
    t = (w - w[0]) * 0.125
    fig = plt.figure(figsize=(6.30, 4.55))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.22], hspace=0.55, wspace=0.25)
    panels = [
        (gs[0, 0], "H", "(a) Health $H$", "ten full units"),
        (gs[0, 1], "A", "(b) Units alive $A$", "ten units"),
        (gs[1, 0], "c", "(c) Centre $c$ of the margins", "map units"),
        (gs[1, 1], "s", "(d) Spread $\\Delta$ of the margins", "map units"),
    ]
    for spec, key, title, unit in panels:
        ax = fig.add_subplot(spec)
        for side in ("blue", "red"):
            y = S[f"{key}_{side}_marine"][w]
            ax.plot(t, y, color=SIDE[side], lw=1.8, label=side.capitalize())
        if key == "c":
            ax.axhline(0, color="0.6", lw=0.8)
            ax.annotate(
                "in reach below 0",
                (t[-1], 0),
                xytext=(-4, -10),
                textcoords="offset points",
                ha="right",
                fontsize=7.5,
                color=MUTED,
            )
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.set_xlim(0, t[-1])
        if key == "H":
            ax.legend(frameon=False, fontsize=8)
    bars = fig.add_subplot(gs[2, :])
    names = ["advance", "hold", "withdraw"]
    for row, (_side, Um) in enumerate((("Blue", U_b), ("Red", U_r))):
        mv = Um[w].argmax(1)
        for k in range(len(w)):
            bars.barh(1 - row, 0.125, left=t[k], color=MOVE[names[mv[k]]], height=0.8, linewidth=0)
    bars.set_yticks([1, 0], ["Blue", "Red"])
    bars.set_xlim(0, t[-1])
    bars.set_xlabel("time (s)")
    bars.spines[["left"]].set_visible(False)
    bars.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MOVE[n]) for n in names]
    bars.legend(
        handles, names, frameon=False, fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -1.1)
    )
    fig.savefig(FIG / "env_example_states.pdf", bbox_inches="tight")
    print("example battle", army, e, "length", len(w) * 0.125, "s")


# ------------------------------------------------------------------ the margin state, drawn (ch. 5)
def margin_schematic():
    rho, r_wd = 5.75, 7.0
    d = np.array([4.9, 5.5, 6.3, 6.9, 7.4, 8.1, 9.2])  # distances of seven Blue units to their nearest enemy
    m = d - rho
    f, c, b = m.min(), np.median(m), m.max()
    fig, (a, bx) = plt.subplots(1, 2, figsize=(6.30, 3.00), gridspec_kw={"width_ratios": [1.25, 1]})
    a.axvspan(0, rho, color="0.93", lw=0)
    a.axvline(rho, color="0.55", lw=1, ls="--")
    a.axvline(r_wd, color="#6250d6", lw=1, ls=":")
    a.text(rho / 2, 7.6, "reach $\\rho$", ha="center", fontsize=8, color="0.35")
    a.text(r_wd + 0.08, 7.6, "withdraw radius", ha="left", fontsize=8, color="#6250d6")
    a.scatter([0] * 7, range(7), color=SIDE["red"], s=55, zorder=3)
    for k, (di, mi) in enumerate(zip(d, m, strict=True)):
        a.plot([0, di], [k, k], color="0.85", lw=0.8, zorder=1)
        a.scatter(di, k, color=SIDE["blue"], s=55, zorder=3)
        a.annotate(
            "",
            xy=(di, k + 0.32),
            xytext=(rho, k + 0.32),
            arrowprops=dict(arrowstyle="<->", color="0.25", lw=0.9),
        )
        tag = {0: ", front $f$", 3: ", centre $c$", 6: ", back $b$"}.get(k, "")
        a.text(max(di, rho) + 0.25, k, f"$m$ = {mi:+.1f}{tag}", fontsize=7.5, va="center", color="0.25")
    a.set_xlim(-0.6, 11.2)
    a.set_ylim(-0.7, 8.2)
    a.set_yticks([])
    a.spines[["left"]].set_visible(False)
    a.set_xlabel("distance to the nearest enemy (map units)")
    a.set_title("(a) Margins of seven units: distance minus reach")
    grid = np.linspace(f - 0.8, b + 0.6, 300)
    share = np.interp(grid, [f, c, b], [0, 0.5, 1], left=0, right=1)
    emp = [(m <= x).mean() for x in grid]
    bx.step(grid, emp, where="post", color="0.7", lw=1.2, label="the units")
    bx.plot(grid, share, color=SIDE["blue"], lw=2, label="read off $f$, $c$, $b$")
    bx.scatter([f, c, b], [0, 0.5, 1], color=SIDE["blue"], s=30, zorder=3)
    for x, lab, col in (
        (0.0, "in reach", "0.35"),
        (r_wd - rho, "within the\nwithdraw radius $W$", "#6250d6"),
    ):
        y = np.interp(x, [f, c, b], [0, 0.5, 1])
        bx.plot([x, x], [0, y], color=col, lw=1, ls="--")
        bx.plot([f - 0.8, x], [y, y], color=col, lw=1, ls="--")
        bx.text(f - 0.75, y + 0.03, f"{lab}: {y:.2f}", fontsize=7.5, color=col, va="bottom")
    bx.set_xlabel("margin (map units)")
    bx.set_ylabel("share of the units")
    bx.set_title("(b) Share of units below a margin")
    bx.set_xlim(f - 0.8, b + 0.6)
    bx.set_ylim(0, 1.08)
    bx.grid(axis="y", color="0.9", lw=0.8)
    bx.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "met_margins.pdf")


# ------------------------------------------------------------------ the physics check (6.1)
def physics():
    """Measured health rate against the incoming fire from the game's damage per second, per unit type (train rows)."""
    z = np.load(DATA / "one_fit" / "rows_train.npz")
    keys = pd.read_parquet(DATA / "one_fit" / "keys_train.parquet", columns=["type", "dH"])
    fire, dH, typ = z["fire"], keys.dH.to_numpy(), keys.type.to_numpy()
    fig, ax = plt.subplots(figsize=(3.91, 3.71))
    hi = np.quantile(fire, 0.995)
    edges = np.linspace(0, hi, 25)
    slopes = {}
    for t, col in zip(("marine", "marauder", "stalker"), SERIES[:3], strict=True):
        w = typ == t
        x, y = fire[w], -dH[w]
        slopes[t] = float((x * y).sum() / (x * x).sum())
        b = np.digitize(x, edges)
        mx = [x[b == k].mean() for k in range(1, len(edges)) if (b == k).sum() > 200]
        my = [y[b == k].mean() for k in range(1, len(edges)) if (b == k).sum() > 200]
        ax.plot(mx, my, "o", color=col, ms=4.5, label=f"{t}s (slope {slopes[t]:.2f})")
        ax.plot([0, hi], [0, slopes[t] * hi], color=col, lw=1, alpha=0.6)
    ax.plot([0, hi], [0, hi], color="0.2", lw=1.3, ls="--", label="the game's rule (slope 1)")
    ax.set_xlabel("incoming fire from the game's damage per second\n(full health per second)")
    ax.set_ylabel("measured loss of health\n(full health per second)")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, None)
    ax.grid(color="0.92", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "res_physics.pdf")
    print("slopes", {k: round(v, 3) for k, v in slopes.items()})


FIGURES = {
    "horizon": horizon,
    "planning": planning,
    "baselines": baselines,
    "sparsity": sparsity,
    "example": example_battle,
    "valtest": val_test,
    "states": example_states,
    "margins": margin_schematic,
    "physics": physics,
}

if __name__ == "__main__":
    import sys as _sys

    for w in _sys.argv[1:] or list(FIGURES):
        FIGURES[w]()
