# ruff: noqa: E501
"""How well does a model that knows the withdraw radius predict at each margin? exp19, train and val only.

    uv run --no-sync python experiments/final/radius_sensitivity.py [--out doc.md]

exp19 is the exp17 design (hold) with each side's withdraw radius = largest reach + a margin drawn per battle from
U[1, 3]. One model (physical block, all four rates, one-fit thresholds and sign rule) is fitted on exp19 train and
rolled out on exp19 val from every 8th step (models.one_fit.OneFit.simulate, each side's own radius). The errors are
scored per side and grouped by that side's margin: centre error (mean absolute error of the side's centres, map
units) and health error (side health as a share of its start health), at 4 and 8 s, for all starts and for starts
where the side withdraws at some point within the horizon. 95 % intervals: bootstrap over battles.
Figure: docs/final/21_radius_sensitivity.png.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))
import exp21_one_fit as E  # noqa: E402
import radius_rule as R  # noqa: E402
from collect_random_wd import REACH  # noqa: E402
from collect_random_wd import SPLITS as SPLITS19  # noqa: E402
from one_fit import ARMIES  # noqa: E402
from one_fit_rollout import EVERY_START, KMAX, hp_share  # noqa: E402
from withdraw_shape import load19  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import DT  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402

E.EXP, E.SPLITS21 = "exp19_random_wd", SPLITS19  # reuse exp21's series builder on exp19 (same seed rule)
HS = (4.0, 8.0)
EDGES = (1.0, 1.5, 2.0, 2.5, 3.0001)
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (dataviz reference palette)
FIG = ROOT / "docs" / "final" / "21_radius_sensitivity.png"


def per_side(model, army):
    types = ARMIES[army]
    S = E.series21(army)
    both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
    pos = np.arange(len(both)) - S["first"]
    starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
    keys = [(s, t) for s in U.SIDES for t in types]
    idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
    m = OneFit(model, "physical", types, {s: S[f"r_wd_{s}"][starts] for s in U.SIDES})
    at = lambda name: S[name][starts]  # noqa: E731
    out, _, _ = m.simulate(
        {k: at(f"H_{k[0]}_{k[1]}") for k in keys}, {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
        {k: at(f"c_{k[0]}_{k[1]}") for k in keys}, {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
        {s: S[f"U_{s}"][idx] for s in U.SIDES}, {s: S[f"focus_{s}"][idx] for s in U.SIDES}, KMAX,
    )  # fmt: skip
    rows = []
    for h in HS:
        kk = round(h / DT)
        ok = starts + kk <= S["last"][starts]
        end = np.minimum(starts + kk, S["last"][starts])
        for s in U.SIDES:
            full = np.maximum(S[f"full_{s}"][starts], 1e-9)
            tr = hp_share(S, {k: S[f"H_{k[0]}_{k[1]}"][end] for k in keys}, s, types) / full
            pr = hp_share(S, out[kk], s, types) / full
            errs, n, pers = np.zeros(len(starts)), np.zeros(len(starts)), np.zeros(len(starts))
            for t in types:
                true = S[f"c_{s}_{t}"][end]
                good = np.isfinite(true) & (S[f"A_{s}_{t}"][end] > 0)
                errs += np.where(good, np.abs(m.last_c[kk][(s, t)] - np.nan_to_num(true)), 0)
                c0 = np.nan_to_num(S[f"c_{s}_{t}"][starts], nan=20.0)
                pers += np.where(good, np.abs(c0 - np.nan_to_num(true)), 0)
                n += good
            wd = (
                (S[f"U_{s}"][idx[:kk]][:, :, 2] == 1).any(axis=0)
                if kk <= KMAX
                else np.zeros(len(starts), bool)
            )
            rows.append(pd.DataFrame({
                "army": army, "ep": S["ep"][starts], "h": h, "side": s, "margin": S[f"r_wd_{s}"][starts] - REACH[army],
                "withdraws": wd, "health error": np.abs(pr - tr), "centre error": np.where(n > 0, errs / np.maximum(n, 1), np.nan),
                "centre persistence": np.where(n > 0, pers / np.maximum(n, 1), np.nan),
            })[ok])  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def binned(d, metric, B=500):
    d = d.dropna(subset=[metric]).copy()
    d["bin"] = pd.cut(d.margin, EDGES, right=False)
    d["battle"] = d.army + ":" + d.ep.astype(str)
    rng = np.random.default_rng(0)
    out = []
    for b, g in d.groupby("bin", observed=True):
        per = g.groupby("battle")[metric].agg(["sum", "size"])
        boot = []
        for _ in range(B):
            k = rng.integers(0, len(per), len(per))
            boot.append(per["sum"].to_numpy()[k].sum() / per["size"].to_numpy()[k].sum())
        out.append({"bin": f"{b.left:.1f}-{min(b.right, 3.0):.1f}", "mid": (b.left + min(b.right, 3.0)) / 2, "rows": len(g),
                    "mean": g[metric].mean(), "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975)})  # fmt: skip
    return pd.DataFrame(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    args = a.parse_args()
    X, Y = load19("train")
    model = R.fit_all(X, Y)
    del X, Y
    D = pd.concat([per_side(model, army) for army in ARMIES], ignore_index=True)
    lines = [
        "# Withdraw margin: rollout error by margin (exp19)",
        "",
        __doc__.split("\n\n", 2)[2].strip(),
        "",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True)
    for ax, metric, unit in zip(
        axes, ("centre error", "health error"), ("map units", "share of start health"), strict=True
    ):
        for subset, col, lab in (
            ("all", BLUE, "all starts"),
            ("withdraws", ORANGE, "side withdraws within 8 s"),
        ):
            g = D[(D.h == 8.0) & ((D.withdraws) if subset == "withdraws" else True)]
            b = binned(g, metric)
            ax.errorbar(
                b.mid,
                b["mean"],
                yerr=[b["mean"] - b.lo, b.hi - b["mean"]],
                color=col,
                lw=2,
                marker="o",
                ms=6,
                capsize=0,
                label=lab,
            )
        ax.set_title(f"{metric.capitalize()} at 8 s", fontsize=10, loc="left")
        ax.set_ylabel(unit, fontsize=9)
        ax.set_xlabel("withdraw margin beyond the reach (map units)", fontsize=9)
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0.9, 3.1)
        ax.set_ylim(0, None)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    for h in HS:
        for metric in ("centre error", "health error"):
            for subset in ("all", "withdraws"):
                g = D[(D.h == h) & ((D.withdraws) if subset == "withdraws" else True)]
                b = binned(g, metric).round(4)
                lines += [
                    f"## {metric} at {h:g} s, {'all starts' if subset == 'all' else 'starts where the side withdraws'}",
                    "",
                    *R.md(b.drop(columns="mid")),
                    "",
                ]
    for subset in ("all", "withdraws"):
        g = D[(D.h == 8.0) & ((D.withdraws) if subset == "withdraws" else True)].dropna(
            subset=["centre error"]
        )
        g = g.assign(bin=pd.cut(g.margin, EDGES, right=False))
        t = g.groupby("bin", observed=True)[["centre error", "centre persistence"]].mean()
        t["model / persistence"] = t["centre error"] / t["centre persistence"]
        label = "all starts" if subset == "all" else "side withdraws"
        lines += [
            f"## Centre error at 8 s against persistence (centre kept at its start value), {label}",
            "",
            "```",
            t.round(3).to_string(),
            "```",
            "",
        ]
    by_army = (
        D[D.h == 8.0]
        .assign(bin=lambda x: pd.cut(x.margin, EDGES, right=False))
        .pivot_table(index="army", columns="bin", values="centre error", observed=True)
        .round(3)
    )
    lines += [
        "## Centre error at 8 s by army and margin (all starts)",
        "",
        "```",
        by_army.to_string(),
        "```",
        "",
    ]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
