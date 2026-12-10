# ruff: noqa: E501
"""The second test sets, read once (docs/final/00_protocol.md, amendment 5).

    uv run --no-sync python experiments/final/test2_eval.py

Builds the typed states of `test2` (2,000 battles per army, Red with its own intents) and `test2_game_red` (1,000,
Red played by the game's script; Red's intent given as advance/nearest) and evaluates, as the first test: rollouts
from every 8th step for 8 s with the real intents; health error, lead R², contact arrival and centre error at 1, 2, 4,
8 s; 95 % bootstrap intervals by battle. Models, all with the frozen coefficients (fit_rates.json, physical):
the main model (the spread held at its measured start value, 16 fitted coefficients in use), the frozen model (the
spread stepped by its equation, 22) and persistence. Paired bootstrap of main minus frozen. One-step R² of the
rates on the test rows. Writes docs/final/28_test2.md and refuses to run again once it exists.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
from centre_spread_types import build  # noqa: E402
from one_fit import ARMIES, OUT, r2  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, per_start, persistence, score  # noqa: E402
from order_contact_rollout import centre_error  # noqa: E402
from test_eval import boot, boot_diff, load_typed, radii, test_rows  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.paths import RAW_DIR  # noqa: E402

DOC = ROOT / "docs" / "final" / "28_test2.md"
RES = OUT.parent / "test2_eval"
SPLITS = ("test2", "test2_game_red")
MODELS = {"main model (spread held)": "hold", "frozen model (spread equation)": "model"}


def typed_states():
    for army, types in ARMIES.items():
        subprocess.run(
            ["uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "build_typed_states.py"),
             f"exp17_final/{army}", *(t.upper() for t in types), *SPLITS, "--held-out"],
            check=True,
        )  # fmt: skip


def points(army, split, types):
    """Margin points; shards one by one (a glob for test2_* would also match test2_game_red)."""
    up = tuple(t.upper() for t in types)
    if (RAW_DIR / "exp17_final" / army / split).exists():
        return build(f"exp17_final/{army}", split, up)
    parts = []
    for k in (0, 1):
        P = build(f"exp17_final/{army}", f"{split}_{k}", up)
        P.index = P.index.set_levels(P.index.levels[0] + 1000 * k, level=0)
        parts.append(P)
    return pd.concat(parts)


def series(army, split):
    types = ARMIES[army]
    st = load_typed(army, split)
    P = points(army, split, types).reindex(st.index)
    S = {"r_wd": radii(army, split)}
    ep = st.index.get_level_values(0).to_numpy()
    n = len(st)
    S.update(ep=ep, last=pd.Series(np.arange(n)).groupby(ep).transform("max").to_numpy(),
             first=pd.Series(np.arange(n)).groupby(ep).transform("min").to_numpy())  # fmt: skip
    col = lambda name: st[name].to_numpy(float) if name in st else np.zeros(n)  # noqa: E731
    for s in U.SIDES:
        p = "" if s == "blue" else "red_"
        S[f"U_{s}"] = st[[f"{p}advance", f"{p}hold", f"{p}withdraw"]].to_numpy(float)
        S[f"focus_{s}"] = st[f"{p}focus"].to_numpy(float)
        S[f"K_{s}"] = (sum(col(f"reach_{s}_{t}") for t in types) > 0).astype(float)
        for t in types:
            S[f"H_{s}_{t}"], S[f"A_{s}_{t}"] = col(f"health_{s}_{t}"), col(f"alive_{s}_{t}")
            f_, c, b = (
                P[f"{q}_{s}_{t}"].to_numpy(float) if f"{q}_{s}_{t}" in P else np.full(n, np.nan)
                for q in "fcb"
            )
            S[f"c_{s}_{t}"], S[f"s_{s}_{t}"] = c, np.maximum(b - f_, 0)
        S[f"full_{s}"] = sum(S[f"A_{s}_{t}"][S["first"]] * 10 * U.full_health(t) for t in types)
    return S, st, P


def main():
    if DOC.exists():
        raise SystemExit(f"{DOC} exists: the second test sets have been read once already (amendment 5)")
    RES.mkdir(parents=True, exist_ok=True)
    typed_states()
    one = json.load(open(OUT / "fit_rates.json"))
    coef = {eq: one[f"{eq}|physical"] for eq in U.EQUATIONS}
    rows, arrival, boots, diffs, onestep = [], [], [], [], []
    for army, types in ARMIES.items():
        for split in SPLITS:
            S, st, P = series(army, split)
            both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
            pos = np.arange(len(both)) - S["first"]
            starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
            keys = [(s, t) for s in U.SIDES for t in types]
            idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
            at = lambda name, st_=starts, S_=S: S_[name][st_]  # noqa: E731
            ps_all = {}
            for name, mode in MODELS.items():
                m = OneFit(coef, "physical", types, S["r_wd"])
                with np.errstate(all="ignore"):
                    out, Kp, blown = m.simulate(
                        {k: at(f"H_{k[0]}_{k[1]}") for k in keys}, {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
                        {k: at(f"c_{k[0]}_{k[1]}") for k in keys}, {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
                        {s: S[f"U_{s}"][idx] for s in U.SIDES}, {s: S[f"focus_{s}"][idx] for s in U.SIDES}, KMAX,
                        spread=mode,
                    )  # fmt: skip
                res, arr = score(S, types, starts, out, Kp)
                ce = centre_error(S, types, starts, m.last_c, np.ones(len(starts), bool))
                for h in HORIZONS:
                    rows.append({"split": split, "army": army, "model": name, "h": h, "health error": res[h][0],
                                 "lead R²": res[h][1], "centre error": ce[h], "blown": float(blown.mean())})  # fmt: skip
                arrival.append({"split": split, "army": army, "model": name, "starts": arr[0],
                                "median late (s)": arr[1], "never": arr[2], "median true (s)": arr[3]})  # fmt: skip
                ps_all[name] = per_start(S, types, starts, out)
            res, _ = score(S, types, starts, persistence(S, types, starts))
            for h in HORIZONS:
                rows.append({"split": split, "army": army, "model": "persistence", "h": h, "health error": res[h][0],
                             "lead R²": res[h][1], "centre error": np.nan, "blown": 0.0})  # fmt: skip
            main_name, frozen_name = list(MODELS)
            for name in MODELS:
                for h, (full, ci) in boot(ps_all[name]).items():
                    boots.append({"split": split, "army": army, "model": name, "h": h,
                                  "health error": f"{full[0]:.3f} [{ci[0][0]:.3f}, {ci[1][0]:.3f}]",
                                  "lead R²": f"{full[1]:.3f} [{ci[0][1]:.3f}, {ci[1][1]:.3f}]"})  # fmt: skip
            for h, (d, ci) in boot_diff(ps_all[main_name], ps_all[frozen_name]).items():
                diffs.append({"split": split, "army": army, "h": h, "d": d, "lo": ci[0], "hi": ci[1],
                              "main minus frozen, lead R²": f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"})  # fmt: skip
            X, Y = test_rows(army, split, st, P)
            for eq in U.EQUATIONS:
                mm = one[f"{eq}|physical"]
                L = U.library(eq, X, "physical")
                p = sum(c * L[n] for n, c in zip(mm["names"], mm["coef"], strict=True) if c) + np.zeros(
                    len(Y)
                )
                onestep.append({"split": split, "equation": eq, "y": Y[U.TARGET[eq]].to_numpy(), "p": p})
            print(f"  {army} {split} done, {len(starts)} starts", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RES / "rollout_test2.csv", index=False)
    pd.DataFrame(arrival).to_csv(RES / "arrival.csv", index=False)
    D = pd.DataFrame(diffs)
    D.to_csv(RES / "main_minus_frozen.csv", index=False)
    lines = ["# The second test sets, read once (10 Dec 2026)", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    for split in SPLITS:
        d = R[R.split == split]
        lines += [f"## {split}", ""]
        for metric in ("lead R²", "health error", "centre error"):
            t = d.pivot_table(index="model", columns="h", values=metric, aggfunc="mean", sort=False).round(3)
            lines += [f"### {metric}, mean over the five armies", "", "```", t.to_string(), "```", ""]
            t = (
                d[d.h.isin([4.0, 8.0])]
                .pivot_table(index="army", columns=["h", "model"], values=metric, sort=False)
                .round(3)
            )
            lines += [f"### {metric} at 4 and 8 s by army", "", "```", t.to_string(), "```", ""]
        bt = pd.DataFrame([b for b in boots if b["split"] == split]).drop(columns="split")
        lines += [
            "### With 95 % intervals (bootstrap by battle)",
            "",
            "```",
            bt.to_string(index=False),
            "```",
            "",
        ]
        dt = D[D.split == split][["army", "h", "main minus frozen, lead R²"]]
        lines += [
            "### Main minus frozen model, lead R², paired 95 % intervals",
            "",
            "```",
            dt.to_string(index=False),
            "```",
            "",
        ]
        at_ = pd.DataFrame([a for a in arrival if a["split"] == split]).drop(columns="split").round(2)
        lines += [
            "### Contact arrival (median predicted minus true)",
            "",
            "```",
            at_.to_string(index=False),
            "```",
            "",
        ]
        os_rows = []
        for eq in U.EQUATIONS:
            sel = [o for o in onestep if o["split"] == split and o["equation"] == eq]
            y, p = np.concatenate([o["y"] for o in sel]), np.concatenate([o["p"] for o in sel])
            os_rows.append({"equation": eq, "rows": len(y), "one-step R²": round(r2(y, p), 3)})
        lines += [
            "### One-step R² on the test rows",
            "",
            "```",
            pd.DataFrame(os_rows).to_string(index=False),
            "```",
            "",
        ]
        lines += [f"Non-finite rollouts (largest share): {d.blown.max():.4f}", ""]
    t2 = R[R.split == "test2"].groupby(["model", "h"])["lead R²"].mean().unstack()
    dd = D[D.split == "test2"]
    ok = {h: int((dd[dd.h == h].hi >= 0).sum()) for h in (4.0, 8.0)}
    m_, f_ = list(MODELS)
    h4 = all(t2.loc[m_, h] >= t2.loc[f_, h] for h in (4.0, 8.0)) and all(v >= 4 for v in ok.values())
    lines += ["## Rule H4 (amendment 5)", "",
              f"Mean lead R² on test2, main vs frozen: 4 s {t2.loc[m_, 4.0]:.3f} vs {t2.loc[f_, 4.0]:.3f}; "
              f"8 s {t2.loc[m_, 8.0]:.3f} vs {t2.loc[f_, 8.0]:.3f}. Armies whose paired interval is not entirely "
              f"below 0: {ok[4.0]} of 5 at 4 s, {ok[8.0]} of 5 at 8 s. **H4 {'passes' if h4 else 'fails'}.**", ""]  # fmt: skip
    text = "\n".join(lines)
    DOC.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
