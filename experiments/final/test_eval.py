# ruff: noqa: E501
"""The test sets of exp17, read once (docs/final/00_protocol.md, amendment 2).

    uv run --no-sync python experiments/final/test_eval.py

Builds the typed states of `test` (2,000 battles per army, Red with its own intents) and `test_game_red` (1,000, Red
played by the game's script; Red's intent given as advance/nearest), and evaluates the fixed shared model and the
reference models exactly as on val: rollouts from every 8th step for 8 s with the real intents (health error, lead R²,
centre error at 1, 2, 4, 8 s), 95 % bootstrap intervals by battle for the shared model and for the paired difference
with the separate fits, and one-step R² of the four rates on the test rows. Writes docs/final/24_test.md and refuses to
run again once it exists.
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
from baselines import models_for  # noqa: E402
from centre_spread_types import build  # noqa: E402
from one_fit import ARMIES, EVERY, OUT, load_rows, r2  # noqa: E402
from one_fit_rollout import (  # noqa: E402
    EVERY_START,
    HORIZONS,
    KMAX,
    fit_block,
    per_start,
    persistence,
    rollout,
    score,
)
from order_contact_rollout import centre_error  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.intent_model import add_controls  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.paths import DATA_DIR, RAW_DIR  # noqa: E402

DOC = ROOT / "docs" / "final" / "24_test.md"
RES = OUT.parent / "test_eval"
SPLITS = ("test", "test_game_red")
B = 1000


def typed_states():
    for army, types in ARMIES.items():
        subprocess.run(
            ["uv", "run", "--no-sync", "python", str(ROOT / "scripts" / "build_typed_states.py"),
             f"exp17_final/{army}", *(t.upper() for t in types), *SPLITS, "--held-out"],
            check=True,
        )  # fmt: skip


def load_typed(army, split):
    st = pd.read_parquet(DATA_DIR / "processed" / "exp17_final" / f"{army}_typed" / f"{split}.parquet")
    if "red_movement" not in st:  # the game's Red: advance/nearest (amendment 2)
        st["red_movement"], st["red_target"] = "advance", "nearest"
    return add_controls(st)


def first_dir(army, split):
    base = RAW_DIR / "exp17_final" / army
    return base / split if (base / split).exists() else sorted(base.glob(f"{split}_*"))[0]


def radii(army, split):
    m = json.load(open(first_dir(army, split) / "manifest.json"))["config"]
    blue = m["policy"]["params"]["withdraw_radius"]
    red = (m.get("red_policy") or {}).get("params", {}).get("withdraw_radius", blue)
    return {"blue": blue, "red": red}


def points(army, split, types):
    """Margin points; the test shards are built one by one (a glob for test_* would also match test_game_red)."""
    up = tuple(t.upper() for t in types)
    if split != "test":
        return build(f"exp17_final/{army}", split, up)
    parts = []
    for k in (0, 1):
        P = build(f"exp17_final/{army}", f"test_{k}", up)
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


def test_rows(army, split, st, P):
    """Rows of the four rates on the test battles (as one_fit.build_rows, every 4th step)."""
    types = ARMIES[army]
    X, Y = U.rows(st, P, types, radii(army, split))
    keep = (Y.step.to_numpy() % EVERY) == 0
    Y = Y[keep].reset_index(drop=True)
    Y["army"] = army
    return X.take(keep), Y


def boot(ps, B=B, seed=0):
    """Health error and lead R² per horizon with 95 % intervals over battles; ps from per_start."""
    rng = np.random.default_rng(seed)
    out = {}
    for h, g in ps.groupby("h"):
        eps = g.ep.unique()
        grp = {e: x for e, x in g.groupby("ep")}

        def stat(sel, grp=grp):
            d = pd.concat([grp[e] for e in sel])
            return d.err.mean(), 1 - ((d.pred - d.real) ** 2).sum() / ((d.real - d.real.mean()) ** 2).sum()

        full = stat(eps)
        bs = np.array([stat(rng.choice(eps, len(eps))) for _ in range(B)])
        out[h] = (full, np.quantile(bs, [0.025, 0.975], axis=0))
    return out


def boot_diff(a, b, B=B, seed=1):
    """Paired difference (a minus b) of lead R² per horizon, resampling battles."""
    rng = np.random.default_rng(seed)
    out = {}
    for h in HORIZONS:
        ga, gb = a[a.h == h], b[b.h == h]
        eps = ga.ep.unique()
        A = {e: x for e, x in ga.groupby("ep")}
        Bd = {e: x for e, x in gb.groupby("ep")}

        def r2l(d):
            return 1 - ((d.pred - d.real) ** 2).sum() / ((d.real - d.real.mean()) ** 2).sum()

        def diff(sel, A=A, Bd=Bd):
            return r2l(pd.concat([A[e] for e in sel])) - r2l(pd.concat([Bd[e] for e in sel]))

        bs = np.array([diff(rng.choice(eps, len(eps))) for _ in range(B)])
        out[h] = (diff(eps), np.quantile(bs, [0.025, 0.975]))
    return out


def main():
    if DOC.exists():
        raise SystemExit(f"{DOC} exists: the test sets have been read once already (protocol amendment 2)")
    RES.mkdir(parents=True, exist_ok=True)
    typed_states()
    Xtr, Ytr = load_rows("train")
    one = json.load(open(OUT / "fit_rates.json"))
    rows, onestep, boots, diffs = [], [], [], []
    for army, types in ARMIES.items():
        w = (Ytr.army == army).to_numpy()
        per_army = fit_block(Xtr.take(w), Ytr[w].reset_index(drop=True))
        for split in SPLITS:
            S, st, P = series(army, split)
            both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
            pos = np.arange(len(both)) - S["first"]
            starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
            keys = [(s, t) for s in U.SIDES for t in types]
            idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
            at = lambda name, st_=starts, S_=S: S_[name][st_]  # noqa: E731
            models = models_for(types, S["r_wd"])
            models["shared model, challenger"] = OneFit(
                {eq: one[f"{eq}|challenger"] for eq in U.EQUATIONS}, "challenger", types, S["r_wd"]
            )
            models["shared model, generic"] = OneFit(
                {eq: one[f"{eq}|generic"] for eq in U.EQUATIONS}, "generic", types, S["r_wd"]
            )
            models["separate fit per army"] = OneFit(per_army, "physical", types, S["r_wd"])
            ps_all = {}
            for name, m in models.items():
                with np.errstate(all="ignore"):
                    out, _, blown = m.simulate(
                        {k: at(f"H_{k[0]}_{k[1]}") for k in keys}, {k: at(f"A_{k[0]}_{k[1]}") for k in keys},
                        {k: at(f"c_{k[0]}_{k[1]}") for k in keys}, {k: at(f"s_{k[0]}_{k[1]}") for k in keys},
                        {s: S[f"U_{s}"][idx] for s in U.SIDES}, {s: S[f"focus_{s}"][idx] for s in U.SIDES}, KMAX,
                    )  # fmt: skip
                res, _ = score(S, types, starts, out)
                ce = centre_error(S, types, starts, m.last_c, np.ones(len(starts), bool))
                for h in HORIZONS:
                    rows.append(
                        {
                            "split": split,
                            "army": army,
                            "model": name,
                            "h": h,
                            "health error": res[h][0],
                            "lead R²": res[h][1],
                            "centre error": ce[h],
                            "blown": float(blown.mean()),
                        }
                    )
                if name in ("one fit", "separate fit per army"):
                    ps_all[name] = per_start(S, types, starts, out)
            out, _, _ = rollout(
                {eq: one[f"{eq}|physical"] for eq in U.EQUATIONS}, "physical", S, types, starts, oracle=True
            )
            res, _ = score(S, types, starts, out)
            for h in HORIZONS:
                rows.append(
                    {
                        "split": split,
                        "army": army,
                        "model": "shared model, measured positions",
                        "h": h,
                        "health error": res[h][0],
                        "lead R²": res[h][1],
                        "centre error": np.nan,
                        "blown": 0.0,
                    }
                )
            res, _ = score(S, types, starts, persistence(S, types, starts))
            for h in HORIZONS:
                rows.append(
                    {
                        "split": split,
                        "army": army,
                        "model": "persistence",
                        "h": h,
                        "health error": res[h][0],
                        "lead R²": res[h][1],
                        "centre error": np.nan,
                        "blown": 0.0,
                    }
                )
            for h, (full, ci) in boot(ps_all["one fit"]).items():
                boots.append(
                    {
                        "split": split,
                        "army": army,
                        "h": h,
                        "health error": f"{full[0]:.3f} [{ci[0][0]:.3f}, {ci[1][0]:.3f}]",
                        "lead R²": f"{full[1]:.3f} [{ci[0][1]:.3f}, {ci[1][1]:.3f}]",
                    }
                )
            for h, (d, ci) in boot_diff(ps_all["separate fit per army"], ps_all["one fit"]).items():
                diffs.append(
                    {
                        "split": split,
                        "army": army,
                        "h": h,
                        "separate minus shared, lead R²": f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]",
                    }
                )
            # one-step R² on the test rows
            X, Y = test_rows(army, split, st, P)
            for eq in U.EQUATIONS:
                mm = one[f"{eq}|physical"]
                L = U.library(eq, X, "physical")
                p = sum(c * L[n] for n, c in zip(mm["names"], mm["coef"], strict=True) if c) + np.zeros(
                    len(Y)
                )
                onestep.append(
                    {
                        "split": split,
                        "army": army,
                        "equation": eq,
                        "rows": len(Y),
                        "y": Y[U.TARGET[eq]].to_numpy(),
                        "p": p,
                    }
                )
            print(f"  {army} {split} done", flush=True)
    R = pd.DataFrame(rows).replace({"model": {"one fit": "shared model"}})
    R.to_csv(RES / "rollout_test.csv", index=False)
    lines = ["# The test sets of exp17, read once (8 Dec 2026)", "", __doc__.split("\n\n", 2)[2].strip(), ""]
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
            "### Shared model with 95 % intervals (bootstrap by battle)",
            "",
            "```",
            bt.to_string(index=False),
            "```",
            "",
        ]
        dt = pd.DataFrame([b for b in diffs if b["split"] == split]).drop(columns="split")
        lines += [
            "### Separate fit per army minus shared model, lead R², paired 95 % intervals",
            "",
            "```",
            dt.to_string(index=False),
            "```",
            "",
        ]
        os_rows = []
        for eq in U.EQUATIONS:
            sel = [o for o in onestep if o["split"] == split and o["equation"] == eq]
            y, p = np.concatenate([o["y"] for o in sel]), np.concatenate([o["p"] for o in sel])
            os_rows.append({"equation": eq, "rows": len(y), "one-step R² (shared model)": round(r2(y, p), 3)})
        lines += [
            "### One-step R² on the test rows",
            "",
            "```",
            pd.DataFrame(os_rows).to_string(index=False),
            "```",
            "",
        ]
        lines += [f"Non-finite rollouts (largest share): {d.blown.max():.4f}", ""]
    text = "\n".join(lines)
    DOC.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
