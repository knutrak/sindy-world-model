# ruff: noqa: E501
"""The one fit against other world models on exp17 (train and val only): Lanchester's law, a neural network, dense SINDy.

    uv run --no-sync python experiments/final/baselines.py train      fit every baseline on train (saves models)
    uv run --no-sync python experiments/final/baselines.py sweep      threshold sweep (terms against one-step R²)
    uv run --no-sync python experiments/final/baselines.py rollout    8 s rollouts of every model on val
    uv run --no-sync python experiments/final/baselines.py report [--out doc.md]   tables and figures

Models, all simulated by the same code (models.one_fit.OneFit.simulate, the one fit's rules for units in reach, fire
and contact), from every 8th step of the val battles for 8 s with both sides' real intents:
  one fit             the physical one fit (fit_rates.json)
  Lanchester (game)   Lanchester's aimed-fire (square) law with the game's rates and nothing fitted: every enemy unit
                      alive fires at its damage per second (health' = -F_alive), the units alive fall in proportion
                      to the health (power 1), the positions do not change
  Lanchester (fitted) the same two terms with one fitted coefficient each (least squares on train, all armies)
  neural network      a multilayer perceptron per rate (3 x 128, SiLU) on every input the library is built from
                      (states, intents, unit statistics, incoming fire, contact, death rates), trained on 1.2 million
                      train rows; per rate only the inputs that rate's library uses; no hand-made terms
  neural network (states and intents only)
                      the same network given only the generic library's information: the six states and both
                      sides' intents (no unit statistics, fire, contact or death rates)
  dense SINDy         the generic and the challenger library with threshold 0 (every term kept, least squares)
  persistence         nothing changes
Threshold sweep: STLSQ thresholds 0 to 0.5 for the physical and generic libraries, number of terms against one-step
val R² per rate.
"""

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from one_fit import ARMIES, OUT, load_rows, r2  # noqa: E402
from one_fit_rollout import EVERY_START, HORIZONS, KMAX, persistence, score, series  # noqa: E402
from order_contact_rollout import centre_error  # noqa: E402

from sindy_wm.models import universal as U  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.models.pipeline import signed_stlsq  # noqa: E402

BASE = OUT.parent / "baselines"
SCALAR = [f.name for f in fields(U.Inputs) if f.name not in ("U_own", "U_opp")]
THRESHOLDS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.25, 0.4)


# ------------------------------------------------------------------ neural network
# inputs the network may use per rate: what that rate's SINDy library is built from. The health rate (H_rate) is the
# health target itself, and the death rates D are the alive target in another form, so they are left out where
# SINDy does not use them (health: no H_rate, no D; alive: H_rate as in the alive law, no D)
EXCLUDE = {
    "health": {"H_rate", "D_own", "D_side", "D_opp"},
    "alive": {"D_own", "D_side", "D_opp"},
    "centre": {"H_rate"},
    "spread": {"H_rate"},
}


# the raw network gets only what the generic library is built from: the six states and both sides' intents
RAW = ("H", "A", "H_opp", "A_opp", "c", "s", "focus_own", "focus_opp")


def features(X, eq, kind="full"):
    names = RAW if kind == "raw" else [n for n in SCALAR if n not in EXCLUDE[eq]]
    cols = [np.asarray(getattr(X, n), float) for n in names]
    cols += [X.U_own[:, i] for i in range(3)] + [X.U_opp[:, i] for i in range(3)]
    return np.nan_to_num(np.clip(np.column_stack(cols), -1e3, 1e3))


def train_nn(X, Y, Xv, Yv, n=1_200_000, epochs=15, seed=0, kind="full"):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(8)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Y), min(n, len(Y)), replace=False)
    nets, info, scale = {}, {}, {}
    for eq in U.EQUATIONS:
        F, Fv = features(X, eq, kind)[idx], features(Xv, eq, kind)
        mu, sd = F.mean(0), F.std(0) + 1e-9
        scale[eq] = (mu, sd)
        y, yv = Y[U.TARGET[eq]].to_numpy()[idx], Yv[U.TARGET[eq]].to_numpy()
        ym, ys = y.mean(), y.std() + 1e-9
        net = torch.nn.Sequential(
            torch.nn.Linear(F.shape[1], 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 1),
        )  # fmt: skip
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        Ft = torch.tensor((F - mu) / sd, dtype=torch.float32)
        yt = torch.tensor((y - ym) / ys, dtype=torch.float32)[:, None]
        for _ in range(epochs):
            perm = torch.randperm(len(yt))
            for b in range(0, len(yt), 4096):
                j = perm[b : b + 4096]
                loss = torch.nn.functional.mse_loss(net(Ft[j]), yt[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        with torch.no_grad():
            pv = net(torch.tensor((Fv - mu) / sd, dtype=torch.float32)).numpy()[:, 0] * ys + ym
        info[eq] = r2(yv, pv)
        nets[eq] = (net, ym, ys)
        print(f"  NN {eq}: val one-step R² {info[eq]:.3f}", flush=True)
    return {"nets": nets, "scale": scale, "kind": kind}, info


class NNFit(OneFit):
    """OneFit whose rates come from the neural networks (same rollout, rules and clipping)."""

    def __init__(self, nn, types, r_wd):
        super().__init__({}, "physical", tuple(types), dict(r_wd))
        self.nn = nn

    def rate(self, eq, X):
        import torch

        net, ym, ys = self.nn["nets"][eq]
        mu, sd = self.nn["scale"][eq]
        F = (features(X, eq, self.nn.get("kind", "full")) - mu) / sd
        with torch.no_grad():
            return net(torch.tensor(F, dtype=torch.float32)).numpy()[:, 0] * ys + ym


# ------------------------------------------------------------------ SINDy variants
def lstsq(eq, X, y, block, names=None):
    L = U.library(eq, X, block)
    names = names or list(L)
    T = np.column_stack([L[n] for n in names])
    co = np.linalg.lstsq(T, y, rcond=None)[0]
    return {"names": names, "coef": co.tolist()}


def sindy(eq, X, y, block, thr):
    L = U.library(eq, X, block)
    names = list(L)
    T = np.column_stack([L[n] for n in names])
    signs = U.SIGNS[eq] if block != "generic" else {}
    co, _ = signed_stlsq(T, y, names, thr, signs)
    return {"names": names, "coef": co.tolist()}


def predict(m, eq, block, X):
    L = U.library(eq, X, block)
    return sum(c * L[n] for n, c in zip(m["names"], m["coef"], strict=True) if c) + np.zeros(len(X))


LANCH_GAME = {"health": {"names": ["damage_alive"], "coef": [1.0]}, "alive": {"names": ["law"], "coef": [1.0]},
              "centre": {"names": [], "coef": []}, "spread": {"names": [], "coef": []}}  # fmt: skip


def train():
    import torch

    BASE.mkdir(parents=True, exist_ok=True)
    X, Y = load_rows("train")
    Xv, Yv = load_rows("val")
    out = {"Lanchester (game)": LANCH_GAME}
    lf = {eq: {"names": [], "coef": []} for eq in U.EQUATIONS}
    for eq, term in (("health", "damage_alive"), ("alive", "law")):
        lf[eq] = lstsq(eq, X, Y[U.TARGET[eq]].to_numpy(), "physical", [term])
    out["Lanchester (fitted)"] = lf
    for block in ("generic", "challenger"):
        out[f"dense SINDy ({block})"] = {
            eq: lstsq(eq, X, Y[U.TARGET[eq]].to_numpy(), block) for eq in U.EQUATIONS
        }
        print(f"  dense {block} fitted", flush=True)
    json.dump(
        {
            k: {"block": "physical" if k.startswith("Lanchester") else k.split("(")[1][:-1], "model": v}
            for k, v in out.items()
        },
        open(BASE / "models.json", "w"),
    )
    one = []
    for name, m in out.items():
        block = "physical" if name.startswith("Lanchester") else name.split("(")[1][:-1]
        for eq in U.EQUATIONS:
            y = Yv[U.TARGET[eq]].to_numpy()
            p = predict(m[eq], eq, block, Xv) if m[eq]["names"] else np.zeros(len(y))
            one.append(
                {
                    "model": name,
                    "equation": eq,
                    "terms": int(np.count_nonzero(m[eq]["coef"])),
                    "R² val": r2(y, p),
                }
            )
    t0 = time.time()
    nn, info = train_nn(X, Y, Xv, Yv)
    torch.save(nn, BASE / "nn.pt")
    one += [
        {"model": "neural network", "equation": eq, "terms": np.nan, "R² val": v} for eq, v in info.items()
    ]
    print(f"  NN trained in {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(one).to_csv(BASE / "one_step.csv", index=False)


def sweep():
    BASE.mkdir(parents=True, exist_ok=True)
    X, Y = load_rows("train")
    Xv, Yv = load_rows("val")
    rows = []
    for block in ("physical", "generic"):
        for eq in U.EQUATIONS:
            y, yv = Y[U.TARGET[eq]].to_numpy(), Yv[U.TARGET[eq]].to_numpy()
            for thr in THRESHOLDS:
                m = sindy(eq, X, y, block, thr) if thr > 0 else lstsq(eq, X, y, block)
                rows.append(
                    {
                        "block": block,
                        "equation": eq,
                        "threshold": thr,
                        "terms": int(np.count_nonzero(m["coef"])),
                        "R² val": r2(yv, predict(m, eq, block, Xv)),
                    }
                )
            print(f"  sweep {block} {eq} done", flush=True)
    pd.DataFrame(rows).to_csv(BASE / "sweep.csv", index=False)


# ------------------------------------------------------------------ rollouts
def models_for(types, r_wd):
    import torch

    one = json.load(open(OUT / "fit_rates.json"))
    ms = {"one fit": OneFit({eq: one[f"{eq}|physical"] for eq in U.EQUATIONS}, "physical", types, r_wd)}
    for name, v in json.load(open(BASE / "models.json")).items():
        ms[name] = OneFit(v["model"], v["block"], types, r_wd)
    ms["neural network"] = NNFit(torch.load(BASE / "nn.pt", weights_only=False), types, r_wd)
    if (BASE / "nn_raw.pt").exists():
        ms["neural network (states and intents only)"] = NNFit(
            torch.load(BASE / "nn_raw.pt", weights_only=False), types, r_wd
        )
    return ms


def train_raw():
    """The neural network given only the generic library's information (states and intents)."""
    import torch

    X, Y = load_rows("train")
    Xv, Yv = load_rows("val")
    nn, info = train_nn(X, Y, Xv, Yv, kind="raw")
    torch.save(nn, BASE / "nn_raw.pt")
    one = pd.read_csv(BASE / "one_step.csv")
    one = one[one.model != "neural network (states and intents only)"]
    add = [
        {"model": "neural network (states and intents only)", "equation": eq, "terms": np.nan, "R² val": v}
        for eq, v in info.items()
    ]
    pd.concat([one, pd.DataFrame(add)], ignore_index=True).to_csv(BASE / "one_step.csv", index=False)


def rollout():
    rows, traj = [], []
    for army, types in ARMIES.items():
        S = series(army)
        both = (sum(S[f"A_blue_{t}"] for t in types) > 0) & (sum(S[f"A_red_{t}"] for t in types) > 0)
        pos = np.arange(len(both)) - S["first"]
        starts = np.flatnonzero(both & (pos % EVERY_START == 0) & (np.arange(len(both)) < S["last"]))
        keys = [(s, t) for s in U.SIDES for t in types]
        idx = np.stack([np.minimum(starts + j, S["last"][starts]) for j in range(KMAX)])
        at = lambda name, st=starts, S=S: S[name][st]  # noqa: E731
        for name, m in models_for(types, S["r_wd"]).items():
            t0 = time.time()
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
                        "army": army,
                        "model": name,
                        "h": h,
                        "health error": res[h][0],
                        "margin R²": res[h][1],
                        "centre error": ce[h],
                        "blown": float(blown.mean()),
                    }
                )
            # predicted margin at every step for the example-battle figure (first 20 battles)
            keep = S["ep"][starts] < 20
            full = {s: np.maximum(S[f"full_{s}"][starts[keep]], 1e-9) for s in U.SIDES}
            for j in range(0, KMAX + 1, 2):
                hp = {
                    s: sum(out[j][(s, t)][keep] * 10 * U.full_health(t) for t in types) / full[s]
                    for s in U.SIDES
                }
                traj.append(
                    pd.DataFrame(
                        {
                            "army": army,
                            "model": name,
                            "ep": S["ep"][starts[keep]],
                            "start": starts[keep] - S["first"][starts[keep]],
                            "j": j,
                            "margin": hp["blue"] - hp["red"],
                        }
                    )
                )
            print(f"  {army}: {name} ({time.time() - t0:.0f} s, blown {blown.mean():.3f})", flush=True)
        pers = persistence(S, types, starts)
        res, _ = score(S, types, starts, pers)
        for h in HORIZONS:
            rows.append(
                {
                    "army": army,
                    "model": "persistence",
                    "h": h,
                    "health error": res[h][0],
                    "margin R²": res[h][1],
                    "centre error": np.nan,
                    "blown": 0.0,
                }
            )
        # true margin of the first 20 battles, per step
        first = S["first"]
        keep = S["ep"] < 20
        hp = {
            s: sum(S[f"H_{s}_{t}"] * 10 * U.full_health(t) for t in types) / np.maximum(S[f"full_{s}"], 1e-9)
            for s in U.SIDES
        }
        traj.append(
            pd.DataFrame(
                {
                    "army": army,
                    "model": "game",
                    "ep": S["ep"][keep],
                    "start": (np.arange(len(keep)) - first)[keep],
                    "j": 0,
                    "margin": (hp["blue"] - hp["red"])[keep],
                }
            )
        )
    pd.DataFrame(rows).to_csv(BASE / "rollout.csv", index=False)
    pd.concat(traj, ignore_index=True).to_parquet(BASE / "trajectories.parquet")


# ------------------------------------------------------------------ report
def report(out):
    one = pd.read_csv(BASE / "one_step.csv")
    R = pd.read_csv(BASE / "rollout.csv")
    sw = pd.read_csv(BASE / "sweep.csv")
    lines = [
        "# The one fit against other world models (exp17 val)",
        "",
        __doc__.split("\n\n", 2)[2].strip(),
        "",
    ]
    lines += [
        "## One-step R² on val",
        "",
        "```",
        one.pivot_table(index="model", columns="equation", values="R² val", sort=False).round(3).to_string(),
        "```",
        "",
    ]
    lines += [
        "```",
        one.pivot_table(index="model", columns="equation", values="terms", sort=False).to_string(),
        "```",
        "",
    ]
    for metric in ("margin R²", "health error", "centre error"):
        t = R.pivot_table(index="model", columns="h", values=metric, aggfunc="mean", sort=False).round(3)
        lines += [f"## {metric}, mean over the five armies", "", "```", t.to_string(), "```", ""]
        t = R[R.h == 8.0].pivot_table(index="army", columns="model", values=metric, sort=False).round(3)
        lines += [f"## {metric} at 8 s by army", "", "```", t.to_string(), "```", ""]
    lines += [
        f"Non-finite rollouts (largest share per model): {R.groupby('model').blown.max().round(4).to_dict()}",
        "",
    ]
    lines += [
        "## Threshold sweep",
        "",
        "```",
        sw.pivot_table(
            index=["block", "threshold"], columns="equation", values=["terms", "R² val"], sort=False
        )
        .round(3)
        .to_string(),
        "```",
        "",
    ]
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["train", "train_raw", "sweep", "rollout", "report"])
    a.add_argument("--out")
    args = a.parse_args()
    {
        "train": train,
        "train_raw": train_raw,
        "sweep": sweep,
        "rollout": rollout,
        "report": lambda: report(args.out),
    }[args.what]()


if __name__ == "__main__":
    main()
