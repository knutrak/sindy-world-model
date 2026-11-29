# ruff: noqa: E501, E731, B905
"""Small test of v2 with Red playing its own intents (marines only; prototype, not the frozen pipeline).

    uv run --no-sync python experiments/final/red_intents_test.py <dir with collected datasets d*> [--out doc.md]

Typed states with both sides' intents, margin points, a symmetric candidate library (each side's own and the
enemy's intents) against the Blue-only library of the frozen v2, Euler rollouts of health, alive, centre and spread
for both sides, and symmetry checks (Blue against Red coefficients and errors). Battles split 75 / 25 by episode.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))
sys.path.insert(0, str(ROOT / "experiments" / "checks"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_typed_states import INTENT_COLS, MAX_REACH  # noqa: E402
from centre_spread import contact  # noqa: E402
from centre_spread_types import margin_points  # noqa: E402
from three_distances import interp_share  # noqa: E402

from sindy_wm.io import storage  # noqa: E402
from sindy_wm.models.intent_model import DT, add_controls, stlsq  # noqa: E402
from sindy_wm.states.typed import load_typed_states, unit_stats  # noqa: E402

T, SG, THR = "marine", 9, 0.05
V = unit_stats("MARINE")["speed"]
SIDES = ("blue", "red")
OPP = {"blue": "red", "red": "blue"}
MV = ("advance", "hold", "withdraw")
HORIZONS = (1.0, 2.0, 4.0, 8.0)


def _one(job):
    d, off = job
    st = load_typed_states(d, ("MARINE",), max_reach=MAX_REACH)
    c = storage.load_controls(d).set_index(["episode_idx", "step"])
    cols = [x for x in INTENT_COLS if x in c]
    st = st.join(c[cols])
    st[cols] = st.groupby(level="episode_idx")[cols].ffill().bfill()
    snaps = storage.load_snapshots(d, storage.load_episode_index(d)["episode_idx"].tolist())
    pts = []
    for ep, g in snaps.groupby("episode_idx"):
        p = margin_points(g, ("MARINE",))
        p["episode_idx"] = ep
        pts.append(p.reset_index().set_index(["episode_idx", "step"]))
    st = st.join(pd.concat(pts))
    st.index = st.index.set_levels(st.index.levels[0] + off, level=0)
    return st


def build(root):
    dirs = sorted(Path(root).glob("d*"))
    with Pool(8) as pool:
        st = pd.concat(pool.map(_one, [(d, 10_000 * i) for i, d in enumerate(dirs)]))
    return add_controls(st)


def u(g, side, prefix_own):
    """Movement indicators (n, 3) and focus for a side: Blue's columns, or Red's red_* columns."""
    p = "" if side == "blue" else "red_"
    return g[[f"{p}{m}" for m in MV]].to_numpy(float), g[f"{p}focus"].to_numpy(float)


def lib_c(c, Uo, Ue, ct, Do, Dp, sym):
    g = ndtr(c / 0.3)
    if sym:  # own and enemy intents: own walking at own speed, enemy walking at enemy speed
        L = {f"own_{m}": Uo[:, i] * V * g for i, m in enumerate(MV)}
        L |= {f"enemy_{m}": Ue[:, i] * V * g for i, m in enumerate(MV)}
        L["own_wd*out"], L["enemy_wd*out"] = Uo[:, 2] * (1 - g), Ue[:, 2] * (1 - g)
    else:  # the frozen v2: only Blue's intents (Ub), closing speeds as for a scripted Red
        L = {f"walk_{m}": Uo[:, i] * g for i, m in enumerate(MV)}
        L["wd*out"] = Uo[:, 2] * (1 - g)
    L["contact"], L["contact*c"], L["D_own"], L["D_opp"] = ct, ct * c, Do, Dp
    return L


def lib_s(s, Uo, Ue, ct, Do, Dp, sym):
    L = {"contact": ct, "contact*s": ct * s, "s": s, "1": np.ones_like(s)}
    L |= {f"own_{m}*contact": Uo[:, i] * ct for i, m in enumerate(MV)}
    if sym:
        L |= {f"enemy_{m}*contact": Ue[:, i] * ct for i, m in enumerate(MV)}
    L["D_own"], L["D_opp"] = Do, Dp
    return L


def blue_only_controls(g, side):
    """The frozen v2's inputs: Blue's intents in both sides' equations; Red's walk scaled by its speed rule."""
    Ub, _ = u(g, "blue", True)
    # closing speeds of the frozen v2 (scripted Red always walks); for marines the same for both sides
    Vb = np.column_stack([np.full(len(g), 2 * V), np.full(len(g), V), np.full(len(g), V)])
    return Ub * Vb


def rows(st, eps):
    """Per side: measured states and rates on the steps where both sides are alive (as in the v2 fit)."""
    out = {s: [] for s in SIDES}
    lnrate = lambda a: -savgol_filter(np.log(np.maximum(a, 1e-3)), SG, 2, deriv=1, delta=DT)
    for ep, g in st[st.index.get_level_values(0).isin(eps)].groupby(level=0, sort=False):
        if len(g) < SG + 2:
            continue
        A = {s: g[f"alive_{s}_{T}"].to_numpy(float) for s in SIDES}
        both = (A["blue"] > 0) & (A["red"] > 0)
        ok = np.convolve(~both, np.ones(SG), "same") == 0
        ok[: SG // 2] = ok[-(SG // 2) :] = False
        D = {s: lnrate(A[s]) for s in SIDES}
        for s in SIDES:
            o = OPP[s]
            H = g[f"health_{s}_{T}"].to_numpy(float)
            f, c, b = (g[f"{q}_{s}_{T}"].to_numpy(float) for q in "fcb")
            sp = np.maximum(b - f, 0)
            fin = ok & np.isfinite(c) & np.isfinite(sp)
            if fin.sum() < 3:
                continue
            Uo, fo = u(g, s, True)
            Ue, fe = u(g, o, True)
            rate = lambda x: savgol_filter(np.nan_to_num(x), SG, 2, deriv=1, delta=DT)
            d = pd.DataFrame(
                {
                    "ep": ep,
                    "H": H,
                    "dH": rate(H),
                    "dlnA": -D[s],
                    "dlnH": rate(np.log(np.maximum(H, 1e-3))),
                    "N_opp": g[f"reach_{o}_{T}"].to_numpy(float),
                    "wd_opp": Ue[:, 2],
                    "focus_opp": fe,
                    "f": f,
                    "c": c,
                    "s": sp,
                    "dc": rate(c),
                    "ds": rate(sp),
                    "Do": D[s],
                    "Dp": D[o],
                }
            )
            d[[f"uo_{m}" for m in MV]] = Uo
            d[[f"ue_{m}" for m in MV]] = Ue
            d[[f"vb_{m}" for m in MV]] = blue_only_controls(g, s)
            out[s].append(d[fin])
    return {s: pd.concat(v) for s, v in out.items()}


def fit(R, sym):
    model = {}
    for s in SIDES:
        d = R[s]
        # the enemy does not shoot while withdrawing; the frozen v2 assumed Red always shoots
        x = d.N_opp * (1 - d.wd_opp) if (sym or s == "red") else d.N_opp
        k = float((x @ d.dH) / (x @ x))
        Xa = np.column_stack([d.dlnH, d.dlnH * d.focus_opp])
        p = np.linalg.lstsq(Xa, d.dlnA, rcond=None)[0]
        w = d.s > 0.05
        alpha = float(np.median((d.c[w] - d.f[w]) / d.s[w]))
        ct = contact(d.c - alpha * d.s).to_numpy()
        Uo = d[[f"uo_{m}" for m in MV]].to_numpy()
        Ue = d[[f"ue_{m}" for m in MV]].to_numpy()
        if not sym:
            Uo = d[[f"vb_{m}" for m in MV]].to_numpy()
        eqs = {}
        for q, L, y in (
            ("c", lib_c(d.c.to_numpy(), Uo, Ue, ct, d.Do.to_numpy(), d.Dp.to_numpy(), sym), d.dc.to_numpy()),
            ("s", lib_s(d.s.to_numpy(), Uo, Ue, ct, d.Do.to_numpy(), d.Dp.to_numpy(), sym), d.ds.to_numpy()),
        ):
            names = list(L)
            Th = np.column_stack(list(L.values()))
            co = stlsq(Th, y, THR)
            eqs[q] = (names, co, float(1 - ((y - Th @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        model[s] = {"k": k, "p": p, "alpha": alpha, "eqs": eqs}
    return model


def rollout(model, st, eps, sym, oracle=False):
    """Euler rollouts from every 8th step, both sides' intents from the data. Returns predicted and true
    health per side at each horizon."""
    K = round(max(HORIZONS) / DT)
    out = []
    for ep, g in st[st.index.get_level_values(0).isin(eps)].groupby(level=0, sort=False):
        n = len(g)
        H0 = {s: g[f"health_{s}_{T}"].to_numpy(float) for s in SIDES}
        A0 = {s: g[f"alive_{s}_{T}"].to_numpy(float) for s in SIDES}
        P = {s: {q: g[f"{q}_{s}_{T}"].to_numpy(float) for q in "fcb"} for s in SIDES}
        N0 = {s: g[f"reach_{s}_{T}"].to_numpy(float) for s in SIDES}
        U = {s: u(g, s, True) for s in SIDES}
        for k0 in range(0, n - 8, 8):
            if not (A0["blue"][k0] > 0 and A0["red"][k0] > 0) or not np.isfinite(
                P["blue"]["c"][k0] + P["red"]["c"][k0]
            ):
                continue
            H = {s: H0[s][k0] for s in SIDES}
            A = {s: A0[s][k0] for s in SIDES}
            c = {s: P[s]["c"][k0] for s in SIDES}
            sp = {s: max(P[s]["b"][k0] - P[s]["f"][k0], 0) for s in SIDES}
            off = {}
            pred = {0: dict(H)}
            Aprev = dict(A)
            for j in range(K):
                k = min(k0 + j, n - 1)
                N = {}
                for s in SIDES:
                    al = model[s]["alpha"]
                    if oracle:
                        N[s] = N0[s][k]
                        continue
                    sh = float(
                        interp_share(
                            np.array([c[s] - al * sp[s]]),
                            np.array([c[s]]),
                            np.array([c[s] + (1 - al) * sp[s]]),
                            np.array([10 * A[s]]),
                        )[0]
                    )
                    if j == 0:
                        off[s] = (N0[s][k0] / A[s] - sh) if A[s] > 1e-9 else 0.0
                    N[s] = A[s] * float(np.clip(sh + off[s] * np.exp(-j * DT), 0, 1))
                D = {s: -(np.log(max(A[s], 1e-3)) - np.log(max(Aprev[s], 1e-3))) / DT for s in SIDES}
                Aprev = dict(A)
                new = {}
                for s in SIDES:
                    o, m = OPP[s], model[s]
                    Uo = U[s][0][k]
                    Ue, fe = U[o][0][k], U[o][1][k]
                    # the enemy does not shoot while withdrawing; the frozen v2 assumed Red always shoots
                    fire = N[o] * (1 - Ue[2]) if (sym or s == "red") else N[o]
                    Hn = max(H[s] + DT * m["k"] * fire, 0.0)  # k < 0
                    p = m["p"][0] + m["p"][1] * fe
                    An = A[s] * (Hn / H[s]) ** p if H[s] > 1e-9 and Hn > 0 else 0.0
                    ct = float(contact(np.array([c[s] - m["alpha"] * sp[s]]))[0])
                    uo = Uo[None]
                    ue = Ue[None]
                    if not sym:
                        uo = blue_only_controls(g.iloc[[k]], s)
                    Lc = lib_c(
                        np.array([c[s]]), uo, ue, np.array([ct]), np.array([D[s]]), np.array([D[o]]), sym
                    )
                    Ls = lib_s(
                        np.array([sp[s]]), uo, ue, np.array([ct]), np.array([D[s]]), np.array([D[o]]), sym
                    )
                    (nc, cc, _), (ns, cs, _) = m["eqs"]["c"], m["eqs"]["s"]
                    cn = c[s] + DT * sum(v * Lc[q][0] for q, v in zip(nc, cc) if v)
                    sn = max(sp[s] + DT * sum(v * Ls[q][0] for q, v in zip(ns, cs) if v), 0.0)
                    new[s] = (Hn, An, cn, sn)
                for s in SIDES:
                    H[s], A[s], c[s], sp[s] = new[s]
                pred[j + 1] = dict(H)
            for h in HORIZONS:
                kk = round(h / DT)
                if k0 + kk >= n:
                    continue
                out.append(
                    {
                        "ep": ep,
                        "h": h,
                        **{f"pred_{s}": pred[kk][s] for s in SIDES},
                        **{f"true_{s}": H0[s][k0 + kk] for s in SIDES},
                        **{f"start_{s}": H0[s][k0] for s in SIDES},
                    }
                )
    return pd.DataFrame(out)


def score(r):
    rows_ = []
    for h, d in r.groupby("h"):
        real = (d.true_blue - d.true_red) - (d.start_blue - d.start_red)
        pred = (d.pred_blue - d.pred_red) - (d.start_blue - d.start_red)
        rows_.append(
            {
                "h": h,
                "starts": len(d),
                "health error Blue": float(np.abs(d.pred_blue - d.true_blue).mean()),
                "health error Red": float(np.abs(d.pred_red - d.true_red).mean()),
                "margin R²": float(1 - ((pred - real) ** 2).sum() / ((real - real.mean()) ** 2).sum()),
            }
        )
    return pd.DataFrame(rows_).set_index("h")


def show(model):
    lines = []
    for s in SIDES:
        m = model[s]
        lines.append(
            f"{s}: health k {m['k']:+.4f}; alive p {m['p'][0]:.3f} + {m['p'][1]:.3f}·focus_enemy; α {m['alpha']:.3f}"
        )
        for q in "cs":
            names, co, r2 = m["eqs"][q]
            lines.append(
                f"   {q}' = "
                + " ".join(f"{v:+.3f}·{n}" for n, v in zip(names, co) if v)
                + f"   [R² {r2:.2f}, {int(np.count_nonzero(co))} terms]"
            )
    return "\n".join(lines)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("root")
    a.add_argument("--out")
    args = a.parse_args()
    cache = Path(args.root) / "typed_with_points.parquet"
    st = pd.read_parquet(cache) if cache.exists() else build(args.root)
    if not cache.exists():
        st.to_parquet(cache)
    eps = np.array(sorted(st.index.get_level_values(0).unique()))
    rng = np.random.default_rng(0)
    va = set(rng.choice(eps, len(eps) // 4, replace=False))
    tr = [e for e in eps if e not in va]
    va = sorted(va)
    check = (st[f"in_red_{T}"] / 10 - st[f"reach_red_{T}"]).abs().max()
    R = rows(st, tr)
    lines = [
        "# v2 with Red's own intents: small test (marines, prototype)",
        "",
        f"Battles: {len(eps)} (train {len(tr)}, val {len(va)}). Control columns in the typed states: "
        + ", ".join(
            c
            for c in st.columns
            if c.startswith("red_") and c in ("red_advance", "red_hold", "red_withdraw", "red_focus")
        )
        + f". Margin-point count check against typed reach: largest difference {check:.3f}.",
        "",
    ]
    res = {}
    for name, sym in (("symmetric library", True), ("Blue-only library (frozen v2 inputs)", False)):
        m = fit(R, sym)
        lines += [f"## {name}", "", "```", show(m), "```", ""]
        res[name] = score(rollout(m, st, va, sym))
        lines += ["Rollout on val:", "", "```", res[name].round(3).to_string(), "```", ""]
    orc = score(rollout(fit(R, True), st, va, True, oracle=True))
    lines += [
        "## Oracle (measured units in reach, symmetric health and alive)",
        "",
        "```",
        orc.round(3).to_string(),
        "```",
        "",
    ]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
