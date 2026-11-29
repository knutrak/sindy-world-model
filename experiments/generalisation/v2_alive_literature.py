# ruff: noqa: E501
"""Alive laws from the literature in the candidate library (plan: docs/generalisation/40_alive_literature_plan.md).

uv run --no-sync python experiments/generalisation/v2_alive_literature.py [army ...]
Train rows for the refits, val for the rollouts (the evaluation of `v2_alive_selected.evaluate`, unchanged).
Output: data/processed/generalisation/v2_alive_literature/ (equations.txt, rows.json, models.pkl).
"""

import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "generalisation"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import v2_alive_selected as V39  # noqa: E402  (sets WALK=scaled, as the frozen v2)

from sindy_wm.models.pipeline import Pipeline  # noqa: E402

OUT = V39.PROC / "generalisation" / "v2_alive_literature"
VARIANTS = {"selected": "stlsq", "literature": "stlsq_lit", "count only": "stlsq_count"}


def refit(army, own, option):
    exp, types, _ = V39.ARMIES[army]
    rows = pd.read_parquet(V39.PROC / f"{exp}_typed" / "rates_train_w9.parquet")
    sel = Pipeline(types, alive=option, **{k: getattr(own, k) for k in V39.SPEC}).fit(rows)
    d = 0.0
    for k in own.coef:
        d = max(d, max(abs(own.coef[k][n] - sel.coef[k][n]) for n in own.coef[k]))
        d = max(d, float(np.max(np.abs(np.subtract(own.p[k], sel.p[k])))))
    d = max(d, float(np.max(np.abs(own.dist_coef - sel.dist_coef))))
    for k in own.share:
        d = max(d, float(np.max(np.abs(np.subtract(own.share[k], sel.share[k])))))
    if d > 1e-9:
        raise SystemExit(f"{army} {option}: the refit changes more than the alive equation ({d:.2e})")
    return sel


def eq_line(names, ca, dropped):
    new = " ".join(f"{v:+.4f}·{n}" for n, v in zip(names, ca, strict=True) if v) or "(empty)"
    return new + (f"  (dropped for sign: {dropped})" if dropped else "")


def main(armies):
    OUT.mkdir(parents=True, exist_ok=True)
    v2 = pickle.load(open(V39.FROZEN, "rb"))
    lines, rows, models = [], [], {}
    for army in armies:
        t0 = time.time()
        own = V39.own_model(army)
        fits = {name: refit(army, own, opt) for name, opt in VARIANTS.items()}
        models[army] = fits
        lines.append(f"## {army}")
        for (s, t), (p, pf) in own.p.items():
            law = f"{p:.4f}·law" + (f" {pf:+.4f}·law*focus" if pf else "")
            lines.append(f"   {s} {t}: law (frozen) {law}   [train R² {fits['selected'].law_r2[(s, t)]:.3f}]")
            for name, m in fits.items():
                lines.append(
                    f"      {name:<11} {eq_line(*m.alive_eq[(s, t)])}   [train R² {m.alive_r2[(s, t)]:.3f}]"
                )
        lines.append(f"   refits {time.time() - t0:.0f} s")
        print("\n".join(lines[-1 - 4 * len(own.p) - 1 :]), flush=True)
        for name, m in fits.items():
            for r in V39.evaluate(army, own, m, v2):
                if r["model"] in ("own (law)", "v2 (law)") and name != "selected":
                    continue  # the law rows are the same in every variant
                r["model"] = r["model"].replace("selected", name)
                rows.append(r)
        t = pd.DataFrame([r for r in rows if r["army"] == army and r["model"].startswith("v2")])
        fmt = lambda x: f"[{x[0]:+.4f}, {x[1]:+.4f}]" if isinstance(x, tuple | list) else x  # noqa: E731
        for c in ("health 95%", "margin 95%", "alive 95%"):
            t[c] = t[c].map(fmt)
        cols = [
            "model",
            "h",
            "health error",
            "health ratio",
            "health 95%",
            "margin R²",
            "margin 95%",
            "alive error",
            "alive 95%",
            "not finite",
        ]
        with pd.option_context("display.width", 300, "display.max_columns", 30):
            print(
                t[cols].round(4).to_string(index=False), f"\n   {army} {time.time() - t0:.0f} s", flush=True
            )
    (OUT / "equations.txt").write_text("\n".join(lines) + "\n")
    json.dump(rows, open(OUT / "rows.json", "w"), indent=1, default=float)
    pickle.dump(models, open(OUT / "models.pkl", "wb"))


if __name__ == "__main__":
    main(sys.argv[1:] or ["marines", "marauders", "stalkers", "mixed", "triple"])
