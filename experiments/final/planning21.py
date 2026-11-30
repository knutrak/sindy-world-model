# ruff: noqa: E501
"""The exp21 one fit as a planner, in battles of the exp21 design (stand instead of hold, random withdraw margin).

    uv run --no-sync python experiments/final/planning21.py smoke                 1 battle per army and policy, timed
    uv run --no-sync python experiments/final/planning21.py run --n 100 [--policies ...] [--armies ...]
    uv run --no-sync python experiments/final/planning21.py analyse [--out doc.md]

Battles as exp21 (`scripts/collect_stand_final.py`: maps, samplers, full shields, 90 s limit), new seeds 68 000 000 +
20 000 x army + i (never used before; not exp21's test seeds). Red plays its own random schedule with stand for hold
and its own random withdraw margin (`MirrorRed(RandomStandSchedule)`, as in the data). Every Blue policy meets the
same battles (same units, spawn, start health, Red schedule and Red radius).

Blue policies (Blue's withdraw radius is its largest reach + a margin; 2 is the middle of the data's U[1, 3]):
    plan-<red>:h4     the exp21 one fit (physical) as the world model, re-plan every 1 s, candidate for 2 s then
                      advance/nearest to 4 s, five candidates: advance and stand x nearest/focus, withdraw/nearest
                      at margin 2; <red> is the assumption about Red's intent (keep / average,
                      `envs.planner.OneFitPlannerPolicy`), Red's radius known
    plan-<red>-r:h4   the same with the withdraw margin as a choice: withdraw/nearest at margin 1, 2 or 3
                      (seven candidates)
    fixed:<m>/<t>     one intent for the whole battle (the five candidates, withdraw at margin 2)
    random            the data's random schedule (stand for hold, random margin)
    oracle:h4         the same scheme with the real simulator as the model (copies of the game and of Red's policy),
                      five candidates
Score: final health margin (Blue minus Red, share of the side's full health at the start), and wins.
Rows: data/processed/exp21_stand/planning/<army>.csv.
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_final import TYPES  # noqa: E402  (same maps and samplers as exp21; radii are set here)
from collect_radius_rule import RandomStandSchedule  # noqa: E402
from collect_random_wd import REACH  # noqa: E402
from one_fit import ARMIES  # noqa: E402
from planning import TrueOracle, paired  # noqa: E402

from sindy_wm.envs.episode import RED_SEED_OFFSET, _set_start_health  # noqa: E402
from sindy_wm.envs.intents import IntentPolicy  # noqa: E402
from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.envs.planner import OneFitPlannerPolicy  # noqa: E402
from sindy_wm.envs.scenarios import load_map_info, make_env, walkable_bounds  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402
from sindy_wm.paths import DATA_DIR  # noqa: E402

MODEL = DATA_DIR / "processed" / "exp21_stand" / "one_fit" / "fit_rates.json"
PLAN = DATA_DIR / "processed" / "exp21_stand" / "planning"
FIRST_SEED = 68_000_000
STEP_MUL, MAX_STEPS = 2, 90 * 16 // 2
MID = 2.0
BASE = (
    ("advance", "nearest", MID),
    ("advance", "focus", MID),
    ("stand", "nearest", MID),
    ("stand", "focus", MID),
    ("withdraw", "nearest", MID),
)
WITH_RADIUS = (
    *BASE[:4],
    ("withdraw", "nearest", 1.0),
    ("withdraw", "nearest", 2.0),
    ("withdraw", "nearest", 3.0),
)
POLICIES = [
    "plan-keep:h4", "plan-keep-r:h4", "plan-average:h4", "plan-average-r:h4",
    *(f"fixed:{m}/{t}" for m, t, _ in BASE), "random", "oracle:h4",
]  # fmt: skip


def model_intent(movement, target):
    """Stand takes hold's place in the model's control vector."""
    return ("hold" if movement == "stand" else movement), target


class StandRadiusPlanner(OneFitPlannerPolicy):
    """OneFitPlannerPolicy that plays stand and lets each candidate carry its own withdraw margin.

    candidates3: (movement, target, margin) with movement in advance / stand / withdraw. The model sees stand in
    hold's column and, in each rollout, Blue's radius = reach + the candidate's margin; Red's radius is `red_radius()`.
    """

    def __init__(self, model, candidates3, reach, red_radius, **kw):
        self.candidates3, self.reach, self.red_radius = tuple(candidates3), reach, red_radius
        super().__init__(
            model,
            candidates=[model_intent(m, t) for m, t, _ in candidates3],
            withdraw_radius=reach + MID,
            **kw,
        )

    def reset(self, seed=None):
        super().reset(seed)
        self._choice = self.candidates3[0]
        self._current = IntentPolicy(
            self._choice[0], self._choice[1], withdraw_radius=self.reach + self._choice[2]
        )

    def _red_options(self):
        opts = super()._red_options()
        return [model_intent(m, t) for m, t in opts]

    def predict(self, env):
        m = len(self._red_options())
        radii = np.array([self.reach + c[2] for c in self.candidates3])
        self.model.r_wd = {"blue": np.repeat(radii, m), "red": float(self.red_radius())}
        return super().predict(env)

    def act(self, env):
        game = env.unwrapped
        if self._logger is None:
            self.live_state(env)
        if (
            self._step % max(1, round(self.replan_seconds / env.seconds_per_step)) == 0
            and game.agents
            and game.enemies
        ):
            scores = self.predict(env)
            self.log.append(scores)
            self._choice = self.candidates3[int(np.argmax(scores))]
            self._current = IntentPolicy(
                self._choice[0], self._choice[1], withdraw_radius=self.reach + self._choice[2]
            )
        self._step += 1
        return self._current.act(env)

    def setting(self):
        mv, t, r = self._choice
        return {"movement": f"{mv}@{r:g}" if mv == "withdraw" else mv, "target": t}


def seed_of(army, i):
    return FIRST_SEED + 20_000 * list(TYPES).index(army) + i


def make_policy(name, army, red_policy):
    reach = REACH[army]
    if name.startswith("fixed:"):
        return IntentPolicy(*name.split(":")[1].split("/"), withdraw_radius=reach + MID)
    if name == "random":
        return RandomStandSchedule(army)
    if name.startswith("oracle"):
        p = TrueOracle(
            commit_seconds=2.0,
            horizon_seconds=4.0,
            withdraw_radius=reach + MID,
            candidates=[c[:2] for c in BASE],
        )
        p.red = red_policy
        return p
    kind = name.split(":")[0]  # plan-keep, plan-keep-r, ...
    red = kind.split("-")[1]
    cands = WITH_RADIUS if kind.endswith("-r") else BASE
    model = OneFit.load(MODEL, ARMIES[army], {"blue": reach + MID, "red": reach + MID})

    def red_intent():
        if red_policy.policy._current is None:
            return None
        st = red_policy.policy.setting()
        return st["movement"], st["target"]

    return StandRadiusPlanner(
        model, cands, reach, red_radius=lambda: red_policy.policy.withdraw_radius,
        commit_seconds=2.0, horizon_seconds=4.0, red=red, red_intent=red_intent,
    )  # fmt: skip


def play(job):
    army, seed, name = job
    scenario, sampler, _ = TYPES[army]
    s = sampler.sample(seed, walkable_bounds(load_map_info(scenario)))
    types = getattr(s, "unit_types", None)
    env = make_env(
        scenario,
        step_mul=STEP_MUL,
        spawn=s.spawn,
        unit_counts=None if types is not None else s.unit_counts,
        unit_types=types,
    )
    env.reset(seed=seed)
    _set_start_health(env, *s.start_health, full_shields=True)
    game = env.unwrapped
    hp0 = {
        "blue": sum(u.hp + u.shield for u in game.agents.values()),
        "red": sum(u.hp + u.shield for u in game.enemies.values()),
    }
    red_policy = MirrorRed(RandomStandSchedule(army))
    policy = make_policy(name, army, red_policy)
    policy.reset(seed)
    red_policy.reset(seed + RED_SEED_OFFSET)
    t0, steps, won, chosen = time.time(), 0, False, {}
    while steps < MAX_STEPS:
        actions = policy.act(env)
        st = policy.setting()
        key = f"{st['movement']}/{st['target']}"
        chosen[key] = chosen.get(key, 0) + 1
        red_policy.apply(env)
        steps += 1
        _, _, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            won = bool(info.get("battle_won", False))
            break
    blue_hp = sum(u.hp + u.shield for u in game.agents.values())
    red_hp = sum(u.hp + u.shield for u in game.enemies.values())
    return {
        "army": army, "seed": seed, "policy": name, "won": won,
        "margin": blue_hp / hp0["blue"] - red_hp / hp0["red"],
        "red_radius": red_policy.policy.withdraw_radius, "seconds": steps * STEP_MUL / 16, "wall_s": time.time() - t0,
        "chosen": json.dumps({k: round(v / steps, 4) for k, v in chosen.items()}),
    }  # fmt: skip


def run(armies, policies, n, workers, tag=""):
    PLAN.mkdir(parents=True, exist_ok=True)
    jobs = []
    for army in armies:
        path = PLAN / f"{army}{tag}.csv"
        done = set()
        if path.exists():
            d = pd.read_csv(path)
            done = set(zip(d.seed, d.policy, strict=True))
        jobs += [
            (army, seed_of(army, i), p)
            for i in range(n)
            for p in policies
            if (seed_of(army, i), p) not in done
        ]
    jobs.sort(key=lambda j: (not j[2].startswith("oracle"), not j[2].startswith("plan")))
    print(f"{len(jobs)} battles", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(play, jobs), 1):
            path = PLAN / f"{r['army']}{tag}.csv"
            pd.DataFrame([r]).to_csv(path, mode="a", header=not path.exists(), index=False)
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)


def analyse(tag=""):
    lines = [
        "# The exp21 one fit as a planner (stand, random withdraw margin; new battles)",
        "",
        __doc__.split("\n\n", 2)[2].strip(),
        "",
    ]
    files = [p for p in sorted(PLAN.glob(f"*{tag}.csv")) if tag or "_smoke" not in p.name]
    d = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    t = d.groupby(["army", "policy"]).agg(
        battles=("seed", "size"), margin=("margin", "mean"), won=("won", "mean"), wall_s=("wall_s", "mean")
    )
    lines += ["## All policies", "", "```", t.round(3).to_string(), "```", ""]
    rows = []
    for army, g in d.groupby("army"):
        fixed = g[g.policy.str.startswith("fixed:")].groupby("policy").margin.mean()
        best = fixed.idxmax() if len(fixed) else None
        for p in sorted(x for x in g.policy.unique() if x.startswith("plan")):
            refs = [best, "random", "oracle:h4"]
            if p.endswith("-r:h4"):
                refs.insert(0, p.replace("-r:h4", ":h4"))
            for ref in refs:
                if ref is None or ref not in set(g.policy):
                    continue
                m, lo, hi, n = paired(g, p, ref)
                rows.append(
                    {
                        "army": army,
                        "planner": p,
                        "against": ref if ref != best else f"best fixed ({ref})",
                        "battles": n,
                        "margin difference": f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                    }
                )
    lines += [
        "## Paired margin differences (same battles, 95 % bootstrap over seeds; the best fixed intent is picked on the same battles)",
        "",
        "```",
        pd.DataFrame(rows).to_string(index=False),
        "```",
        "",
    ]
    # what the radius planner chose
    ch = []
    for (army, p), g in d[d.policy.str.contains("-r:")].groupby(["army", "policy"]):
        s = pd.DataFrame([json.loads(x) for x in g.chosen]).fillna(0).mean()
        ch.append({"army": army, "policy": p, **{k: round(v, 3) for k, v in s.sort_index().items()}})
    if ch:
        lines += [
            "## Share of steps per intent, radius planners",
            "",
            "```",
            pd.DataFrame(ch).fillna(0).to_string(index=False),
            "```",
            "",
        ]
    # pooled over armies
    pooled = []
    for p in sorted(x for x in d.policy.unique() if x.startswith("plan")):
        for ref in ("random", "oracle:h4", p.replace("-r:h4", ":h4") if p.endswith("-r:h4") else None):
            if ref is None:
                continue
            g = d[d.policy.isin([p, ref])].copy()
            g["seed"] = g.army + ":" + g.seed.astype(str)
            m, lo, hi, n = paired(g, p, ref)
            pooled.append(
                {
                    "planner": p,
                    "against": ref,
                    "battles": n,
                    "margin difference": f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                }
            )
    lines += [
        "## Pooled over the five armies",
        "",
        "```",
        pd.DataFrame(pooled).to_string(index=False),
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["smoke", "run", "analyse"])
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--policies", nargs="*", default=POLICIES)
    a.add_argument("--armies", nargs="*", default=list(TYPES))
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--out")
    args = a.parse_args()
    if args.what == "smoke":
        run(args.armies, args.policies, 1, args.workers, tag="_smoke")
        print(analyse("_smoke"))
        return
    if args.what == "run":
        run(args.armies, args.policies, args.n, args.workers)
        return
    text = analyse()
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
