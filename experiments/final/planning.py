# ruff: noqa: E501
"""The one fit as a planner (docs/final/00_protocol.md, "Planning"): new battles in the simulator, never the test seeds.

    uv run --no-sync python experiments/final/planning.py smoke                 1 battle per army, Red and policy, timed
    uv run --no-sync python experiments/final/planning.py run --n 100 [--policies ...] [--armies ...] [--red ...]
    uv run --no-sync python experiments/final/planning.py analyse [--out doc.md]

Battles as in the final dataset (`scripts/collect_final.py`: same maps, samplers, withdraw radii, full shields,
90 s limit), seeds 65 000 000 + 20 000 x army + 10 000 x Red kind (never used before). Red is played either by its
own random intent schedule (as in the data, `MirrorRed(IntentSchedule)`, its own stream) or by the game's script.
Every Blue policy meets the same battles (same seeds: same units, spawn, start health and Red schedule).

Blue policies:
    planhold-<red>:h<H>  as plan-<red>, with the spread held at its live value (amendment 4, 27_spread_check)
    plan-<red>:h<H>   the one fit (physical library) as the world model, re-plan every 1 s, candidate for 2 s then
                      advance/nearest to H s; <red> is the assumption about Red's intent (keep / average / worst,
                      `envs.planner.OneFitPlannerPolicy`); against the game's script, keep = advance/nearest
    fixed:<m>/<t>     one intent for the whole battle (the planner's five candidates)
    random            the data's random intent schedule
    oracle:h<H>       the same planning scheme with the real simulator as the model (copies of the game and of
                      Red's policy, so it also knows Red's future intents): what a perfect model would reach
    oracle-keep:h<H>  the fair oracle (added 9 Dec, report review): a copy of the game, but in the copy Red keeps
                      its current intent (read from Red's policy, as plan-keep does), so it does not know Red's
                      future intents. Splits the plan-keep vs oracle gap into model error and knowledge of Red.
                      Run against Red's random intents only (against the script it would equal oracle).
Score: final health margin (Blue minus Red, share of the side's full health at the start), and wins.
Rows: data/processed/exp17_final/planning/<army>_<red>.csv (one per seed and policy; reruns skip done rows).
"""

import argparse
import copy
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
from collect_final import TYPES  # noqa: E402
from one_fit import ARMIES, OUT  # noqa: E402

from sindy_wm.envs.episode import RED_SEED_OFFSET, _set_start_health  # noqa: E402
from sindy_wm.envs.intents import IntentPolicy, IntentSchedule  # noqa: E402
from sindy_wm.envs.mirror import MirrorRed  # noqa: E402
from sindy_wm.envs.planner import CANDIDATES, OneFitPlannerPolicy, OraclePlannerPolicy  # noqa: E402
from sindy_wm.envs.scenarios import load_map_info, make_env, walkable_bounds  # noqa: E402
from sindy_wm.models.one_fit import OneFit  # noqa: E402

PLAN = OUT.parent / "planning"
FIRST_SEED = 65_000_000
REDS = ("intents", "script")
STEP_MUL, MAX_STEPS = 2, 90 * 16 // 2
POLICIES = [
    "plan-keep:h4",
    "plan-average:h4",
    "plan-worst:h4",
    *(f"fixed:{m}/{t}" for m, t in CANDIDATES),
    "random",
    "oracle:h4",
]


def seed_of(army, red, i):
    return FIRST_SEED + 20_000 * list(TYPES).index(army) + 10_000 * REDS.index(red) + i


class TrueOracle(OraclePlannerPolicy):
    """`OraclePlannerPolicy` whose copies also play Red's policy (a copy of it, so with Red's future intents)."""

    red = None

    def _lookahead(self, env, intent):
        sim, red = copy.deepcopy(env), copy.deepcopy(self.red)
        commit = round(self.commit_seconds / env.seconds_per_step)
        steps = round(self.horizon_seconds / env.seconds_per_step)
        first = self._make(intent)
        then = IntentPolicy("advance", "nearest", withdraw_radius=self.withdraw_radius)
        for n in range(steps):
            actions = (first if n < commit else then).act(sim)
            if red is not None:
                red.apply(sim)
            _, _, terminated, truncated, _ = sim.step(actions)
            if terminated or truncated:
                break
        return self._score(sim.unwrapped)


class KeepOracle(TrueOracle):
    """The fair oracle: the copy's Red keeps its current intent, so the copy knows the game but not Red's future."""

    live_red = None

    def _lookahead(self, env, intent):
        if self.live_red is None:  # the game's script: the copy runs the script itself, as in oracle
            self.red = None
            return super()._lookahead(env, intent)
        movement, target = "advance", "nearest"
        if self.live_red.policy._current is not None:
            st = self.live_red.policy.setting()
            movement, target = st["movement"], st["target"]
        keep = IntentPolicy(movement, target, withdraw_radius=self.withdraw_radius)
        keep.reset(0)
        self.red = MirrorRed(keep)
        return super()._lookahead(env, intent)


def make_policy(name, army, wd, red_policy):
    if name.startswith("fixed:"):
        return IntentPolicy(*name.split(":")[1].split("/"), withdraw_radius=wd)
    if name == "random":
        return IntentSchedule(withdraw_radius=wd)
    kind, h = name.split(":")
    h = float(h[1:])
    if kind == "oracle":
        p = TrueOracle(commit_seconds=2.0, horizon_seconds=h, withdraw_radius=wd)
        p.red = red_policy
        return p
    if kind == "oracle-keep":
        p = KeepOracle(commit_seconds=2.0, horizon_seconds=h, withdraw_radius=wd)
        p.live_red = red_policy
        return p
    model = OneFit.load(OUT / "fit_rates.json", ARMIES[army], {"blue": wd, "red": wd})

    def red_intent():
        if red_policy is None or red_policy.policy._current is None:
            return None
        st = red_policy.policy.setting()
        return st["movement"], st["target"]

    return OneFitPlannerPolicy(
        model,
        spread="hold" if kind.startswith("planhold") else "model",
        commit_seconds=2.0,
        horizon_seconds=h,
        withdraw_radius=wd,
        red=kind.split("-")[1],
        red_intent=red_intent,
    )


def play(job):
    army, red, seed, name = job
    scenario, sampler, wd = TYPES[army]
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
    n0 = {"blue": len(game.agents), "red": len(game.enemies)}
    red_policy = MirrorRed(IntentSchedule(withdraw_radius=wd)) if red == "intents" else None
    policy = make_policy(name, army, wd, red_policy)
    policy.reset(seed)
    if red_policy is not None:
        red_policy.reset(seed + RED_SEED_OFFSET)
    t0, steps, won, chosen = time.time(), 0, False, {}
    while steps < MAX_STEPS:
        actions = policy.act(env)
        st = policy.setting()
        key = f"{st['movement']}/{st['target']}"
        chosen[key] = chosen.get(key, 0) + 1
        if red_policy is not None:
            red_policy.apply(env)
        steps += 1
        _, _, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            won = bool(info.get("battle_won", False))
            break
    blue_hp = sum(u.hp + u.shield for u in game.agents.values())
    red_hp = sum(u.hp + u.shield for u in game.enemies.values())
    return {
        "army": army,
        "red": red,
        "seed": seed,
        "policy": name,
        "won": won,
        "margin": blue_hp / hp0["blue"] - red_hp / hp0["red"],
        "blue_left": blue_hp / hp0["blue"],
        "red_left": red_hp / hp0["red"],
        "n_blue": n0["blue"],
        "n_red": n0["red"],
        "seconds": steps * STEP_MUL / 16,
        "wall_s": time.time() - t0,
        # shares of the steps each intent was played (one text column, so appended rows keep the same columns)
        "chosen": json.dumps({k: round(v / steps, 4) for k, v in chosen.items()}),
    }


def run(armies, reds, policies, n, workers, tag=""):
    PLAN.mkdir(parents=True, exist_ok=True)
    jobs = []
    for army in armies:
        for red in reds:
            path = PLAN / f"{army}_{red}{tag}.csv"
            done = set()
            if path.exists():
                d = pd.read_csv(path)
                done = set(zip(d.seed, d.policy, strict=True))
            jobs += [
                (army, red, seed_of(army, red, i), p)
                for i in range(n)
                for p in policies
                if (seed_of(army, red, i), p) not in done
            ]
    # slow policies first, so the pool ends evenly
    jobs.sort(key=lambda j: (not j[3].startswith("oracle"), not j[3].startswith("plan")))
    print(f"{len(jobs)} battles", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(play, jobs), 1):
            path = PLAN / f"{r['army']}_{r['red']}{tag}.csv"
            pd.DataFrame([r]).to_csv(path, mode="a", header=not path.exists(), index=False)
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)


def paired(d, a, b, B=2000):
    """Mean margin of a minus b over the same seeds, 95 % bootstrap interval over seeds."""
    x = d[d.policy == a].set_index("seed").margin
    y = d[d.policy == b].set_index("seed").margin
    diff = (x - y.reindex(x.index)).dropna().to_numpy()
    rng = np.random.default_rng(0)
    bs = rng.choice(diff, (B, len(diff))).mean(1)
    return diff.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), len(diff)


def analyse(tag=""):
    lines = [
        "# The one fit as a planner (new battles, not the test seeds)",
        "",
        __doc__.split("\n\n", 2)[2].strip(),
        "",
    ]
    for red in REDS:
        parts = [pd.read_csv(p) for p in sorted(PLAN.glob(f"*_{red}{tag}.csv"))]
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True)
        lines += [f"## Red: {'its own random intents' if red == 'intents' else 'the game script'}", ""]
        t = d.groupby(["army", "policy"]).agg(
            battles=("seed", "size"),
            margin=("margin", "mean"),
            won=("won", "mean"),
            wall_s=("wall_s", "mean"),
        )
        lines += ["```", t.round(3).to_string(), "```", ""]
        rows = []
        for army, g in d.groupby("army"):
            fixed = g[g.policy.str.startswith("fixed:")].groupby("policy").margin.mean()
            best = fixed.idxmax() if len(fixed) else None
            for p in sorted(g.policy.unique()):
                if not p.startswith("plan"):
                    continue
                for ref in (best, "random", "oracle:h4"):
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
            "Paired margin differences (planner minus reference, same battles, 95 % bootstrap over seeds). The best "
            "fixed intent is picked on the same battles, so it is an optimistic reference.",
            "",
            "```",
            pd.DataFrame(rows).to_string(index=False),
            "```",
            "",
        ]
    return "\n".join(lines)


def main():
    global FIRST_SEED
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["smoke", "run", "analyse"])
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--policies", nargs="*", default=POLICIES)
    a.add_argument("--armies", nargs="*", default=list(TYPES))
    a.add_argument("--red", nargs="*", default=list(REDS))
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--out")
    a.add_argument(
        "--first-seed", type=int, default=FIRST_SEED, help="65 000 000 (08_planning); 66 000 000 (27)"
    )
    a.add_argument("--tag", default="", help="file suffix, e.g. _spread_check")
    args = a.parse_args()
    FIRST_SEED = args.first_seed  # seeds go into the jobs here, in the main process
    if args.what == "smoke":
        run(args.armies, args.red, args.policies, 1, args.workers, tag="_smoke")
        print(analyse("_smoke"))
        return
    if args.what == "run":
        run(args.armies, args.red, args.policies, args.n, args.workers, tag=args.tag)
        return
    text = analyse(args.tag)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
