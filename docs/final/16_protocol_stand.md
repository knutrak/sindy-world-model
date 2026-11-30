# Stand instead of hold (exp21): protocol (30 Nov 2026)

Decided by Knut on 30 Nov, after the paired checks of the day (docs/final/09-15). Written before any exp21 battle
is played; changes after this are added as dated amendments.

## Why

Hold differs from advance only before contact: once any unit of a side can be ordered to attack (6 map units, centre
to centre), the whole side walks and chases like advance. In the one fit it gets almost no term of its own
(walk_*_hold -0.08, physics -1), and its contact sits at the order limit rather than the reach (a 0.25 gap for marines,
docs/final/12-14). Stand (`envs.intents`, added for the planning experiments) never walks: a unit attacks an enemy
inside its own attack reach, otherwise it stands still. A re-planning planner can still play "wait, then attack" as
stand followed by advance. The withdraw radius was scaled by the weapon reach (7 / 8.67 / 8.83 / 8), although the cap
of 6 sets the reach of marauders and stalkers (docs/final/09-11).

## What changes from exp17 (everything else is exp17: docs/final/00_protocol.md with its amendments)

1. **Stand in place of hold**, on both sides. The schedule draws advance / hold / withdraw with weights 0.5 / 0.3 /
   0.2 exactly as before, and every hold segment is played as stand (`scripts/collect_stand.py: StandSchedule`).
   The controls record the movement as "stand"; in the model stand takes hold's place in the control vector.
2. **One withdraw rule for every army:** the radius is the army's largest reach + 1.25 (the marines' margin in exp17):
   7.0 for marines, 7.25 for marauders, stalkers, mixed and three types. Same radius for both sides.
3. New seeds (never used before): train 67 100 000, val 67 200 000, test 67 300 000, test against the game's Red
   67 400 000; + 20,000 × army type + 1,000 × shard, as in exp17.

Samplers, scenarios, army sizes (Red 6-18), full shields, Red with its own independent intents, 0.125 s steps,
90 s limit: as exp17.

## Splits (per army type, as exp17)

| split | battles | Red |
|---|---|---|
| train | 6,000 (6 shards) | its own intents (stand for hold) |
| val | 1,000 | its own intents |
| test | 2,000 (2 shards) | its own intents |
| test_game_red | 1,000 | the game's scripted Red (Blue plays stand for hold) |

Data: `data/raw/exp21_stand/<army>/<split>[_<shard>]`, script `scripts/collect_stand_final.py`.

## Use

- Train and val only until a decision is written here: after the val results, Knut decides whether the exp21 model
  replaces the exp17 one fit as the final model, or stays a comparison in the discussion.
- The test splits are collected now but not built into states or looked at before that decision
  (`build_typed_states.py` refuses test sets without `--held-out`). If exp21 becomes the final model, its test is
  checked once, with the same scores as the exp17 test. If it does not, the exp21 test is not used.
- The fit follows the one fit (physical, challenger and generic blocks; same thresholds and sign rule), with stand in
  hold's column. Physics for the hold terms is then 0 (a standing side never walks).

## Amendment 1 (30 Nov, before any exp21 battle was kept)

The first exp21 run (radius = largest reach + 1.25) was stopped after about 15 minutes, with no split finished, and
its partial data deleted: in the paired exp18 test that margin made the centre rate clearly harder to predict
(val R² 0.354 -> 0.270). The radius rule is now chosen by a short paired test under stand (exp22,
`scripts/collect_radius_rule.py`, `experiments/final/radius_rule.py`, docs/final/17_radius_rule.md) between
  fixed    largest reach + 2.5 for every army, and
  random   largest reach + U[1, 3] per battle and side (as exp19),
with exp20 (stand, exp17's radii) as reference. Decision rule, fixed before the exp22 data exist: the rule with the
lower 8 s rollout centre error on val, averaged over the five armies, then the lower health error; if fixed and
random are within 3 % on the centre error, random, because it also supports a planner that varies the radius.
exp21 is then collected with the chosen rule; everything else in this protocol stands.

## Amendment 2 (30 Nov): the radius rule

The paired test under stand (docs/final/17_radius_rule.md; 2,500 train + 1,000 val battles per rule on the exp17
seeds) gave, averaged over the five armies at 8 s on val: centre error random 0.465, fixed 0.490 (per army, for
reference, 0.467); health error 0.048 / 0.059 (0.047); margin R² 0.504 / 0.454 (0.492). Random has the lower centre
error by more than 3 %, so by the decision rule exp21 uses **largest reach + U[1, 3] per battle and side**
(`collect_radius_rule.RandomStandSchedule`, margin from default_rng([seed, 7]); Red's from seed + RED_SEED_OFFSET).
Fixed had the best one-step centre R² (0.391 against 0.345) but the worst rollouts. Everything else stands.
