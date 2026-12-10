# Final dataset and world model: protocol (draft 28 Nov 2026; data decisions fixed 29 Nov)

Draft by Claude for Knut to edit. Decisions marked **[decide]** are open; the recommendation is given with each.
Nothing here is collected yet. When agreed, this file is committed before the pilot, and changes after that are
added as dated amendments.

## Purpose

One dataset and one world model as the report's final result. The earlier datasets (exp06-exp16) and models (the
closure model, per-army v2) become the development history in the report. The final model is the best model found
on the new training and validation data; an untouched test split gives one final check of how it does on unseen
battles. There are no pass rules: the test numbers are reported as they come.

## What changes from the earlier data

1. **Red has intents too.** Red is played by `MirrorRed` (`src/sindy_wm/envs/mirror.py`) with its own random intent
   schedule, drawn the same way as Blue's. The data records both sides' intents.
2. **Shields start full.** Today `_set_start_health` (`src/sindy_wm/envs/episode.py`) scales hp and shield by the
   same fraction, so stalkers refill their shields while the sides approach (about 10 % of all damage,
   `docs/checks/shield_regen.md`). New rule: the side's total health fraction is kept, but it is taken from hp
   first: shield = max_shield, hp = max(1, f · (max_hp + max_shield) − max_shield); only if that would leave hp
   below 1 is the shield lowered too. Units without shields are unchanged.
3. **All army types and sizes in one dataset**, with Red 6-18 units (the map's limit for armies with marauders).

## Data design

**Army types** (five), the same mix on both sides as in the earlier samplers:

| type | sampler | unit size | withdraw radius |
|---|---|---|---|
| marines | `CloseBattleSampler` | 0.75 | 7.0 |
| marauders | `CloseBattleSampler(unit_size=1.125)` | 1.125 | 7 × 7.125 / 5.75 |
| stalkers | `CloseBattleSampler` | (as exp07) | 7 × 7.25 / 5.75 |
| mixed marines + marauders | `MixedBattleSampler` | 1.125 | 8.0 |
| three types | `TripleMixSampler` | 1.25 | 8.0 |

**Decided 29 Nov (data):** stalkers' unit size 1.25; withdraw radius per army type as before; Red redraws when
both sides would withdraw (kept with probability 0.25; `RedIntentSchedule`); split sizes as in the table. Dataset
`data/raw/exp17_final/<type>/<split>[_<shard>]`, script `scripts/collect_final.py`, seeds per type in blocks of
20,000 within each split (marines +0, marauders +20,000, stalkers +40,000, mixed +60,000, three types +80,000), large
splits in shards of 1,000. Dry run (20 battles per type, scratch): both sides withdrawing in 0.2-1.4 % of steps.

**[decided: 1.25] Stalkers' unit size.** exp07 used the sampler's default 0.75 (the marine size), although a stalker is
bigger (1.25 in `TripleMixSampler`); the size only sets the spawn formation's spacing and the map's limit.
Recommendation: 1.25, so the spawn matches the unit and the limit (25 per side) is the same as for the other armies.

**[decided: per type, as before] Withdraw radius per army type or one value for all.** Recommendation: keep the earlier values (the model
takes the radius as an input anyway), so the scripts behave as in the development data.

**Sizes:** Red 6-18 units, Blue 0.75-1.33 × Red (at most 24, checked against the map before collection); strength
ratio, health fractions and spawn as in `CloseBattleSampler`.

**Intents, both sides:** `IntentSchedule` as before (segments of 1-4 s; movement weights advance 0.5, hold 0.3,
withdraw 0.2; target nearest or focus), drawn independently for Blue and Red from different random streams.
**[decided: redraw, keep 0.25] Down-weight both sides withdrawing at once** (no fight until the 90 s limit). Recommendation: redraw
Red's segment if both would withdraw, so such pairs stay rare but possible; report the realised pair shares.

**Map:** the same open band as all earlier data. Other maps are left out of this dataset (the model has no map
input); a bigger open map or maps with terrain can be a later test-only set.

## Splits and seeds (new range 64 x00 000 +, never used before)

| split | per army type | total | seeds | use |
|---|---|---|---|---|
| pilot | 100 | 500 | 64 000 000 + | end-to-end check of code only; never used for results |
| train | 6,000 | 30,000 | 64 100 000 + | fitting and all experiments |
| val | 1,000 | 5,000 | 64 200 000 + | choosing between variants; reported as development results |
| test | 2,000 | 10,000 | 64 300 000 + | untouched until the final model is chosen; evaluated once |
| test, game's Red | 1,000 | 5,000 | 64 400 000 + | Red played by the game's script; links to the earlier results |

Within each split the army types get consecutive blocks of 20,000 seeds (e.g. train marines 64 100 000, marauders
64 120 000, ...). **[decided: as above]** Estimated collection time about 2 hours on 8 processes,
processing about 1 hour, about 3-5 GB on disk.

## Code work before the pilot

1. Collection with `MirrorRed` and Red's own `IntentSchedule`; Red's intents saved in the controls like Blue's.
2. The shield rule above, as a new option of `_set_start_health` (the old behaviour stays the default, so earlier
   data can be reproduced).
3. Typed states and rates with Red's controls; the candidate libraries take each side's own intents (Red's centre
   and spread equations get Red's movement terms; the closing speed is own speed × own side walks + enemy speed ×
   enemy side walks).
4. Rollout and the world-model interface accept intents for both sides; Red's intent defaults to "keep the current
   one" when a planner does not give it.
5. Tests for each of these.

**Cutoff:** if collection with Red's intents does not work end to end on the pilot by **6 Dec 2026**, fall back to
the game's scripted Red for all splits, with everything else in this protocol unchanged.

## Pilot (500 battles)

Only to check that collection, states, fitting, rollout and evaluation run end to end and give finite, plausible
numbers. Bugs found on the pilot may be fixed; no model choice is made from it, and its numbers are not reported.

## Development (train and val, free)

Any experiments, fitted on train and compared on val. A short log in `docs/final/01_development_log.md`: one line
per variant (what, why, the val result), so the report can say how many variants were tried. Starting points to
decide among on val:

- **[decide] One fit across all army types, or one per type.** Recommendation: try both; the report's main model
  is one fit if it costs little on val against the per-type fits.
- **[decide] Blue and Red share their equations** (same coefficients, each side with its own intents).
  Recommendation: try it; with intents on both sides it is the natural form and halves the terms.
- **[decide] Alive equation: hand law or selected by SINDy.** First understand why the selection is empty for
  stalkers (`docs/generalisation/39_v2_alive_selected.md`).
- **[decide] Threshold for the centre and spread equations,** from the stability analysis
  (`docs/generalisation/38_v2_stability.md`) rather than tuned freely.
- **[decide] Drop the centroid distance equation** (nothing in v2 uses it). Recommendation: drop it.
- **[decide] A context term for the army's mix** (the type's share of its own army) in the alive and centre
  equations. Recommendation: offer it as a candidate and keep it only if SINDy selects it.
- **[decide] One walking term for all movements** instead of one per movement.
- Learning curve: refit on a quarter and a half of train; report whether the terms and coefficients have settled.

## The final check (test)

When the model is chosen, its code and fitted files are committed with checksums, and the test split is evaluated
once. Reported: health error and margin R² at 1, 2, 4 and 8 s for each army type, against the reference models
below, with 95 % bootstrap intervals by battle. **[decide] Horizons also as a share of the typical battle length per
army type.** No pass rules; whatever comes out is reported. If the model is changed after the test, the changed
model's test numbers are reported as such.

**Reference models, fitted on the same train:** per-type v2, the closure model, Lanchester's aimed-fire law,
persistence and linear extrapolation; **[decide]** the neural network baseline (recommendation: include it, it shows
the price of readability on the same data).

**Planning (optional, after the test):** the final model in the planner against the best fixed intent and the
perfect model, with Red played by the game's script and by a random intent schedule. **[decide]** whether this is in
scope before the deadline.

## In the report

- Chapter 5 describes the final model and this protocol; chapter 6 reports the development results (val, labelled)
  and the test numbers; the earlier datasets and models are summarised as the path to the final design.
- The pilot is mentioned but not reported.

## Timeline (proposal)

| when | what |
|---|---|
| by 1 Dec | protocol agreed and committed |
| by 6 Dec | code for Red's intents and the shield rule, tests, pilot (cutoff) |
| 7 Dec | collection and processing |
| 7-14 Dec | development on train and val |
| about 15 Dec | final model chosen, test evaluated |
| 15-25 Dec | chapters 5 and 6 |

## Amendment 1 (29 Nov 2026, after the pilot and before the full collection)

The rule that Red redraws when both sides would withdraw (`RedIntentSchedule`) is dropped. Red now uses the same
`IntentSchedule` as Blue, drawn independently from its own random stream (seed + 1 000 000 007). Reason: only Red
redraws, so Red withdrew less and attacked more than Blue, and the data leaned towards Red. On 2,000 mixed battles
(scratch, smoke-test seeds): with the rule Blue won 0.471 [0.449, 0.493] and Red advanced faster near contact (0.53
against 0.47 map units/s); with independent schedules Blue won 0.499 [0.476, 0.520] with equal speeds. No battle
reached the 90 s limit in either case (6,004 battles), so the rule was not needed. The pilot collected with the rule
(commit 9f8d6a0) is moved to `data/raw/exp17_final_pilot_rule/` and the pilot is collected again; nothing else
changes.

## Amendment 2 (8 Dec 2026, before the test sets are read): cut-off and the test

**Cut-off.** The model is fixed: the physical shared model ("one fit") in
`data/processed/exp17_final/one_fit/fit_rates.json`, simulated by `src/sindy_wm/models/one_fit.py` with the library in
`src/sindy_wm/models/universal.py`. The reference models are those of the report: the challenger and generic one fits
(same file), separate physical fits for each army (refitted on train by the evaluation script, same code as
`one_fit_rollout.py`), Lanchester's law with the game's rates and fitted, the neural networks with all inputs and with
states and intents only (`data/processed/exp17_final/baselines/`), the model given the measured centre and spread, and
persistence. Linear extrapolation and the closure model are dropped from the list above (earlier models only).
SHA-256 at the cut-off:

```
8bfe89f3e30a6584eaf4ac7e1c4b404938c1c4b915dd83b5182a4e98d715cc5a fit_rates.json
fe4c5b9c785a78df3ae2db7f802c52eff32a64adfce1fe304e07e008105dd62e baselines/models.json
50cd22321361d660b136e8b6f57dfbbc7bf7a17fb3606935ce01149b46d792c2 baselines/nn.pt
c19f880b9789fdd3646428ccd07d4004800eb8b0847f7a4fe736c5c17075ef2c baselines/nn_raw.pt
3f261713931f10cb3ef990051660a9e51fb04c2032e716ca91f62afb8a1e7fbd src/sindy_wm/models/universal.py
d5e2dea75dc47a52e209f37b814c17ee465aa90ef8a3f6fa1997d94224ba486c src/sindy_wm/models/one_fit.py
```

**The test.** `experiments/final/test_eval.py` builds the two test sets (`test`, 2,000 battles per army, and
`test_game_red`, 1,000) and evaluates them once, as on val: rollouts from every 8th step for 8 s with the real intents,
health error and lead R² (Blue's health share minus Red's) at 1, 2, 4 and 8 s per army, centre error, 95 % bootstrap
intervals by battle for the shared model and for its paired difference with the separate fits, and one-step R² of the
four rates. The script refuses to run a second time. No pass rules.

**Red's intent against the game's Red.** The game's script plays Red in `test_game_red`, so Red has no intent in the
data, but the model needs one. Red's intent is given as advance with nearest at every step, the same assumption the
planner makes against the game's Red (`docs/final/08_planning.md`).

**Note (8 Dec, same day).** The first run of `test_eval.py` (commit 3d73a65) stopped with an error while loading the
margin points of the first test set: the loader looked for shard folders `test_*`, which also matched
`test_game_red`. It stopped before any rollout or score was computed; only the typed states of the test sets were
written. The loader now builds `test_0` and `test_1` one by one, and the evaluation is run again; nothing else changes.

## Amendment 3 (10 Dec 2026, before the data exist): spread check on fresh battles

**Why.** On val, the frozen model was simulated with the spread stepped by its equation (as frozen), held at its
measured value at the start of each rollout, and set to 0 (`docs/final/26_spread_ablation.md`). Holding it was
slightly better than its equation in every army; setting it to 0 halved the lead R². This was found on val, which
was used during development, and the test sets are spent, so it is checked once on battles never used before.

**Data.** New split `check` in `scripts/collect_final.py`: 1,000 battles per army (5,000 in all), Red with its own
random intents, the same samplers, maps, withdraw radii and full shields as `test`; seeds 64 500 000 + 20 000 x type
(never used before). No game's-Red set and no planning (kept lean, Knut).

**Model.** Unchanged: `fit_rates.json` (SHA-256 8bfe89f3...dd62e, as in amendment 2) and `universal.py`
(3f261713...2e). `one_fit.py` has two additions since amendment 2: the `spread=` option of `simulate` ("model",
the default, is the frozen rollout; "hold"; "zero") and `last_A` (the predicted units alive, kept for the LTD2
score). The default reproduces the stored val scores exactly (marines lead R² 0.5357, 0.5284, 0.4975, 0.4398 at
1, 2, 4, 8 s in both `rollout_val.csv` and the ablation). SHA-256 of the new `one_fit.py`:
2b33db98ae674edf091b5abcea1a5c0f729b00c22a4589bc5c8b63d0b409b301.

**Evaluation.** `experiments/final/spread_check.py`, run once (it refuses a second run): rollouts from every 8th
step for 8 s with the real intents, as on val; health error, lead R², contact arrival, and lead R² in LTD2 terms
(per side the sum over types of units x sqrt(health per unit) x mean dps, as a share of its battle-start value;
descriptive); paired bootstrap by battle (1,000) of hold - model and zero - model.

**Rules (fixed now).**
- **H1, a fixed spread is at least as good:** the mean over armies of lead R² for hold is not below model at 4 s and
  at 8 s, and the paired 95 % interval of hold - model is not entirely below 0 in at least 4 of 5 armies at both
  horizons.
- **H2, the spread is needed:** at 4 s, lead R² for zero is below model with the paired interval entirely below 0
  in all 5 armies.
- Reported without a rule: the frozen model's lead R² next to its test value (0.480 at 8 s), health error, contact
  arrival, LTD2.
Results are reported whatever the outcome, in `docs/final/27_spread_check.md`.

## Amendment 4 (10 Dec 2026, before the battles are played): planning with the spread held

**Why.** Amendment 3 passed: holding the spread at its measured start value predicts the lead slightly better than
the spread equation (`27_spread_check.md`). If the model with the spread held is used in the report, its planning
result is needed too.

**Battles.** As `08_planning.md` (`experiments/final/planning.py`: maps, samplers, withdraw radii, full shields,
90 s limit, both kinds of Red), 100 new battles per army and Red kind, seeds 66 000 000 + 20 000 x army + 10 000 x Red
kind (never used before; 65, 67 and 68 million are used). Output suffix `_spread_check`.

**Policies, all on the same battles.** `plan-keep:h4` (the planner of the report: re-plan every 1 s, candidate for
2 s then advance/nearest to 4 s, Red assumed to keep its intent), `planhold-keep:h4` (the same, with
`OneFitPlannerPolicy(spread="hold")`: the live spread kept through the look-ahead), the five fixed intents, and the
random intent schedule. No oracle (its result does not depend on the model). The frozen coefficients are unchanged.

**Rule (fixed now).**
- **H3, planning with the spread held is not worse:** the paired 95 % interval (bootstrap over seeds) of
  planhold - plan in final health margin is not entirely below 0 in at least 4 of 5 armies, for each kind of Red.
- Reported without a rule: planhold - plan per army and its mean; planhold - best fixed intent (picked on the same
  battles) and planhold - random, as in `08_planning.md`; wins.
Expected beforehand: no change to the planning conclusion (the planner gap to a perfect model is 0.10-0.16, mainly
movement); 100 battles give intervals of about +-0.03. Results in `27_spread_check.md`, whatever the outcome.

## Amendment 5 (10 Dec 2026, before the data exist): the main model and a second test

**Why.** Amendments 3 and 4 showed on fresh battles that holding the spread at its measured start value predicts
the lead slightly better than the spread equation (H1), that the spread state is needed (H2), and that planning is
as good (H3) (`27_spread_check.md`). That change was made after the first test (amendment 2) had been read, so the
first test does not cover it. A second test set, as large as the first, is collected for it.

**The main model (fixed now).** The physical shared model with the frozen coefficients (`fit_rates.json`,
SHA-256 8bfe89f3...dd62e, unchanged) for health, units alive and centre, simulated by `one_fit.py` with
`spread="hold"`: the spread of each type and side is read from the battle at the start of a prediction and kept
constant. 16 fitted coefficients are in use (health 2, alive 1, centre 13); the spread equation is not used.
Code at commit of this amendment; `one_fit.py` and `universal.py` as in amendment 3.

**Data.** New splits in `scripts/collect_final.py`: `test2`, 2,000 battles per army, Red with its own intents,
seeds 64 600 000 + 20 000 x type + 1,000 x shard; `test2_game_red`, 1,000 per army, Red played by the game's
script, seeds 64 700 000 + 20 000 x type (never used before). Samplers, maps, withdraw radii, full shields as `test`.

**Evaluation.** `experiments/final/test2_eval.py`, run once (it refuses a second run), as the first test: rollouts
from every 8th step for 8 s with the real intents (against the game's Red: Red's intent advance/nearest, as in
amendment 2); health error, lead R², centre error and contact arrival at 1, 2, 4, 8 s; 95 % bootstrap intervals by
battle; the main model, the frozen model (spread equation) and persistence; paired bootstrap of main minus frozen;
one-step R² of the rates.

**Rule (fixed now).**
- **H4, the main model is at least as good as the frozen model on the new test:** on `test2`, its mean lead R² over
  the armies is not below the frozen model's at 4 s and at 8 s, and the paired 95 % interval of main minus frozen is
  not entirely below 0 in at least 4 of 5 armies at both horizons.
- Reported without a rule: `test2_game_red` (the same comparison), the main model's scores with intervals, and the
  frozen model on `test2` next to its first-test values (lead R² 0.480 at 8 s).
Results in `docs/final/28_test2.md`, whatever the outcome. The first test (amendment 2) stays the blind test of the
frozen model; the second is the blind test of the main model.
