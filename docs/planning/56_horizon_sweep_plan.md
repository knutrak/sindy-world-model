# Planning horizon sweep, 2-8 s, frozen and v2 planners: plan (27 Nov 2026)

Exploratory, asked by Knut after `55` (a 6 s horizon helped both planners equally; S3 fell). Written before any
battle of this plan. Script: `experiments/planning/v2_plan56.py`.

## Question

Is there a best planning horizon, and is it the same for both planners and all scenarios? `55` gave 3, 4 and 6 s;
this adds 2, 5 and 8 s, so each planner has the curve 2, 3, 4, 5, 6, 8 s.

## Policies (planner settings as `52`/`54` except the horizon: re-plan 1 s, commit 2 s, five candidates)

- frozen planner `model:h2`, `model:h5`, `model:h8`;
- v2 planner `model-v2:h2`, `model-v2:h5`, `model-v2:h8`;
- perfect-model ceiling `oracle5-h2`, `oracle5-h8` (3 s and 6 s are in `53`/`55`).

Scenarios S1, S2, S3 (flagged), S5, S6 on the seeds of `53` and `55` (S1-S5 61 x00 000 +, S6 62 100 000 +), 400 each,
so every horizon is paired on the same battles. S4 is left out (time). These seeds are already used, so this is
exploratory: a horizon chosen here is not a tested result until it is confirmed on new seeds (separate plan).

## Read-outs (paired win-rate differences, 95% bootstrap by seed; main scenarios S1, S2, S5, S6)

- **Curves:** win rate and mean final margin by horizon, per planner and scenario; the ceiling's curve (2, 3, 6, 8 s).
- **Each horizon against 3 s,** per planner and scenario (3 s = the horizon used in every planning test before `54`).
- **Common gain (rule):** a horizon h is a common gain if, for **both** planners, h beats 3 s in at least one main
  scenario and loses in none.
- **Best horizon per planner:** the horizon with the highest mean win rate over the four main scenarios (reported,
  no test). This is the horizon a confirmation test would use.
- **v2 − frozen at each horizon.**
- **Mechanism:** switches per re-plan, near-tie share (candidates' scores within the planner's tie band) and the
  withdraw share by horizon, to see whether the gain comes from steadier intents or from better-separated scores.

**Expectation (Claude):** in the main scenarios the win rate rises from 2 s to about 6 s and is flat or slightly lower at
8 s; 5, 6 and 8 s are common gains; frozen and v2 tie from 5 s on; S3 is best at 3-4 s and falls after; the near-tie
share falls as the horizon grows while switches do not; the ceiling keeps rising to 8 s.

Estimated time: about 70 minutes on 8 workers (half of it the 8 s ceiling).
