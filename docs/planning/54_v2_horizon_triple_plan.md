# Longer planning horizons and three-type armies, v2 against the frozen planner: plan (27 Nov 2026)

Exploratory, asked by Knut after `53` (3 s horizon: v2 ties in S1, S2, S5, beats in S3, S4). Written before any
battle of this plan. Script: `experiments/planning/v2_plan54.py`.

## Hypothesis (Knut's and Claude's, written down before)

v2 predicts who is gaining better at 4-8 s (blind test, `docs/generalisation/33`), while the frozen model is reliable
only to about 3 s. So with a longer horizon the frozen planner should get worse and v2 should hold up, widening the gap.

## Policies (planner settings as `52` except the horizon: re-plan 1 s, commit 2 s, five candidates)

- frozen planner at horizon 4 s and 6 s (`model:h4`, `model:h6`); its 3 s results are `53`'s (same seeds).
- v2 planner at 4 s and 6 s (`model-v2:h4`, `model-v2:h6`); 3 s from `53`.
- perfect-model ceiling at 6 s (`oracle5-h6`, new; the 3 s ceiling is `53`'s).

S1-S5: `53`'s seeds (61 x00 000 +, 400 each), so every comparison with the 3 s runs is paired on the same battles.

## The three-type scenario S6 (new)

Map `mixed_m_mrd_s`, `TripleMixSampler`, withdraw radius 8.0, at most 90 s: as the three-type data (exp12). Models:
`triple_model.pkl` (frozen-style pipeline) and v2's three-type model (`frozen_v2.pkl`).

1. **Best fixed intent first, on separate seeds:** the six fixed intents on 200 battles, seeds 62 000 000 +; the one
   with the most wins is S6's best fixed intent (as Phase A chose the others).
2. **Test, seeds 62 100 000 +, 400 battles:** frozen and v2 planners at 3, 4 and 6 s, S6's best fixed intent,
   `oracle5-h3` and `oracle5-h6`.

## Read-outs (paired win-rate differences, 95% bootstrap by seed; main scenarios S1, S2, S5, S6; S3, S4 flagged)

- **H1 (frozen gets worse):** frozen at 6 s − frozen at 3 s: loses in at least two of S1, S2, S5, S6.
- **H2 (primary):** v2 at 6 s − frozen at 3 s (the frozen planner as used so far): beats in at least one of S1, S2, S5,
  S6 and loses in none.
- **H3:** v2 at 6 s − frozen at 6 s (same horizon): beats in at least one of the main scenarios and loses in none.
- **H4:** v2 at 6 s − best fixed intent: beats in at least one of the main scenarios and loses in none.
- Reported: every horizon (4 s too), mean final margin, picks, share of the 6 s ceiling.

**Expectation (Claude):** H1 holds; H3 holds (the frozen planner degrades); H2 and H4 uncertain, likely ties outside S3;
S6 like S2 (mixed), with v2's prediction gain for three types (margin R² 0.27 → 0.43 at 4 s) giving perhaps a small edge.

Estimated time: about 45-60 minutes on 8 workers (most of it the 6 s oracle).
