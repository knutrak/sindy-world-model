# Planning with pipeline v2 against the frozen pipeline: plan (26 Nov 2026)

Exploratory test asked by Knut after the v2 blind test (`docs/generalisation/33`). Written before any battle is played.
Script: `experiments/planning/v2_plan52.py` (uses `phase_b.py`'s battle loop).

## Policies (the same planner settings as `42`/`43`)

- **frozen planner** `model:h3`: the frozen pipeline, five team-level candidates (`CANDIDATES`), horizon 3 s, commit
  2 s, re-plan 1 s, score = predicted health margin (Blue − Red) at the horizon.
- **v2 planner** `model-v2:h3`: the same planner and candidates, with the frozen v2 models of the blind test
  (`data/processed/v2_blind/frozen_v2.pkl`, checksums in `docs/generalisation/32_v2_frozen.sha256`): marines for S1,
  mixed for S2-S5. Centre and spread of the margins are read from the live snapshot at each re-plan.
- **best fixed intent** per scenario (`BEST_FIXED`, fixed in Phase A): S1, S3, S4 hold/focus; S2, S5 advance/focus.
- **oracle5-h3**: perfect model with the same candidates and settings (the matched ceiling).

## Battles

S1-S5 (`headroom.SCENARIOS`: S1 marines; S2 mixed; S3 range asymmetry; S4 Blue weaker 0.6-0.8; S5 uneven mix),
**new seeds 61 x00 000 +** (S1 61 000 000, ..., S5 61 400 000; never used), 400 per scenario, every policy on the
same seeds (paired). Scripted Red as in every planning test. Estimated time 20-30 minutes on 8 workers.

## Read-outs (paired difference in win rate, 95% bootstrap by seed)

- **Q1 (primary):** v2 planner − frozen planner: **v2 beats in at least one of S1, S2, S5 and loses in none** (S3, S4
  flagged as in `42`, reported).
- **Q2:** v2 planner − best fixed intent: same reading (the statement the frozen planner did not meet in `43`).
- Reported: mean final margin, share of the matched ceiling ((v2 − best fixed) / (oracle − best fixed)), pick shares.

**Expectation (Claude):** the blind test showed v2 ranks *who is gaining* better (margin R² at 2-4 s up by about 0.1-0.25
for marines and mixed). Earlier, better reach states (μ, σ in `43`) moved planning by only +1 to +4 points with mostly
ties. Expected: Q1 ties in most scenarios, perhaps beats in S2; Q2 does not hold. A clear Q1 win would be a surprise.

Amendment 1 (26 Nov, after S1, S2, S4, S5 ran and before any result was analysed): S3 stopped with an error, since a
side can have no unit of a type there and the frozen margin function takes a minimum over an empty set. The planning
script now gives such a type empty points (the frozen v2 files are unchanged); S3 is run again in full.
