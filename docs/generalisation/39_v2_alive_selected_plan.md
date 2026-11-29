# v2 with the alive equation selected by SINDy: plan (28 Nov 2026)

Written before any fit or rollout. Script: `experiments/generalisation/v2_alive_selected.py`. **Train (fit) and val
(rollouts) only**; no held-out data. Frozen files are read, not written.

## Why

The frozen v2 (`32`) runs on each army's own pipeline model, whose alive equation is the hand-fitted law
A' = p A Ĥ'/H (+ focus term for Red). The report says SINDy selects the alive equation; the option
`Pipeline(..., alive="stlsq")` does that (`25`: identical for marines; Red's focus term dropped for marauders and
mixed). This checks whether v2 predicts the same when the own model is the selected one, so the report's claim and
its tested model match, at least on val.

## Models

- **Own (law):** the frozen own model (marauders, mixed: `generalisation_frozen.pkl`; stalkers: `stalker_model.pkl`;
  triple: `triple_model.pkl`).
- **Own (selected):** the same configuration (withdraw rule, rule allocation, thresholds 0.15 / 0.05, reach cap 6, the
  model's own withdraw radius) refitted on the same train rows with `alive="stlsq"`. Check: health, share and distance
  equations identical to the frozen own model (only the alive equation may differ).
- **v2 (law)** = frozen v2 (`data/processed/v2_blind/frozen_v2.pkl`) on Own (law): as the blind test.
- **v2 (selected)** = the same frozen centre and spread equations on Own (selected). The centre/spread fit does not
  use the own model, so only the alive equation changes.

Armies: marauders, mixed, stalkers, triple. Marines: refit only, to confirm the selected alive equation is the law
(then v2 (selected) = v2 (law), no rollout needed).

## Evaluation (val, as `v2_blind.one`)

Start points every 8th step, horizons 1, 2, 4, 8 s. Health error (team level, mean over sides), margin R², units in
reach bias, alive error. Paired 95% bootstrap by battle (1,000 resamples) of **v2 (selected) − v2 (law)** for health
error and margin error; also own (selected) − own (law).

## Expectations (Claude, before running)

Stalkers and triple: unknown what STLSQ keeps (not run before); likely the law, perhaps without Red's focus term.
Differences in health error within ±1% and margin R² within ±0.01 at all horizons in all four armies (as `25` for the
own models: within 0.4%). If so, the report can say v2 was evaluated with the hand law but the selected law predicts
the same on val; the held-out results themselves stay those of the law version.
