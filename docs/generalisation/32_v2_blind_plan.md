# Blind test of pipeline v2 (centre + spread of the margins): pre-registered plan (26 Nov 2026)

Written, with the frozen models and both scripts committed, **before any exp15 battle is collected**. After this
commit, nothing in the model, the scripts or the rules below changes; amendments, if any, are dated and written before
the results they could affect are read.

## Why a new test

Pipeline v2 was built on val on 26 Nov (`26`-`31`): several choices were made after seeing val results (the start
offset, the centre + spread form, the walking speed as input with a fitted scale). The held-out sets of exp06-exp14
are spent. So the only fair test is new battles, read once.

## What is frozen

`data/processed/v2_blind/frozen_v2.pkl` (equations copied to `32_v2_frozen.json` and `32_v2_frozen_equations.txt`, checksums to `32_v2_frozen.sha256`, so the commit records them) = `centre_spread_types/scaled/models.pkl` (fitted on each army's train set only):
per army and (side, unit type) the centre and spread equations, α, the walking-speed variant "scaled". Checksums of
the models, the reference models and the code are in `data/processed/v2_blind/frozen.sha256`; `v2_blind.py` refuses to
run if any of them changed.

v2 per (side, type), states centre c and spread s of the nearest-enemy margins:

- c' = Σ_u ξ_u · u · V_u · Φ(c/0.3) + (contact, contact·c, withdraw-out, deaths terms as selected)
  with V_u the closing speed from the game's walking speeds (advance: own + enemy; hold, withdraw: Red's), ξ_u fitted
  (0.1-0.3 on val);
- s' = (contact, contact·s, s, constant, movement·contact, deaths terms as selected);
- share in reach from the interpolation through front = c − α s, centre c, back = c + (1 − α) s; start offset fading
  in 1 s; everything else (health, alive, distance) is the army's own pipeline model.

**Reference:** each army's own pipeline model (frozen set: marines, marauders, mixed; `stalker_model.pkl`,
`triple_model.pkl`), unchanged.

## Data (exp15, `scripts/collect_v2_blind.py`)

1,000 new battles per army, seeds 60 x00 000 + (marines 60 000 000, marauders 60 100 000, stalkers 60 200 000, mixed
60 300 000, three types 60 400 000; none used before), same scenarios, samplers and withdraw radii as the training
data. Estimated collection time: about 5-10 minutes per army.

## Rules (read once, `experiments/generalisation/v2_blind.py`)

Start points every 8th step, horizons 1, 2, 4, 8 s, paired 95% bootstrap by battle (1,000 resamples).

- **B1 margin (primary):** margin error of v2 below the own model at **2 s and 4 s** (95% interval below 0), in **at
  least 4 of the 5 armies**.
- **B2 health:** health error (mean over sides) at most **1.05 × own at 2 s** and **1.10 × own at 4 s**, in **all 5**.
- **B3 stable:** no state of v2 non-finite in any start point.
- Reported, no pass/fail: every horizon, margin R², units-in-reach bias, the oracle (measured centre and spread).

**Expectations (Claude, from val; val was read many times, so these are not independent predictions):** B1 met in all
5 at 2 s and in 4-5 at 4 s (three types borderline); B2 met for marauders, stalkers and mixed, borderline for marines
(+4% at 4 s), **not met for three types** (+10% at 4 s on val); B3 met. So the most likely verdict is B1 met, B2 not
met (three types).

## What follows

- B1 met: v2 predicts who is gaining better than the own pipeline on unseen battles; reported as pipeline v2 next to the
  frozen pipeline, with B2's per-army health result stated as it comes out.
- B1 not met: v2 stays an exploratory result (`31`), and the frozen pipeline stays the only tested model.
- Either way the numbers are reported in full; no refit or retune on exp15.
