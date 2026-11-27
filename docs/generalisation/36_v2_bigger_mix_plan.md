# Bigger battles, part 2: mixed and three-type armies: plan (27 Nov 2026)

Asked by Knut after `35` (marauders: v2's lead grew; marines 3×: better only at 2 s). Written, with the added sets
in `scripts/collect_bigger.py` and the `mix` part of `experiments/generalisation/v2_bigger.py`, **before any battle
of these sets is collected**. Frozen v2 and own models (mixed, `triple_model.pkl`) unchanged; nothing refitted.

## Data (exp16, new seeds 63 500 000 +)

Same scenarios, samplers and withdraw radius (8.0) as the training data; only Red's unit count changes. Mixed and
three-type armies contain marauders (and stalkers), so the map's open band (31 × 15) allows at most 25 per side, as
for marauders in `34`: a moderate step (about 1.3× the training maximum), not 3×.

| set | sampler | Red units | battles | first seed |
|---|---|---|---|---|
| mixed, control | `MixedBattleSampler` | 6-14 | 500 | 63 500 000 |
| mixed, big | `MixedBattleSampler` | 15-18 (Blue at most 24) | 500 | 63 600 000 |
| three types, control | `TripleMixSampler` | 6-14 | 500 | 63 700 000 |
| three types, big | `TripleMixSampler` | 15-18 | 500 | 63 800 000 |

## Rules (as `34`, evaluation of the blind test `33`)

- **G1 (primary):** in the big sets, v2's margin error below the own model's at 2 s and 4 s (95% interval below 0),
  in both armies.
- **G2:** v2's margin R² gain at 4 s larger in the big set than in its control set.
- **G3 health:** v2 at most 1.05 × own at 2 s and 1.10 × own at 4 s in the big sets.
- **G4 stable:** no non-finite state.

**Expectation (Claude):** the step is the same as for marauders, where everything held, but these armies contain
marines, where v2's lead shrank with size. Expected: G1 holds in both, G2 holds for mixed and is uncertain for three
types (its health ratio was the weakest in the blind test), G3 holds, G4 holds.

Estimated time: collection about 5 minutes (in parallel), evaluation about 5 minutes.
