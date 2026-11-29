# v2 with the alive equation selected by SINDy: results (28 Nov 2026)

Plan: `39_v2_alive_selected_plan.md`. Script: `experiments/generalisation/v2_alive_selected.py` (about 1 minute for all
armies). Train rows for the refit, **val** for the rollouts; no held-out data. Output:
`data/processed/generalisation/v2_alive_selected/` (`equations.txt`, `rows.json`, `models.pkl`; supplementary run in
`thr_0.10/`). Exploratory; val has been read many times before.

## Refit check

With `alive="stlsq"` and the frozen configuration, the health, share, `p` and distance equations are **identical** to
the frozen own models in all five armies (max difference 0.0). Only the alive equation can differ.

## What STLSQ selects (threshold 0.15, sign rule)

| army | side, type | hand law (frozen) | selected by STLSQ |
|---|---|---|---|
| marines | Blue | 0.663·law | identical |
| | Red | 0.562·law + 0.260·law·focus | identical |
| marauders | Blue | 0.614·law | identical |
| | Red | 0.535·law + 0.159·law·focus | **0.608·law** |
| mixed | Blue marine, marauder | 0.578·law, 0.444·law | identical |
| | Red marine | 0.506·law + 0.155·law·focus | **0.352·law − 0.090·enemy in reach** |
| | Red marauder | 0.376·law + 0.140·law·focus | **0.434·law** |
| stalkers | Blue | 0.657·law | **nothing (empty equation)** |
| | Red | 0.545·law + 0.215·law·focus | **nothing (empty equation)** |
| triple | Blue marine, marauder, stalker | 0.477, 0.425, 0.449·law | identical |
| | Red marine, marauder, stalker | 0.41-0.35·law + 0.12-0.15·law·focus | **0.475, 0.436, 0.410·law** (focus dropped) |

Marines, marauders and mixed as in `25`. New: three types drops Red's focus term for every unit type; **stalkers keep
no term at all**, so in the rollout their units stay alive until the type's health reaches zero.

**Why stalkers come out empty** (diagnosed after the run, train rows): the stalker health rate is only
−0.068 · units in reach, so the law term (A·Ĥ'/H) and enemy in reach carry the same signal. In the full least-squares
fit they share it (standardised effects 0.13 and 0.11 for Blue, 0.12 and 0.09 for Red), and both fall under 0.15 in
the same iteration, so STLSQ drops every term. Alone, the law has effect 0.27 (Blue) and 0.30 (Red) and would be
kept. Deaths are also noisy for stalkers (law R² 0.05-0.07; shields make the death times lumpier than health). At
threshold 0.10 STLSQ keeps Blue 0.356·law − 0.036·enemy in reach and Red 0.534·law − 0.0075·constant (supplementary
run below).

## Val: v2 (selected) against v2 (law)

Health error (team level, mean over sides), margin R²; ratio and paired 95% interval of v2 (selected) − v2 (law),
bootstrap by battle. Marines: the selected model is the law, so v2 (selected) = v2 (law) (no rollout).

| army | h | health v2 (law) | health v2 (sel.) | ratio | health Δ 95% | margin R² law → sel. | margin Δ 95% | alive error law → sel. |
|---|---|---|---|---|---|---|---|---|
| marauders | 1 | 0.0121 | 0.0121 | 1.000 | [+0.0000, +0.0000] | 0.371 → 0.371 | [−0.0000, +0.0000] | 0.038 → 0.038 |
| | 2 | 0.0213 | 0.0213 | 1.000 | [−0.0000, +0.0000] | 0.432 → 0.433 | [−0.0000, −0.0000] | 0.048 → 0.048 |
| | 4 | 0.0393 | 0.0394 | 1.001 | [+0.0000, +0.0001] | 0.400 → 0.401 | [−0.0001, +0.0000] | 0.071 → 0.072 |
| | 8 | 0.0656 | 0.0655 | 0.999 | [−0.0002, +0.0000] | 0.169 → 0.176 | [−0.0006, −0.0000] | 0.117 → 0.117 |
| mixed | 1 | 0.0201 | 0.0201 | 1.000 | [−0.0000, +0.0000] | 0.436 → 0.438 | [−0.0000, −0.0000] | 0.037 → 0.038 |
| | 2 | 0.0355 | 0.0355 | 0.999 | [−0.0000, −0.0000] | 0.477 → 0.481 | [−0.0002, −0.0001] | 0.049 → 0.050 |
| | 4 | 0.0657 | 0.0656 | 0.998 | [−0.0002, −0.0000] | 0.379 → 0.389 | [−0.0006, −0.0003] | 0.071 → 0.072 |
| | 8 | 0.1108 | 0.1101 | 0.994 | [−0.0010, −0.0004] | −0.117 → −0.077 | [−0.0030, −0.0018] | 0.118 → 0.117 |
| triple | 1 | 0.0265 | 0.0265 | 1.000 | [−0.0000, +0.0000] | 0.386 → 0.387 | [−0.0000, −0.0000] | 0.035 → 0.035 |
| | 2 | 0.0449 | 0.0449 | 1.000 | [−0.0000, +0.0000] | 0.455 → 0.457 | [−0.0001, −0.0001] | 0.047 → 0.047 |
| | 4 | 0.0879 | 0.0881 | 1.002 | [+0.0001, +0.0003] | 0.393 → 0.396 | [−0.0003, −0.0000] | 0.068 → 0.069 |
| | 8 | 0.1497 | 0.1499 | 1.002 | [+0.0000, +0.0005] | 0.113 → 0.121 | [−0.0013, −0.0001] | 0.106 → 0.106 |
| **stalkers** | 1 | 0.0099 | 0.0098 | 0.998 | [−0.0000, −0.0000] | 0.309 → 0.311 | [−0.0000, −0.0000] | 0.029 → 0.025 |
| | 2 | 0.0149 | 0.0150 | 1.012 | [+0.0001, +0.0002] | 0.444 → 0.446 | [−0.0001, −0.0000] | 0.040 → 0.049 |
| | 4 | 0.0246 | 0.0256 | **1.040** | [+0.0007, +0.0013] | 0.533 → 0.527 | [−0.0000, +0.0002] | 0.053 → **0.098** |
| | 8 | 0.0421 | 0.0466 | **1.109** | [+0.0034, +0.0058] | 0.505 → 0.463 | [+0.0010, +0.0021] | 0.078 → **0.188** |

Own (selected) against own (law) moves the same way (marauders, mixed, triple within ±0.4% health at every horizon;
stalkers +4.5% at 4 s, +14% at 8 s, alive error 0.054 → 0.098 at 4 s). No state non-finite in any model. Full rows
(reach bias, own models) in `rows.json`.

### Supplementary: stalkers with alive threshold 0.10 (after seeing the run above)

`THR_ALIVE=0.10` (output `thr_0.10/`): v2 (selected) against v2 (law): health ratio 1.001 / 1.002 / 1.006 / 1.013 at
1 / 2 / 4 / 8 s (intervals above 0, all ≤ +0.0006), margin R² 0.309 / 0.445 / 0.535 / 0.506 (law 0.309 / 0.444 /
0.533 / 0.505), alive error 0.031 / 0.043 / 0.056 / 0.078 (law 0.029 / 0.040 / 0.053 / 0.078). This threshold was
chosen after the result, so it is a diagnosis, not a selected model.

## Reading

- **For four of five armies the claim holds:** STLSQ, offered the law next to five other shapes, keeps the
  health-following law (marines and the Blue side everywhere with the hand-fitted numbers), drops Red's focus term in
  marauders, mixed and three types, and v2 on top of it predicts the same as the frozen v2 on val: health within
  ±0.6% at every horizon, margin R² equal or up to 0.04 higher (mixed at 8 s). So for marines, marauders, mixed and
  three types, "the alive equation is selected by SINDy" and "v2 was tested with the hand law" are compatible: on val
  the two give the same predictions; the held-out numbers are still those of the law version.
- **Stalkers break it:** at the pipeline's threshold 0.15, STLSQ selects nothing, because the law and enemy in reach
  are nearly the same column and split the effect. The resulting model never loses units before health is gone, and
  v2's health error is 4% worse at 4 s and 11% at 8 s, the alive error doubles at 4 s. Lowering the threshold to 0.10
  brings back the law (with a small extra term) and the val results of the law version (within 1.3%).
- **What this means for the report:** the sentence "SINDy selects the alive equation" needs the qualifier that it does
  so with the hand-proposed law in the library, and that for stalkers the selection at the default threshold fails
  (empty equation) because of collinearity; the hand law is then a choice, not a selection. Either keep the hand law
  for all armies and say the selection agrees in four of five, or report the stalker failure as a limitation of plain
  STLSQ with correlated candidates (a fix would be a fallback that keeps the strongest term, or standardising after
  removing the shared part, not tested here).

Question to think about before writing it up: is the focus term in Red's law a real effect if STLSQ drops it in three
of five armies, or a small correction the hand fit kept only because least squares keeps everything?
