# Alive laws from the literature in the candidate library: results (28 Nov 2026)

Plan: `40_alive_literature_plan.md` (written before the run). Script: `experiments/generalisation/v2_alive_literature.py`
(2 min for all armies). Train rows for the refits, **val** for the rollouts (the evaluation of `39`, unchanged); no
held-out data. Output: `data/processed/generalisation/v2_alive_literature/` (`equations.txt`, `rows.json`,
`models.pkl`). Exploratory; val has been read many times.

Checks: in every variant the health, `p`, share and distance equations are identical to the frozen own models (max
difference ≤ 1e-9). The variant "selected" reproduces `39` exactly (same equations, same val numbers).

## What STLSQ selects (threshold 0.15, sign rule; train R² of the alive equation in brackets)

Terms: law = A·Ĥ'/H; R_opp = enemy units in reach (fire share); √(A·R_opp) = Helmbold W = ½ with enemies in reach.

| army | side, type | law (frozen) | selected (`39`) | literature | count only |
|---|---|---|---|---|---|
| marines | Blue | 0.663·law [0.199] | same | same | −0.203·R_opp [0.176] |
| | Red | 0.562·law + 0.260·law·focus [0.314] | same | same | −0.222·R_opp [0.269] |
| marauders | Blue | 0.614·law [0.077] | same | same | −0.137·R_opp [0.068] |
| | Red | 0.535·law + 0.159·law·focus [0.111] | 0.608·law [0.105] | 0.608·law | −0.141·R_opp [0.093] |
| stalkers | Blue | 0.657·law [0.048] | empty [−0.12] | empty | −0.075·R_opp [0.047] |
| | Red | 0.545·law + 0.215·law·focus [0.064] | empty [−0.15] | **−0.067·√(A·R_opp)** [0.045] | −0.067·√(A·R_opp) [0.045] |
| mixed | Blue marine | 0.578·law [0.127] | same | same | −0.185·R_opp [0.112] |
| | Blue marauder | 0.444·law [0.048] | same | same | empty [−0.08] |
| | Red marine | 0.506·law + 0.155·law·focus [0.192] | 0.352·law − 0.090·R_opp [0.194] | **0.592·law** [0.185] | −0.207·R_opp [0.177] |
| | Red marauder | 0.376·law + 0.140·law·focus [0.087] | 0.434·law [0.083] | 0.434·law | −0.073·R_opp [0.055] |
| triple | Blue marine, marauder, stalker | 0.477, 0.425, 0.449·law [0.04-0.09] | same | same | −0.158, −0.078·R_opp, empty |
| | Red marine | 0.407·law + 0.115·law·focus [0.114] | 0.475·law [0.110] | same | −0.095·R_opp − 0.082·√(A·R_opp) [0.108] |
| | Red marauder, stalker | 0.378, 0.349·law + focus [0.08, 0.05] | 0.436, 0.410·law | same | −0.078·R_opp, empty |

Lanchester's linear law (A·A_opp, A·R_opp) is **never kept**. In six equations a product term came out with the
wrong sign (fewer deaths with more own and enemy units) and was dropped by the sign rule. Enemy alive (the square law
with all enemies) is never kept either; when a count law is kept it is the square law with enemies in reach.

Train R² is low for every alive equation (0.04-0.31): deaths are whole units, so the per-step rate is lumpy whatever the
law. Where the count-only variant keeps a term it fits 2-40% worse than the law (stalkers Blue 0.047 vs 0.048, marines Blue
0.176 vs 0.199, mixed Red marauder 0.055 vs 0.087); three of its equations are empty (mixed Blue marauder, triple
Blue and Red stalker).

## Val: v2 with each alive equation against v2 (law)

Health ratio (v2 variant / v2 law) and alive error at 4 and 8 s; margin R² at 4 s; full rows with intervals in
`rows.json` and the script's output. The health-difference intervals exclude 0 for every ratio ≥ 1.005 except at 8 s for
marines count only (1.007, [−0.0012, +0.0026]) and stalkers literature (1.014, [−0.0001, +0.0012]).

| army | v2 (law): health err. 4 s, margin R² 4 s, alive err. 4 s | literature: health ratio 4 / 8 s | count only: health ratio 4 / 8 s | count only: alive err. 4 s | count only: margin R² 4 s |
|---|---|---|---|---|---|
| marines | 0.0544, 0.191, 0.092 | 1.002 / 1.001 | 1.023 / 1.007 | 0.105 | 0.208 |
| marauders | 0.0393, 0.400, 0.071 | 1.001 / 0.999 | 1.014 / 1.017 | 0.081 | 0.406 |
| stalkers | 0.0246, 0.533, 0.053 | 1.007 / 1.014 | 1.007 / 1.019 | 0.059 | 0.540 |
| mixed | 0.0657, 0.379, 0.071 | 1.001 / 1.000 | 1.056 / 1.029 | 0.085 | 0.385 |
| triple | 0.0879, 0.393, 0.068 | 1.002 / 1.002 | 1.052 / 1.091 | 0.082 | 0.399 |

For comparison, stalkers with the old library (`39`, empty equations): health ratio 1.040 / 1.109, alive error 0.098 at
4 s. With the literature library: alive error 0.075 at 4 s, 0.129 at 8 s (law 0.078). No state non-finite in any run.

## Against the expectations in the plan

- Q1, law kept wherever it was in `39`: **met** in all equations; products rejected: **met**. Stalkers: Blue stays
  empty; Red takes Helmbold with reach (√(A·R_opp)), which recovers most of the health loss of `39` (1.040 → 1.007 at
  4 s) but not the alive error at 8 s.
- Q2, an in-reach term chosen: **met** (R_opp almost everywhere, once with √(A·R_opp)); R² clearly below the law:
  **partly** (2-40% lower, not dramatic, since all alive fits are weak); v2's health error up several per cent at 4 and
  8 s: **met** for mixed and triple (5-9%), smaller for marines, marauders, stalkers (0.7-2.3%); margin R² down: **not
  met**: it is equal or slightly higher in every army (largest mixed 8 s −0.117 → −0.016, triple 8 s 0.113 → 0.149),
  while health and alive errors rise.

## Reading

- **The literature laws do not beat the health-following law.** Offered next to it, STLSQ keeps the law everywhere it
  kept it before; the linear law is never kept, and its product term usually has the wrong sign. In this game, deaths
  follow lost health (focused fire on a unit until it dies), not an encounter rate of own × enemy numbers.
- **Written as a classical count law, deaths follow the square law with enemies in reach.** That is the form the health
  equation already has (H' ∝ units in reach × fire share), so the count-only alive equation is close to a copy of the
  health equation with the health dropped. It costs alive accuracy everywhere and health accuracy where several unit
  types share losses (mixed, triple).
- **Selection is path dependent.** Adding terms that are never kept still changed mixed Red marine (0.352·law − 0.090·
  R_opp → 0.592·law) and turned stalkers Red from empty to a Helmbold term. The selected equation depends on what else
  is in the library, not only on the data. Worth one sentence in the report next to `39`'s stalker case.
- **Margin R² is not the measure to choose alive laws by:** the count-only variant has worse health and alive errors and
  a slightly better margin R², so errors on the two sides partly cancel in the margin.
- Nothing here is adopted; v2 keeps the hand law (as tested in `33`).

Question to think about: if deaths in the count-only model are "square law in reach" and health is also "square law in
reach", is the alive equation telling us anything beyond the health equation, or is the law term (deaths in step
with health) the whole content?
