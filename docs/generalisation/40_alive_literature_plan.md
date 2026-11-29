# Alive laws from the literature in the candidate library: plan (28 Nov 2026)

Written before any fit or rollout. Script: `experiments/generalisation/v2_alive_literature.py`. **Train (fit) and val
(rollouts) only**; no held-out data. Frozen files are read, not written. Exploratory; val has been read many times.

## Why

The alive library of `alive="stlsq"` (`25`, `39`) offers the health-following law and single count terms (enemy alive,
enemy in reach, own alive, a constant). It has no product of own and enemy numbers, so Lanchester's linear law and the
laws between the linear and square laws could not be selected. This adds them and asks two questions:

- **Q1 (full library):** offered the classical laws next to the health-following law, does STLSQ still keep the law?
- **Q2 (count laws only, no law term):** if deaths had to be written as a classical attrition law in unit numbers, as
  Lanchester-type models do, which form does STLSQ choose, how well does it fit, and what does it cost v2 on val?

## Candidates added (all with expected sign −, table scales: units / 10, health in ten full units)

Enemy numbers are split by the fire share onto the type, as for the existing `A_opp` and `R_opp`.

| term | law | form |
|---|---|---|
| `A_own*A_opp` | Lanchester linear law (area fire; Lanchester 1916) | A' = −k A_own A_opp |
| `A_own*R_opp` | the same with enemies in reach | A' = −k A_own R_opp |
| `sqrt(A_own*A_opp)` | Helmbold (1965) with W = 1/2, half-way between linear and square | A' = −k A_opp (A_own/A_opp)^(1/2) |
| `sqrt(A_own*R_opp)` | the same with enemies in reach | |

Already in the library: square law (`A_opp`, `R_opp`; Lanchester 1916), logarithmic law (`A_own`; Peterson 1953),
constant losses (`1`). Laws with fitted exponents (Bracken 1995, Fricker 1998) are not linear in their parameters and
are left out; Helmbold's W = 1/2 stands in for the middle of that range. Deitchman's guerrilla model (one side linear,
the other square) is covered, since each side's equation is selected on its own.

## Variants

- **law (frozen):** the own models (`generalisation_frozen.pkl`, `stalker_model.pkl`, `triple_model.pkl`), as `39`.
- **selected (doc 39):** `alive="stlsq"`, old library. Re-run here as the reference; must reproduce `39`'s equations.
- **literature:** `alive="stlsq_lit"`, old library + the four terms (Q1).
- **count only:** `alive="stlsq_count"`, the literature library without `law` and `law*focus` (Q2).

All: same configuration, train rows (`rates_train_w9`), threshold 0.15 and sign rule (no other threshold is run).
Check: health, `p`, share and distance equations identical to the frozen own model (only alive may differ). v2's centre
and spread equations are the frozen ones (`frozen_v2.pkl`); the v2 fit does not use the alive equation.

## Measures

Per army (marines, marauders, stalkers, mixed, triple), side and type: the selected terms, and the train R² of the
alive equation (on the rows it is fitted on). On val, start points every 8th step, horizons 1, 2, 4, 8 s, as `39`:
health error, margin R², alive error; ratio and paired 95% bootstrap by battle (1,000) of each variant's v2 against
v2 (law). Marines are rolled out too (unlike `39`), as count only will differ there.

## Expectations (Claude, before running)

- Q1: the law is kept wherever it was in `39`; the product terms are rejected because the law term already is a
  product of own units and a rate set by the enemies in reach. Stalkers: unknown; the new terms correlate with `law`
  and `R_opp`, so the empty equation of `39` may stay or one product term may take the shared signal.
- Q2: an in-reach term (`R_opp` or `sqrt(A_own*R_opp)`) is chosen, not enemy alive; train R² clearly below the law's;
  on val, alive error up and v2's health error up by several per cent at 4 and 8 s, margin R² down.
- No variant is adopted from this: any change to the model would need its own plan.
