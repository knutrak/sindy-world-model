# Bigger battles: v2 and the own pipeline outside the training sizes: plan (27 Nov 2026)

Exploratory test asked by Knut. Written, with both scripts, **before any battle of exp16 is collected**. The frozen v2
models (`data/processed/v2_blind/frozen_v2.pkl`, checksums in `docs/generalisation/32_v2_frozen.sha256`) and the own
models are used unchanged; nothing is refitted.

## Question

All training data has Red 6-14 units (Blue 0.75-1.33 × Red). With bigger armies the formations are deeper and the
"who is in reach" phase lasts longer, which is what v2 models and the closure only approximates. Does v2's advantage on
the margin hold, or grow, outside the training sizes? And does its health prediction hold (the spread's contraction
time was fitted on the training sizes)?

## Data (exp16, `scripts/collect_bigger.py`, new seeds 63 x00 000 +)

Same scenarios, samplers (`CloseBattleSampler`: strength ratio, health, spawn distance, force ratio) and withdraw radii
as the training data; only Red's unit count range changes. The map's open band (31 × 15) limits marauders to 25 per
side, so marauders cannot go as far as marines.

| set | Red units | battles | first seed |
|---|---|---|---|
| marines, control | 6-14 (training range) | 500 | 63 000 000 |
| marines, mid | 20-28 | 500 | 63 100 000 |
| marines, big | 36-44 | 500 | 63 200 000 |
| marauders, control | 6-14 | 500 | 63 300 000 |
| marauders, big | 15-18 (Blue at most 24) | 500 | 63 400 000 |

Smoke test (3 battles at the largest sizes, scratch folder, not kept): 0.4-1.1 s per battle. Collection about 10 minutes.

## Evaluation (`experiments/generalisation/v2_bigger.py`, as the blind test `33`)

Start points every 8th step, horizons 1, 2, 4, 8 s, paired 95% bootstrap by battle; v2 against the army's own model
(marines, marauders), oracle (measured centre and spread) reported. States are counts / 10, so the big sets also take
both models outside the state range they were fitted on.

- **G1 (primary):** in the largest set of each army (marines big, marauders big), v2's margin error is below the own
  model's at **2 s and 4 s** (95% interval below 0), **in both armies**.
- **G2 (trend):** v2's margin R² gain over the own model at 4 s is larger in the largest set than in the control set
  (point estimates; marines over three sizes).
- **G3 health:** health error of v2 at most 1.05 × own at 2 s and 1.10 × own at 4 s in the largest sets.
- **G4 stable:** no non-finite state in any start point.
- Reported: every horizon and set, margin R², units-in-reach bias, the oracle.

**Expectation (Claude):** G1 holds in both; G2 holds for marines (the own closure's errors grow with depth); G3
uncertain, more likely missed for marines big, since the spread's contraction time was fitted on small armies; G4 holds.
The control sets should repeat the blind test (`33`).
