# Handoff 9 Dec 2026: report state, decisions, numbers, plan (deadline 16 Dec)

Read this first in a new session. It replaces `HANDOFF_writing.md` (30 Nov) for anything that changed since.

## 1. Where things stand
- Report (`report/`, own git repo synced with Overleaf; commit b49e3c6, tag `baseline-2026-12-08` = before the cuts):
  ch. 1, 4, 5, 6 written; abstract, preface, ch. 2, 3, 7, 8 are still notes boxes; appendices A-D written.
  ~48 pages from ch. 1 to the end of appendix D. Target 40-50 in total, so ch. 2 + 3 + 7 + 8 must fit in ~5-8 pages.
- The final model is fixed (cut-off 8 Dec, protocol amendment 2 in `00_protocol.md`, checksums) and the **test sets
  have been read once** (`24_test.md`). Do not change the model now.
- Code repo pushed to GitHub (knutrak/sindy-world-model); README rewritten 8 Dec.

## 2. Decisions (do not reopen)
- The model is **"the shared model"** (was "one fit" in code/docs): one set of four SINDy equations (health, units
  alive, centre and spread of the margins) for every army, unit type and side; unit types differ only through game
  statistics. Physical library, STLSQ, sign rule, thresholds 0.15 (health, alive) and 0.05 (centre, spread).
- **"Lead"** = Blue's health share minus Red's ("lead R²", "final lead"). **"Margin"** only = a unit's distance to its
  nearest enemy minus its reach.
- exp17 stays final. Side checks exp18-23 (withdraw radius rules, stand instead of hold, exp21 with its own test,
  never read) changed nothing worth adopting; in the report they are one row each in table 6.6 and a short note in ch. 4.
- RQ2 evidence = earlier models, condensed in appendix C.1. RQ4: force sizes and unit types answered, single unit
  properties not, opponent transfer answered by the game's-Red test.
- Planning is a test of the model, not a main result; RQ5 is Phase 2.

## 3. Key numbers (validation / test)
- One-step R² (physical): health 0.66, alive 0.26, centre 0.36, spread 0.10 (val and test identical to 2 decimals).
- Lead R² at 8 s, mean over armies: val 0.49, **test 0.48**; health error at 8 s 0.053 / 0.054; persistence 0.24.
- With measured centre and spread: lead R² at 4 s 0.66-0.72 (+~0.2) → movement is **a large part** of the error,
  not "the largest" (changed 9 Dec, report 035a263): ~¾ of the 8 s health error remains with centre and spread
  known, and no damage-side oracle was run, so no ranking of error sources is shown. Use this wording in ch. 7/8.
- Contact predicted 0.38 s late. Physics check: health slope vs game fire 0.86 / 0.87 / 0.92 (marine/marauder/stalker).
- Shared vs separate per-army fits (test): shared better for stalkers, mixed, three types; marines worse; marauders
  better up to 4 s, worse at 8 s.
- Game's Red (unseen opponent, Red's intent given as advance/nearest): lead R² 0.45-0.52 up to 4 s, 0.07 at 8 s;
  health one-step 0.72 but centre -0.06 (movement does not transfer); with measured positions 0.51 at 8 s.
- Baselines at 8 s (val, lead R² / health error): Lanchester with game rates -1.57 / 0.145; Lanchester fitted 0.33 /
  0.084 (fitted rate 0.31 = a third of units firing); neural network 0.21 / 0.056 (best one-step and short horizon,
  drifts); NN on states+intents only 0.01; dense generic SINDy 0.25; dense challenger 0.53 (150 terms).
  Knowledge vs method table: SINDy 0.25 → 0.49, NN 0.01 → 0.21 (both columns: SINDy wins over several seconds).
- Planning (Red with intents): planner beats random by +0.10 to +0.17 final lead, within 0.01-0.03 of the best
  single intent, 0.17-0.22 below the perfect-model planner. The "keep" planner reads Red's intent from Red's policy
  (stated in 5.7.1 and 6.5).

## 4. Report map (what is where)
- ch. 4: SMAClite, unit table, intents (hold differs from advance only before contact; withdraw radius two sentences),
  data collection + splits paragraph, fig. 4.3 battle frame (older data, optional cut), **new fig. 4.4** (one battle:
  H, A, c, Δ, intents).
- ch. 5: overview fig. 5.1 + tables 5.1 (parts) and 5.2 (steps with completion criteria), state with **margin
  figure**, game inputs (dps formula), units in reach and fire, the equations, identification + libraries,
  simulation + **5.7.1 what the model sees** (fit vs predict vs plan; leakage discussion), baselines (paragraph),
  evaluation (metrics, checks, development/test with dated cut-off, planning test), 5.10 interface (3 sentences).
- ch. 6: 6.1 equations (table 6.2, **physics-check figure**), 6.2 prediction (horizon figure, **val-vs-test figure**),
  6.3 baselines (3 figures: baselines over horizon, example battle, sparsity; knowledge-vs-method table),
  6.4 armies (table, game's-Red paragraph), 6.5 planning (figure), 6.6 what else was tried (table), 6.7 summary (4 bullets).
- Appendices: A inputs from the game, B data sets (exp17 + exp18-23), C state in earlier models / planning variants /
  discrete time / prediction errors by army, D reproducibility.
- Figures are made by `experiments/final/report_figures.py` (`uv run --no-sync python experiments/final/report_figures.py <name>`).

## 5. Open items (priority order) and plan
1. 9 Dec: Knut's skeleton read (headings, first sentences, captions) for the red thread.
2. 10-11 Dec: ch. 7 (RQ answers with certainty, discovered vs designed, planning vs prediction, limitations incl.
   5.7.1 points and hold≈advance, transfer, **sustainability ½ page, required by ITK**) and ch. 8 (no new claims;
   further work traceable: stand/random withdraw margin data, multi-step NN, opponent intent inference, movement model,
   interface for the shared model, Phase 2 LLM).
3. 12-13 Dec: ch. 2 (≤3 p: Lanchester, SINDy/STLSQ/SINDYc/derivatives/bootstrap, world models + receding horizon) and
   ch. 3 (≤1.5 p); literature-search description; missing sources noted in the notes boxes.
4. 14 Dec: ch. 1 approach (project type, tools, supervision, literature search, **AI use**), abstract, preface
   (credits, reader, resources, help, AI), NTNU AI declaration form, title-page TODOs.
5. 15 Dec: examiner read, cut to ≤50 pages (optional cuts: fig. 4.3, appendix C.2), `\shownotesfalse`, check refs.
6. Smaller: 6 s planner rerun TODO (run or drop), fig. 1.1 source TODO, notation units check, references (arXiv →
   peer-reviewed where possible).

## 6. Working agreements
- Knut writes ch. 7/8 reflections; Claude reviews as a sparring partner (examiner questions, number checks, cuts).
- Report repo: Claude may commit and push report edits, but **pull first**, and not while Knut edits in Overleaf.
- Code repo: Knut commits and pushes (Claude gives commands), except when a protocol step requires a commit.
- Build locally: LaTeX in `/Library/TeX/texbin` (not on PATH); biber needs an arm64 copy
  (`lipo /Library/TeX/texbin/biber -thin arm64 -output <scratch>/bin/biber`), latexmk with `-outdir` in scratch,
  create the report's subfolders in the outdir first, use `-g` if latexmk remembers an old biber error.
  Render pages with `gs -sDEVICE=png16m`.
- Writing style (guide + Knut): readable for someone who does not know SMAC, short sentences, one term per concept,
  present tense for facts, past for what was done, no "will" outside ch. 1.
- Review checklist against the ITK guide: `docs/final/23_report_review.md`.
