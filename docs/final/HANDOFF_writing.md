# Handoff for writing: the one fit, its results, and the state of the report (30 Nov 2026)

Entry point for the writing chat (updated 30 Nov evening: ch. 1–5 of the report rewritten, see section 7). Everything about the final model and its results that the report needs, where the
numbers live, what is still open, and how the report stands against the writing guide. Deadline: **16 Dec 2026**
(preparation thesis, TTK4550-type fordypning, about 50 pages).

## 1. The decisions (Knut)

- **One model:** the **one fit** is the main model for both the method (ch. 5) and the main result (ch. 6). It is
  one set of SINDy equations shared by every army type, unit type and both sides.
- **Earlier work is the path:** the per-army models, pipelines v1/v2 and the planning studies become the path to the
  final design, not separate results.
- **Marines:** their per-army advantage is accepted as the price of one model; no reweighting.
- **Walking:** units avoiding each other is left to the dynamics; the fitted walking coefficient is kept as it is.
- **Writing first:** writing starts now. The 6 s planner rerun and the single test-split check come later.
- **Red thread:** the most important thing in the report is a red thread that connects everything from problem to
  results.

## 2. Data: exp17, the final dataset

- **Battles:** five armies, each with its own map: marines (10m_vs_10m), marauders, stalkers, mixed (marine +
  marauder) and triple (marine + marauder + stalker).
  - Red has 6–18 units; Blue has 0.75–1.33× Red's count.
  - Shields start full; the battle limit is 90 s.
- **Intents:** both sides play random intent schedules. Segments last 1–4 s; movement is advance 0.5, hold 0.3,
  withdraw 0.2; the target (nearest or focus) is 50/50. Red plays through `MirrorRed` on its own random stream.
- **Splits:** train 30k, val 5k, test 10k, and test_game_red 5k (Red played by the game's script).
  - Seeds start at 64 x00 000.
  - Collected by `scripts/collect_final.py` at commit 2e0f245.
  - Protocol: `docs/final/00_protocol.md`.
- **Test splits:** **never read during development.** Neither test split has been built or read yet.

## 3. The model (`src/sindy_wm/models/universal.py`, rollout `src/sindy_wm/models/one_fit.py`)

### States and inputs

**State per (side, unit type):**
- **H:** health, where 1 = ten full units.
- **A:** units alive / 10.
- **c:** centre (median) of the units' nearest-enemy margins (distance minus reach).
- **s:** spread of those margins (back − front).
- **Units in reach:** A times the share read off front c − s/2, centre c and back c + s/2 (`interp_share`).

**Inputs:** each side's movement shares (advance, hold, withdraw) and its focus.

**Game stats inside the terms:**
- dps, with SMAClite's bonus (marauder +10, stalker +5 against armoured); shields take the hit before armour.
- Speed, full health (hp + shield), unit size (2·radius), reach capped at 6, and the withdraw radius.

### Fitting

- **Method:** STLSQ on standardised terms, with a sign rule on the physical terms.
- **Thresholds:** health and alive 0.15; centre and spread 0.05.
- **Rows:** every 4th step; rates smoothed with a Savitzky-Golay window of 9 steps (1.125 s).
- **Fire:** the health equation is fitted on the *measured* fire allocation.

**Three libraries:**
- **physical:** hand-built from the game's rules.
- **challenger:** physical plus a generic degree-2 block of H, A, H_opp, A_opp, c, s, exp(−c), exp(−s).
- **generic:** a degree-2 polynomial in the states and intents, with hold as the reference.

### The fitted equations (physical library, train; val one-step R² in brackets)

```
health' = +0.709·damage + 0.110·damage_alive                                              (0.659)
alive'  = +0.539·law          law = H_rate·A / max(H, 0.1·A)                              (0.255)
centre' = −0.352·walk_own_adv + 0.221·walk_own_adv·K − 0.081·walk_own_hold + 0.291·walk_own_wd
          − 0.363·walk_opp_adv + 0.296·walk_opp_adv·K + 0.287·walk_opp_wd
          − 0.207·wd_in_own − 0.239·wd_in_opp + 0.151·contact − 0.152·contact·c + 0.608·D_opp·l − 0.135   (0.362)
spread' = −0.130·contact·s + 0.122·wd·contact·v + 0.070·wd_opp·contact·v − 0.666·D_own·l + 0.375·D_opp·l − 0.052  (0.102)
```

**How the libraries compare:**
- **Challenger:** keeps 0 generic terms in health and alive. In centre it keeps 10 (+0.02 R²), in spread 20 (+0.02).
- **Generic baseline:** health 0.439, alive 0.129, centre 0.341, spread 0.074.
- **Physical terms read as physics:** damage near 1 after the smoothing bias; the walking terms are about −v when
  far apart (−0.55 on clean rows; −0.35 overall, pulled down by misfit of the contact and withdraw rows).
- **Doc:** `docs/final/02_one_fit_rates.md`.

### Checks and fixes on the way (all in the development log)

- **Missing bonus damage:** the physics check found it. After the fix, the health slope is 0.80–0.92 for every type.
- **Alive law:** not selected until health per unit was floored at 0.1 of a full unit (0.07 % of rows had outliers).
- **Walking gate:** a per-unit gate instead of the median gate changed nothing.

### Symmetry: Blue and Red share the equations

- **By construction:** the equations use own/opp roles, so Blue's equations depend on Red's intents through the opp
  walking terms, wd_in_opp and wd_opp in spread.
- **Health and alive:** they use Red's intent only indirectly, through the fire and the reach.
- **Separate Blue-only and Red-only refits:** every coefficient agrees within 0.03. Examples: damage 0.709 / 0.709;
  walk_own_adv −0.368 / −0.349; D_opp·l 0.635 / 0.603.
- **Own vs opp terms:** nearly mirror images (advance −0.352 / −0.363, withdraw 0.291 / 0.287): the closing speed is
  the sum of both sides' walking.

### Rollout (Euler, 0.125 s, both sides' intents as inputs)

- **Target choice:** each attacker splits its fire over the enemy types by their units in reach.
- **Team contact:** K = min(1, units in reach).
- **Withdraw fire fix (29 Nov):** a withdrawing side does not fire: fire × (1 − attackers' withdraw share).
  - In the game, a withdrawing unit walks away instead of shooting. It deals 0.9–1.2 % of the measured fire, but the
    old rollout formula gave it 5–9× that.
  - Total fire was overstated by 3–19 %; after the fix the ratio is 0.97–1.11 (marines still 1.11, from advance and
    hold).
  - No refit was needed.

## 4. Results on val (development; the test is not run yet)

### Rollouts

From every 8th step, 8 s ahead. Docs: `docs/final/06_withdraw_fire_rollout.md` and `07_bootstrap_eval_wd_fire.md`;
the older `03` and `04` are from before the fix.

| army | margin R² 4 s, before → after the fire fix | health error 8 s | per-army − one fit, margin R² 4 s [95 %] |
|---|---|---|---|
| marauders | 0.386 → 0.456 | 0.051 | [−0.022, −0.003] |
| marines | 0.343 → 0.498 | 0.076 | [+0.052, +0.075] |
| mixed | 0.418 → 0.528 | 0.055 | [−0.097, −0.079] |
| stalkers | 0.464 → 0.543 | 0.037 | [−0.068, −0.053] |
| triple | 0.444 → 0.538 | 0.046 | [−0.113, −0.094] |

- **One fit vs per-army fits:** the one fit beats the per-army fits of the same library in 4 of 5 armies; marines
  are the exception.
- **Why marines:** short battles with little health give few rows per battle (7.7 % of rows; triple has 36.7 %).
- **Challenger:** +0.00 to +0.03 over physical. The generic library is clearly worse everywhere.
- **Oracle (measured c and s):** adds +0.16 to +0.23 margin R². **Movement is now the largest remaining error.**
- **Contact:** predicted 0.38 s late (median).
- **Bootstrap of the fit (30 refits of train):** every physical term is kept in 100 % of refits (contact·c 80 %), with
  coefficients within about ±0.02.
  - In the challenger, generic terms are kept in at most 10 % of refits in health and alive.
  - In centre, 9 generic terms are always kept but with wide ranges; in spread, 20 are kept with narrow ranges.
  - Doc: `docs/final/05_bootstrap_fit.md`.

### Planning

New battles in the simulator, seeds 65 000 000 +, 100 per army and kind of Red. Doc: `docs/final/08_planning.md`.

**Setup:**
- **Planner:** re-plans every 1 s. It rolls the one fit forward per candidate (five intents for 2 s, then
  advance/nearest up to a **4 s horizon**) and picks the best predicted margin.
- **Red's intent:** assumed to be kept, averaged over Red's schedule, or the worst case.
- **Comparisons:** five fixed intents, random schedule, and an oracle (the same scheme in real simulator copies).

**Margin difference, planner (keep) minus reference:**

| army | vs best fixed (Red intents) | vs best fixed (Red script) | vs oracle |
|---|---|---|---|
| marauders | −0.013 [−0.043, +0.016] | +0.005 [−0.017, +0.026] | −0.17 / −0.23 |
| marines | −0.011 [−0.042, +0.020] | −0.051 [−0.088, −0.018] | −0.17 / −0.24 |
| mixed | −0.028 [−0.057, +0.001] | −0.017 [−0.060, +0.025] | −0.22 / −0.26 |
| stalkers | −0.023 [−0.051, +0.004] | −0.009 [−0.024, +0.006] | −0.18 / −0.26 |
| triple | −0.032 [−0.067, −0.000] | −0.003 [−0.024, +0.018] | −0.20 / −0.21 |

- **Overall:** the planner is as good as the best fixed intent, never better, and far below the oracle. The oracle
  reaches about +0.30 margin and 88–94 % wins.
- **Against random:** the planner beats Blue's random schedule by +0.10 to +0.17 against Red with intents.
- **Red assumption:** average and worst case are no better than keep (stalkers about −0.13).
- **What the planner picks:** advance/nearest or hold/nearest 91–97 % of the time; hold and advance play the same
  once the sides are in contact.
- **Horizon:** the earlier sweep (`docs/planning/57_horizon_sweep.md`) found **6 s** best. **A 6 s rerun is still
  to do** (about 30 min, paired with the 4 s battles):
  `uv run --no-sync python experiments/final/planning.py run --n 100 --policies plan-keep:h6 plan-average:h6 plan-worst:h6 oracle:h6`
  - The analyse step needs the oracle reference changed to h6.
- **Possible reading:** "a good predictor is not yet a good planner". The model predicts the margin, but it must rank
  candidates that differ only briefly. This matches the earlier planning studies, where the gap was the timing of
  short-horizon geometry.

## 5. Where everything is

| what | where |
|---|---|
| protocol | `docs/final/00_protocol.md` |
| development log, one line per step | `docs/final/01_development_log.md` |
| rates / rollouts / bootstrap / fire fix / planning | `docs/final/02`–`08` |
| library and rows | `src/sindy_wm/models/universal.py`, tests `tests/test_universal_library.py` |
| rollout, shared by val and planner | `src/sindy_wm/models/one_fit.py` (reproduces the val rollouts exactly) |
| planner | `src/sindy_wm/envs/planner.py: OneFitPlannerPolicy` |
| scripts | `experiments/final/`: `physics_check.py`, `one_fit.py`, `walk_gate.py`, `one_fit_rollout.py`, `bootstrap.py`, `planning.py` |
| fitted model and cached rows | `data/processed/exp17_final/one_fit/` (`fit_rates.json`) |
| planning rows | `data/processed/exp17_final/planning/<army>_<red>.csv` |

**Commits:** 7a1a188, c56a48b, 482c734, e06b63a (bootstrap and the withdraw fire fix). **Not committed yet:**
`one_fit.py` (model), `planning.py`, the planner class, `08_planning.md`, and this file.

## 6. Still open before ch. 6 is final

1. **Commit:** the planning work.
2. **6 s planner rerun:** see above.
3. **Cut-off for model changes:** then build and run the `test` and `test_game_red` splits **once**
   (`scripts/build_typed_states.py ... --held-out`; the rows script refuses test splits, so an eval script is needed).
   Report them next to val.
4. **Known weak spots:** marines' fire is overstated by 11 % (the units-in-reach estimate); contact is 0.38 s late;
   the movement equations hold the largest remaining error.

## 7. The report (`report/`, its own repo synced with Overleaf; pull first)

**Writing guide:** M. A. Lundteigen, https://www.itk.ntnu.no/ansatte/lundteigen_ma/tips. What it asks for:
- **Red thread** from background and problem through theory to results, checked regularly.
- **Chapters:** introduction (motivation; problem, goal, RQs and subtasks; approach incl. literature search and
  **use of AI**; delimitations; outline), then method (main steps and *why*), theory, own contributions, discussion
  (methods, results, uncertainty, transferability, **sustainability, ½–¾ page, required**), and conclusion plus
  further work (no new claims; further work traceable to the discussion).
- **Executive summary:** an elevator pitch with no abbreviations.
- **What examiners value:** a precise problem; theory discussed, not summarised; method steps as a flowchart with a
  completion criterion per step; uncertainty discussed; terms and abbreviations defined at first use.
- **Writing:** start each section with a bullet list of its content, then write short paragraphs to the bullets.
  Use present tense for established facts and past tense for what was done; no "will" outside ch. 1. Make the text
  concise, without AI vagueness.
- **Length:** about 50 pages for 15 sp.

**State on 30 Nov, evening (report commit 5d65e94, pushed to Overleaf).** Chapters 1–5 were rewritten for the one
fit. Every rewritten part is marked in the PDF:
- **Markers:** a green bar in the right margin and a green label `[Rewritten 30 Nov (one fit): …]`
  (`\begin{rewritten}{…}`); single changed sentences are in green (`\new{…}`); inside guide boxes, only a green label
  (`\rewritelabel{added note}`).
- **Hiding them:** `\shownotesfalse` in `preamble/notes.tex` hides all markers; the text stays.
- **Old text:** in the report's git history (commit d27c497).
- **When Knut has read and accepted a part:** remove its markers.

**What each chapter now holds:**
- **ch1:** motivation and RQs kept.
  - The problem statement has both sides with intents and asks for one set of equations for every army, type and side.
  - Scope is rewritten (5–24 units, Red with intents, the game's Red only as a test, unit statistics as the scenario
    parameters the project description asks for).
  - Contributions and outline are rewritten.
- **ch2–3:** still mostly guide boxes. The system equation now has u_B, u_R and the unit statistics as π. Each guide
  box has a note on what the one fit uses: STLSQ with standardisation and the sign rule, both sides' intents,
  Savitzky-Golay bias on withdraw, the two bootstraps, and the Red assumptions in planning. ch3 also has sources to
  find: parametric, constrained and grey-box SINDy; multi-type Lanchester.
  **The theory prose is not written.**
- **ch4:** Red plays its own intents in the data, and the game's Red only in tests. Intents and control vectors are
  per side. Data collection describes exp17. The battle table is computed from exp17 train (median duration
  11.9–30.0 s, Blue wins 50 % in every army). The splits are the four sets, with the test sets read once.
- **ch5, rewritten throughout:**
  - overview with a new figure 5.1 and table 5.1;
  - the state (no distance);
  - **new 5.3**, game inputs with the dps formula;
  - 5.4, units in reach, contact, fire split and incoming fire with the withdraw rule;
  - 5.5, the four equations with candidates and expected coefficients (table of the centre terms);
  - 5.6, fitting on 3.7 M rows, plus the three libraries;
  - **new 5.7**, simulation;
  - baselines (persistence, per-army fits, generic and challenger, oracle c and s);
  - metrics, checks (physics before fitting, expected values, stability, the two sides), development and test data,
    and the planning test;
  - the interface section is kept, with a TODO.
  - **Fitted numbers are not in ch5; they go to ch6.**
- **ch6–8, abstract:** untouched. They still describe the old pipeline. ch6 refers to the removed `sec:met:distance`,
  so it shows `??` until it is rewritten.

**Red TODOs Knut must decide (in the PDF):**
1. **Red thread** (below): whether the path through earlier models goes into results or discussion; the outline in
   ch1 and the guide box of ch5 depend on it.
2. **State comparison:** does the comparison of team-level, unit-type and unit-level states (earlier models, RQ2) stay
   a contribution, and where is it reported? This also decides the one or two sentences in 5.2 on why the final state
   was chosen.
3. **Earlier baselines:** linear extrapolation, Lanchester, team level and MLP. Run any of them for the one fit, or
   report them only for the earlier models?
4. **Figures:** make figures 4.x (battle frame, example battle) from exp17, and show Red's movement too.
5. **Appendix B:** add exp17, with the earlier datasets as history.
6. **Properties reference:** keep the reference to the properties experiment in 1.3?
7. **Cut-off:** a date for model changes, then the test sets once.
8. **Planner horizon:** the 6 s rerun.
9. **Interface:** put the one fit behind it (Red's intent is now an input too).
10. **Figure 5.1:** add a completion criterion for each step, as the writing guide asks.
11. **Sign rule:** find a source (constrained SINDy?) or present it as a choice made here.

**Still missing against the writing guide:** theory prose (ch2–3); the sustainability section (½–¾ page, required);
the literature search and AI use in ch1 (the approach); the abstract as an elevator pitch; the conclusion; ch6 for
the one fit.

**Proposed order from here:**
1. **ch6 results for the one fit (1–4 Dec):** fitted equations against the expected values, one-step R², rollouts
   with intervals, the fire fix, the side symmetry, planning, and the test numbers once the cut-off is set.
2. **ch2 + ch3 theory and related work (5–8 Dec).**
3. **ch7, incl. sustainability (9–11 Dec).**
4. **ch1 approach (literature search, AI use), ch8, abstract (12–14 Dec).**
5. **Read-through for the red thread, terms and references; remove the markers (15–16 Dec).**

**Open question for Knut, which decides how ch5/6 are built:** is the red thread "a world model built in steps,
ending in one fit for all battles" (old models as the path), or "one fit for all battles" from the start (old models
only in the discussion and appendix)? Second open question raised on 30 Nov: should ch5 already argue that selecting
among designed terms is still identification, or leave that argument entirely to "discovered or designed?" in ch7?

**Compiling locally:** MacTeX's biber fails on this macOS. Make an arm64 copy with
`lipo /Library/TeX/texbin/biber -thin arm64 -output <scratch>/bin/biber`, put it first in PATH, and run
`latexmk -pdf -outdir=<scratch>/build main.tex`; the first run may need a second pass. To look at pages, render them
with `gs -sDEVICE=png16m` (pdftoppm and pdftotext are not installed).

## 8. How to work with Knut

- **Sparring partner:** ask questions about results and review his drafts; don't hand over conclusions.
- **Readable text:** no unexplained jargon, but keep the level of the 1.1 draft.
- **Report repo:** may commit and push the report repo to Overleaf (pull and compile first, never force-push).
- **Code repo:** commit only when asked; Knut pushes.
- **Spent seeds:** never touch spent sets (exp14, exp15, exp16, the exp12 test split, seeds 40/50/60–63 x00 000) or
  the exp17 test splits during development.
