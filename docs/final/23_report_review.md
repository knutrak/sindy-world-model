# Report review against the ITK writing guide (4 Dec 2026, 12 days to the deadline)

Guide: https://www.itk.ntnu.no/ansatte/lundteigen_ma/tips, plus the ITK fordypning page (mandatory items marked **M**).
Read from the compiled PDF of report commit d3c6b32. 30 "Notes for this part" boxes and 21 TODOs are still in the text.

## Overall
- Chapters 1, 4, 5 and 6 are written; the abstract, preface, ch. 2, ch. 3, ch. 7, ch. 8 and appendices A–D are notes,
  TODOs or content from the old pipeline. Written main text is about 30 pages; the remaining chapters add about 12–15,
  so the total lands near the 50-page target. Writing is the bottleneck, not experiments.
- The red thread now runs problem → method → results. It breaks at RQ2 and RQ4 (results do not answer them as asked)
  and ends at ch. 6, because the discussion and the conclusion that should close it are empty.

## Priority 1: missing parts the guide or ITK requires
1. **Abstract** (elevator pitch, no abbreviations): problem, what was done, main findings with one number each, main limitation.
2. **Preface (M)**: subject area and credits (TTK4550-type, 15 sp), intended reader, resources provided (SMAClite,
   FFI/NTNU), help received and from whom, AI use; also fill in the NTNU AI declaration form (handed in with the report in Inspera).
   Title page TODOs: course code, department, supervisors.
3. **Overall approach in ch. 1**: project type (method development plus testing), tools, how the work was organised with
   supervisor and FFI, AI use, and **how the literature search was done** (databases, search terms; can go in an appendix).
   Nothing about the literature search exists yet.
4. **Ch. 2 theory**: only guide notes. The guide asks for theory that is explained, justified and tied to its use, not
   summarised. Needed: Lanchester (square/linear, heterogeneous), SINDy + STLSQ + SINDYc + derivative estimation +
   bootstrap, world models and receding-horizon planning. 4–5 pages. Sources still missing: constrained/grey-box SINDy (sign rule), parametric SINDy, planning against an unknown opponent.
5. **Ch. 3 related work**: notes only. 2–3 pages: what others did, what differs here, the gap.
6. **Ch. 7 discussion**: empty apart from a stale paragraph. Must hold: RQ answers with certainty, discovered or designed
   (the knowledge-vs-method table in 6.3 is the evidence now), assessment of the method, uncertainty and assumptions
   (5.7.1), transfer to other simulators, limitations, and **sustainability ½–¾ page (M)**.
7. **Ch. 8 conclusion and further work**: empty. Conclusion back to the problem, nothing new; further work traceable to the discussion.
8. **Test sets**: never run. 4.4 and 5.9.3 already say they "were read once" — currently untrue. Run them, or rewrite as val-only.

## Priority 2: consistency (left over from the old pipeline or from questions in the text)
9. Questions left in the text: ch. 1 "(I have now idea if FFI has any connection to VR forces…", "(Should I even include RQ5…";
   ch. 4 "I am not really modelling health regen…", "Should I rallly include the red scan radius…". Decide and remove.
   Typo "Forskningsintitutt"; "Losses in combat has".
10. **"margin" means two things**: a unit's distance beyond reach (5.2) and Blue's minus Red's health share (5.9, ch. 6,
    "margin R²", "final margin"). The guide asks for one term per concept. Rename one (for example "health lead").
11. **"one fit"** is project jargon used in markers and some text; an examiner meets it undefined. Name the model once
    in ch. 1 (for example "the shared model") and use that.
12. **RQ2 (state representation)** is not answered by the results; the earlier comparison of state levels was removed,
    and 5.2 and 1.4 have TODOs about it. Either bring back a condensed comparison (half a page, one table) or answer RQ2
    in ch. 7 from what the one fit shows (centre/spread enough for damage, not for movement; the oracle result) and say
    honestly what was compared earlier.
13. **RQ4** asks about force sizes, unit types *and unit properties*; properties are explicitly not reported (1.3) and the
    test against the game's Red is a TODO. The answer in ch. 7 must say which parts are answered.
14. **Stale content**: notation list (H_B, N_B, distance d, firepower k; not H_s^t, A_s^t, c, Δ, K, F, W, ρ, dps, D);
    appendix A (frozen per-army v2 equations with a distance equation); appendix B (exp06–exp12, not exp17);
    appendix C TODOs (C.1 duplicates 6.6; C.2 is cited from 4.2 for stand and kite); appendix D (old WorldModel API);
    5.10 interface (wraps the earlier models); limitations paragraph on shields (describes old data — exp17 starts shields full);
    7.2 and 7.4 notes about v2; figures 4.3 and 4.4 (old data, show the old distance state).
15. Contributions (1.4): six items, "simple baselines" now understates Lanchester/NN/dense SINDy; the test bed is long.
    Trim to four or five that match ch. 6 and the RQs. Outline (1.5) has a TODO and must match the new ch. 6.
16. Planning result in 6.5 says "keep worked best" without the caveat from 5.7.1 that keep reads Red's intent. Add half a sentence.
17. Fig. 4.1 uses Blizzard images with an open copyright TODO; the guide prefers own figures. Drop it or replace with the SMAClite view.
18. Fig. 5.1 needs **completion criteria per step** (the guide asks for them explicitly).

## Priority 3: quality
19. Uncertainty: intervals are given for one fit vs per-army and for planning, not for the baseline comparison in 6.3 or
    the prediction table 6.2. One sentence on the size of the bootstrap intervals, or intervals for the key comparison (one fit vs NN at 8 s).
20. References: 4 arXiv preprints for work with peer-reviewed versions (check Ha & Schmidhuber, DreamerV3); numbered style
    must be in order of first citation; web pages need access dates.
21. Remove all "Notes for this part" boxes and repository paths before submission (`\shownotesfalse` hides markers but check the notes boxes too).
22. Tense and filler: mostly fine in ch. 4–6; ch. 1 uses "is studied", "will" absent — good.

## Suggested order for the 12 days
1. Decide RQ2/RQ4 framing and the "margin" term (1 hour) → fix ch. 1 questions, notation, contributions, outline.
2. Run the test sets (half a day) → fill 6.2/6.4 TODOs; decide on the 6 s planner rerun (or drop the TODO).
3. Write ch. 7 and ch. 8 (2–3 days) — they close the red thread.
4. Write ch. 2 and ch. 3 with sources (3 days), including the literature-search description.
5. Appendices: one-fit equations, exp17 datasets table, reproducibility; drop A/C content from the old pipeline (1 day).
6. Abstract, preface, AI declaration, title page, sustainability (1 day).
7. Final pass: remove notes, check references, read as an examiner (1 day).
