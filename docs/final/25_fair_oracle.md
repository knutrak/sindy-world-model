# Fair oracle planner (9 Dec 2026, after the report review)

Question: the oracle planner (`oracle:h4`, the game as the model) copies Red's policy, so it knows Red's future
intents. How much of the 0.17-0.22 gap between plan-keep and the oracle is model error, and how much is knowing
Red's future?

Variant `oracle-keep:h4` in `experiments/final/planning.py`: the same copy of the game, but in the copy Red keeps
its current intent (read from Red's policy, as plan-keep does). Same information about Red as plan-keep; only the
model differs. Red with its own random intents, the same 100 battles per army (seeds 65 000 000 + ...) as
`08_planning.md`; rows appended to `data/processed/exp17_final/planning/<army>_intents.csv`. Run time 481 s, 8 workers.
Not run against the game's script (there the copy runs the script itself, so it equals `oracle:h4`).
The model and the test sets are not touched.

Final lead (mean over 100 battles) and paired differences (95 % bootstrap over battles):

```
           keep   fair   full   best fixed  won (fair)  fair - keep (model)      full - fair (Red's future)  fair - best fixed
marauders  0.128  0.257  0.303  0.141       0.85        +0.129 [+0.094, +0.164]  +0.046 [+0.021, +0.074]     +0.116 [+0.084, +0.149]
marines    0.133  0.235  0.301  0.144       0.79        +0.102 [+0.069, +0.140]  +0.066 [+0.038, +0.096]     +0.091 [+0.056, +0.127]
mixed      0.148  0.294  0.367  0.176       0.87        +0.146 [+0.104, +0.192]  +0.074 [+0.041, +0.109]     +0.118 [+0.076, +0.159]
stalkers   0.122  0.255  0.300  0.145       0.87        +0.132 [+0.088, +0.178]  +0.046 [+0.018, +0.074]     +0.109 [+0.070, +0.148]
triple     0.109  0.265  0.312  0.141       0.85        +0.156 [+0.114, +0.199]  +0.047 [+0.025, +0.070]     +0.124 [+0.091, +0.157]
```

Reading:
- Model error is 0.10-0.16 of the gap (60-77 %), knowing Red's future 0.05-0.07 (23-39 %). All intervals exclude 0.
- Without knowing Red's future, a perfect model still beats the best single intent by 0.09-0.12 and wins 79-87 %.
  So the planning scheme can find better intents than any fixed one; the shared model's errors are what stop it.
- The report's old sentence ("the gap is in the model") was mostly right, but about a third of the gap was knowledge
  of Red. Report text to update: 6.5, 6.7 last bullet, C.3 (one row), 5.9.4 (the fair reference).
