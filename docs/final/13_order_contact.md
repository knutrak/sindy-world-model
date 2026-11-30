# Contact at the order limit (6) instead of the reach

## exp17 (one fit's rows)

K at the order limit equals K from the reach on 98.2% of the train rows.

Centre refits, one-step R² on val:

| K | terms | R² val | R² wd rows | R² hold rows | marines | marauders | stalkers | mixed | triple | walk_own_hold | walk_opp_hold | walk_own_wd | walk_opp_wd | walk_own_adv*K | walk_opp_adv*K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reach | 13 | 0.362 | 0.223 | 0.442 | 0.424 | 0.445 | 0.387 | 0.373 | 0.287 | -0.081 | 0.0 | 0.291 | 0.287 | 0.221 | 0.296 |
| order | 13 | 0.361 | 0.229 | 0.441 | 0.415 | 0.444 | 0.386 | 0.375 | 0.288 | -0.073 | -0.066 | 0.287 | 0.251 | 0.238 | 0.274 |
| hold | 13 | 0.362 | 0.229 | 0.442 | 0.426 | 0.445 | 0.387 | 0.376 | 0.287 | -0.075 | -0.066 | 0.293 | 0.256 | 0.233 | 0.275 |

Withdraw plateau c'/v (own side withdraws, enemy holds, W = 1, enemy not in contact by each K):

| army | reach K | rows (reach K) | order K | rows (order K) |
|---|---|---|---|---|
| marauders | 0.562 | 6761 | 0.562 | 6761 |
| marines | 0.05 | 3170 | 0.291 | 234 |
| mixed | 0.281 | 10762 | 0.423 | 6694 |
| stalkers | 0.523 | 7626 | 0.523 | 7626 |
| triple | 0.315 | 15972 | 0.337 | 14610 |

## exp19 (radius drawn per battle)

K at the order limit equals K from the reach on 98.3% of the train rows.

Centre refits, one-step R² on val:

| K | terms | R² val | R² wd rows | R² hold rows | marines | marauders | stalkers | mixed | triple | walk_own_hold | walk_opp_hold | walk_own_wd | walk_opp_wd | walk_own_adv*K | walk_opp_adv*K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reach | 11 | 0.334 | 0.197 | 0.407 | 0.479 | 0.368 | 0.296 | 0.398 | 0.271 | 0.0 | 0.0 | 0.299 | 0.259 | 0.248 | 0.292 |
| order | 13 | 0.339 | 0.203 | 0.417 | 0.485 | 0.374 | 0.305 | 0.399 | 0.276 | 0.0 | -0.072 | 0.311 | 0.235 | 0.255 | 0.263 |
| hold | 13 | 0.341 | 0.202 | 0.417 | 0.484 | 0.376 | 0.307 | 0.405 | 0.277 | 0.0 | -0.073 | 0.318 | 0.24 | 0.25 | 0.263 |

Withdraw plateau c'/v (own side withdraws, enemy holds, W = 1, enemy not in contact by each K):

| army | reach K | rows (reach K) | order K | rows (order K) |
|---|---|---|---|---|
| marauders | 0.512 | 337 | 0.512 | 337 |
| marines | 0.075 | 284 | 0.444 | 30 |
| mixed | 0.318 | 601 | 0.436 | 405 |
| stalkers | 0.48 | 301 | 0.48 | 301 |
| triple | 0.33 | 1020 | 0.349 | 954 |

## Reading (30 Nov)

- The diagnosis holds: with contact at the order limit, the marines' withdraw plateau rises from 0.05 to 0.29 (exp17)
  and 0.44 (exp19), and most marine rows the reach-based K called "not in contact" (3,170 -> 234 in exp17) were in
  fact contact for the script. Marauders and stalkers do not change (reach = order limit for them).
- The fit barely changes: the two K agree on 98 % of the rows. Centre R² val exp17 0.362 -> 0.361-0.362 (withdraw rows
  0.223 -> 0.229), exp19 0.334 -> 0.339-0.341. The hold term of the enemy becomes active (-0.07; physics -1).
- So: correct, and it removes the army pattern in the withdraw plateau, but it is not where the centre error is.
  The plateau is still 0.3-0.56, not 1 (left: staircase movement N/S/E/W, the 1.1 s smoothing of the rate, chasing
  inside reach). Untested: the effect in rollouts and the planner, where K comes from the model's contact gate
  (front margin < 0), which for marines would become front margin < 0.25.
