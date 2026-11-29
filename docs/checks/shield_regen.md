# Shield recovery of stalkers (val, 27 Nov)

Script: `experiments/checks/shield_recovery.py`. Recovered shield as a share of all damage dealt to stalkers (shield + hp lost), split by whether the unit had been hit before.

| data | battles | start shield / max (median) | recovered before first hit | recovered after a hit |
|---|---|---|---|---|
| exp07_stalkers | 300 | 0.73 | 9.7% | 1.9% |
| exp12_triple | 500 | 0.72 | 8.4% | 0.9% |

Reading: recovery during combat is small. The larger part is shield refilling during the approach, because the sampler's start health fraction lowers the shield too and an unhit unit has no cooldown running. No equation of the model lets health rise. Reported as a limitation (report, section Limitations); not modelled.
