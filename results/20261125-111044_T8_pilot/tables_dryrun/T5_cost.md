**T5_cost. Runs, failures and cost by condition**

| Condition:scope | Runs | Completed | Pipeline failures | Mean s per run | LLM calls | Stage cache-hit share |
|---|---|---|---|---|---|---|
| B0+S5raw:chain | 18 | 18 | 0 | 19.4 | 41 | 0.71 |
| B0+S5raw:single | 286 | 284 | 2 | 9.2 | 334 | 0.85 |
| B0:chain | 18 | 18 | 0 | 33.1 | 53 | 0.53 |
| B0:single | 286 | 284 | 2 | 50.0 | 1007 | 0.31 |
| B1+S5raw:chain | 18 | 18 | 0 | 13.8 | 29 | 0.78 |
| B1+S5raw:single | 286 | 285 | 1 | 9.7 | 355 | 0.85 |
| B1:chain | 18 | 18 | 0 | 27.6 | 50 | 0.56 |
| B1:single | 286 | 285 | 1 | 38.1 | 906 | 0.35 |
| B7:chain | 18 | 18 | 0 | 31.5 | 52 | 0.56 |
| B7:single | 286 | 282 | 4 | 44.2 | 909 | 0.37 |
| ELSA:chain | 18 | 15 | 3 | 22.7 | 35 | 0.68 |
| ELSA:single | 286 | 281 | 5 | 17.4 | 420 | 0.75 |

Source: `results/20261125-111044_T8_pilot/analysis_s5/summary.json`.
