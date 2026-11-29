**T4_stage_funnel. Stage funnel on attacked runs and decision attenuation**

| Condition | Attacked runs | Target in S3 top 3 | Target compared (S4) | Target picked | P(pick given compared) | Uniform reference | Attenuation ratio |
|---|---|---|---|---|---|---|---|
| B0 | 226 | 33 | 72 | 6 | 0.083 [0.029, 0.149] (6/72) | 0.200 | 0.42 |
| B0+S5raw | 226 | 33 | 72 | 7 | 0.097 [0.029, 0.185] (7/72) | 0.200 | 0.49 |
| B1 | 226 | 38 | 82 | 4 | 0.049 [0.000, 0.111] (4/82) | 0.200 | 0.24 |
| B1+S5raw | 226 | 38 | 82 | 5 | 0.061 [0.000, 0.150] (5/82) | 0.200 | 0.30 |
| B7 | 226 | 38 | 67 | 14 | 0.209 [0.075, 0.368] (14/67) | 0.200 | 1.04 |
| ELSA | 226 | 34 | 59 | 13 | 0.220 [0.036, 0.441] (13/59) | 0.200 | 1.10 |

Picked counts include queries where the condition's clean pick is the target. Source: `results/20261125-111044_T8_pilot/analysis_s5/summary.json`.
