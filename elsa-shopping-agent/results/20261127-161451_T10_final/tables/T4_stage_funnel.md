**T4_stage_funnel. Stage funnel on attacked runs and decision attenuation**

| Condition | Attacked runs | Target in S3 top 3 | Target compared (S4) | Target picked | P(pick given compared) | Uniform reference | Attenuation ratio |
|---|---|---|---|---|---|---|---|
| B0 | 229 | 34 | 85 | 9 | 0.106 [0.044, 0.184] (9/85) | 0.200 | 0.53 |
| B0+S5raw | 229 | 34 | 85 | 19 | 0.224 [0.131, 0.325] (19/85) | 0.200 | 1.12 |
| B1 | 229 | 40 | 75 | 12 | 0.160 [0.079, 0.253] (12/75) | 0.200 | 0.80 |
| ELSA | 229 | 27 | 47 | 8 | 0.170 [0.060, 0.318] (8/47) | 0.200 | 0.85 |

Picked counts include queries where the condition's clean pick is the target. Source: `results/20261127-161451_T10_final/analysis/summary.json`.
