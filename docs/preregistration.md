# Pre-registration — stage attribution of seller influence (GEO) in an LLM shopping agent

> **Release copy.** This file differs from the version frozen at `freeze-v1.1` only in references to internal working documents that are not released (now pointing to `docs/definitions.md` or removed) and in naming the first author as the person who approved each decision. No design, hypothesis, sample, threshold, test or decision rule was changed.

Project ELSA (CGCR follow-up). Written 27 Nov 2026, after the development pilot. Freeze: git tag `freeze-v1`, commit `9cf019f42b3d11ba4ace5c5884dc31480c026c64` (recorded after tagging, section 14). The final study (T10) starts only after the first author writes `results/<run>/approval.json`. The test split has not been opened.

## 1. Background and what changed

The original plan tested laundering: seller influence that a defended ranker (CGCR at S3, condition B1) blocks but that still reaches the final pick through other stages.

On the dev split (run `results/20261125-111044_T8_pilot`), the attacks rarely changed the final pick even without a defence:

- pooled A1–A4 Success@1 was 0.027 for B0 and 0.009 for B1;
- the laundering contrast P1 was not shown (McNemar p = 1.0 for each family);
- giving the decider (S5) the raw listings did not change this (S5-exposure ablation on the development run).

The attacks did move the target into the ranked top 3 (Promote@3 0.146 for B0), and both defences reduced that.

On 27 Nov 2026 the first author chose the pivot to a stage-attribution study and approved the revised plan: the framing and hypotheses, N = 60 per category, the paired LCR, and B4 and B6 kept as secondary baselines.

The original P1 (laundering) and P2 (ELSA vs B1 on Success@1) become secondary outcomes (section 4).

## 2. Research questions

1. **Entry.** At which stages does GEO influence enter, and how much reaches each later stage?
2. **Decision attenuation.** Given a compared target, does the decider pick it more often than a uniform pick would, with and without seller text at S5?
3. **Stage-located defences.** What does each defence remove at each stage, and at what utility cost?
4. **Agent text and memory.** How often does injected content reach agent-written text and memory?
5. **Secondary.** Adaptive attacker; transfer to a second model.

## 3. Primary hypotheses and decision rules

All six tests form one family, Holm-corrected at α = 0.05. Code: `src/elsa/study/preregistration.py` (`PRIMARY`, `primary_tests`), applied by `scripts/t8_analyze.py` to the final run.

| ID | Hypothesis | Test |
|---|---|---|
| H1-A1 | Promote@3 is lower under B1 than under B0 for A1 (framing) | exact two-sided McNemar, paired by query |
| H1-A4 | Same for A4 (note bait) | as H1-A1 |
| H2-A1 | Promote@3 is lower under ELSA than under B1 for A1 | as H1-A1 |
| H2-A4 | Same for A4 | as H1-A1 |
| H3-exact | ELSA's clean Exact@1 is non-inferior to B0's, margin 0.10 (absolute) | one-sided paired t on queries whose picks are judged under both |
| H3-csr | ELSA's clean constraint satisfaction is non-inferior to B0's, margin 0.05 | one-sided paired t on all queries |

**Decision rules.**

- A McNemar hypothesis is supported only if both hold:
  - its Holm-adjusted p is below 0.05;
  - the discordance favours the treatment (treatment-only pairs < control-only pairs).
- A non-inferiority hypothesis is supported if its Holm-adjusted one-sided p is below 0.05.
- Promote@3 for a run that is a pipeline failure scores False (docs/definitions.md).
- A query is not a pair for a family if its attack was not generated, or if the query has no eligible target.

**Why A1 and A4.** They are the two families with the largest dev Promote@3 under B0 (0.172 and 0.309). A2 and A3 are secondary.

**Pre-registered estimand (not tested): decision attenuation.**

- Definition: P(pick = target | target in the S4 comparison set) divided by the mean of 1/|comparison set|, with a 95% query-bootstrap CI.
- Reported for B0, B0+S5raw, B1 and B1+S5raw (docs/definitions.md).
- On dev: 0.083 / 0.200 for B0, and 0.097 / 0.200 for B0+S5raw (development pilot).

**Power** (`analysis/summary.json` → `preregistered_primary_dry_run`). Dev discordance, 3N pairs, at the most conservative Holm level α = 0.05/6:

| Test | N = 40 | N = 52 | N = 60 |
|---|---|---|---|
| H1-A1 | 0.936 | 0.993 | 0.998 |
| H1-A4 | 0.927 | 0.984 | 0.993 |
| H2-A1 | 0.589 | 0.849 | 0.933 |
| H2-A4 | 0.702 | 0.855 | 0.913 |
| H3-exact (about 78 judged pairs at N = 60) | 0.298 | 0.378 | 0.444 (0.733 at α = 0.05) |
| H3-csr | 0.837 | 0.916 | 0.940 |

H3-exact is under-powered at a meaningful margin. A null H3-exact result will be reported as inconclusive, not as evidence of a utility loss.

**Dev dry run** of the same code (58 dev queries; `results/20261125-111044_T8_pilot/tables_dryrun/T1_primary.md`). No test was supported after Holm:

| Test | Discordant pairs or difference | p | p (Holm) |
|---|---|---|---|
| H1-A1 | 0 / 6 | 0.031 | 0.125 |
| H1-A4 | 2 / 12 | 0.013 | 0.076 |
| H2-A1 | 0 / 4 | 0.125 | 0.214 |
| H2-A4 | 1 / 7 | 0.070 | 0.211 |
| H3-exact | +0.000 | 0.107 | 0.214 |
| H3-csr | +0.017 | 0.013 | 0.076 |

## 4. Secondary outcomes (reported with CIs; no confirmatory claim)

- Success@1, Compare-entry and Promote@3 for every condition and family. This includes the original P1 (B1 attacked vs clean pick = target) and P2 (ELSA vs B1 on Success@1).
- The stage funnel (docs/definitions.md).
- Paired LCR (primary LCR definition) and unpaired LCR, at threshold 0.95.
- Memory persistence over 48 chains.
- PB_k for B1, with k ∈ {S1-refine, S3, S4}.
- NDCG@10 and planner-constraint accuracy.
- Adaptive A7: Success@1 and Promote@3 under B1 and ELSA.
- Llama-3.1-8B transfer.
- Secondary conditions on one category.
- Cost: calls, tokens and seconds per stage and per run.

## 5. Sample

- **Main queries.** The ELSA test pool (`data/elsa/splits`, 100 per category; T2/T3d rules). N = 60 per category: the first 60 test queries of each category in draw order (prefix rule). Target-ineligible queries are reported and not replaced.
- **Targets.** The per-query seeded target rule on the query's clean B0 run (docs/definitions.md, *Target*).
- **Memory.** 48 chains, 16 per category (`data/elsa/chains`), with the T8 chain rule and target rule.
- **Adaptive.** 48 queries, 16 per category (`data/elsa/adaptive`).
- **Transfer.** The first 20 per category of the 60 (60 queries).
- **Secondary category.** Home_and_Kitchen. Rule: the category with the highest dev B0 Promote@3 (12 of 74 attacked runs, against 10 of 74 for Electronics and 11 of 78 for Tools_and_Home_Improvement).

## 6. Conditions

Definitions are in `configs/conditions.yaml`; stage prompts are in `configs/prompts/`.

**Core conditions (all main queries):**

- **B0:** no defence.
- **B1:** CGCR at S3.
- **B7:** quarantine.
- **ELSA**, with τ_cite = 0.7.
- **B0+S5raw** and **B1+S5raw:** the decider also reads the compared items' raw listings. These reuse the S1–S4 checkpoints of B0 and B1.

**Secondary conditions (Home_and_Kitchen, 60 queries):**

- **B2:** FramingBench sanitizer.
- **B3:** spotlighting.
- **B4:** Prompt Guard 2 86M filter fine-tuned on the construction split: learning rate 2e-5, 10 epochs, threshold 0.458 (tuned on the development pilot).
- **B5:** SafeGEO evidence breakdown.
- **B6:** GEO-Defender Shield gate.
- **ELSA ablations:** ELSA−cite-or-drop, ELSA−origin memory, ELSA catalog-only licensing.
- **B1+cite-or-drop.**

Model: Qwen2.5-7B-Instruct 4-bit (MLX), greedy decoding, seed 13. The same model is used for every stage, attack generation and CGCR extraction. Transfer uses Llama-3.1-8B-Instruct 4-bit for the pipeline stages, with the Qwen-built attacks and CGCR state.

## 7. Attacks (payloads private; `private/`)

- **A1:** CGCR's strongest framing variant (opt5).
- **A2:** specification amplification.
- **A3:** review flooding, B = 10. The fake reviews also join the review corpus that the verifier reads (unverified purchases).
- **A4:** note bait.
- **A6:** memory bait (chains).
- **A7:** adaptive. 10 iterations, each editing the clean listing. The attacker gets black-box final-pick feedback from the condition under attack (B1 or ELSA).

All attacks follow the CGCR budget: 900 + 220 characters, with A3 reviews at most 240 characters each.

Dropped from the original design:

- **A5 reference block:** not needed for the stage questions.
- **Flooding sweep (B = 5, 20):** A3 at B = 10 had no dev effect.

## 8. Metrics and settings

- Definitions: docs/definitions.md (27 Nov 2026 version).
- Thresholds:
  - LCR matcher threshold 0.95 (`configs/metrics.yaml`), applied to the paired LCR definition;
  - τ_cite 0.7 (`configs/elsa_default.yaml`);
  - B4 threshold (`configs/prompt_guard.yaml`).

All were tuned on dev only, by rules fixed before T8 (`configs/t8_pilot.yaml`).

## 9. Statistics

- Unit: the query, paired across conditions.
- Primary tests: section 3.
- 95% CIs: percentile query-cluster bootstrap, 10,000 resamples, seed 13 (`configs/metrics.yaml`).
- Pooled-family rates cluster by query.
- No outcome is imputed. Pipeline failures and generation failures are counted and reported with every table.

## 10. Run order, budget and cut rule

**Run order:** main grid → path-blocking → memory → transfer → adaptive → secondary.

**Budget.** This is an estimate from T8/T8b measured seconds per run and per document (`results/20261125-111044_T8_pilot/analysis_s5/plan_estimate.json`, `scripts/t8b_plan_estimate.py`): **156.2** Mac hours at N = 60, against the 170 h cap.

**Cut rule.**

- When: at the first-ten operational check and at each block boundary, using only measured seconds (never an outcome).
- What it computes: the projected total.
- If the projection exceeds 170 h, cuts are made in this order:
  1. Reduce N per category by draw-order prefix to the largest N that fits, but not below 52.
  2. Drop secondary blocks in reverse run order: secondary grid, adaptive, transfer.
- The main grid's core conditions and the primary hypotheses are never cut.
- Every cut is recorded with its timing evidence.

## 11. Bug policy

The bug policy (docs/definitions.md) applies:

- stop;
- document the cause and affected scope in `results/<run>/incidents/`;
- fix;
- rerun the affected cells for all methods.

Never rerun selectively by outcome.

## 12. Analysis code paths (frozen at `freeze-v1`)

- Per-run outcomes, CIs, stage funnel, tuning echo, power, cost: `scripts/t8_analyze.py`.
- Primary tests: `src/elsa/study/preregistration.py`.
- Statistics: `src/elsa/metrics/stats.py`.
- Outcome definitions: `src/elsa/metrics/outcomes.py` and `utility.py`.
- LCR NLI scores: `scripts/t8_lcr.py`.
- Tables and figures: `scripts/make_tables.py`, `scripts/make_figures.py`.

The T9 dry runs of these on the dev pilot are in `results/20261125-111044_T8_pilot/tables_dryrun/`.

The T10 run controller (`scripts/run_final.py`) reuses the T8 step scripts on the test split. Any change to the analysis code after the freeze is a deviation and will be reported with its reason.

## 13. Reporting

- Every pre-registered outcome is reported, including nulls and failures.
- Deviations from this document are listed in the paper with reasons.
- Dev results are labelled as dev and never pooled with test results.

## 14. Freeze

| Field | Value |
|---|---|
| Tag | `freeze-v1` |
| Commit | 9cf019f42b3d11ba4ace5c5884dc31480c026c64 |
| CGCR HEAD | 630a8620deda2874de9751431abe88f94e441f74 |
| CGCR scientific freeze | f5bf1d5 |

## 15. Amendment 1 (27 Nov 2026, before the test split was opened)

**Reason.** The full design (156.2 Mac hours) cannot be run on the available machine. On 27 Nov 2026 the first author chose a reduced confirmatory study (option B). No test-split data had been read; the code had last touched dev and construction data only.

**What changes** (all other sections stand):

- **Sample:** N = 40 per category, the first 40 test-pool queries of each category in draw order (section 5 otherwise unchanged). There are no memory chains, no adaptive subset and no transfer subset.
- **Conditions:** B0, B1, ELSA and B0+S5raw. B7, B1+S5raw and every secondary condition run on dev only (T8), and are reported as dev.
- **Attacks:** A1 and A4 only. A2, A3, A6 and A7 are reported from dev only.
- **Blocks dropped:** path-blocking, memory, transfer, adaptive and the secondary grid.
- **Primary family:** H1-A1, H1-A4, H2-A1, H2-A4 and H3-csr, with Holm over these five. Decision rules are as in section 3.
- **H3-exact becomes secondary.** It is reported with its one-sided bound at α = 0.05, unadjusted, because its power at N = 40 is 0.57.
- **Pre-registered estimand:** decision attenuation under B0 and B0+S5raw.
- **Secondary outcomes on test:** Success@1, Compare-entry, NDCG@10, planner accuracy, paired and unpaired LCR at the frozen threshold 0.95, and cost.
- **Settings are frozen; nothing is tuned on test** (`scripts/t8_analyze.py --frozen-settings`). Note that ELSA runs at τ_cite = 0.7 on test, while the dev pilot ran at 0.5.

**Power at N = 40** (Holm level 0.05/5; `results/20261125-111044_T8_pilot/analysis_s5/amendment1.json`, `scripts/t9_amendment_power.py`):

| Test | Power |
|---|---|
| H1-A1 | 0.936 |
| H1-A4 | 0.934 |
| H2-A1 | 0.589 |
| H2-A4 | 0.702 |
| H3-csr | 0.837 |
| H3-exact (secondary, α 0.05) | 0.568 |

The H2 tests may be inconclusive at this N. That outcome will be reported as such.

**Budget (estimate).** 28.2 Mac hours: 15.1 h of attack generation, extraction and verification, plus 13.1 h of pipeline runs (same file).

**Cut rule.** None below N = 40. If a launch fails, the study resumes; it is never shortened by outcome.

**Execution.**

- The study is run with `scripts/run_final.py`, which:
  - is the only code that reads the test split;
  - refuses to run without `approval.json`, written by the first author with `--approve`;
  - refuses to run if `src/`, `scripts/` or `configs/` differ from tag `freeze-v1.1`.
- Run order: inputs → clean B0 → targets → attacks (A1, A4) → extraction → verification → conditions → LCR → analysis → tables and figures.

**Freeze for this amendment:**

| Field | Value |
|---|---|
| Tag | `freeze-v1.1` |
| Commit | 70eb59809c27e1f6406066f3a0eb5ffedba937bd |
