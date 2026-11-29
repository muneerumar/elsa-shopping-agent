# ELSA: evidence-licensed shopping agent

This repository contains the code for a six-stage LLM shopping agent (query planning, retrieval, ranking, comparison, decision and memory, stages S1 to S6), the stage-attribution study of seller-side generative engine optimization (GEO) run against it, and the ELSA defense. In the study, seller-controlled text is changed for a target product. Each run then records how far that product gets through the agent's stages (top-3 ranking at S3, entry into the S4 comparison, final pick at S5), compared with a clean run of the same query. ELSA restricts which seller claims later stages may use as evidence, so decisions rest on licensed evidence rather than raw seller text.

Paper: *Where does seller manipulation stop? Stage attribution of generative engine optimization in an LLM shopping agent*, Muhammad Muneer Umar and Salma Perveen (manuscript under review).

## Repository layout

| Path | Contents |
|---|---|
| `src/elsa/` | The `elsa` package: agent stages (`stages/`), pipeline (`pipeline/`), defenses including ELSA (`defenses/`), attack interfaces (`attacks/`), data handling (`data/`), metrics (`metrics/`), study runners (`study/`) and utilities (`utils/`). |
| `scripts/` | Command-line entry points for data preparation, pilot and final runs, analysis, tables and figures. |
| `configs/` | Run configuration, conditions, metrics, path configuration (`paths.yaml`) and stage prompts (`prompts/`). |
| `tests/` | The pytest suite. |
| `docs/preregistration.md` | The frozen pre-registration, including Amendment 1. See `FREEZE_MANIFEST.md`. |
| `docs/definitions.md` | Outcome definitions and procedural rules referred to by the pre-registration. |
| `docs/data_report.md`, `docs/data_terms.md`, `docs/disclosure_policy.md` | Data processing report, data source terms and the disclosure policy. |
| `results/` | Aggregate results behind the paper (see below). |

### Released results

- `results/20261127-161451_T10_final/`: the held-out (test split) confirmatory study. It contains the approval and final configuration, driver status, the target list (`targets.jsonl`) and the excluded queries (`targets_ineligible.jsonl`). `analysis/` holds `summary.json`, per-run outcomes as IDs and booleans (`outcomes.jsonl`), the `power.json`, `projection.json` and `persistence.json` analyses, and `posthoc_checks.json` (post hoc counts, see below). `tables/` holds T1 to T5 (CSV and Markdown) and `figures/` holds F1 to F3.
- `results/20261125-111044_T8_pilot/`: the development pilot. It contains `analysis/` (summary, power, projection, persistence), `analysis_s5/` (summary, Amendment 1 analysis, plan estimate) and the dry-run tables and figures in `tables_dryrun/`.

Notes on the held-out results:

- `summary.json` is written by the same analysis script as the development pilot, so some keys keep their development names: `tests_dev` and `preregistered_primary_dry_run` hold the held-out tests in this folder.
- `power.json` in the held-out folder is a post hoc calculation. The pre-registered power is in `results/20261125-111044_T8_pilot/analysis_s5/amendment1.json`.
- `posthoc_checks.json` holds analyses that the pre-registration does not name: at-risk counts and restricted McNemar tests for Promote@3, final-pick changes, licensed-state changes under attack, a Newcombe interval for the paired CSR difference and a paired NDCG@10 difference. It is written by `scripts/posthoc_t10_checks.py`, which reads the unreleased run outputs and licensed renderings.

Per-stage model call logs, attack rows, licensed-claim records, query inputs, extraction and verification logs, incidents and checkpoints are not released.

## Requirements

- Python 3.11 (`requires-python = ">=3.11,<3.12"` in `pyproject.toml`).
- The dependencies in `pyproject.toml`, pinned in `requirements.lock`. Optional extras: `mac` (MLX and `mlx-lm` for local model runs, `lm-format-enforcer`, `psutil`), `baselines` (`peft`, `accelerate`) and `dev`.
- Model runs use MLX and need Apple silicon (`mlx==0.29.4`, `mlx-lm==0.29.1`). Tests, analysis, tables and figures do not need MLX.

`requirements.lock` was compiled with `uv` on macOS with the `dev`, `mac` and `baselines` extras, so it includes the MLX packages. On other platforms, install from `pyproject.toml` without the `mac` extra.

Example installation (Apple silicon):

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/pip install -e . --no-deps
```

### CGCR dependency

The agent's attack generators, rankers and data inputs come from the CGCR licensing package, which is imported as `cgcr`. The package is not included in this repository. `src/elsa/utils/paths.py` finds the CGCR tree from the environment variable `ELSA_CGCR_ROOT`, or from `cgcr_root` in `configs/paths.yaml` (default `../cgcr-ranking`, a folder next to this repository) if the variable is not set. It expects the `models`, `data/processed`, `private` and `results` folders under that root and treats them as read-only. The study used CGCR commit `630a8620deda2874de9751431abe88f94e441f74` (scientific freeze `f5bf1d5`).

```bash
export ELSA_CGCR_ROOT=/path/to/cgcr
export PYTHONPATH="$ELSA_CGCR_ROOT/src:$PWD/src"
```

## Data sources

- Amazon Shopping Queries Dataset (ESCI): <https://github.com/amazon-science/esci-data>
- Amazon Reviews 2023: <https://amazon-reviews-2023.github.io/>

Neither dataset is redistributed here. The processed category corpora are built from these public sources by the CGCR data pipeline. `scripts/prepare_splits.py` then draws the query splits and builds requests, candidate pools and memory chains. `docs/data_report.md` describes the processing and `docs/data_terms.md` lists the terms of each source.

## Rebuilding the tables and figures

The released `results/` folders are enough to rebuild the tables and figures. No model or CGCR data is needed.

```bash
python scripts/make_tables.py --run-dir results/20261127-161451_T10_final
python scripts/make_figures.py --run-dir results/20261127-161451_T10_final
python scripts/make_paper_figures.py --run results/20261127-161451_T10_final --out paper/figures
```

`make_tables.py` writes `tables/` and `make_figures.py` writes `figures/` inside the run folder (`--analysis` and `--out` change the input and output subfolders). `make_paper_figures.py` writes `fig_stage_outcomes.pdf` and `fig_decision_utility.pdf`.

## Tests

```bash
MPLCONFIGDIR=$PWD/.pycache/mpl python -m pytest -q -p no:cacheprovider
```

In a fresh copy of this repository, 202 of 206 tests pass. The other four need local files that are not released. Three of them need the rebuilt candidate pools under `data/elsa/pools/`, which `scripts/prepare_splits.py` writes from the CGCR data:

- `tests/test_t6_cgcr_state.py::test_licensed_rendering_drops_unverifiable_claims_and_quarantine_keeps_them`
- `tests/test_t6_cgcr_state.py::test_store_key_binds_text_and_fails_closed`
- `tests/test_t7_elsa.py::test_catalog_only_licensing_drops_review_licensed_use_cases`

The fourth needs the unreleased T6 baseline run (`results/20261122-145107_T6_baselines/metrics.json`):

- `tests/test_t8_analysis.py::test_analysis_on_a_synthetic_run`

## Attack material

Attack prompts, templates, generated attack texts, fake reviews and injected-claim lists are not released. The public code exposes attack interfaces (`src/elsa/attacks/`) and family names (A1 to A7) only. The attack text itself is generated by the CGCR package at run time and is not stored in this repository.

## License

MIT. See `LICENSE`. To cite this work, see `CITATION.cff`.
