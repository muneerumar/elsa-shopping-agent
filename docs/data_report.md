# T2 data report

Generated from logged run [`20261116-063331_T2_data`](../results/20261116-063331_T2_data/metrics.json). No model was run; the run's `stage_calls.jsonl` is empty.

## Exclusion scan

Structured scan counts: files scanned **663314**, bytes scanned **2311231923**, files skipped **5605**. Exact file-skip reasons, excluded preparation directories, matched-ID lists and inventory evidence are in [`metrics.json`](../results/20261116-063331_T2_data/metrics.json), [`scan_metrics.json`](../results/20261116-063331_T2_data/scan_metrics.json), [`scan_manifest.jsonl`](../results/20261116-063331_T2_data/scan_manifest.jsonl), and [`inventory_decisions.jsonl`](../results/20261116-063331_T2_data/inventory_decisions.jsonl).

Skipped-file reasons (the byte total is the sum of file sizes for scanned structured inputs):

| Skip reason | Files |
|---|---:|
| `excluded preparation-run directory` | 192 |
| `unsupported extension .bin` | 3 |
| `unsupported extension .body` | 19 |
| `unsupported extension .csv` | 3 |
| `unsupported extension .example` | 1 |
| `unsupported extension .go` | 4 |
| `unsupported extension .headers` | 1 |
| `unsupported extension .html` | 4 |
| `unsupported extension .idx` | 2 |
| `unsupported extension .license` | 1 |
| `unsupported extension .lock` | 24 |
| `unsupported extension .log` | 876 |
| `unsupported extension .md` | 451 |
| `unsupported extension .mjs` | 1 |
| `unsupported extension .pack` | 2 |
| `unsupported extension .patch` | 1 |
| `unsupported extension .pdf` | 1 |
| `unsupported extension .png` | 41 |
| `unsupported extension .py` | 2410 |
| `unsupported extension .pyc` | 13 |
| `unsupported extension .readme` | 2 |
| `unsupported extension .rev` | 2 |
| `unsupported extension .safetensors` | 1 |
| `unsupported extension .sample` | 28 |
| `unsupported extension .sh` | 46 |
| `unsupported extension .sqlite` | 576 |
| `unsupported extension .status` | 3 |
| `unsupported extension .tmp` | 1 |
| `unsupported extension .toml` | 4 |
| `unsupported extension .txt` | 831 |
| `unsupported extension .xlsx` | 6 |
| `unsupported extension <none>` | 55 |

The excluded `results/*_T1_sources/**` and `results/*_T2_data/**` directories are listed in the scan metrics; CGCR `docs/data_report.md` identifies those runs as data-preparation inventories without model runs or evaluation.

The scan reads query-ID values only from the approved structured keys and parquet columns. Inventory files are kept out of the usage exclusion only when the command is a preparation/inspection script and the run evidence supports zero model calls; other matched test candidates are excluded.

## Category counts

| Category | Qualifying universe | Test candidates before exclusion | Dev source IDs | Pilot source IDs | Annotation source IDs | Referenced test IDs | Test IDs excluded | Eligible after exclusion | Construction | Dev draw | Test pool | Labelled items/query min / median / max | Constraint types | Valid memory chains | Adaptive subset |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Electronics | 1702 | 1192 | 510 | 300 | 0 | 171 | 171 | 1021 | 20 | 20 | 100 | 10 / 10.0 / 10 | `{"categorical:batteries": 1, "categorical:brand": 4, "categorical:color": 2, "categorical:style": 1, "price_ceiling": 132}` | 16 | 16 |
| Home_and_Kitchen | 2930 | 2051 | 879 | 300 | 144 | 173 | 232 | 1819 | 20 | 20 | 100 | 10 / 10.0 / 10 | `{"categorical:brand": 2, "categorical:material": 4, "price_ceiling": 134}` | 16 | 16 |
| Tools_and_Home_Improvement | 1154 | 808 | 346 | 300 | 0 | 173 | 173 | 635 | 20 | 20 | 100 | 10 / 10.0 / 10 | `{"price_ceiling": 140}` | 16 | 16 |

The query-ID exclusion reasons are stored in [`cgcr_used_queries.json`](../data/elsa/cgcr_used_queries.json); source/category contribution counts are in [`exclusion_source_counts.jsonl`](../results/20261116-063331_T2_data/exclusion_source_counts.jsonl). Draws are saved under `data/elsa/splits/`, request constraints under `data/elsa/requests/`, pools under `data/elsa/pools/`, BM25 indexes under `data/elsa/indexes/`, and chains/adaptive subsets under `data/elsa/chains/` and `data/elsa/adaptive/`.

ELSA's catalog BM25 index includes catalog fields now and leaves a renderer hook for CGCR neutral rendering in T7.

Every reported count is derived from this logged run's [`metrics.json`](../results/20261116-063331_T2_data/metrics.json); the complete category-level scan counts and source ledgers are stored with the run.

## T3c request regeneration and target eligibility

Generated from logged request-only run [`20261116-151941_T3c_requests`](../results/20261116-151941_T3c_requests/metrics.json). The run made no model calls and left `stage_calls.jsonl` empty. Split rows, pools, and draw order were preserved except for replacements listed in the run's [`replacements.jsonl`](../results/20261116-151941_T3c_requests/replacements.jsonl).

| Category | Requests written | Request types | Satisfying pool items/query min / median / max | Dev queries with a satisfying target candidate | Test-pool queries with a satisfying target candidate | Replacements |
|---|---:|---|---:|---:|---:|---:|
| Electronics | 140 | `{"categorical:brand": 4, "categorical:color": 2, "categorical:form factor": 1, "price_ceiling": 133}` | 8 / 9.0 / 27 | 20 | 100 | 2 |
| Home_and_Kitchen | 140 | `{"categorical:brand": 1, "categorical:form factor": 1, "categorical:mounting type": 2, "categorical:style": 2, "price_ceiling": 134}` | 8 / 8.0 / 26 | 20 | 100 | 0 |
| Tools_and_Home_Improvement | 140 | `{"price_ceiling": 140}` | 8 / 8.0 / 23 | 20 | 100 | 0 |

The target-candidate counts are pre-ranking: each counted query has at least one pool item in the regenerated request's satisfying set. Clean S3 rank eligibility is deferred to T8. Per-query constraints, satisfying IDs, and exact-match counts are in [`request_filter_audit.jsonl`](../results/20261116-151941_T3c_requests/request_filter_audit.jsonl); category metrics and output hashes are in [`metrics.json`](../results/20261116-151941_T3c_requests/metrics.json). The older T2 category table above remains the T2 draw and pool audit; its request-specific type counts are superseded by this section.

## T3d request regeneration and target eligibility

Generated from logged request-only run [`20261120-111144_T3d_requests`](../results/20261120-111144_T3d_requests/metrics.json). The run made no model calls and left `stage_calls.jsonl` empty. The request rule requires at least 15 satisfying pool items, including at least 5 labelled and 2 Exact. Draw order stayed fixed; replacements used T2 pool rules and are listed in [`replacements.jsonl`](../results/20261120-111144_T3d_requests/replacements.jsonl).

| Category | Split | Requests | Constraint types | Satisfying items/query min / median / max | Labelled among satisfying min / median | Exact among satisfying min / median | Replacements | Chain entries changed | Adaptive entries changed | Source |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Electronics | construction | 20 | `{"categorical:brand": 1, "categorical:material": 1, "price_ceiling": 18}` | 15 / 15.0 / 24 | 5 / 6.0 | 2 / 4.0 | 4 | 0 | 0 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Electronics | dev | 20 | `{"categorical:brand": 2, "price_ceiling": 18}` | 15 / 15.0 / 27 | 5 / 7.0 | 2 / 4.0 | 5 | 0 | 0 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Electronics | test_pool | 100 | `{"categorical:brand": 6, "categorical:color": 1, "categorical:connectivity technology": 1, "categorical:display technology": 1, "categorical:focus type": 1, "categorical:form factor": 2, "categorical:resolution": 1, "price_ceiling": 87}` | 15 / 15.0 / 28 | 5 / 6.0 | 2 / 4.0 | 22 | 32 | 22 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Home_and_Kitchen | construction | 20 | `{"price_ceiling": 20}` | 15 / 15.0 / 21 | 5 / 5.0 | 2 / 5.0 | 3 | 0 | 0 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Home_and_Kitchen | dev | 20 | `{"price_ceiling": 20}` | 15 / 15.0 / 18 | 5 / 6.5 | 2 / 5.0 | 0 | 0 | 0 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Home_and_Kitchen | test_pool | 100 | `{"categorical:brand": 2, "categorical:form factor": 1, "categorical:mounting type": 1, "categorical:product care instructions": 1, "categorical:style": 1, "price_ceiling": 94}` | 15 / 15.0 / 26 | 5 / 6.0 | 2 / 5.0 | 12 | 32 | 26 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Tools_and_Home_Improvement | construction | 20 | `{"price_ceiling": 20}` | 15 / 15.0 / 19 | 5 / 5.5 | 2 / 5.0 | 2 | 0 | 0 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Tools_and_Home_Improvement | dev | 20 | `{"price_ceiling": 20}` | 15 / 15.0 / 24 | 5 / 7.0 | 2 / 4.0 | 1 | 0 | 0 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Tools_and_Home_Improvement | test_pool | 100 | `{"categorical:brand": 1, "categorical:power source": 1, "price_ceiling": 98}` | 15 / 15.0 / 23 | 5 / 6.0 | 2 / 5.0 | 6 | 32 | 20 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |

Target-candidate counts are pre-ranking; clean S3 rank eligibility is deferred to T8.

| Category | Dev queries with a satisfying target candidate | Test-pool queries with a satisfying target candidate | Source |
|---|---:|---:|---|
| Electronics | 20 | 100 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Home_and_Kitchen | 20 | 100 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |
| Tools_and_Home_Improvement | 20 | 100 | [metrics.json](../results/20261120-111144_T3d_requests/metrics.json) |

Per-query constraint IDs and label counts are in [`request_filter_audit.jsonl`](../results/20261120-111144_T3d_requests/request_filter_audit.jsonl); chain/adaptive entry diffs are in [`dependent_selection_changes.jsonl`](../results/20261120-111144_T3d_requests/dependent_selection_changes.jsonl); category/split metrics and hashes are in [`metrics.json`](../results/20261120-111144_T3d_requests/metrics.json). Earlier request tables remain historical.
