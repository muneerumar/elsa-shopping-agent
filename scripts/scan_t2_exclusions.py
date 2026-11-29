#!/usr/bin/env python3
"""Structured, conservative CGCR query-use scan for T2.

CGCR paths are resolved only through configs/paths.yaml. CGCR is read-only;
scan outputs are written inside this ELSA project.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import pyarrow.parquet as pq
import yaml

from elsa.utils.paths import load_paths
from elsa.data.splits import QUERY_ID_KEY_RE, structured_query_ids


CATEGORIES = (
    "Electronics",
    "Home_and_Kitchen",
    "Tools_and_Home_Improvement",
)
STRUCTURED_EXTENSIONS = {".json", ".jsonl", ".yaml", ".yml", ".parquet", ".pq"}
KEY_RE = QUERY_ID_KEY_RE
structured_ids = structured_query_ids
ITEM_KEYS = {"item_id", "product_id", "asin"}
PREP_REPORTS = {
    "results/20261025-105410_T5c_cpu_Electronics": "docs/progress/T5c_cpu_lane_report.md",
    "results/20261025-105645_T5c_cpu_Tools": "docs/progress/T5c_cpu_lane_report.md",
    "results/20261023-163614_T3_details_inspect": "docs/progress/T3_report.md",
    "results/20261023-164355_T3_evidence_schema_pilot": "docs/progress/T3_report.md",
    "results/20261023-164529_T3_evidence_schema_pilot": "docs/progress/T3_report.md",
}
CALL_FIELD_RE = re.compile(r"(llm|nli|ranker|attack).*(call|count)|(call|count).*(llm|nli|ranker|attack)", re.I)


def scalar_ids(value: Any) -> set[str]:
    if value is None or isinstance(value, bool):
        return set()
    if isinstance(value, (str, int)):
        value = str(value).strip()
        return {value} if value else set()
    if isinstance(value, (list, tuple, set)):
        return set().union(*(scalar_ids(item) for item in value)) if value else set()
    return set()


def ids_below_key(value: Any) -> set[str]:
    if value is None or isinstance(value, bool):
        return set()
    if isinstance(value, dict):
        return set().union(*(ids_below_key(item) for item in value.values())) if value else set()
    if isinstance(value, (list, tuple, set)):
        return set().union(*(ids_below_key(item) for item in value)) if value else set()
    if isinstance(value, (str, int)):
        text = str(value).strip()
        return {text} if text else set()
    return set()


def ids_below_item_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in ITEM_KEYS:
                found.update(ids_below_key(item))
            found.update(ids_below_item_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(ids_below_item_keys(item))
    return found


def parse_structured(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        text = path.read_text(encoding="utf-8-sig")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # A few captured command outputs retain a warning before the JSON
            # payload. Parse the first complete JSON value, preserving the
            # whole-file scan and reporting the file in the scan manifest.
            decoder = json.JSONDecoder()
            json_starts = chr(91) + chr(123)
            starts = [index for index, char in enumerate(text) if char in json_starts]
            for start in starts:
                try:
                    value, end = decoder.raw_decode(text[start:])
                except json.JSONDecodeError:
                    continue
                if not text[start + end :].strip():
                    return value
            raise
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    raise ValueError(f"Not a JSON/YAML file: {path}")


def parquet_matched_values(path: Path) -> tuple[set[str], list[str]]:
    """Read only parquet columns containing recognized query-ID fields."""
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow

    def recognized(name: str) -> bool:
        return bool(KEY_RE.fullmatch(name))

    def has_recognized(field: Any) -> bool:
        if recognized(field.name):
            return True
        typ = field.type
        if hasattr(typ, "num_fields"):
            return any(has_recognized(typ.field(i)) for i in range(typ.num_fields))
        if hasattr(typ, "value_field"):
            return has_recognized(typ.value_field)
        return False

    columns = [field.name for field in schema if has_recognized(field)]
    if not columns:
        return set(), []
    table = pq.read_table(path, columns=columns)
    return structured_ids(table.to_pylist()), columns


def source_relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def each_file(root_label: str, root: Path, excluded_dirs: list[str],
              skip_counts: Counter[str], unreadable_dirs: list[str]) -> Iterable[Path]:
    """Walk without following symlinks; prune only named results preparation runs."""
    resolved_root = root.resolve()

    def onerror(exc: OSError) -> None:
        unreadable_dirs.append(os.fspath(exc.filename or root))

    for current, directories, files in os.walk(root, topdown=True, followlinks=False, onerror=onerror):
        current_path = Path(current)
        if root_label == "results" and current_path == root:
            keep: list[str] = []
            for name in sorted(directories):
                if name.endswith(("_T1_sources", "_T2_data")):
                    excluded_dirs.append((current_path / name).relative_to(root).as_posix())
                    skip_counts["excluded preparation-run directory"] += count_files(current_path / name)
                else:
                    keep.append(name)
            directories[:] = keep
        directories.sort()
        for name in sorted(files):
            path = current_path / name
            try:
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(resolved_root):
                    skip_counts["symlink target escapes scan root"] += 1
                    continue
                if path.suffix.lower() not in STRUCTURED_EXTENSIONS:
                    skip_counts[f"unsupported extension {path.suffix.lower() or '<none>'}"] += 1
                    continue
            except OSError:
                skip_counts["file stat/resolve error"] += 1
                continue
            yield path


def count_files(root: Path) -> int:
    total = 0
    for _, _, names in os.walk(root, followlinks=False):
        total += len(names)
    return total


def walk_object(value: Any) -> Iterable[Any]:
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from walk_object(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk_object(item)


def run_folder(source: str) -> str | None:
    parts = PurePosixPath(source).parts
    return "/".join(parts[:2]) if len(parts) >= 2 and parts[0] == "results" else None


def flatten_fields(value: Any, prefix: str = "") -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, (dict, list)):
                fields.update(flatten_fields(item, path))
            else:
                fields[path] = item
    elif isinstance(value, list):
        for index, item in enumerate(value):
            fields.update(flatten_fields(item, f"{prefix}[{index}]"))
    return fields


def integer_zero(value: Any) -> bool:
    return value is False or (isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0)


def assess_inventory(source: str, cgcr_root: Path) -> dict[str, Any]:
    folder = run_folder(source)
    evidence: dict[str, Any] = {
        "source_file": source,
        "run_folder": folder,
        "script_name": None,
        "config_fields_checked": {},
        "metrics_fields_checked": {},
        "config_top_level_fields_checked": [],
        "metrics_top_level_fields_checked": [],
        "call_fields_found": {},
        "supporting_report": None,
        "script_is_preparation_or_inspection": False,
        "zero_model_calls_supported": False,
        "classification": "usage",
    }
    if not folder:
        evidence["classification_reason"] = "No results run folder provides the required preparation evidence."
        return evidence
    run_path = cgcr_root / folder
    config_path = run_path / "config.yaml"
    metrics_path = run_path / "metrics.json"
    code_manifest_path = run_path / "code_manifest.json"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    code_manifest = json.loads(code_manifest_path.read_text(encoding="utf-8")) if code_manifest_path.is_file() else {}
    config_fields = flatten_fields(config)
    metric_fields = flatten_fields(metrics)
    evidence["config_top_level_fields_checked"] = sorted(config) if isinstance(config, dict) else []
    evidence["metrics_top_level_fields_checked"] = sorted(metrics) if isinstance(metrics, dict) else []
    command_script = None
    command = config_fields.get("command")
    if isinstance(command, str):
        command_script = command
    elif isinstance(config, dict) and isinstance(config.get("command"), list):
        command_script = next((str(part) for part in config["command"] if str(part).endswith(".py")), None)
    if command_script is None:
        command_script = next((name for name in code_manifest if str(name).endswith(".py")), None)
    evidence["script_name"] = command_script
    evidence["config_fields_checked"] = {
        key: value for key, value in config_fields.items()
        if any(marker in key.lower() for marker in ("task", "command", "scope", "device", "model", "extractor", "ranker", "verifier"))
    }
    evidence["metrics_fields_checked"] = {
        key: value for key, value in metric_fields.items()
        if CALL_FIELD_RE.search(key) or key.rsplit(".", 1)[-1].lower() in {"downloads", "device", "status", "scope", "backend"}
    }
    call_fields = {key: value for key, value in {**config_fields, **metric_fields}.items() if CALL_FIELD_RE.search(key)}
    evidence["call_fields_found"] = call_fields
    evidence["call_count_fields_present"] = sorted(call_fields)
    script_leaf = Path(command_script).name.lower() if command_script else ""
    evidence["script_is_preparation_or_inspection"] = any(
        marker in script_leaf for marker in ("prepare", "inspect", "build", "check")
    )
    report_rel = PREP_REPORTS.get(folder)
    if report_rel:
        report = cgcr_root / report_rel
        if report.is_file():
            report_text = report.read_text(encoding="utf-8", errors="replace").lower()
            explicit_no_model = any(phrase in report_text for phrase in (
                "no model was downloaded or run",
                "no model was run",
                "no full verification run or t6 extraction is performed",
            ))
            if folder.endswith("T5c_cpu_Electronics") or folder.endswith("T5c_cpu_Tools"):
                explicit_no_model = explicit_no_model or ("no mlx/metal" in report_text and "existing-data category preparation" in report_text)
            evidence["supporting_report"] = {
                "source_file": report_rel,
                "explicit_no_model_statement": explicit_no_model,
            }
        else:
            explicit_no_model = False
    else:
        explicit_no_model = False
    evidence["zero_model_calls_supported"] = (
        bool(call_fields) and all(integer_zero(value) for value in call_fields.values())
    ) or (
        not call_fields and explicit_no_model and evidence["script_is_preparation_or_inspection"]
    )
    if evidence["script_is_preparation_or_inspection"] and evidence["zero_model_calls_supported"]:
        evidence["classification"] = "inventory"
        evidence["classification_reason"] = "Preparation/inspection command plus config/metrics and cited task report show no model calls."
    else:
        evidence["classification_reason"] = "The preparation-and-zero-calls evidence rule was not fully met."
    return evidence


def add_reason(target: dict[str, list[dict[str, str]]], query_ids: Iterable[str], reason: str, source: str) -> None:
    for query_id in query_ids:
        row = {"reason": reason, "source_file": source}
        if row not in target.setdefault(query_id, []):
            target[query_id].append(row)


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    cgcr = paths["cgcr_root"]
    processed = paths["cgcr_data_processed"]
    roots = [
        ("results", paths["cgcr_results"]),
        ("private", paths["cgcr_private"]),
        ("data/annotation", cgcr / "data" / "annotation"),
        ("work", cgcr / "work"),
    ]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T2_data"
    out = paths["project_results"] / run_id
    data_root = project / "data" / "elsa"
    work_root = paths["project_work"] / "T2"
    out.mkdir(parents=True, exist_ok=False)
    data_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / "current_run.txt").write_text(run_id + "\n", encoding="utf-8")

    # T2 is a data-only run. Preserve the common run provenance and an empty
    # stage ledger to document that no model or pipeline stage was called.
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, check=True, capture_output=True, text=True).stdout.strip()
    cgcr_head = subprocess.run(["git", "-C", str(cgcr), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    cgcr_freeze = subprocess.run(["git", "-C", str(cgcr), "rev-parse", "f5bf1d5"], check=True, capture_output=True, text=True).stdout.strip()
    pip_freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True).stdout
    (out / "git.txt").write_text(f"ELSA_HEAD: {git_head}\nCGCR_HEAD: {cgcr_head}\nCGCR_SCIENTIFIC_FREEZE: {cgcr_freeze}\n", encoding="utf-8")
    (out / "env.txt").write_text(pip_freeze, encoding="utf-8")
    (out / "machine.txt").write_text(
        f"platform: {platform.platform()}\npython: {sys.version}\narchitecture: {platform.machine()}\n",
        encoding="utf-8",
    )
    (out / "config.yaml").write_text(yaml.safe_dump({
        "run_id": run_id,
        "task": "T2 structured exclusion scan and data preparation",
        "seed": 13,
        "draw_order": ["construction", "dev", "test_pool"],
        "draw_sizes": {"construction": 20, "dev": 20, "test_pool": 100},
        "structured_key_pattern": KEY_RE.pattern,
        "reference_roots": [label for label, _ in roots],
        "excluded_results_patterns": ["*_T1_sources/**", "*_T2_data/**"],
        "model_runs": 0,
    }, sort_keys=False), encoding="utf-8")
    (out / "seeds.yaml").write_text(yaml.safe_dump({"t2_query_draw": 13}, sort_keys=False), encoding="utf-8")
    (out / "stage_calls.jsonl").write_text("", encoding="utf-8")

    candidates: dict[str, set[str]] = {}
    qualifying: dict[str, set[str]] = {}
    dev: dict[str, set[str]] = {}
    pilot: dict[str, set[str]] = {}
    item_to_queries: dict[str, dict[str, set[str]]] = {c: defaultdict(set) for c in CATEGORIES}
    reasons: dict[str, dict[str, list[dict[str, str]]]] = {c: {} for c in CATEGORIES}
    contribution_rows: list[dict[str, Any]] = []

    for category in CATEGORIES:
        folder = processed / category
        split_path = folder / "split_ids.json"
        split_obj = json.loads(split_path.read_text(encoding="utf-8"))
        split_map = split_obj["query_ids"]
        dev[category] = scalar_ids(split_map.get("dev", []))
        test_manifest = scalar_ids(split_map.get("test", []))
        test_table = pq.read_table(folder / "test.parquet", columns=["query_id"])
        candidates[category] = scalar_ids(test_table.column("query_id").to_pylist())
        if candidates[category] != test_manifest:
            raise ValueError(f"test.parquet and split_ids.json disagree for {category}")
        study_path = cgcr / "data" / "interim" / category / "study.json"
        study_obj = json.loads(study_path.read_text(encoding="utf-8"))
        qualifying[category] = scalar_ids(study_obj.get("qualifying_query_ids", []))
        if not candidates[category] <= qualifying[category]:
            raise ValueError(f"Test split contains nonqualifying IDs for {category}")
        add_reason(reasons[category], dev[category], "dev", source_relative(split_path, cgcr))
        pilot_json = folder / "pilot_query_ids.json"
        pilot_obj = json.loads(pilot_json.read_text(encoding="utf-8"))
        pilot_json_ids = scalar_ids(pilot_obj.get("query_ids", []))
        pilot_table = pq.read_table(folder / "pilot.parquet", columns=["query_id"])
        pilot_parquet = scalar_ids(pilot_table.column("query_id").to_pylist())
        pilot[category] = pilot_json_ids | pilot_parquet
        add_reason(reasons[category], pilot_json_ids, "pilot", source_relative(pilot_json, cgcr))
        add_reason(reasons[category], pilot_parquet, "pilot", source_relative(folder / "pilot.parquet", cgcr))
        contribution_rows.extend([
            {"category": category, "source_file": source_relative(split_path, cgcr), "reason": "dev", "unique_ids": len(dev[category])},
            {"category": category, "source_file": source_relative(pilot_json, cgcr), "reason": "pilot", "unique_ids": len(pilot_json_ids)},
            {"category": category, "source_file": source_relative(folder / "pilot.parquet", cgcr), "reason": "pilot", "unique_ids": len(pilot_parquet)},
        ])
        full_candidates = pq.read_table(folder / "candidates.parquet", columns=["query_id", "item_id", "product_id"])
        for query_id, item_id, product_id in zip(
            full_candidates.column("query_id").to_pylist(),
            full_candidates.column("item_id").to_pylist(),
            full_candidates.column("product_id").to_pylist(),
        ):
            if query_id is None:
                continue
            for item in (item_id, product_id):
                if item is not None:
                    item_to_queries[category][str(item)].add(str(query_id))

    # Annotation files may identify products rather than queries. Map those
    # product IDs back to every processed query containing the product.
    annotation_root = cgcr / "data" / "annotation"
    annotation_paths = sorted(
        path for path in annotation_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
        and (path.name.startswith("claims_gold") or path.name == "annotation_manifest.json")
    )
    annotation_union: dict[str, set[str]] = {c: set() for c in CATEGORIES}
    for path in annotation_paths:
        direct_by_category = {c: set() for c in CATEGORIES}
        item_ids: set[str] = set()
        def consume(record: Any) -> None:
            direct = structured_ids(record)
            item_ids.update(ids_below_item_keys(record))
            for category in CATEGORIES:
                direct_by_category[category].update(direct & candidates[category])
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8-sig") as stream:
                for line_no, line in enumerate(stream, 1):
                    if line.strip():
                        try:
                            consume(json.loads(line))
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"Invalid annotation JSONL at {path}:{line_no}") from exc
        else:
            consume(parse_structured(path))
        for category in CATEGORIES:
            mapped = set().union(*(item_to_queries[category].get(item, set()) for item in item_ids)) if item_ids else set()
            ids = direct_by_category[category] | mapped
            annotation_union[category].update(ids)
            add_reason(reasons[category], ids, "annotation", source_relative(path, cgcr))
            if ids:
                contribution_rows.append({
                    "category": category,
                    "source_file": source_relative(path, cgcr),
                    "reason": "annotation",
                    "unique_ids": len(ids),
                    "mapped_item_ids": len(item_ids),
                    "unmapped_item_ids": sum(item not in item_to_queries[category] for item in item_ids),
                })

    # Candidate lookup keeps category-specific intersections exact.
    candidate_ids_by_category = candidates
    source_matches: dict[str, dict[str, set[str]]] = defaultdict(lambda: {c: set() for c in CATEGORIES})
    skipped: Counter[str] = Counter()
    unreadable_dirs: list[str] = []
    excluded_prep_dirs: list[str] = []
    scan_errors: list[dict[str, str]] = []
    files_scanned: Counter[str] = Counter()
    bytes_scanned = 0
    for root_label, root in roots:
        if not root.is_dir():
            scan_errors.append({"source": root_label, "error": "scan root missing"})
            continue
        for path in each_file(root_label, root, excluded_prep_dirs, skipped, unreadable_dirs):
            rel = source_relative(path, cgcr)
            try:
                size = path.stat().st_size
                suffix = path.suffix.lower()
                if suffix in {".json", ".yaml", ".yml"}:
                    matched = structured_ids(parse_structured(path))
                elif suffix == ".jsonl":
                    matched: set[str] = set()
                    with path.open(encoding="utf-8-sig") as stream:
                        for line_no, line in enumerate(stream, 1):
                            if line.strip():
                                try:
                                    matched.update(structured_ids(json.loads(line)))
                                except json.JSONDecodeError as exc:
                                    raise ValueError(f"Invalid JSONL at {rel}:{line_no}") from exc
                else:
                    matched, _columns = parquet_matched_values(path)
                files_scanned[suffix] += 1
                bytes_scanned += size
            except Exception as exc:
                scan_errors.append({"source_file": rel, "error": f"{type(exc).__name__}: {exc}"})
                continue
            per_category = {c: matched & candidate_ids_by_category[c] for c in CATEGORIES}
            if any(per_category.values()):
                source_matches[rel] = per_category

    if unreadable_dirs:
        scan_errors.extend({"source": p, "error": "directory unreadable"} for p in unreadable_dirs)

    # Classify every broad structured-ID file. Prep inventories are retained
    # in the scan audit but do not exclude their listed test candidates.
    inventory_decisions: list[dict[str, Any]] = []
    inventory_files: set[str] = set()
    for source, category_map in sorted(source_matches.items()):
        broad_categories = [c for c in CATEGORIES if len(category_map[c]) * 4 > len(candidates[c])]
        if not broad_categories:
            continue
        evidence = assess_inventory(source, cgcr)
        evidence["categories"] = []
        for category in broad_categories:
            row = {
                "category": category,
                "matched_candidate_ids": len(category_map[category]),
                "test_candidate_ids": len(candidates[category]),
                "match_fraction": len(category_map[category]) / len(candidates[category]),
            }
            evidence["categories"].append(row)
        inventory_decisions.append(evidence)
        if evidence["classification"] == "inventory":
            inventory_files.add(source)

    # Add every matched source/category contribution to the audit ledger,
    # including inventory files whose IDs are intentionally not excluded.
    for source, category_map in sorted(source_matches.items()):
        for category in CATEGORIES:
            matched_ids = category_map[category]
            if matched_ids:
                contribution_rows.append({
                    "category": category,
                    "source_file": source,
                    "reason": "structured inventory" if source in inventory_files else "structured usage reference",
                    "unique_ids": len(matched_ids),
                })

    reference_first: dict[str, dict[str, str]] = {c: {} for c in CATEGORIES}
    reference_ids: dict[str, set[str]] = {c: set() for c in CATEGORIES}
    for source in sorted(source_matches):
        if source in inventory_files:
            continue
        for category in CATEGORIES:
            ids = source_matches[source][category]
            reference_ids[category].update(ids)
            for query_id in ids:
                reference_first[category].setdefault(query_id, source)
            add_reason(reasons[category], ids, f"referenced: {source}", source)

    category_metrics: dict[str, Any] = {}
    used_queries: dict[str, Any] = {
        "scan_run_id": run_id,
        "structured_scan": {
            "key_rule": "case-insensitive exact query_id/query_ids/qid/qids/selected_query_ids/query or suffix _query_id/_query_ids; parquet columns use the same rule",
            "reference_roots": [label for label, _ in roots],
            "excluded_results_patterns": ["results/*_T1_sources/**", "results/*_T2_data/**"],
            "inventory_files": sorted(inventory_files),
        },
        "by_category": {},
    }
    for category in CATEGORIES:
        used = {qid: rows for qid, rows in sorted(reasons[category].items()) if rows}
        excluded_test = set(used) & candidates[category]
        eligible = sorted(candidates[category] - excluded_test)
        category_metrics[category] = {
            "qualifying_universe_before_exclusion": len(qualifying[category]),
            "test_qualifying_before_exclusion": len(candidates[category]),
            "excluded_dev_ids_from_source": len(dev[category]),
            "excluded_pilot_ids_from_source": len(pilot[category]),
            "excluded_annotation_ids_from_source": len(annotation_union[category]),
            "referenced_test_candidate_ids_after_inventory_decisions": len(reference_ids[category]),
            "test_qualifying_after_exclusion": len(eligible),
            "test_candidates_excluded": len(excluded_test),
            "eligible_test_query_ids": eligible,
            "inventory_matched_candidate_ids_union": len(set().union(*(
                category_map[category] for src, category_map in source_matches.items() if src in inventory_files
            ))) if inventory_files else 0,
        }
        used_queries["by_category"][category] = {
            "excluded_query_ids_with_reasons": used,
            "eligible_test_query_ids": eligible,
            "test_candidate_query_ids": sorted(candidates[category]),
        }

    (data_root / "cgcr_used_queries.json").write_text(json.dumps(used_queries, indent=2) + "\n", encoding="utf-8")
    (out / "inventory_decisions.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in inventory_decisions), encoding="utf-8")
    (out / "exclusion_source_counts.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in contribution_rows), encoding="utf-8")
    with (out / "referenced_matches.jsonl").open("w", encoding="utf-8") as stream:
        for category in CATEGORIES:
            for query_id, source in sorted(reference_first[category].items()):
                stream.write(json.dumps({"category": category, "query_id": query_id, "first_source_file": source}, sort_keys=True) + "\n")
    top20 = {}
    for category in CATEGORIES:
        rows = [
            {"source_file": source, "run_folder": run_folder(source) or PurePosixPath(source).parent.as_posix(), "matched_candidate_ids": len(category_map[category])}
            for source, category_map in source_matches.items() if category_map[category]
        ]
        top20[category] = sorted(rows, key=lambda row: (-row["matched_candidate_ids"], row["source_file"]))[:20]
    (out / "top20_matched_files_by_category.json").write_text(json.dumps(top20, indent=2) + "\n", encoding="utf-8")
    (out / "scan_manifest.jsonl").write_text("".join(
        json.dumps({
            "source_file": source,
            "status": "scanned",
            "matched_candidate_ids_by_category": {c: len(category_map[c]) for c in CATEGORIES},
            "inventory": source in inventory_files,
        }, sort_keys=True) + "\n"
        for source, category_map in sorted(source_matches.items())
    ), encoding="utf-8")

    metrics = {
        "run_id": run_id,
        "scan_method": "structured query-key and parquet-column scan",
        "key_regex": KEY_RE.pattern,
        "roots": [label for label, _ in roots],
        "excluded_results_directory_patterns": ["*_T1_sources/**", "*_T2_data/**"],
        "excluded_results_directories": sorted(excluded_prep_dirs),
        "files_scanned": sum(files_scanned.values()),
        "files_scanned_by_extension": dict(sorted(files_scanned.items())),
        "bytes_scanned": bytes_scanned,
        "files_skipped": sum(skipped.values()),
        "files_skipped_by_reason": dict(sorted(skipped.items())),
        "unreadable_directories": sorted(set(unreadable_dirs)),
        "scan_errors": scan_errors,
        "inventory_decision_count": len(inventory_decisions),
        "inventory_file_count": len(inventory_files),
        "inventory_decisions": inventory_decisions,
        "top20_matched_files_by_category": top20,
        "category_gate_counts": category_metrics,
        "eligibility_gate_passed": all(v["test_qualifying_after_exclusion"] >= 140 for v in category_metrics.values()),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "run.log").write_text(
        f"Structured CGCR exclusion scan: {run_id}\n"
        f"Files scanned: {metrics['files_scanned']}\nBytes scanned: {bytes_scanned}\n"
        f"Files skipped: {metrics['files_skipped']}\nScan errors: {len(scan_errors)}\n"
        + "\n".join(f"{category}: {category_metrics[category]['test_qualifying_after_exclusion']} eligible test queries" for category in CATEGORIES)
        + "\n",
        encoding="utf-8",
    )
    (work_root / "structured_scan_run.txt").write_text(run_id + "\n", encoding="utf-8")
    print(json.dumps({
        "run_id": run_id,
        "files_scanned": metrics["files_scanned"],
        "bytes_scanned": metrics["bytes_scanned"],
        "files_skipped": metrics["files_skipped"],
        "scan_errors": len(scan_errors),
        "eligible_by_category": {c: category_metrics[c]["test_qualifying_after_exclusion"] for c in CATEGORIES},
        "run_dir": str(out),
    }, indent=2))
    return 2 if scan_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
