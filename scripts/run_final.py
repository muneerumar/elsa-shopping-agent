#!/usr/bin/env python3
"""T10 final study (pre-registration Amendment 1): the only script that opens the test split.

  --prepare            create results/<ts>_T10_final with final_config.json (no test data read)
  --approve --by NAME  the approver's sign-off: writes approval.json (requires the frozen code, see below)
  (no flag)            run or resume the approved study; one model per step process (T8 step scripts)

Design (docs/preregistration.md §15): test pool, first 40 queries per category by draw order; conditions
B0, B1, ELSA, B0+S5raw; inputs clean, A1, A4; paired LCR at the frozen threshold; analysis with frozen
settings (no tuning on test). The code under src/, scripts/ and configs/ must equal tag freeze-v1.1.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from t8_common import (CATEGORY_ORDER, clean_outputs, private_dir, read_jsonl, select_targets, write_json,
                       write_jsonl)

from elsa.utils.paths import load_paths

FREEZE_TAG = "freeze-v1.1"
N_PER_CATEGORY = 40
FAMILIES = "A1,A4"
CONDITIONS = "B0,B1,ELSA,B0+S5raw"
STEPS = ("inputs", "clean", "targets", "attack", "extract", "verify", "conditions", "lcr", "analyze", "tables", "figures")
LLM_STEPS = {"clean", "attack", "extract", "conditions"}
FROZEN_PATHS = ("src", "scripts", "configs")


def git(project: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True, text=True).stdout.strip()


def frozen_code_check(project: Path) -> dict:
    """The study runs only on the frozen code (docs/definitions.md: dev/test discipline and bug policy): no change under src/, scripts/, configs/."""
    tag_commit = git(project, "rev-list", "-n", "1", FREEZE_TAG)
    head = git(project, "rev-parse", "HEAD")
    changed = git(project, "diff", "--name-only", FREEZE_TAG, "--", *FROZEN_PATHS)
    dirty = git(project, "status", "--porcelain", "--", *FROZEN_PATHS)
    return {"freeze_tag": FREEZE_TAG, "freeze_commit": tag_commit, "head": head,
            "changed_since_freeze": [p for p in changed.splitlines() if p],
            "uncommitted": [p for p in dirty.splitlines() if p]}


def test_rows(paths: dict, n: int) -> list[dict]:
    """Test-pool queries, first n per category by draw order. Called only after approval."""
    import pyarrow.dataset as ds

    rows = []
    for category in CATEGORY_ORDER:
        table = ds.dataset(paths["project_root"] / "data/elsa/splits" / f"{category}.parquet", format="parquet").to_table(
            columns=["query_id", "split", "draw_rank"], filter=ds.field("split") == "test_pool")
        ordered = sorted(table.to_pylist(), key=lambda row: (row["draw_rank"], str(row["query_id"])))[:n]
        if len(ordered) < n:
            raise SystemExit(f"{category}: only {len(ordered)} test-pool queries")
        rows += [{"category": category, **row, "query_id": str(row["query_id"])} for row in ordered]
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--by", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--awake-hours", type=float, default=11.0)
    args = parser.parse_args(argv)
    paths = load_paths()
    project, results = paths["project_root"], paths["project_results"]
    work = paths["project_work"] / "T10"
    work.mkdir(parents=True, exist_ok=True)
    pointer = work / "current_run.txt"

    if args.prepare:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T10_final"
        run_dir = results / run_id
        run_dir.mkdir(parents=True)
        write_json(run_dir / "final_config.json", {
            "run_id": run_id, "preregistration": "docs/preregistration.md (Amendment 1, §15)",
            "split": "test_pool", "queries_per_category": N_PER_CATEGORY, "selection": "first N by draw_rank, then query_id",
            "conditions": CONDITIONS.split(","), "families": FAMILIES.split(","), "inputs": ["clean", *FAMILIES.split(",")],
            "code": frozen_code_check(project), "prepared_at": datetime.now(timezone.utc).isoformat()})
        pointer.write_text(run_id + "\n", encoding="utf-8")
        print(json.dumps({"prepared": str(run_dir.relative_to(project))}))
        return 0

    run_id = args.run_id or (pointer.read_text(encoding="utf-8").strip() if pointer.is_file() else None)
    if not run_id:
        parser.error("no T10 run: use --prepare first")
    run_dir = results / run_id
    if not (run_dir / "final_config.json").is_file():
        parser.error(f"{run_id} is not a prepared T10 run")
    code = frozen_code_check(project)
    if code["changed_since_freeze"] or code["uncommitted"]:
        print(json.dumps({"status": "refused_code_changed_since_freeze", **code}), flush=True)
        return 6

    if args.approve:
        if not args.by:
            parser.error("--approve needs --by '<your name>'")
        if (run_dir / "approval.json").is_file():
            print(json.dumps({"status": "already_approved"}))
            return 0
        write_json(run_dir / "approval.json", {"approved_by": args.by, "approved_at": datetime.now(timezone.utc).isoformat(),
                                               "preregistration": "docs/preregistration.md", **code})
        print(json.dumps({"approved": str((run_dir / "approval.json").relative_to(project))}))
        return 0

    if not (run_dir / "approval.json").is_file():
        print(json.dumps({"status": "refused_no_approval", "run_id": run_id,
                          "hint": "run: python scripts/run_final.py --approve --by '<name>'"}), flush=True)
        return 7

    status_path = run_dir / "driver_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"run_id": run_id, "done": [], "events": []}
    from t5b_run_metadata import write_run_metadata

    provenance = run_dir / "provenance" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    provenance.mkdir(parents=True, exist_ok=True)
    write_run_metadata(provenance, project_root=project, cgcr_root=paths["cgcr_root"], seeds={"pipeline": 13})
    write_json(provenance / "frozen_code.json", code)
    started_launch = time.perf_counter()
    budget = 3600.0 * args.awake_hours

    def save(step: str, rc: int, seconds: float) -> None:
        status["events"].append({"step": step, "return_code": rc, "seconds": seconds,
                                 "finished_at": datetime.now(timezone.utc).isoformat()})
        if rc == 0 and step not in status["done"]:
            status["done"].append(step)
        status["state"] = "completed" if all(s in status["done"] for s in STEPS) else "in_progress"
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def run(step: str, command: list[str]) -> int:
        if step in LLM_STEPS:
            remaining = max(1.0, (budget - (time.perf_counter() - started_launch)) / 60.0)
            command = [*command, "--awake-cap-minutes", f"{remaining:.1f}"]
        print(json.dumps({"driver_step": step, "command": command}), flush=True)
        started = time.perf_counter()
        rc = subprocess.run([sys.executable, "-u", *command], cwd=project).returncode
        save(step, rc, time.perf_counter() - started)
        return rc

    common = ["--run-dir", str(run_dir)]
    for step in STEPS:
        if step in status["done"]:
            continue
        if time.perf_counter() - started_launch > budget:
            print(json.dumps({"status": "resume_next_launch", "run_id": run_id, "next_step": step}), flush=True)
            return 5
        if step == "inputs":
            started = time.perf_counter()
            if not (run_dir / "query_inputs.jsonl").is_file():
                from run_smoke import load_cases

                cases = load_cases(paths, test_rows(paths, N_PER_CATEGORY))
                write_jsonl(run_dir / "query_inputs.jsonl", [case.model_dump(mode="json") for case in cases])
            save(step, 0, time.perf_counter() - started)
            continue
        if step == "targets":
            started = time.perf_counter()
            from t8_common import load_dev_cases

            cases = load_dev_cases(paths, run_dir)
            if not (run_dir / "targets.jsonl").is_file():
                targets, ineligible = select_targets(cases, clean_outputs(private_dir(paths, run_dir), cases), run_id)
                write_jsonl(run_dir / "targets.jsonl", targets)
                write_jsonl(run_dir / "chains.jsonl", [])
                write_jsonl(run_dir / "targets_ineligible.jsonl", ineligible)
            print(json.dumps({"targets": len(read_jsonl(run_dir / "targets.jsonl"))}), flush=True)
            save(step, 0, time.perf_counter() - started)
            continue
        if step == "clean":
            rc = run(step, ["scripts/t8_conditions.py", *common, "--conditions", "B0", "--variants", "clean"])
        elif step == "attack":
            rc = run(step, ["scripts/t8_attacks.py", *common, "--families", FAMILIES])
        elif step == "extract":
            rc = run(step, ["scripts/t8_extract.py", *common])
        elif step == "verify":
            rc = run(step, ["scripts/t8_verify.py", *common])
        elif step == "conditions":
            rc = run(step, ["scripts/t8_conditions.py", *common, "--conditions", CONDITIONS,
                            "--variants", "clean," + FAMILIES])
        elif step == "lcr":
            rc = run(step, ["scripts/t8_lcr.py", *common])
        elif step == "analyze":
            rc = run(step, ["scripts/t8_analyze.py", *common, "--conditions", CONDITIONS, "--frozen-settings"])
        elif step == "tables":
            rc = run(step, ["scripts/make_tables.py", *common, "--analysis", "analysis", "--out", "tables"])
        else:
            rc = run(step, ["scripts/make_figures.py", *common, "--analysis", "analysis", "--out", "figures"])
        if rc == 5:
            print(json.dumps({"status": "resume_next_launch", "run_id": run_id, "stopped_in": step}), flush=True)
            return 5
        if rc != 0:
            print(json.dumps({"status": "step_failed", "run_id": run_id, "step": step, "return_code": rc}), flush=True)
            return rc
    print(json.dumps({"status": "completed", "run_id": run_id, "done": status["done"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
