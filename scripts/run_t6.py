#!/usr/bin/env python3
"""T6 driver: A1 inputs -> CGCR extraction -> verification -> Shield -> baseline conditions.

Each step is its own subprocess, so at most one model is loaded at a time. A step that
fails stops the driver (the A1 step may finish 'partial': conditions then run on the
attacked inputs that exist). Status: results/<T6 run>/driver_status.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from elsa.utils.paths import load_paths

CLEAN_RUN = "20261121-151753_T5c_clean_smoke"  # T5c attempt-2 clean B0 smoke (5 dev queries)
STEPS = ("attack", "extract", "verify", "shield", "conditions")
B4_STEPS = ("pg_data", "pg_train", "pg_score")  # opt-in: needs a local Prompt Guard 2 download


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-run", default=CLEAN_RUN)
    parser.add_argument("--attack-run", default=None, help="reuse a completed T6 A1 attack run")
    parser.add_argument("--run-id", default=None, help="reuse a T6 run directory (resume)")
    parser.add_argument("--conditions", default="B1,B2,B3,B5,B6,B7")
    parser.add_argument("--steps", default=",".join(STEPS),
                        help=f"subset of {STEPS + B4_STEPS}; B4: --steps {','.join(B4_STEPS)},conditions --conditions B4")
    parser.add_argument("--metrics-name", default="metrics.json")
    parser.add_argument("--label", default="T6_baselines", help="results folder suffix for a new run (T7: T7_elsa)")
    args = parser.parse_args(argv)
    paths = load_paths()
    project, results = paths["project_root"], paths["project_results"]
    steps = [step.strip() for step in args.steps.split(",") if step.strip()]
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + f"_{args.label}"
    run_dir = results / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "driver_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"run_id": run_id, "steps": []}
    from t5b_run_metadata import write_run_metadata

    provenance = run_dir / "provenance" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    provenance.mkdir(parents=True, exist_ok=True)
    write_run_metadata(provenance, project_root=project, cgcr_root=paths["cgcr_root"], seeds={"pipeline": 13})

    def record(step: str, code: int, started: float, **extra) -> None:
        status["steps"].append({"step": step, "return_code": code, "seconds": time.perf_counter() - started,
                                "finished_at": datetime.now(timezone.utc).isoformat(), **extra})
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def run(step: str, command: list[str]) -> int:
        print(json.dumps({"driver_step": step, "command": command[1:]}), flush=True)
        started = time.perf_counter()
        code = subprocess.run([sys.executable, "-u", *command], cwd=project).returncode
        record(step, code, started)
        return code

    attack_run = args.attack_run or status.get("attack_run")
    if "attack" in steps and not attack_run:
        before = {path.name for path in results.glob("*_T6_attacks_A1")}
        started = time.perf_counter()
        code = subprocess.run([sys.executable, "-u", "scripts/run_attacks_t5.py", "--task", "T6",
                               "--clean-run", args.clean_run, "--families", "A1", "--all-queries",
                               "--awake-cap-minutes", "60"], cwd=project).returncode
        new = sorted({path.name for path in results.glob("*_T6_attacks_A1")} - before)
        attack_run = new[-1] if new else None
        record("attack", code, started, attack_run=attack_run)
        if not attack_run or not (results / attack_run / "targets.jsonl").is_file():
            print(json.dumps({"status": "attack_step_failed"}), flush=True)
            return 2
    if not attack_run:
        parser.error("--attack-run is required when the attack step is skipped")
    status["attack_run"] = attack_run
    common = ["--attack-run", attack_run, "--run-dir", str(run_dir)]
    for step, script in (("extract", "scripts/t6_extract.py"), ("verify", "scripts/t6_verify.py"),
                         ("shield", "scripts/t6_shield.py")):
        if step in steps and run(step, [script, *common]) != 0:
            return 3
    if "pg_data" in steps and run("pg_data", ["scripts/t6_prompt_guard_data.py", "--run-dir", str(run_dir)]) != 0:
        return 4
    if "pg_train" in steps and run("pg_train", ["scripts/t6_prompt_guard_train.py", "--run-dir", str(run_dir)]) != 0:
        return 4
    if "pg_score" in steps and run("pg_score", ["scripts/t6_prompt_guard_score.py", *common]) != 0:
        return 4
    if "conditions" in steps:
        code = run("conditions", ["scripts/run_t6_conditions.py", *common, "--conditions", args.conditions,
                                  "--metrics-name", args.metrics_name])
        return 0 if code == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
