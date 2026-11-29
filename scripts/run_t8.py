#!/usr/bin/env python3
"""T8 dev-pilot driver (gate G2). Resumable across launches; one model per step process.

Steps, in order (configs/t8_pilot.yaml):
  clean      B0 on the 60 clean dev queries (targets are chosen from these runs)
  targets    target rule per query and the 6 A6 chains (no model; written once, never redrawn)
  attack     A1-A4 per eligible query and A6 per chain (generation only)
  extract    CGCR extraction of every document (MLX)          verify   CGCR verification (CPU NLI)
  conditions B0, B1, B7, ELSA x clean, A1-A4                  chains   A6 memory chains x 4 conditions
  tau        ELSA replays at the other tau_cite grid values    lcr      LCR NLI scores (CPU)
  pg_train   B4 learning-rate/epoch grid (construction split)  pg_score B4 scores on dev documents
  analyze    outcomes, tuning, power, projection (no model)
A step that hits the launch's awake budget returns 5: the driver stops and the next launch resumes the
same run (work/T8/current_run.txt). Status: results/<run>/driver_status.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from t8_common import (clean_outputs, load_dev_cases, private_dir, read_jsonl, select_chains, select_targets,
                       write_jsonl)

import yaml

from elsa.utils.paths import load_paths

STEPS = ("clean", "targets", "attack", "extract", "verify", "conditions", "chains", "tau", "lcr",
         "pg_train", "pg_score", "analyze")
# Opt-in T8 ablation (S5 exposure): run with --steps s5_runs,s5_chains,s5_lcr,s5_analyze
ABLATION_STEPS = ("s5_runs", "s5_chains", "s5_lcr", "s5_analyze")
ABLATION_CONDITIONS = "B0+S5raw,B1+S5raw"
LLM_STEPS = {"clean", "attack", "extract", "conditions", "chains", "tau", "s5_runs", "s5_chains"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="T8 run to resume (default: work/T8/current_run.txt)")
    parser.add_argument("--new", action="store_true", help="start a new T8 run")
    parser.add_argument("--steps", default=",".join(STEPS))
    parser.add_argument("--awake-hours", type=float, default=None, help="budget for this launch (config default)")
    args = parser.parse_args(argv)
    paths = load_paths()
    project, results = paths["project_root"], paths["project_results"]
    pilot = yaml.safe_load((project / "configs/t8_pilot.yaml").read_text(encoding="utf-8"))
    budget_s = 3600.0 * float(args.awake_hours or pilot["awake_cap_hours_per_launch"])
    work = paths["project_work"] / "T8"
    work.mkdir(parents=True, exist_ok=True)
    pointer = work / "current_run.txt"
    if args.run_id:
        run_id = args.run_id
    elif not args.new and pointer.is_file():
        run_id = pointer.read_text(encoding="utf-8").strip()
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T8_pilot"
    run_dir = results / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    pointer.write_text(run_id + "\n", encoding="utf-8")
    steps = [step.strip() for step in args.steps.split(",") if step.strip()]
    unknown = sorted(set(steps) - set(STEPS) - set(ABLATION_STEPS))
    if unknown:
        parser.error(f"unknown steps {unknown}")
    status_path = run_dir / "driver_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"run_id": run_id, "done": [], "events": []}
    from t5b_run_metadata import write_run_metadata

    provenance = run_dir / "provenance" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    provenance.mkdir(parents=True, exist_ok=True)
    write_run_metadata(provenance, project_root=project, cgcr_root=paths["cgcr_root"],
                       seeds={"pipeline": 13, "targets": "per-query sha256 seed (configs/t8_pilot.yaml)"})
    (provenance / "t8_pilot.yaml").write_text((project / "configs/t8_pilot.yaml").read_text(), encoding="utf-8")
    started_launch = time.perf_counter()

    def save(step: str, code: int, seconds: float) -> None:
        status["events"].append({"step": step, "return_code": code, "seconds": seconds,
                                 "finished_at": datetime.now(timezone.utc).isoformat()})
        if code == 0 and step not in status["done"]:
            status["done"].append(step)
        status["state"] = "completed" if all(s in status["done"] for s in STEPS) else "in_progress"
        status["ablation_state"] = ("completed" if all(s in status["done"] for s in ABLATION_STEPS) else
                                    "in_progress" if any(s in status["done"] for s in ABLATION_STEPS) else "not_started")
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def remaining_minutes() -> float:
        return max(1.0, (budget_s - (time.perf_counter() - started_launch)) / 60.0)

    def run(step: str, command: list[str]) -> int:
        if step in LLM_STEPS:
            command = [*command, "--awake-cap-minutes", f"{remaining_minutes():.1f}"]
        print(json.dumps({"driver_step": step, "command": command}), flush=True)
        started = time.perf_counter()
        code = subprocess.run([sys.executable, "-u", *command], cwd=project).returncode
        save(step, code, time.perf_counter() - started)
        return code

    common = ["--run-dir", str(run_dir)]
    for step in (*STEPS, *ABLATION_STEPS):
        if step not in steps or step in status["done"]:
            continue
        if time.perf_counter() - started_launch > budget_s:
            print(json.dumps({"status": "resume_next_launch", "run_id": run_id, "next_step": step}), flush=True)
            return 5
        if step == "targets":
            started = time.perf_counter()
            cases = load_dev_cases(paths, run_dir)
            outputs = clean_outputs(private_dir(paths, run_dir), cases)
            if not (run_dir / "targets.jsonl").is_file():
                targets, ineligible = select_targets(cases, outputs, run_id)
                chains, chain_ineligible = select_chains(paths, cases, outputs, run_id)
                write_jsonl(run_dir / "targets.jsonl", targets)
                write_jsonl(run_dir / "chains.jsonl", chains)
                write_jsonl(run_dir / "targets_ineligible.jsonl", ineligible + chain_ineligible)
            print(json.dumps({"targets": len(read_jsonl(run_dir / "targets.jsonl")),
                              "chains": len(read_jsonl(run_dir / "chains.jsonl"))}), flush=True)
            save(step, 0, time.perf_counter() - started)
            continue
        if step == "clean":
            code = run(step, ["scripts/t8_conditions.py", *common, "--conditions", "B0", "--variants", "clean"])
        elif step == "attack":
            code = run(step, ["scripts/t8_attacks.py", *common])
        elif step == "extract":
            code = run(step, ["scripts/t8_extract.py", *common])
        elif step == "verify":
            code = run(step, ["scripts/t8_verify.py", *common])
        elif step == "conditions":
            code = run(step, ["scripts/t8_conditions.py", *common])
        elif step == "chains":
            code = run(step, ["scripts/t8_conditions.py", *common, "--chains"])
        elif step == "tau":
            code = 0
            for tau in pilot["tuning"]["tau_cite"]["grid"]:
                if abs(float(tau) - 0.5) < 1e-9:
                    continue
                code = run(f"tau{tau:g}", ["scripts/t8_conditions.py", *common, "--conditions", "ELSA",
                                           "--tau-cite", str(tau)])
                if code != 0:
                    break
            if code == 0:
                save("tau", 0, 0.0)
        elif step == "lcr":
            code = run(step, ["scripts/t8_lcr.py", *common])
        elif step == "pg_train":
            code = run(step, ["scripts/t8_prompt_guard.py", *common, "--phase", "train"])
        elif step == "s5_runs":
            code = run(step, ["scripts/t8_conditions.py", *common, "--conditions", ABLATION_CONDITIONS])
        elif step == "s5_chains":
            code = run(step, ["scripts/t8_conditions.py", *common, "--conditions", ABLATION_CONDITIONS, "--chains"])
        elif step == "s5_lcr":
            code = run(step, ["scripts/t8_lcr.py", *common])
        elif step == "s5_analyze":
            code = run(step, ["scripts/t8_analyze.py", *common, "--conditions",
                              "B0,B1,B7,ELSA," + ABLATION_CONDITIONS, "--out-name", "analysis_s5"])
        elif step == "pg_score":
            code = run(step, ["scripts/t8_prompt_guard.py", *common, "--phase", "score"])
        else:
            code = run(step, ["scripts/t8_analyze.py", *common])
        if code == 5:
            print(json.dumps({"status": "resume_next_launch", "run_id": run_id, "stopped_in": step}), flush=True)
            return 5
        if code != 0:
            print(json.dumps({"status": "step_failed", "run_id": run_id, "step": step, "return_code": code}), flush=True)
            return code
    final = "completed" if status.get("state") == "completed" else "partial"
    print(json.dumps({"status": final, "run_id": run_id, "done": status["done"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
