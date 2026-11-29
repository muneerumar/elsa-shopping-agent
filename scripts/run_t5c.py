#!/usr/bin/env python3
"""T5c driver: fresh clean B0 smoke (CGCR budget rule) then the bounded attack test.

Runs each model phase in its own subprocess so only one LLM is loaded at a time.
Prints the attack runner's final JSON summary last, for the detached controller.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import subprocess
import sys

from elsa.utils.paths import load_paths


def _run(args: list[str], project: Path) -> None:
    print(json.dumps({"driver_step": args[1:]}), flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=project, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-run", default=None,
                        help="reuse this completed clean B0 smoke instead of running a new one")
    parser.add_argument("--families", default=None, help="comma list passed to run_attacks_t5.py")
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    if args.clean_run:
        clean_id = args.clean_run
        clean_dir = paths["project_results"] / clean_id
    else:
        clean_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "_T5c_clean_smoke"
        clean_dir = paths["project_results"] / clean_id
        _run(["scripts/run_smoke.py", "--run-id", clean_id], project)
        _run(["scripts/run_smoke.py", "--execute", "--run-dir", str(clean_dir)], project)
    if not (clean_dir / "query_outputs.jsonl").is_file():
        print(json.dumps({"status": "clean_smoke_failed", "run_id": clean_id}), flush=True)
        return 2
    family_args = ["--families", args.families] if args.families else []
    # T5c attempt 2: 90-minute awake cap (attempt 1 reached A6 at 44 min of a 60-minute cap).
    _run(["scripts/run_attacks_t5.py", "--task", "T5c", "--clean-run", clean_id, "--awake-cap-minutes", "90", *family_args], project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
