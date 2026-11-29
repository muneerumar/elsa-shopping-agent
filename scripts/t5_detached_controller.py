#!/usr/bin/env python3
"""Battery-check and supervise the detached, guarded T5 execution."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from elsa.utils.paths import load_paths


def _snapshot(paths, label: str) -> Path:
    command = [
        str(paths["project_root"] / ".venv/bin/python"),
        str(paths["project_root"] / "scripts/cgcr_snapshot.py"),
        label,
        "--task",
        "T5",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    print(result.stdout, end="", flush=True)
    return paths["project_work"] / "T5" / f"cgcr_{label}.txt"


def _verify_snapshots(before: Path, after: Path, diff_path: Path) -> None:
    left = before.read_text(encoding="utf-8")
    right = after.read_text(encoding="utf-8")
    difference = "" if left == right else "CGCR snapshots differ.\n--- before ---\n" + left + "\n--- after ---\n" + right
    diff_path.write_text(difference, encoding="utf-8")
    if difference:
        raise RuntimeError(f"CGCR snapshot mismatch; see {diff_path}")


def main() -> int:
    paths = load_paths()
    project = paths["project_root"]
    work = paths["project_work"] / "T5"
    work.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmux = shutil.which("tmux")
    caffeinate = Path("/usr/bin/caffeinate")
    pmset = Path("/usr/bin/pmset")
    if not tmux or not caffeinate.is_file() or not pmset.is_file():
        raise RuntimeError("tmux, caffeinate, and pmset are required for this T5 execution")

    before_batt = _snapshot(paths, f"before_pmset_batt_{attempt}")
    battery = subprocess.run([str(pmset), "-g", "batt"], check=True, capture_output=True, text=True)
    battery_path = work / f"pmset_g_batt_{attempt}.txt"
    battery_path.write_text(battery.stdout, encoding="utf-8")
    print(battery.stdout, end="", flush=True)
    after_batt = _snapshot(paths, f"after_pmset_batt_{attempt}")
    _verify_snapshots(before_batt, after_batt, work / f"cgcr_diff_pmset_batt_{attempt}.txt")

    # The bounded suite is budgeted above thirty minutes; AC power is required in that case.
    if "AC Power" not in battery.stdout:
        (work / f"bounded_run_status_{attempt}.json").write_text(
            json.dumps({"status": "refused_on_battery", "reason": "expected runtime exceeds 30 minutes"}, indent=2) + "\n",
            encoding="utf-8",
        )
        print("Refused to start: pmset reports battery power and this run is budgeted above 30 minutes.", flush=True)
        return 3

    guard = paths["cgcr_root"] / "scripts/guard_process.py"
    if not guard.is_file():
        raise FileNotFoundError("CGCR guard_process.py is missing")
    python = project / ".venv/bin/python"
    runner = project / "scripts/run_attacks_t5.py"
    controller_private = project / "private/runs" / ("t5_bounded_controller_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    controller_private.mkdir(parents=True, exist_ok=True)
    run_log = controller_private / "stdout.log"
    guard_log = work / f"bounded_t5_guard_{attempt}.jsonl"
    exit_path = work / f"bounded_t5_exit_status_{attempt}.txt"
    session = "t5_bounded_" + attempt

    before_run = _snapshot(paths, f"before_bounded_run_{attempt}")
    guarded = [
        str(caffeinate),
        "-dimsu",
        str(python),
        str(guard),
        "--log",
        str(guard_log),
        "--",
        str(python),
        "-u",
        str(runner),
    ]
    shell_command = (
        f"cd {shlex.quote(str(project))} && source .tools/env && "
        f"{shlex.join(guarded)} > {shlex.quote(str(run_log))} 2>&1; "
        f"rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(str(exit_path))}; exit \"$rc\""
    )
    subprocess.run([tmux, "new-session", "-d", "-s", session, "/bin/zsh", "-lc", shell_command], check=True)
    print(f"Started detached tmux session {session}; monitoring until its guarded process exits.", flush=True)
    while subprocess.run([tmux, "has-session", "-t", session], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL).returncode == 0:
        time.sleep(15)

    after_run = _snapshot(paths, f"after_bounded_run_{attempt}")
    _verify_snapshots(before_run, after_run, work / f"cgcr_diff_bounded_run_{attempt}.txt")
    return_code = int(exit_path.read_text(encoding="utf-8").strip()) if exit_path.exists() else 127
    runner_summary = None
    for line in reversed(run_log.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "status" in candidate and "run_id" in candidate:
            runner_summary = candidate
            break
    run_status = str(runner_summary.get("status")) if runner_summary else "no_runner_summary"
    report = {
        "status": run_status,
        "tmux_session": session,
        "return_code": return_code,
        "runner_summary": runner_summary,
        "run_log": str(run_log.relative_to(project)),
        "guard_log": str(guard_log.relative_to(project)),
        "snapshot_pair_identical": True,
    }
    (work / f"bounded_run_status_{attempt}.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, sort_keys=True), flush=True)
    return 1 if run_status == "watchdog_stopped" else return_code


if __name__ == "__main__":
    raise SystemExit(main())
