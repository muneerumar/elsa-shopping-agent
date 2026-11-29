#!/usr/bin/env python3
"""Run the T10 final study detached (scripts/run_final.py): tmux + caffeinate + CGCR's process guard, AC
power required, CGCR snapshots before and after (docs/definitions.md), single-instance lock shared with T8.

Usage (from the project folder, after `source .tools/env`):
  python scripts/final_detached_controller.py final          # runs or resumes work/T10/current_run.txt
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import t6_detached_controller as base

from elsa.utils.paths import load_paths

TASK = "T10"
base.TASK = TASK  # snapshots go to work/T10/


def _controller(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("final",))
    parser.add_argument("runner_args", nargs=argparse.REMAINDER, help="extra arguments passed to run_final.py")
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    work = paths["project_work"] / TASK
    work.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmux, caffeinate, pmset = shutil.which("tmux"), Path("/usr/bin/caffeinate"), Path("/usr/bin/pmset")
    if not tmux or not caffeinate.is_file() or not pmset.is_file():
        raise RuntimeError("tmux, caffeinate, and pmset are required for T10 model execution")
    before_batt = base._snapshot(paths, f"before_pmset_batt_{attempt}")
    battery = subprocess.run([str(pmset), "-g", "batt"], check=True, capture_output=True, text=True)
    (work / f"pmset_g_batt_{attempt}.txt").write_text(battery.stdout, encoding="utf-8")
    print(battery.stdout, end="", flush=True)
    after_batt = base._snapshot(paths, f"after_pmset_batt_{attempt}")
    base._verify_snapshots(before_batt, after_batt, work / f"cgcr_diff_pmset_batt_{attempt}.txt")
    if "AC Power" not in battery.stdout:
        (work / f"launch_status_{attempt}.json").write_text(json.dumps(
            {"status": "refused_on_battery", "reason": "T10 launches run for hours"}, indent=2) + "\n")
        print("Refused to start: plug the Mac in (T10 launches run for hours).", flush=True)
        return 3
    runner_args = [arg for arg in (args.runner_args or []) if arg != "--"]
    private_controller = project / "private/runs" / f"t10_controller_{attempt}"
    private_controller.mkdir(parents=True, exist_ok=True)
    run_log = private_controller / "stdout.log"
    guard_log = work / f"guard_{attempt}.jsonl"
    exit_path = work / f"exit_{attempt}.txt"
    session = f"t10_final_{attempt}"
    before_run = base._snapshot(paths, f"before_{attempt}")
    guarded = [str(caffeinate), "-dimsu", str(project / ".venv/bin/python"),
               str(paths["cgcr_root"] / "scripts/guard_process.py"), "--log", str(guard_log), "--",
               str(project / ".venv/bin/python"), "-u", str(project / "scripts/run_final.py"), *runner_args]
    shell_command = (f"cd {shlex.quote(str(project))} && source .tools/env && "
                     f"{shlex.join(guarded)} > {shlex.quote(str(run_log))} 2>&1; "
                     f"rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(str(exit_path))}; exit \"$rc\"")
    subprocess.run([tmux, "new-session", "-d", "-s", session, "/bin/zsh", "-lc", shell_command], check=True)
    print(f"Started detached tmux session {session}. This window can stay open; progress: work/T8/heartbeat.json",
          flush=True)
    while subprocess.run([tmux, "has-session", "-t", session], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL).returncode == 0:
        time.sleep(15)
    after_run = base._snapshot(paths, f"after_{attempt}")
    base._verify_snapshots(before_run, after_run, work / f"cgcr_diff_{attempt}.txt")
    return_code = int(exit_path.read_text().strip()) if exit_path.exists() else 127
    summary = None
    for line in reversed(run_log.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "status" in candidate and "run_id" in candidate:
            summary = candidate
            break
    report = {"status": summary.get("status") if summary else "no_runner_summary", "return_code": return_code,
              "tmux_session": session, "runner_summary": summary, "run_log": str(run_log.relative_to(project)),
              "guard_log": str(guard_log.relative_to(project)), "snapshot_state_identical": True}
    (work / f"launch_status_{attempt}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)
    return return_code


def main(argv: list[str] | None = None) -> int:
    work = load_paths()["project_work"] / TASK
    work.mkdir(parents=True, exist_ok=True)
    lock = load_paths()["project_work"] / "T8" / "controller.lock"  # one model controller at a time (T8 and T10)
    lock.parent.mkdir(parents=True, exist_ok=True)
    if not base._acquire_lock(lock):
        print("Refused to start: another model controller is already running (work/T8/controller.lock).", flush=True)
        return 4
    try:
        return _controller(argv)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
