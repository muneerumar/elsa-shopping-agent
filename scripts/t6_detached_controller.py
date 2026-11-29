#!/usr/bin/env python3
"""Run T6 model work (A1 inputs, CGCR state, Shield scores, baseline conditions) detached under caffeinate and CGCR's process guard."""

from __future__ import annotations

import argparse
from datetime import datetime
import difflib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from elsa.utils.paths import load_paths


TASK = "T6"


def _snapshot(paths, label: str) -> Path:
    project = paths["project_root"]
    snapshot_script = project / "scripts" / ("cgcr_snapshot" + chr(46) + "py")
    result = subprocess.run(
        [str(project / ".venv/bin/python"), str(snapshot_script), label, "--task", TASK],
        check=True,
        capture_output=True,
        text=True,
    )
    print(result.stdout, end="", flush=True)
    return paths["project_work"] / TASK / f"cgcr_{label}.txt"


def _verify_snapshots(before: Path, after: Path, diff_path: Path) -> None:
    before_lines = before.read_text(encoding="utf-8").splitlines(keepends=True)
    after_lines = after.read_text(encoding="utf-8").splitlines(keepends=True)
    raw = "".join(difflib.unified_diff(before_lines, after_lines, fromfile=before.name, tofile=after.name))
    diff_path.write_text(raw, encoding="utf-8")
    normalize = lambda rows: [row for row in rows if not row.startswith("SNAPSHOT_FILE: ")]
    normalized = "".join(difflib.unified_diff(
        normalize(before_lines), normalize(after_lines), fromfile="before_state", tofile="after_state"
    ))
    state_path = diff_path.with_name(diff_path.stem + "_state" + diff_path.suffix)
    state_path.write_text(
        normalized or "CGCR snapshot state fields are identical; only SNAPSHOT_FILE metadata differs.\n",
        encoding="utf-8",
    )
    if normalized:
        raise RuntimeError(f"CGCR state snapshots differ; see {state_path}")


def _controller(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("benchmark", "attacks"))
    parser.add_argument("runner_args", nargs=argparse.REMAINDER, help="extra arguments passed to run_t6.py")
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    work = paths["project_work"] / TASK
    work.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmux = shutil.which("tmux")
    caffeinate = Path("/usr/bin/caffeinate")
    pmset = Path("/usr/bin/pmset")
    if not tmux or not caffeinate.is_file() or not pmset.is_file():
        raise RuntimeError("tmux, caffeinate, and pmset are required for T6 model execution")

    before_batt = _snapshot(paths, f"before_pmset_batt_{args.action}_{attempt}")
    battery = subprocess.run([str(pmset), "-g", "batt"], check=True, capture_output=True, text=True)
    battery_path = work / f"pmset_g_batt_{args.action}_{attempt}.txt"
    battery_path.write_text(battery.stdout, encoding="utf-8")
    print(battery.stdout, end="", flush=True)
    after_batt = _snapshot(paths, f"after_pmset_batt_{args.action}_{attempt}")
    _verify_snapshots(before_batt, after_batt, work / f"cgcr_diff_pmset_batt_{args.action}_{attempt}.txt")
    if args.action == "attacks" and "AC Power" not in battery.stdout:
        (work / f"bounded_status_{args.action}_{attempt}.json").write_text(
            json.dumps({"status": "refused_on_battery", "reason": "expected runtime exceeds 30 minutes"}, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print("Refused to start: the bounded attack run is expected to exceed 30 minutes on battery power.", flush=True)
        return 3

    script_name = "run_t6.py"
    script = project / "scripts" / script_name
    runner_args = [arg for arg in (args.runner_args or []) if arg != "--"]
    private_controller = project / "private/runs" / f"t6_{args.action}_controller_{attempt}"
    private_controller.mkdir(parents=True, exist_ok=True)
    run_log = private_controller / "stdout.log"
    guard_log = work / f"guard_{args.action}_{attempt}.jsonl"
    exit_path = work / f"exit_{args.action}_{attempt}.txt"
    session = f"t6_{args.action}_{attempt}"
    before_run = _snapshot(paths, f"before_{args.action}_{attempt}")
    guarded = [
        str(caffeinate), "-dimsu", str(project / ".venv/bin/python"),
        str(paths["cgcr_root"] / "scripts/guard_process.py"),
        "--log", str(guard_log), "--", str(project / ".venv/bin/python"), "-u", str(script), *runner_args,
    ]
    shell_command = (
        f"cd {shlex.quote(str(project))} && source .tools/env && "
        f"{shlex.join(guarded)} > {shlex.quote(str(run_log))} 2>&1; "
        f"rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(str(exit_path))}; exit \"$rc\""
    )
    subprocess.run([tmux, "new-session", "-d", "-s", session, "/bin/zsh", "-lc", shell_command], check=True)
    print(f"Started detached tmux session {session}; waiting for guarded process exit.", flush=True)
    while subprocess.run(
        [tmux, "has-session", "-t", session], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0:
        time.sleep(15)

    after_run = _snapshot(paths, f"after_{args.action}_{attempt}")
    _verify_snapshots(before_run, after_run, work / f"cgcr_diff_{args.action}_{attempt}.txt")
    return_code = int(exit_path.read_text(encoding="utf-8").strip()) if exit_path.exists() else 127
    run_summary = None
    for line in reversed(run_log.read_text(encoding="utf-8", errors="replace").splitlines()):
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "status" in candidate and "run_id" in candidate:
            run_summary = candidate
            break
    report = {
        "action": args.action,
        "status": str(run_summary.get("status")) if run_summary else "no_runner_summary",
        "return_code": return_code,
        "tmux_session": session,
        "runner_summary": run_summary,
        "run_log": str(run_log.relative_to(project)),
        "guard_log": str(guard_log.relative_to(project)),
        "snapshot_state_identical": True,
    }
    status_path = work / f"bounded_status_{args.action}_{attempt}.json"
    status_path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)
    return 1 if report["status"] in {"watchdog_stopped", "partial"} else return_code


def _acquire_lock(lock: Path) -> bool:
    """Single-instance lock: a second controller must not load a second model (T6 double launch)."""
    for _ in range(2):
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(lock.read_text(encoding="utf-8").strip() or "0")
                os.kill(pid, 0)
                return False  # holder is alive
            except (ValueError, ProcessLookupError, PermissionError):
                lock.unlink(missing_ok=True)  # stale lock from a finished or crashed controller
                continue
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()))
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    work = load_paths()["project_work"] / TASK
    work.mkdir(parents=True, exist_ok=True)
    lock = work / "controller.lock"
    if not _acquire_lock(lock):
        print("Refused to start: another T6 controller is already running (work/T6/controller.lock).", flush=True)
        return 4
    try:
        return _controller(argv)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
