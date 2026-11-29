"""Write the common traceability files for a T5b model run."""

from __future__ import annotations

import json
import hashlib
import os
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any


def _git_value(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def write_run_metadata(run_dir: Path, *, project_root: Path, cgcr_root: Path, seeds: dict[str, Any]) -> None:
    run_dir = Path(run_dir)
    project_root = Path(project_root)
    cgcr_root = Path(cgcr_root)
    (run_dir / "elsa_git_hash.txt").write_text(
        _git_value(project_root, "rev-parse", "HEAD") + "\n", encoding="utf-8"
    )
    status = _git_value(project_root, "status", "--porcelain")
    (run_dir / "elsa_git_status.txt").write_text(status + ("\n" if status else ""), encoding="utf-8")
    (run_dir / "cgcr_head.txt").write_text(
        _git_value(cgcr_root, "rev-parse", "HEAD") + "\n", encoding="utf-8"
    )
    (run_dir / "cgcr_scientific_freeze.txt").write_text(
        _git_value(cgcr_root, "rev-parse", "f5bf1d5") + "\n", encoding="utf-8"
    )
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    (run_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    import psutil

    machine = {
        "platform": platform.platform(),
        "mac_version": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "total_memory_bytes": int(psutil.virtual_memory().total),
    }
    (run_dir / "machine_info.json").write_text(
        json.dumps(machine, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "seeds.json").write_text(
        json.dumps(seeds, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    source_digest = hashlib.sha256()
    for relative in ("src/elsa", "scripts", "configs", "tests"):
        root = project_root / relative
        for current, directories, files in os.walk(root):
            directories[:] = sorted(name for name in directories if name != "__pycache__")
            for filename in sorted(files):
                path = Path(current) / filename
                relpath = path.relative_to(project_root).as_posix()
                source_digest.update(relpath.encode("utf-8"))
                source_digest.update(path.read_bytes())
    (run_dir / "elsa_source_tree_sha256.txt").write_text(source_digest.hexdigest() + "\n", encoding="utf-8")
