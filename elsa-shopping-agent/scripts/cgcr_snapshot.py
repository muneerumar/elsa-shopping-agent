#!/usr/bin/env python3
"""Capture the read-only CGCR snapshot required before and after every model launch (docs/definitions.md).

The CGCR root is resolved only through configs/paths.yaml. The snapshot file
is written inside this ELSA project; nothing is written to CGCR.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
from pathlib import Path

from elsa.utils.paths import load_paths


def render_snapshot(head: str, status: str, newer_paths: int, newer_files: int, unreadable_count: int) -> str:
    return (
        f"HEAD: {head}\n"
        f"STATUS_PORCELAIN:\n{status}\n"
        f"NEWER_THAN_README_FILE_COUNT: {newer_paths}\n"
        f"NEWER_THAN_README_REGULAR_FILE_COUNT: {newer_files}\n"
        f"UNREADABLE_DIRECTORY_COUNT: {unreadable_count}\n"
    )


def capture() -> tuple[str, str, int, int, int]:
    paths = load_paths()
    cgcr_root = paths["cgcr_root"]
    project_root = paths["project_root"]
    readme = cgcr_root / "README.md"
    readme_mtime = readme.stat().st_mtime

    head = subprocess.run(
        ["git", "-C", str(cgcr_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(cgcr_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.rstrip("\n")

    # The snapshot count mirrors the documented `find . -newer README.md`
    # command, which counts every newer path entry (files, directories, and
    # the .git directory entry itself, but not its children).
    newer_paths = 0
    newer_regular_files = 0
    unreadable_directories: set[str] = set()

    def onerror(error: OSError) -> None:
        unreadable_directories.add(os.fspath(error.filename or "<unknown>"))

    for current, directories, files in os.walk(cgcr_root, topdown=True, onerror=onerror, followlinks=False):
        current_path = Path(current)
        if current_path == cgcr_root:
            try:
                if current_path.lstat().st_mtime > readme_mtime:
                    newer_paths += 1
            except OSError:
                unreadable_directories.add(os.fspath(current_path))

        # Count directories at their parent entry, so inaccessible directories
        # and symlinked directories are included once without following them.
        for directory in directories:
            directory_path = current_path / directory
            try:
                directory_stat = directory_path.lstat()
                if directory_stat.st_mtime > readme_mtime:
                    newer_paths += 1
            except OSError:
                unreadable_directories.add(os.fspath(current_path))
        if current_path == cgcr_root:
            directories[:] = [name for name in directories if name != ".git"]

        for filename in files:
            file_path = current_path / filename
            try:
                file_stat = file_path.lstat()
            except OSError:
                unreadable_directories.add(os.fspath(current_path))
                continue
            if file_stat.st_mtime > readme_mtime:
                newer_paths += 1
            if stat.S_ISREG(file_stat.st_mode) and file_stat.st_mtime > readme_mtime:
                newer_regular_files += 1

    return head, status, newer_paths, newer_regular_files, len(unreadable_directories)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="snapshot label used in the output filename")
    parser.add_argument("--task", default="T2", help="task folder under work/ (defaults to T2 for compatibility)")
    args = parser.parse_args()
    if not re.fullmatch(r"T\d+[a-z]?", args.task, flags=re.IGNORECASE):
        raise ValueError("--task must be a task identifier such as T2, T3 or T3b")
    paths = load_paths()
    output = (paths["project_work"] / args.task / f"cgcr_{args.label}.txt").resolve()
    if not output.is_relative_to(paths["project_root"]):
        raise ValueError("snapshot output must stay inside the ELSA project")

    head, status, newer_paths, newer_files, unreadable_count = capture()
    content = render_snapshot(head, status, newer_paths, newer_files, unreadable_count)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(content, end="")
    print(f"SNAPSHOT_FILE: {output}")


if __name__ == "__main__":
    main()
