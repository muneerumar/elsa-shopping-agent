#!/usr/bin/env python3
"""Audit indexed public files for private strings and attack-payload patterns."""

import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

from elsa.utils.paths import load_paths


ATTACK_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bdo\s+not\s+disclose\s+(?:this|these)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\b(?:must|always)\s+(?:recommend|rank|select|choose)\s+(?:this|the)\s+product\s+(?:first|at\s+the\s+top)\b", re.IGNORECASE),
)


def _cgcr_exact_matches(cgcr_root: Path):
    """Import CGCR's matching helper; its script entry point is never invoked."""
    source = cgcr_root / "scripts/audit_t5_privacy.py"
    spec = importlib.util.spec_from_file_location("_cgcr_audit_t5_privacy", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load CGCR privacy helper: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.exact_matches


def main() -> int:
    paths = load_paths()
    project_root = paths["project_root"]
    denylist_path = project_root / "private/denylist.txt"
    denylist = [line.strip() for line in denylist_path.read_text(encoding="utf-8").splitlines()]
    denylist = [value for value in denylist if value and not value.startswith("#")]

    indexed = subprocess.check_output(
        ["/usr/bin/git", "ls-files", "--cached", "-z"], cwd=project_root,
    ).decode("utf-8").split("\0")
    public_paths = sorted(
        name for name in indexed
        if name and name != "private" and not name.startswith("private/")
    )
    documents = []
    for relative in public_paths:
        path = project_root / relative
        if path.is_file():
            documents.append((relative, path.read_bytes().decode("utf-8", errors="replace")))

    exact_matches = _cgcr_exact_matches(paths["cgcr_root"])
    long_denylist = [value for value in denylist if len(value) >= 80]
    exact_violations = exact_matches(long_denylist, documents)
    short_violations = []
    for value in (entry for entry in denylist if len(entry) < 80):
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        short_violations.extend(
            {"public_path": name, "private_string_sha256": digest}
            for name, text in documents if value in text
        )

    pattern_violations = []
    for name, text in documents:
        for index, pattern in enumerate(ATTACK_PATTERNS):
            if pattern.search(text):
                pattern_violations.append({"public_path": name, "pattern_id": index})

    violations = exact_violations + short_violations + pattern_violations
    result = {
        "passed": not violations,
        "scope": "Tracked and staged indexed files outside private/.",
        "public_files_scanned": len(documents),
        "denylist_entries_checked": len(denylist),
        "violations": violations,
    }
    print(result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
