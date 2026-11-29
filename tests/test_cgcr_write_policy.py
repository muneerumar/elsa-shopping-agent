"""Static guards for CGCR write destinations and forbidden script execution."""

import ast
from pathlib import Path

from elsa.utils.paths import load_paths


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCANNED_ROOTS = (PROJECT_ROOT / "src/elsa", PROJECT_ROOT / "scripts")
EXECUTORS = {"run", "Popen", "call", "check_call", "check_output", "system", "execv", "execve"}


def _files():
    return [path for root in SCANNED_ROOTS for path in root.rglob("*.py")]


def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def test_no_cpu_lane_import_or_call():
    violations = []
    for path in _files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name == "cgcr.utils.cpu_lane" or alias.name.startswith("cgcr.utils.cpu_lane.")
                for alias in node.names
            ):
                violations.append(f"{path}: forbidden import")
            elif isinstance(node, ast.ImportFrom) and (
                node.module == "cgcr.utils.cpu_lane"
                or (node.module == "cgcr.utils" and any(alias.name == "cpu_lane" for alias in node.names))
            ):
                violations.append(f"{path}: forbidden from-import")
            elif isinstance(node, ast.Call) and "cgcr.utils.cpu_lane" in _call_name(node.func):
                violations.append(f"{path}: forbidden call")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "cgcr.utils.cpu_lane" in node.value:
                violations.append(f"{path}: forbidden dynamic reference")
    assert not violations, "\n".join(violations)


def test_only_guard_process_may_be_run_from_cgcr_scripts():
    violations = []
    for path in _files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        script_variables = {}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            value = node.value
            if value is None:
                continue
            source = ast.unparse(value)
            constants = [child.value for child in ast.walk(value) if isinstance(child, ast.Constant) and isinstance(child.value, str)]
            scripts = [value for value in constants if value.endswith(".py")]
            if "cgcr_root" not in source and "CGCR_ROOT" not in source:
                continue
            if "scripts" not in constants or not scripts:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for child in ast.walk(target):
                    if isinstance(child, ast.Name):
                        script_variables[child.id] = scripts
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node.func)
            if name.split(".")[-1] not in EXECUTORS:
                continue
            source = ast.unparse(node)
            if not any(marker in source for marker in ("cgcr_root", "CGCR_ROOT", "cgcr")):
                continue
            constants = [child.value for child in ast.walk(node) if isinstance(child, ast.Constant) and isinstance(child.value, str)]
            scripts = [value for value in constants if value.endswith(".py")]
            for child in ast.walk(node):
                if isinstance(child, ast.Name):
                    scripts.extend(script_variables.get(child.id, []))
            if scripts and (set(scripts) != {"guard_process.py"} or "--log" not in constants or "project_work" not in source):
                violations.append(f"{path}: disallowed CGCR script execution: {scripts}")
    assert not violations, "\n".join(violations)


def test_configured_cache_results_and_log_destinations_are_project_local():
    paths = load_paths()
    cgcr_root = paths["cgcr_root"].resolve()
    output_terms = ("cache", "result", "log", "run", "work")
    for key, path in paths.items():
        # cgcr_* entries name read-only inputs; only project_* entries can be writer destinations.
        if key.startswith("project_") and any(term in key.lower() for term in output_terms):
            resolved = path.resolve()
            assert resolved.is_relative_to(paths["project_root"])
            assert not resolved.is_relative_to(cgcr_root), f"{key} resolves under CGCR_ROOT: {resolved}"
