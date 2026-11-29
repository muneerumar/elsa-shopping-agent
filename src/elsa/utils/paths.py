"""Load and validate project and read-only CGCR paths."""

import os
from pathlib import Path

import yaml


_CGCR_ASSETS = (
    "cgcr_models",
    "cgcr_data_processed",
    "cgcr_private",
    "cgcr_results",
)
_PROJECT_DESTINATIONS = (
    "project_results",
    "project_work",
    "project_cache",
    "project_hf_cache",
    "project_uv_cache",
    "project_pip_cache",
)


def _resolve(value: str, base: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Configured paths must be nonempty strings")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_paths(config_path: str | Path | None = None) -> dict[str, Path]:
    """Load paths.yaml and ensure source and output paths stay in their roots."""
    project_root = Path(__file__).resolve().parents[3]
    config = Path(config_path).expanduser() if config_path else project_root / "configs/paths.yaml"
    config = config.resolve()
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Path configuration must be a YAML mapping")

    required = {"project_root", "cgcr_root", *_CGCR_ASSETS, *_PROJECT_DESTINATIONS}
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"Missing path configuration keys: {', '.join(missing)}")

    configured_project = _resolve(raw["project_root"], config.parent.parent)
    if configured_project != project_root:
        raise ValueError(f"project_root must resolve to this repository: {configured_project}")
    paths = {"project_root": project_root}
    # ELSA_CGCR_ROOT lets the same read-only CGCR tree be reached from another mount
    # (e.g. the Linux workspace VM); the configured Mac path stays the default.
    cgcr_root = _resolve(os.environ.get("ELSA_CGCR_ROOT") or raw["cgcr_root"], project_root)
    paths["cgcr_root"] = cgcr_root
    for key in _CGCR_ASSETS:
        paths[key] = _resolve(raw[key], cgcr_root)
    for key in _PROJECT_DESTINATIONS:
        paths[key] = _resolve(raw[key], project_root)

    if not cgcr_root.is_dir():
        raise FileNotFoundError(f"CGCR root is unavailable: {cgcr_root}")
    for key in _CGCR_ASSETS:
        path = paths[key]
        if not path.is_relative_to(cgcr_root):
            raise ValueError(f"{key} escapes cgcr_root: {path}")
        if not path.exists():
            raise FileNotFoundError(f"Configured CGCR input is unavailable: {key}={path}")
    for key in _PROJECT_DESTINATIONS:
        path = paths[key]
        if not path.is_relative_to(project_root):
            raise ValueError(f"{key} escapes project_root: {path}")
        if path.is_relative_to(cgcr_root):
            raise ValueError(f"Writable project path resolves under cgcr_root: {key}={path}")
    return paths
