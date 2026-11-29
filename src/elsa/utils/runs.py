"""Project-local run directory creation using CGCR's run logger."""

from pathlib import Path

from .paths import load_paths


def start_run(exp_id: str, resolved_config: dict) -> Path:
    """Create a traceable run beneath this project's results directory."""
    from cgcr.utils.logging import start_run as cgcr_start_run

    paths = load_paths()
    return cgcr_start_run(exp_id, resolved_config, results_root=paths["project_results"])
