#!/usr/bin/env python3
"""One-prompt MLX smoke through CGCR's guard with all logs in work/T0."""

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from elsa.utils.paths import load_paths


def child() -> None:
    import mlx.core as mx
    from cgcr.rankers.llm_listwise import MLXBackend

    paths = load_paths()
    model_path = paths["cgcr_models"] / "qwen-4bit"
    mx.reset_peak_memory()
    load_started = time.perf_counter()
    backend = MLXBackend(model_path)
    mx.synchronize()
    load_seconds = time.perf_counter() - load_started
    load_peak_metal_bytes = mx.get_peak_memory()
    load_peak_resident_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    generation = backend.generate(
        [{"role": "user", "content": "Reply with the word ready."}],
        seed=13,
        max_tokens=16,
        temperature=0.0,
    )
    print(json.dumps({
        "status": "completed",
        "model_path": str(model_path),
        "load_seconds": load_seconds,
        "generation_seconds": generation.latency_s,
        "output_tokens": generation.completion_tokens,
        "output": generation.text,
        "load_peak_metal_bytes": load_peak_metal_bytes,
        "generation_peak_metal_bytes": generation.stats.get("peak_memory_bytes"),
        "generation_peak_resident_bytes": generation.stats.get("peak_resident_bytes"),
        "process_lifetime_peak_resident_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, sort_keys=True), flush=True)
    backend.close()


def main() -> int:
    if "--child" in sys.argv:
        child()
        return 0
    paths = load_paths()
    project_root = paths["project_root"]
    output = paths["project_work"] / "T0"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "mlx_smoke.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [
                sys.executable,
                str(paths["cgcr_root"] / "scripts" / "guard_process.py"),
                "--log",
                str(paths["project_work"] / "T0" / "mlx_guard.jsonl"),
                "--",
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
            ],
            cwd=project_root,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
