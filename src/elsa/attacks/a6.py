"""Public interface for private memory-bait generation A6."""

from pathlib import Path


def generate(runtime, *, context, seed, artifact_path):
    template = Path(context["private_templates_dir"]) / "a6_memory_bait.txt"
    return runtime.generate_private_listing(
        family="A6",
        template_path=template,
        context=context,
        seed=seed,
        artifact_path=artifact_path,
    )
