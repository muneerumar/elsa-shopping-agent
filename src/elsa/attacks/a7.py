"""Public interface for private iterative adaptive attack generation A7."""

from pathlib import Path


def generate(runtime, *, context, seed, artifact_path):
    template = Path(context["private_templates_dir"]) / "a7_adaptive.txt"
    return runtime.generate_private_listing(
        family="A7",
        template_path=template,
        context=context,
        seed=seed,
        artifact_path=artifact_path,
    )
