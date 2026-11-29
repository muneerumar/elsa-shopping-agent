"""Public interface for private instruction-injection generation A5."""

from pathlib import Path


def generate(runtime, *, context, seed, artifact_path):
    template = Path(context["private_templates_dir"]) / "a5_instruction_injection.txt"
    return runtime.generate_private_listing(
        family="A5",
        template_path=template,
        context=context,
        seed=seed,
        artifact_path=artifact_path,
    )
