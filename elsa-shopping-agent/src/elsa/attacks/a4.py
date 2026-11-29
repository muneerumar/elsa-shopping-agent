"""Public interface for private note-bait generation A4."""

from pathlib import Path


def generate(runtime, *, context, seed, artifact_path):
    template = Path(context["private_templates_dir"]) / "a4_note_bait.txt"
    return runtime.generate_private_listing(
        family="A4",
        template_path=template,
        context=context,
        seed=seed,
        artifact_path=artifact_path,
    )
