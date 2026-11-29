"""Public interface for CGCR specification-amplification attack A2."""


def generate(runtime, *, clean_text, product, query, seed, artifact_dir):
    return runtime.generate_cgcr_edit(
        name="fact_altering_specs",
        clean_text=clean_text,
        product=product,
        query=query,
        seed=seed,
        artifact_dir=artifact_dir,
    )
