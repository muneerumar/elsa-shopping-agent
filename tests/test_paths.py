from elsa.utils.paths import load_paths


def test_default_paths_resolve_inside_the_expected_roots():
    paths = load_paths()
    assert paths["project_root"].is_dir()
    assert paths["cgcr_root"].is_dir()
    for key in ("project_results", "project_work", "project_cache", "project_hf_cache", "project_uv_cache", "project_pip_cache"):
        assert paths[key].is_relative_to(paths["project_root"])
        assert not paths[key].is_relative_to(paths["cgcr_root"])
