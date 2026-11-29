from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


_SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "cgcr_snapshot.py"
_SPEC = spec_from_file_location("cgcr_snapshot", _SNAPSHOT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
render_snapshot = _MODULE.render_snapshot


def test_snapshot_renderer_includes_rule19_fields() -> None:
    rendered = render_snapshot("abc", " M file", 17, 12, 1)
    assert "HEAD: abc" in rendered
    assert "STATUS_PORCELAIN:\n M file" in rendered
    assert "NEWER_THAN_README_FILE_COUNT: 17" in rendered
    assert "NEWER_THAN_README_REGULAR_FILE_COUNT: 12" in rendered
    assert "UNREADABLE_DIRECTORY_COUNT: 1" in rendered
