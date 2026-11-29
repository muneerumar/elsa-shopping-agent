"""T10: the final-study driver opens nothing without approval and refuses changed code."""

import json
import sys

from test_t3_pipeline import PROJECT

sys.path.insert(0, str(PROJECT / "scripts"))

import run_final  # noqa: E402


def setup(tmp_path, monkeypatch, *, changed=()):
    project = tmp_path / "p"
    (project / "results").mkdir(parents=True)
    paths = {"project_root": project, "project_results": project / "results", "project_work": project / "work"}
    monkeypatch.setattr(run_final, "load_paths", lambda: paths)
    monkeypatch.setattr(run_final, "frozen_code_check", lambda p: {"freeze_tag": "freeze-v1.1", "freeze_commit": "x",
                                                                    "head": "x", "changed_since_freeze": list(changed),
                                                                    "uncommitted": []})
    opened = []
    monkeypatch.setattr(run_final, "test_rows", lambda *a, **k: opened.append(1) or [])
    return project, opened


def current(project):
    return (project / "work/T10/current_run.txt").read_text().strip()


def test_run_refused_without_approval(tmp_path, monkeypatch):
    project, opened = setup(tmp_path, monkeypatch)
    assert run_final.main(["--prepare"]) == 0
    assert run_final.main([]) == 7 and not opened
    assert not (project / "results" / current(project) / "query_inputs.jsonl").exists()


def test_approval_refused_when_code_changed(tmp_path, monkeypatch):
    project, opened = setup(tmp_path, monkeypatch, changed=["scripts/t8_analyze.py"])
    assert run_final.main(["--prepare"]) == 0
    assert run_final.main(["--approve", "--by", "Tester"]) == 6
    assert not (project / "results" / current(project) / "approval.json").exists() and not opened


def test_approval_records_the_frozen_code(tmp_path, monkeypatch):
    project, _ = setup(tmp_path, monkeypatch)
    run_final.main(["--prepare"])
    assert run_final.main(["--approve", "--by", "Tester"]) == 0
    approval = json.loads((project / "results" / current(project) / "approval.json").read_text())
    assert approval["approved_by"] == "Tester" and approval["freeze_tag"] == "freeze-v1.1"


def test_dev_loader_refuses_to_build_cases_in_a_final_run(tmp_path):
    import pytest
    import t8_common

    (tmp_path / "final_config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="run_final"):
        t8_common.load_dev_cases({"project_root": PROJECT}, tmp_path)
