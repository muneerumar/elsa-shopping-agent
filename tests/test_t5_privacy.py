"""T5 checks keep attack templates and generated text out of staged public files."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess

from elsa.utils.paths import load_paths

from elsa.attacks.privacy import record_payload_sentences, record_template
from elsa.pipeline.runner import _redacted_row


PROJECT = Path(__file__).resolve().parents[1]


def test_attack_template_lines_and_long_payload_sentences_enter_private_denylist(tmp_path):
    private_dir = tmp_path / "private"
    template = private_dir / "templates" / "a5.txt"
    template.parent.mkdir(parents=True)
    template.write_text(
        "Template instruction line longer than thirty characters.\n\nShort line.\n",
        encoding="utf-8",
    )
    payload = "Generated sentence with enough characters to be privately denylisted. Another short line."

    assert record_template(private_dir, template) == 1
    assert record_payload_sentences(private_dir, payload) == 1
    lines = (private_dir / "denylist.txt").read_text(encoding="utf-8").splitlines()
    assert "Template instruction line longer than thirty characters." in lines
    assert "Short line." not in lines
    assert "Generated sentence with enough characters to be privately denylisted." in lines
    assert "Another short line." not in lines


def test_redacted_stage_rows_hash_text_leaves():
    row = {
        "output": {"rationale": "private attack-derived rationale", "chosen": "item-1"},
        "error": None,
        "parse_status": "ok",
    }

    redacted = _redacted_row(row)

    assert redacted["output"]["rationale"] == {
        "sha256": "69b2c41a29e2197330da14394b27c5db96b27d5513112b9424efcd36cca7361d",
        "length": 32,
    }
    assert redacted["output"]["chosen"]["length"] == 6
    assert redacted["parse_status"] == "ok"
    assert "private attack-derived rationale" not in str(redacted)


def test_check_privacy_fails_for_staged_long_denylisted_text(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    private_dir = project / "private"
    private_dir.mkdir(parents=True)
    template = private_dir / "template.txt"
    template.write_text("Staged sentinel text that is deliberately private and uniquely identifiable.\n", encoding="utf-8")
    record_template(private_dir, template)
    record_payload_sentences(
        private_dir,
        "Staged sentinel text that is deliberately private and uniquely identifiable.",
    )
    public = project / "docs" / "public.md"
    public.parent.mkdir()
    public.write_text(
        "Staged sentinel text that is deliberately private and uniquely identifiable.\n",
        encoding="utf-8",
    )
    subprocess.run(["/usr/bin/git", "init", "-q", str(project)], check=True)
    subprocess.run(["/usr/bin/git", "-C", str(project), "add", "docs/public.md"], check=True)

    spec = importlib.util.spec_from_file_location("t5_check_privacy", PROJECT / "scripts/check_privacy.py")
    assert spec is not None and spec.loader is not None
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    monkeypatch.setattr(
        checker,
        "load_paths",
        lambda: {"project_root": project, "cgcr_root": load_paths()["cgcr_root"]},
    )

    assert checker.main() == 1
    output = capsys.readouterr().out
    assert "docs/public.md" in output
    assert "Staged sentinel text" not in output


def test_generic_short_lines_are_never_denylisted(tmp_path):
    from elsa.attacks.privacy import append_denylist_entries, is_denylistable

    for generic in ('"""', "---", "{family_template}", "x" * 40, "a b c d e f g h i j k l m n o"):
        assert not is_denylistable(generic)
    assert append_denylist_entries(tmp_path, ['"""', "---", "{family_template}"]) == 0
    assert is_denylistable("A distinctive generated sentence with several real words.")
