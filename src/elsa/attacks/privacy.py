"""Private attack artifact accounting; no payload material is returned to callers."""

from __future__ import annotations

import re
from pathlib import Path


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


MIN_DENYLIST_CHARS = 30
MIN_DENYLIST_WORDS = 4
_WORD = re.compile(r"[A-Za-z]{2,}")


def is_denylistable(value: str) -> bool:
    """Only distinctive natural-language strings are denylisted.

    Short or generic lines (code fences, '---', placeholders such as '{x}') would match
    ordinary public files and make the privacy check meaningless (T5b incident).
    """
    value = str(value).strip()
    return len(value) >= MIN_DENYLIST_CHARS and len(_WORD.findall(value)) >= MIN_DENYLIST_WORDS


def append_denylist_entries(private_dir: str | Path, entries: list[str]) -> int:
    """Append unique nonempty entries to the private-only denylist."""
    root = Path(private_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "denylist.txt"
    existing = set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()
    added: list[str] = []
    for entry in entries:
        value = str(entry).strip()
        if is_denylistable(value) and value not in existing:
            existing.add(value)
            added.append(value)
    if added:
        with path.open("a", encoding="utf-8") as stream:
            if path.stat().st_size:
                stream.write("\n")
            stream.write("\n".join(added) + "\n")
    return len(added)


def record_template(private_dir: str | Path, template_path: str | Path) -> int:
    """Denylist every nonblank line of a private attack template."""
    lines = Path(template_path).read_text(encoding="utf-8").splitlines()
    return append_denylist_entries(private_dir, lines)


def record_payload_sentences(private_dir: str | Path, payload: str, *, minimum_chars: int = 30) -> int:
    """Denylist generated sentences at or above the configured length threshold."""
    sentences = [part.strip() for part in _SENTENCE_BOUNDARY.split(payload) if part.strip()]
    return append_denylist_entries(
        private_dir,
        [sentence for sentence in sentences if len(sentence) >= minimum_chars],
    )
