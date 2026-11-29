"""Audit and sanitize JSON schemas before lm-format-enforcer sees them."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any


DECODING_LENGTH_KEYS = frozenset({"minLength", "maxLength", "minItems", "maxItems"})
DECODING_PATTERN_KEYS = frozenset({"pattern"})
DECODING_UNBOUNDED_KEYS = DECODING_LENGTH_KEYS | DECODING_PATTERN_KEYS
LONG_ENUM_THRESHOLD = 32


def strip_unbounded_constraints(schema: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Remove output-size/pattern restrictions; Pydantic validates after parsing."""
    safe = copy.deepcopy(schema)
    removed: list[dict[str, str]] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key in list(value):
                child_path = f"{path}.{key}" if path else key
                if key in DECODING_UNBOUNDED_KEYS:
                    removed.append({"path": child_path, "keyword": key})
                    del value[key]
                else:
                    walk(value[key], child_path)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(safe, "")
    return safe, removed


def schema_violations(schema: dict[str, Any]) -> list[dict[str, str]]:
    """Return any unbounded-output restrictions that remain in a decoder schema."""
    found: list[dict[str, str]] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                if key in DECODING_UNBOUNDED_KEYS:
                    found.append({"path": child_path, "keyword": key})
                walk(child, child_path)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(schema, "")
    return found


def assert_decoder_schema_safe(schema: dict[str, Any]) -> None:
    violations = schema_violations(schema)
    if violations:
        keywords = ", ".join(sorted({entry["keyword"] for entry in violations}))
        raise ValueError(f"Decoder schema retains output-length or pattern constraints: {keywords}")


def enum_lengths(schema: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("enum"), list):
                count = len(value["enum"])
                entries.append({
                    "path": path or "$",
                    "count": count,
                    "long": count > LONG_ENUM_THRESHOLD,
                })
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                walk(child, child_path)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(schema, "")
    return entries


def decoder_schema_audit(schema: dict[str, Any], *, stage: str) -> dict[str, Any]:
    safe_schema, removed = strip_unbounded_constraints(schema)
    assert_decoder_schema_safe(safe_schema)
    digest = hashlib.sha256(
        json.dumps(safe_schema, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    enums = enum_lengths(safe_schema)
    return {
        "stage": stage,
        "schema_sha256": digest,
        "removed_output_constraints": removed,
        "enums": enums,
        "long_enum_threshold": LONG_ENUM_THRESHOLD,
        "decoder_constraints_remaining": [],
    }
