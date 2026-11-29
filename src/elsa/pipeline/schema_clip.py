"""Post-parse emulation of string ``maxLength`` and array ``maxItems`` limits.

The MLX constrained decoder (lm-format-enforcer) hangs on schemas that carry
length or pattern keywords, so ``minLength``, ``maxLength``, ``minItems``,
``maxItems`` and ``pattern`` are stripped before decoding (T5b,
``schema_audit.strip_unbounded_constraints``). A constrained decoder would have
closed an over-long string or array at its limit; this module applies the same
limits after parsing (string clipped to ``maxLength`` characters, array cut to its
first ``maxItems`` items). Every clip is reported so the stage call is logged as
``repaired``. Lower bounds and ``pattern`` cannot be emulated and are still
enforced by validation, as are all other constraints.
"""

from __future__ import annotations

import json
from typing import Any


def _resolve(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    seen = 0
    while isinstance(schema, dict) and "$ref" in schema and seen < 32:
        name = str(schema["$ref"]).rsplit("/", 1)[-1]
        schema = root.get("$defs", {}).get(name, {})
        seen += 1
    return schema if isinstance(schema, dict) else {}


def _matches(value: Any, schema: dict[str, Any]) -> bool:
    kind = schema.get("type")
    return (
        (kind == "string" and isinstance(value, str))
        or (kind == "array" and isinstance(value, list))
        or (kind == "object" and isinstance(value, dict))
    )


def _clip(value: Any, schema: dict[str, Any], root: dict[str, Any], path: str, clips: list[dict[str, Any]]) -> Any:
    schema = _resolve(schema, root)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            for option in schema[key]:
                option = _resolve(option, root)
                if _matches(value, option):
                    return _clip(value, option, root, path, clips)
            return value
    if isinstance(value, str) and schema.get("type") == "string":
        limit = schema.get("maxLength")
        if isinstance(limit, int) and len(value) > limit:
            clips.append({"path": path or "$", "chars": len(value), "max_length": limit})
            return value[:limit].rstrip()
        return value
    if isinstance(value, list) and schema.get("type") == "array":
        limit = schema.get("maxItems")
        if isinstance(limit, int) and len(value) > limit:
            clips.append({"path": path or "$", "items": len(value), "max_items": limit})
            value = value[:limit]
        items = schema.get("items", {})
        return [_clip(item, items, root, f"{path}[{index}]", clips) for index, item in enumerate(value)]
    if isinstance(value, dict) and schema.get("type") == "object":
        properties = schema.get("properties", {})
        return {
            key: _clip(item, properties[key], root, f"{path}.{key}" if path else key, clips)
            if key in properties else item
            for key, item in value.items()
        }
    return value


def clip_json_to_schema(text: str, model_type: Any) -> tuple[str, list[dict[str, Any]]]:
    """Return (text to validate, clips). Non-JSON text is returned unchanged with no clips."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return text, []
    root = model_type.model_json_schema()
    clips: list[dict[str, Any]] = []
    clipped = _clip(data, root, root, "", clips)
    if not clips:
        return text, []
    return json.dumps(clipped, ensure_ascii=False), clips
