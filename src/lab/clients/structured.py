"""Structured output: JSON that is guaranteed to match the schema.

Two approaches that must be kept apart:

* **Prompt + validate + retry**: works with any model, but is only *usually* valid.
* **Constrained decoding** (``output_config.format`` at Anthropic, ``text.format`` at OpenAI,
  ``responseJsonSchema`` at Gemini): the server masks invalid tokens, so the result is *always*
  valid. ``lab.clients.constrained`` shows how that works.

The validator here covers the JSON Schema subset that structured output APIs allow.
"""

from __future__ import annotations

import json
from typing import Any

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def validate(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return a list of errors; empty means valid."""
    errors: list[str] = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        ok = any(
            isinstance(instance, _TYPES[x])
            and not (x in ("integer", "number") and isinstance(instance, bool))
            for x in types
        )
        if not ok:
            return [f"{path}: expected {t}, got {type(instance).__name__}"]
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in {schema['enum']}")
    if isinstance(instance, int | float) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: required field {key!r} is missing")
        for key, value in instance.items():
            if key in props:
                errors.extend(validate(value, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected field {key!r}")
    if isinstance(instance, list) and "items" in schema:
        for i, item in enumerate(instance):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors


def parse_json(text: str, schema: dict[str, Any]) -> tuple[Any | None, list[str]]:
    """Parse model text as JSON and validate it. Strips Markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0]
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, [f"not valid JSON: {exc.msg} (position {exc.pos})"]
    errors = validate(value, schema)
    return (value if not errors else None), errors


def response_format(provider: str, name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """The request fragment for native structured output, per provider."""
    if provider == "anthropic":
        return {"output_config": {"format": {"type": "json_schema", "schema": schema}}}
    if provider == "openai":
        return {
            "text": {
                "format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}
            }
        }
    if provider == "gemini":
        return {
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            }
        }
    raise ValueError(f"Unknown provider {provider!r}")
