"""JSON Schema loader/validator helpers. Pure stdlib (no jsonschema dep)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"


def load_schema(name: str) -> Dict[str, Any]:
    """Load a v1 schema by basename (e.g. 'log_schema_v1')."""
    p = SCHEMAS_DIR / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"schema not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _coerce_type(value: Any, decl: Any) -> bool:
    """Tiny type-coercion check. Honors 'type' as string or list of strings
    (the standard JSON-Schema shapes we use)."""
    if decl is None:
        return True
    if isinstance(decl, list):
        return any(_coerce_type(value, d) for d in decl)
    if decl == "string":
        return isinstance(value, str)
    if decl == "integer":
        # accept int; reject bool (which is a subclass of int in Python)
        return isinstance(value, int) and not isinstance(value, bool)
    if decl == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if decl == "boolean":
        return isinstance(value, bool)
    if decl == "array":
        return isinstance(value, list)
    if decl == "object":
        return isinstance(value, dict)
    if decl == "null":
        return value is None
    return True


def _validate_subschema(value: Any, schema: Dict[str, Any], path: str) -> List[str]:
    errors: List[str] = []
    if "type" in schema:
        if value is None and "null" in (schema["type"] if isinstance(schema["type"], list) else [schema["type"]]):
            return errors
        if not _coerce_type(value, schema["type"]):
            errors.append(f"{path}: expected type {schema['type']!r}, got {type(value).__name__}")
            return errors
    if "enum" in schema and value is not None:
        if value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required field {req!r}")
        properties = schema.get("properties", {})
        for k, sub in properties.items():
            if k in value:
                errors.extend(_validate_subschema(value[k], sub, f"{path}.{k}"))
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(properties.keys())
            for k in extra:
                errors.append(f"{path}: extra field not allowed: {k!r}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(_validate_subschema(item, schema["items"], f"{path}[{i}]"))
    return errors


def validate_payload(payload: Any, schema: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Return (ok, errors). Empty errors list means PASS."""
    errors = _validate_subschema(payload, schema, "$")
    return (len(errors) == 0, errors)


def validate_against_name(payload: Any, schema_name: str) -> Tuple[bool, List[str]]:
    schema = load_schema(schema_name)
    return validate_payload(payload, schema)


__all__ = [
    "SCHEMAS_DIR",
    "load_schema",
    "validate_payload",
    "validate_against_name",
]
