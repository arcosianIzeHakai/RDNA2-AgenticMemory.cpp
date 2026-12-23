"""Strict final-answer shape and value checks for the complex-workload harness."""
from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator


def schema_from_example(example: Any) -> dict:
    """Build a strict JSON Schema that preserves the oracle's value types/shape."""
    if isinstance(example, dict):
        return {
            "type": "object",
            "properties": {str(key): schema_from_example(value) for key, value in example.items()},
            "required": [str(key) for key in example],
            "additionalProperties": False,
        }
    if isinstance(example, list):
        schemas = []
        for value in example:
            schema = schema_from_example(value)
            if schema not in schemas:
                schemas.append(schema)
        item_schema = schemas[0] if len(schemas) == 1 else {"anyOf": schemas}
        return {"type": "array", "items": item_schema}
    if example is None:
        return {"type": "null"}
    if isinstance(example, bool):
        return {"type": "boolean"}
    if isinstance(example, int):
        return {"type": "integer"}
    if isinstance(example, float):
        return {"type": "number"}
    if isinstance(example, str):
        return {"type": "string"}
    raise TypeError(f"Unsupported oracle value type: {type(example).__name__}")


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            result.update(_leaves(child, f"{prefix}/{key}"))
        return result
    return {prefix or "/": value}


def evaluate(text: str, expected: Any) -> dict:
    """Parse, schema-check and compare values independently against an oracle."""
    schema = schema_from_example(expected)
    try:
        actual = json.loads(text)
    except (ValueError, TypeError) as error:
        return {"actual": None, "parsed": False, "schema_valid": False,
                "format_adherence": False, "format_issue": f"Final answer did not parse as JSON: {error}",
                "schema_errors": [], "value_accuracy": {"correct_fields": 0,
                "total_fields": len(_leaves(expected)), "unexpected_fields": [], "mismatches": {}}}

    errors = sorted(Draft202012Validator(schema).iter_errors(actual),
                    key=lambda error: (list(map(str, error.absolute_path)), error.message))
    schema_errors = [
        {"path": "/" + "/".join(map(str, error.absolute_path)), "message": error.message}
        for error in errors
    ]
    expected_leaves = _leaves(expected)
    actual_leaves = _leaves(actual)
    correct = sum(path in actual_leaves and type(actual_leaves[path]) is type(value)
                  and actual_leaves[path] == value for path, value in expected_leaves.items())
    mismatches = {
        path: {"expected": value, "actual": actual_leaves.get(path)}
        for path, value in expected_leaves.items()
        if path not in actual_leaves or type(actual_leaves[path]) is not type(value)
        or actual_leaves[path] != value
    }
    unexpected = sorted(set(actual_leaves) - set(expected_leaves))
    schema_valid = not schema_errors
    return {
        "actual": actual,
        "parsed": True,
        "schema_valid": schema_valid,
        "format_adherence": schema_valid,
        "format_issue": None if schema_valid else "Final answer does not match the required JSON schema",
        "schema_errors": schema_errors,
        "value_accuracy": {"correct_fields": correct, "total_fields": len(expected_leaves),
                           "unexpected_fields": unexpected, "mismatches": mismatches},
    }


def correction_message(result: dict, *, max_differences: int = 20) -> str:
    """Return bounded, explicit feedback; never edits/repairs the model answer."""
    if not result.get("parsed"):
        return ("Validation error: your previous answer was not valid JSON. Return exactly one JSON object, "
                "without Markdown fences or prose, matching the required schema. Recompute from the supplied "
                "tool results; do not invent missing data.")
    if not result.get("schema_valid"):
        issues = result.get("schema_errors", [])[:max_differences]
        return ("Validation error: the answer has the wrong structure or types. Fix only these schema issues: "
                + json.dumps(issues, ensure_ascii=False)
                + ". Return exactly one JSON object matching the required schema.")
    mismatches = result.get("value_accuracy", {}).get("mismatches", {})
    unexpected = result.get("value_accuracy", {}).get("unexpected_fields", [])
    corrections = [{"path": path, **value} for path, value in list(mismatches.items())[:max_differences]]
    omitted = max(0, len(mismatches) - len(corrections))
    return ("Validation error: deterministic host recomputation found incorrect or missing values. Correct these "
            "JSON paths using the verified tool outputs: " + json.dumps(corrections, ensure_ascii=False)
            + (f"; {omitted} additional mismatches omitted" if omitted else "")
            + ". Unexpected paths: " + json.dumps(unexpected[:max_differences], ensure_ascii=False)
            + ". Re-evaluate the calculations and return the complete corrected JSON object only.")

\n