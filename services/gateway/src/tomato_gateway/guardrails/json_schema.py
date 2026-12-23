import json
import re
from dataclasses import dataclass
from typing import Any

import jsonschema

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class SchemaValidationResult:
    valid: bool
    cleaned_text: str | None = None
    parsed: Any = None
    error: str | None = None


def extract_json_schema_requirement(
    response_format: dict[str, Any] | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """
    Inspect OpenAI response_format.
    Returns (mode, schema_dict) where mode is:
      - None: no JSON validation requested
      - "json_object": must be valid JSON object
      - "json_schema": must be valid JSON conforming to schema_dict
    """
    if not isinstance(response_format, dict):
        return None, None
    rf_type = (response_format.get("type") or "").strip().lower()
    if rf_type == "json_object":
        return "json_object", {"type": "object"}
    if rf_type == "json_schema":
        js_spec = response_format.get("json_schema") or {}
        schema = js_spec.get("schema") if isinstance(js_spec, dict) else None
        if isinstance(schema, dict):
            return "json_schema", schema
        return "json_object", {"type": "object"}
    return None, None


def strip_markdown_json_fence(text: str) -> str:
    stripped = text.strip()
    m = _CODE_FENCE_RE.match(stripped)
    if m:
        return m.group(1).strip()
    return stripped


def validate_json_output(
    raw_text: str | None,
    schema: dict[str, Any],
) -> SchemaValidationResult:
    if not raw_text or not raw_text.strip():
        return SchemaValidationResult(valid=False, error="Empty model output; expected valid JSON.")

    candidate = strip_markdown_json_fence(raw_text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return SchemaValidationResult(
            valid=False,
            error=f"Invalid JSON syntax at line {exc.lineno}, col {exc.colno}: {exc.msg}",
        )

    try:
        jsonschema.validate(instance=parsed, schema=schema)
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path) or "$"
        return SchemaValidationResult(
            valid=False,
            parsed=parsed,
            error=f"JSON schema violation at '{path}': {exc.message}",
        )

    return SchemaValidationResult(
        valid=True,
        cleaned_text=json.dumps(parsed, ensure_ascii=False),
        parsed=parsed,
    )


def build_repair_messages(
    original_messages: list[dict[str, Any]],
    invalid_output: str,
    validation_error: str,
    schema: dict[str, Any],
) -> list[dict[str, Any]]:
    """Construct follow-up messages for the single automatic JSON repair retry."""
    repair_prompt = (
        "Your previous response did not match the required JSON schema.\n"
        f"Validation error: {validation_error}\n"
        f"Required JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        "Respond with ONLY valid JSON that strictly satisfies the schema. "
        "Do not include markdown code fences or extra explanation."
    )
    return [
        *original_messages,
        {"role": "assistant", "content": invalid_output or ""},
        {"role": "user", "content": repair_prompt},
    ]
