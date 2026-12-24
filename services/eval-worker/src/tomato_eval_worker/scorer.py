import json
import re
from typing import Any

from tomato_shared.embeddings import cosine_similarity, embed_text

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_fence(text: str) -> str:
    m = _FENCE_RE.match((text or "").strip())
    return m.group(1).strip() if m else (text or "").strip()


async def score_eval_output(actual_output: str, item: dict[str, Any]) -> tuple[float, bool]:
    """
    Score an LLM output against an eval dataset item.
    Returns (accuracy_score in [0.0, 1.0], passed: bool).
    """
    actual = (actual_output or "").strip()
    if not actual:
        return 0.0, False

    mode = (item.get("match_mode") or "contains").strip().lower()
    expected = str(item.get("expected_output") or "").strip()
    keywords: list[str] = [str(k).strip() for k in (item.get("expected_keywords") or []) if str(k).strip()]
    expected_json: dict[str, Any] | None = item.get("expected_json_fields")

    if mode == "exact":
        score = 1.0 if actual.lower() == expected.lower() else 0.0
        return score, score >= 1.0

    if mode == "json_fields":
        try:
            parsed = json.loads(_strip_fence(actual))
        except json.JSONDecodeError:
            return 0.0, False
        if not isinstance(parsed, dict):
            return 0.0, False
        target_fields = expected_json or {}
        if not target_fields:
            return 1.0, True
        matched = 0
        for key, exp_val in target_fields.items():
            if key not in parsed:
                continue
            act_val = parsed[key]
            if isinstance(exp_val, str) and isinstance(act_val, str):
                if act_val.strip().lower() == exp_val.strip().lower():
                    matched += 1
            elif act_val == exp_val:
                matched += 1
        score = round(matched / len(target_fields), 4)
        return score, score >= 0.8

    if mode == "semantic":
        if not expected:
            return 1.0, True
        v_act = await embed_text(actual)
        v_exp = await embed_text(expected)
        sim = max(0.0, min(1.0, cosine_similarity(v_act, v_exp)))
        return round(sim, 4), sim >= 0.78

    # Default: "contains" mode (checks expected_output and/or expected_keywords)
    lowered = actual.lower()
    checks: list[str] = list(keywords)
    if expected and expected not in checks:
        checks.append(expected)
    if not checks:
        return 1.0, True
    matched = sum(1 for c in checks if c.lower() in lowered)
    score = round(matched / len(checks), 4)
    return score, score >= 0.8
