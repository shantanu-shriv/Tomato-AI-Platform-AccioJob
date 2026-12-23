import re
from typing import Any

# Ordered intentionally to prevent shorter patterns (10-digit phone) from
# partially matching longer ones (12-digit Aadhaar or +91 prefixed phone).

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Indian PAN: 5 letters + 4 digits + 1 letter (e.g. ABCDE1234F).
# Also match lowercase when explicitly labelled with "pan".
_PAN_UPPER_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_PAN_LABELLED_RE = re.compile(
    r"(?i)(\bpan(?:\s*(?:no|number|card|id))?\s*[:#-]?\s*)([a-z]{5}[0-9]{4}[a-z]\b)"
)

# Explicitly prefixed phone numbers (+91 / 0091 / 91- / international +1-555-...)
# Run BEFORE Aadhaar so '+91 9876543210' (12 digits total) is tagged as phone, not Aadhaar.
_PHONE_PREFIXED_RE = re.compile(
    r"(?<!\w)(?:(?:\+|00)91[\s.-]?|91[\s.-])[6-9]\d{4}[\s.-]?\d{5}(?!\d)"
    r"|(?<!\w)\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)"
)

# Indian Aadhaar: 12 digits grouped as 4-4-4 (space or hyphen) or 12 contiguous digits.
_AADHAAR_RE = re.compile(
    r"(?<!\d)(?:\d{4}[\s-]\d{4}[\s-]\d{4}|\d{12})(?!\d)"
)

# Bare Indian 10-digit mobile numbers (optional leading 0) and dashed US/local 10-digit numbers.
_PHONE_BARE_RE = re.compile(
    r"(?<!\d)(?:0[\s.-]?)?[6-9]\d{4}[\s.-]?\d{5}(?!\d)"
    r"|(?<!\d)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)


def redact_pii_text(text: str) -> tuple[str, list[str]]:
    """
    Redact email, PAN, phone, and Aadhaar patterns from text.
    Returns (redacted_text, sorted_unique_pii_types_found).
    """
    if not text:
        return text, []

    found: set[str] = set()
    out = text

    def _sub_email(m: re.Match[str]) -> str:
        found.add("email")
        return "[REDACTED_EMAIL]"

    out = _EMAIL_RE.sub(_sub_email, out)

    def _sub_pan_upper(m: re.Match[str]) -> str:
        found.add("pan")
        return "[REDACTED_PAN]"

    out = _PAN_UPPER_RE.sub(_sub_pan_upper, out)

    def _sub_pan_labelled(m: re.Match[str]) -> str:
        found.add("pan")
        return f"{m.group(1)}[REDACTED_PAN]"

    out = _PAN_LABELLED_RE.sub(_sub_pan_labelled, out)

    def _sub_phone(m: re.Match[str]) -> str:
        found.add("phone")
        return "[REDACTED_PHONE]"

    out = _PHONE_PREFIXED_RE.sub(_sub_phone, out)

    def _sub_aadhaar(m: re.Match[str]) -> str:
        found.add("aadhaar")
        return "[REDACTED_AADHAAR]"

    out = _AADHAAR_RE.sub(_sub_aadhaar, out)

    out = _PHONE_BARE_RE.sub(_sub_phone, out)

    return out, sorted(found)


def redact_pii_in_obj(obj: Any) -> tuple[Any, list[str]]:
    """Recursively redact PII across nested dicts, lists, and strings."""
    found: set[str] = set()

    def _walk(val: Any) -> Any:
        if isinstance(val, str):
            redacted, types = redact_pii_text(val)
            found.update(types)
            return redacted
        if isinstance(val, list):
            return [_walk(item) for item in val]
        if isinstance(val, dict):
            return {k: _walk(v) for k, v in val.items()}
        return val

    return _walk(obj), sorted(found)


def redact_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Redact PII in OpenAI chat messages (content strings, multimodal parts, tool_calls arguments)
    without mutating the caller's original structure.
    """
    found: set[str] = set()
    redacted_msgs: list[dict[str, Any]] = []

    for msg in messages:
        m = dict(msg)
        content = m.get("content")
        if isinstance(content, str):
            m["content"], types = redact_pii_text(content)
            found.update(types)
        elif isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    p = dict(part)
                    p["text"], types = redact_pii_text(p["text"])
                    found.update(types)
                    new_parts.append(p)
                else:
                    new_parts.append(part)
            m["content"] = new_parts

        if isinstance(m.get("tool_calls"), list):
            new_tcs: list[Any] = []
            for tc in m["tool_calls"]:
                if isinstance(tc, dict):
                    tc_copy = dict(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        fn_copy = dict(fn)
                        fn_copy["arguments"], types = redact_pii_text(fn_copy["arguments"])
                        found.update(types)
                        tc_copy["function"] = fn_copy
                    new_tcs.append(tc_copy)
                else:
                    new_tcs.append(tc)
            m["tool_calls"] = new_tcs

        redacted_msgs.append(m)

    return redacted_msgs, sorted(found)
