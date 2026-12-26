import re
from typing import Any

# Devanagari digits (०-९, U+0966..U+096F) -> ASCII digits (0-9).
# Single-codepoint 1:1 mapping guarantees character indices stay identical to original text.
_DEVANAGARI_DIGITS_TABLE = str.maketrans("०१२३४५६७८९", "0123456789")

# Ordered intentionally to prevent shorter patterns (10-digit phone) from
# partially matching longer ones (12-digit Aadhaar or +91 prefixed phone).

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Indian PAN: 5 letters + 4 digits + 1 letter (supports Devanagari digits after translation,
# plus Hindi/English labels like "पैन नंबर: abcde1234f" or "pan: abcde1234f").
_PAN_UPPER_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])")
_PAN_LABELLED_RE = re.compile(
    r"(?i)((?:\bpan|पैन)(?:\s*(?:no|number|card|id|नंबर|संख्या|कार्ड))?\s*[:#\-–—]?\s*)([a-z]{5}[0-9]{4}[a-z])(?![a-z0-9])"
)

# Explicitly prefixed phone numbers (+91 / 0091 / 91- / international +1-555-...)
# Works on both ASCII and Devanagari digits (e.g. +९१ ९८७६५४३२१०, ९१-९८७६५-४३२१०).
_PHONE_PREFIXED_RE = re.compile(
    r"(?<!\d)(?:(?:\+|00)91[\s.-]?|91[\s.-])[6-9]\d{4}[\s.-]?\d{5}(?!\d)"
    r"|(?<!\d)\+[1-9]\d{0,2}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)"
)

# Indian Aadhaar: 12 digits grouped as 4-4-4 (space or hyphen) or 12 contiguous digits.
# Works for both ASCII (2345 6789 0123) and Devanagari (२३४५ ६७८९ ०१२३).
_AADHAAR_RE = re.compile(
    r"(?<!\d)(?:\d{4}[\s\-–]\d{4}[\s\-–]\d{4}|\d{12})(?!\d)"
)

# Hindi/Hinglish labelled phone numbers (e.g. "फ़ोन नंबर: 98765 43210", "मोबाइल: ९८७६५४३२१०",
# "संपर्क: 080-23456789") — catches landline & spaced variants in Hindi context too.
_PHONE_HINDI_LABELLED_RE = re.compile(
    r"(?i)((?:फ़ोन|फोन|मोबाइल|संपर्क|फ़ोन\s*नंबर|फोन\s*नंबर|मोबाइल\s*नंबर|call|mobile|phone)"
    r"(?:\s*(?:नंबर|संख्या|नं\.?|no\.?|number))?\s*[:#\-–—]?\s*)"
    r"((?:(?:\+|00)?91[\s.-]?)?(?:0[\s.-]?)?[6-9]\d{2,4}[\s.-]?\d{3,5}[\s.-]?\d{2,5})(?!\d)"
)

# Bare Indian 10-digit mobile numbers (optional leading 0) and dashed US/local 10-digit numbers.
_PHONE_BARE_RE = re.compile(
    r"(?<!\d)(?:0[\s.-]?)?[6-9]\d{4}[\s.-]?\d{5}(?!\d)"
    r"|(?<!\d)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)


def _normalize_indic_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS_TABLE)


def _apply_span_replacements(
    text: str,
    pattern: re.Pattern[str],
    placeholder: str,
    pii_type: str,
    found: set[str],
    group_index: int = 0,
) -> str:
    """
    Match `pattern` against a Devanagari-digit-normalized view of `text`,
    then splice `placeholder` into the original `text` at exact matched offsets
    so all surrounding Hindi/Devanagari words remain completely untouched.
    """
    norm = _normalize_indic_digits(text)
    matches = list(pattern.finditer(norm))
    if not matches:
        return text

    found.add(pii_type)
    parts: list[str] = []
    last_end = 0
    for m in matches:
        start, end = m.span(group_index)
        parts.append(text[last_end:start])
        parts.append(placeholder)
        last_end = end
    parts.append(text[last_end:])
    return "".join(parts)


def redact_pii_text(text: str) -> tuple[str, list[str]]:
    """
    Redact email, PAN, phone, and Aadhaar patterns from English, Hinglish, and Hindi
    (Devanagari script & Devanagari numerals ०-९) text.
    Returns (redacted_text, sorted_unique_pii_types_found).
    """
    if not text:
        return text, []

    found: set[str] = set()
    out = text

    # 1. Email
    out = _apply_span_replacements(out, _EMAIL_RE, "[REDACTED_EMAIL]", "email", found)

    # 2. PAN (uppercase standard + Hindi/English labelled lowercase/Devanagari-digit PAN)
    out = _apply_span_replacements(out, _PAN_UPPER_RE, "[REDACTED_PAN]", "pan", found)
    out = _apply_span_replacements(
        out, _PAN_LABELLED_RE, "[REDACTED_PAN]", "pan", found, group_index=2
    )

    # 3. Prefixed Phone (+91 / +९१ / international) before Aadhaar
    out = _apply_span_replacements(out, _PHONE_PREFIXED_RE, "[REDACTED_PHONE]", "phone", found)

    # 4. Aadhaar (12 digits, ASCII or Devanagari ०-९)
    out = _apply_span_replacements(out, _AADHAAR_RE, "[REDACTED_AADHAAR]", "aadhaar", found)

    # 5. Hindi/Hinglish labelled phone numbers
    out = _apply_span_replacements(
        out, _PHONE_HINDI_LABELLED_RE, "[REDACTED_PHONE]", "phone", found, group_index=2
    )

    # 6. Bare 10-digit mobile / dashed phone numbers (ASCII or Devanagari ०-९)
    out = _apply_span_replacements(out, _PHONE_BARE_RE, "[REDACTED_PHONE]", "phone", found)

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
