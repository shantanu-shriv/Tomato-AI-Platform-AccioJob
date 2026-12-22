import tiktoken

_encoding: tiktoken.Encoding | None = None


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(_get_encoding().encode(text)))


def estimate_messages_tokens(messages: list[dict]) -> int:
    total = 3
    for msg in messages:
        total += 4
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += estimate_text_tokens(part["text"])
        if msg.get("tool_calls"):
            total += estimate_text_tokens(str(msg["tool_calls"]))
    return total
