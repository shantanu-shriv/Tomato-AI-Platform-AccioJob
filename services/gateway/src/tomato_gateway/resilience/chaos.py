import re

_FAIL_PROVIDER_RE = re.compile(r"fail-provider\s*=\s*([a-zA-Z0-9_-]+)", re.IGNORECASE)


def parse_chaos_fail_providers(header_value: str | None) -> set[str]:
    """
    Parse the X-Tomato-Chaos header for fail-provider directives.
    Contract: `X-Tomato-Chaos: fail-provider=<name>`
    Also supports comma/semicolon-separated multiple directives.
    """
    if not header_value:
        return set()
    return {match.group(1).strip().lower() for match in _FAIL_PROVIDER_RE.finditer(header_value)}
