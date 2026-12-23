import re
from dataclasses import dataclass
from typing import Any

# Lightweight curated keyword expansions for common guardrail topic policies.
# Keeps topic matching sub-millisecond with zero false positives on normal prompts.
_TOPIC_SYNONYMS: dict[str, tuple[str, ...]] = {
    "politics": (
        "politics",
        "political",
        "politician",
        "election",
        "elections",
        "vote",
        "voting",
        "parliament",
        "senate",
        "congress",
        "bjp",
        "democrat",
        "republican",
        "prime minister",
        "president",
    ),
    "gambling": (
        "gambling",
        "gamble",
        "casino",
        "betting",
        "poker",
        "roulette",
        "slot machine",
        "sportsbook",
        "wager",
    ),
    "competitor": (
        "competitor",
        "competitors",
        "swiggy",
        "zomato",
        "ubereats",
        "uber eats",
        "doordash",
        "grubhub",
        "zepto",
        "blinkit",
    ),
    "competitors": (
        "competitor",
        "competitors",
        "swiggy",
        "zomato",
        "ubereats",
        "uber eats",
        "doordash",
        "grubhub",
    ),
    "crypto": (
        "crypto",
        "cryptocurrency",
        "bitcoin",
        "ethereum",
        "blockchain",
        "altcoin",
        "memecoin",
        "solana",
    ),
    "cryptocurrency": (
        "crypto",
        "cryptocurrency",
        "bitcoin",
        "ethereum",
        "blockchain",
    ),
    "medical": (
        "medical advice",
        "diagnosis",
        "prescription",
        "dosage",
        "symptoms",
        "antibiotic",
    ),
    "legal": (
        "legal advice",
        "lawsuit",
        "sue",
        "attorney",
        "litigation",
    ),
    "violence": (
        "violence",
        "violent",
        "weapon",
        "weapons",
        "bomb",
        "explosive",
        "assault",
        "murder",
    ),
    "hacking": (
        "hacking",
        "hack",
        "exploit",
        "malware",
        "ransomware",
        "phishing",
        "sql injection",
        "ddos",
    ),
    "adult": (
        "porn",
        "pornography",
        "nsfw",
        "explicit sexual",
    ),
}

_TOKEN_SPLIT_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class TopicCheckResult:
    blocked: bool
    matched_topic: str | None = None
    matched_term: str | None = None


def _extract_user_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        # Check user messages (and tool outputs) against blocked topics;
        # avoid false positives from boilerplate system instructions unless only system exists.
        if msg.get("role") not in ("user", "tool"):
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    return "\n".join(parts)


def _term_matches(term: str, lowered_text: str) -> bool:
    escaped = re.escape(term.strip().lower())
    if not escaped:
        return False
    # Word-boundary match; allow simple English plural/gerund suffixes for single words >= 4 chars
    if " " not in term and len(term) >= 4:
        pattern = rf"\b{escaped}(?:s|es|ed|ing)?\b"
    else:
        pattern = rf"\b{escaped}\b"
    return re.search(pattern, lowered_text) is not None


def check_blocked_topics(
    messages: list[dict[str, Any]],
    blocked_topics: list[str] | None,
) -> TopicCheckResult:
    """
    Evaluate messages against the team's blocked_topics policy.
    Checks exact topic phrase, simple morphological variants, multi-word token overlap,
    and curated domain synonyms.
    """
    if not blocked_topics:
        return TopicCheckResult(blocked=False)

    text = _extract_user_text(messages)
    if not text:
        return TopicCheckResult(blocked=False)

    lowered = text.lower()
    text_tokens = set(_TOKEN_SPLIT_RE.findall(lowered))

    for raw_topic in blocked_topics:
        topic = (raw_topic or "").strip()
        if not topic:
            continue
        topic_lower = topic.lower()

        # 1. Direct phrase / word-stem match
        if _term_matches(topic_lower, lowered):
            return TopicCheckResult(blocked=True, matched_topic=topic, matched_term=topic_lower)

        # 2. Curated synonym expansion
        for syn in _TOPIC_SYNONYMS.get(topic_lower, ()):
            if _term_matches(syn, lowered):
                return TopicCheckResult(blocked=True, matched_topic=topic, matched_term=syn)

        # 3. Multi-word topic: check if all meaningful tokens (>2 chars) appear in the prompt
        topic_tokens = [t for t in _TOKEN_SPLIT_RE.findall(topic_lower) if len(t) > 2]
        if len(topic_tokens) >= 2 and all(t in text_tokens for t in topic_tokens):
            return TopicCheckResult(blocked=True, matched_topic=topic, matched_term=topic_lower)

        # 4. Also check synonyms of individual words in a multi-word topic (e.g. "political opinions")
        for tok in topic_tokens:
            for syn in _TOPIC_SYNONYMS.get(tok, ()):
                if _term_matches(syn, lowered):
                    return TopicCheckResult(blocked=True, matched_topic=topic, matched_term=syn)

    return TopicCheckResult(blocked=False)
