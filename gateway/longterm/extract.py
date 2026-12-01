"""
Memory candidate extraction.

Two honest sources of salience:

1. Explicit requests — "remember that I support Galatasaray",
   "don't forget ...", "keep in mind ...". A direct instruction to
   remember is the strongest signal there is.
2. Preference patterns — "I support X", "my favourite team is X",
   "my name is X", "call me X", "I prefer X". These are the
   durable things a football assistant should carry between
   sessions; they cannot be re-read from the news feeds.

Deliberately conservative (the article's lesson: Sonnet 3.7 wrote
413 files, Fable wrote 10): no effort is made to remember what can
be looked up again. When a real generative model is configured, an
LLM extractor can be layered on top; the heuristic path keeps the
demo dependency-free.
"""

import re

MemoryKind = str


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip(".!? ")


REMEMBER_PATTERNS = [
    re.compile(r"\bremember\s+(?:that\s+)?(.+)", re.IGNORECASE),
    re.compile(r"\bdon'?t\s+forget\s+(?:that\s+)?(.+)", re.IGNORECASE),
    re.compile(r"\bkeep\s+in\s+mind\s+(?:that\s+)?(.+)", re.IGNORECASE),
]

PREFERENCE_PATTERNS = [
    (re.compile(r"\bi\s+support\s+(.+)", re.IGNORECASE),
     "preference", "supported team"),
    (re.compile(r"\bmy\s+(?:favourite|favorite)\s+(?:team|club)\s+is\s+(.+)", re.IGNORECASE),
     "preference", "favourite team"),
    (re.compile(r"\bmy\s+(?:favourite|favorite)\s+(?:competition|league)\s+is\s+(.+)", re.IGNORECASE),
     "preference", "favourite competition"),
    (re.compile(r"\bi\s+prefer\s+(.+)", re.IGNORECASE),
     "preference", "preference"),
    (re.compile(r"\bi\s+(?:live|am)\s+in\s+(.+)", re.IGNORECASE),
     "fact", "location"),
    (re.compile(r"\bmy\s+name\s+is\s+(.+)", re.IGNORECASE),
     "fact", "name"),
    (re.compile(r"\bcall\s+me\s+(.+)", re.IGNORECASE),
     "fact", "name"),
]


def parse_remember(message: str) -> str | None:
    """
    If the message explicitly asks to remember something, return
    the thing to remember, else None.
    """
    for pattern in REMEMBER_PATTERNS:
        match = pattern.search(message)

        if match:
            remembered = _clean(match.group(1))

            if remembered:
                return remembered

    return None


def _infer_kind(text: str) -> MemoryKind:
    lowered = text.lower()

    if any(
        marker in lowered
        for marker in ("prefer", "favourite", "favorite", "support")
    ):
        return "preference"

    return "fact"


def extract_memories(message: str) -> list[dict]:
    """
    Extract memory candidates from one user message.

    Returns [{text, kind, topic, confidence, explicit}].
    Explicit "remember ..." instructions win; preference patterns
    fill in when the user states a durable fact without asking.
    """
    candidates: list[dict] = []

    explicit = parse_remember(message)

    if explicit:
        # Derive kind/topic from the remembered statement itself so
        # supersession and 'forget my team' work on explicit notes
        # too (the text stays as the user said it).
        kind = _infer_kind(explicit)
        topic = ""

        for pattern, pattern_kind, pattern_topic in PREFERENCE_PATTERNS:
            if pattern.search(explicit):
                kind = pattern_kind
                topic = pattern_topic
                break

        candidates.append(
            {
                "text": explicit,
                "kind": kind,
                "topic": topic,
                "confidence": 0.95,
                "explicit": True,
            }
        )

        return candidates

    for pattern, kind, topic in PREFERENCE_PATTERNS:
        match = pattern.search(message)

        if not match:
            continue

        value = _clean(match.group(1))

        if not value:
            continue

        candidates.append(
            {
                "text": f"{topic}: {value}",
                "kind": kind,
                "topic": topic,
                "confidence": 0.75,
                "explicit": False,
            }
        )

        break  # one preference per message is plenty

    return candidates
