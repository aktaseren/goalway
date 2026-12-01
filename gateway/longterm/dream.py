"""
Dreaming: offline consolidation of long-term memory.

Reads transcripts (conversations) the way the hippocampus replays
experience: extracts candidate notes, dedupes them, supersedes
contradictions, prunes to the note budget, then rebuilds the two
derived layers — the topic index and the injected digest.

The article's lessons encoded here:
- salience over volume: duplicates are merged, contradictions are
  superseded (never both versions live), the note count is capped
- every note keeps provenance, so a note can be checked against the
  transcript it came from
- the injected layer is small and budgeted; overflow stays below,
  searchable but not preloaded
"""

import logging
from datetime import datetime, timezone

from gateway.config import (
    MEMORY_DB_PATH,
    MEMORY_DIGEST_CHARS,
    MEMORY_MAX_NOTES,
)
from gateway.longterm.extract import extract_memories
from gateway.longterm.store import MemoryStore, get_memory_store

logger = logging.getLogger("goalway.longterm")

DUPLICATE_SIMILARITY = 0.7


def _tokens(text: str) -> set[str]:
    import re

    from gateway.rag.qa import _stem

    return {
        _stem(token)
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if len(token) > 2
    }


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of content tokens — deterministic and
    works with any embedding provider."""
    tokens_a = _tokens(a)
    tokens_b = _tokens(b)

    if not tokens_a or not tokens_b:
        return 0.0

    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def consolidate_candidate(
    store: MemoryStore,
    owner: str,
    candidate: dict,
    source_conversation: str = "",
    source_turn: int = 0,
    report: dict | None = None,
) -> str:
    """
    Merge one candidate into the owner's memory.

    Returns what happened: 'created' | 'duplicate' | 'superseded'.
    """
    existing = store.list_notes(owner)

    text = candidate["text"]

    for note in existing:
        if similarity(text, note.text) >= DUPLICATE_SIMILARITY:
            # Same memory again — keep the (possibly richer) text
            # and refresh recency.
            if len(text) > len(note.text) + 5:
                store.update_text(note.note_id, text)

            store.touch(note.note_id)

            return "duplicate"

    # Contradiction: same explicit topic, different value ->
    # supersede the old note (e.g. "supported team" changes).
    topic = candidate.get("topic") or ""

    if topic:
        for note in existing:
            if note.topic == topic and similarity(text, note.text) < DUPLICATE_SIMILARITY:
                new_note = store.add(
                    owner=owner,
                    text=text,
                    kind=candidate["kind"],
                    topic=topic,
                    confidence=candidate["confidence"],
                    source_conversation=source_conversation,
                    source_turn=source_turn,
                )
                store.supersede(note.note_id, new_note.note_id)

                return "superseded"

    store.add(
        owner=owner,
        text=text,
        kind=candidate["kind"],
        topic=topic,
        confidence=candidate["confidence"],
        source_conversation=source_conversation,
        source_turn=source_turn,
    )

    return "created"


def _prune(store: MemoryStore, owner: str) -> int:
    """Cap the note count: prune the least salient beyond budget."""
    notes = store.list_notes(owner)

    if len(notes) <= MEMORY_MAX_NOTES:
        return 0

    by_salience = sorted(notes, key=lambda note: note.salience())

    prune_count = len(notes) - MEMORY_MAX_NOTES
    pruned = 0

    for note in by_salience[:prune_count]:
        store.delete(note.note_id, owner)
        pruned += 1

    return pruned


def dream(
    store: MemoryStore | None = None,
    generate: bool = True,
) -> dict:
    """
    Run one dreaming pass over all transcripts.

    Returns a report:
    {conversations, messages, created, duplicates, superseded,
     pruned, notes_total, digest_chars}
    """
    from gateway.conversations import (
        get_conversation,
        list_conversations,
    )

    store = store or get_memory_store()

    report = {
        "conversations": 0,
        "messages": 0,
        "created": 0,
        "duplicates": 0,
        "superseded": 0,
        "pruned": 0,
    }

    for conversation_id in list_conversations():
        messages = get_conversation(conversation_id) or []

        owner = store.get_meta(
            f"conv_owner:{conversation_id}", "shared"
        )

        cursor_key = f"cursor:{conversation_id}"
        processed = int(store.get_meta(cursor_key, "0") or 0)

        new_messages = messages[processed:]

        if not new_messages:
            continue

        report["conversations"] += 1

        for offset, message in enumerate(new_messages):
            report["messages"] += 1

            if message.get("role") != "user":
                continue

            for candidate in extract_memories(
                message.get("content", "")
            ):
                outcome = consolidate_candidate(
                    store,
                    owner,
                    candidate,
                    source_conversation=conversation_id,
                    source_turn=processed + offset,
                )

                if outcome == "created":
                    report["created"] += 1
                elif outcome == "duplicate":
                    report["duplicates"] += 1
                elif outcome == "superseded":
                    report["superseded"] += 1

        store.set_meta(cursor_key, str(len(messages)))

    owners = {note.owner for note in store.all_notes()}

    for owner in owners:
        report["pruned"] += _prune(store, owner)

    store.set_meta(
        "last_dream",
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    total_notes = len(store.all_notes())

    digest_chars = 0

    for owner in owners:
        digest_chars += len(build_digest(store, owner)["text"])

    report["notes_total"] = total_notes
    report["digest_chars"] = digest_chars

    logger.info("dream complete: %s", report)

    return report


def build_index(
    store: MemoryStore | None = None,
    owner: str = "shared",
) -> dict:
    """Topic -> note ids, the small map layer above raw notes."""
    store = store or get_memory_store()

    notes = store.list_notes(owner)
    topics: dict[str, list[str]] = {}

    for note in notes:
        key = note.topic or note.kind

        topics.setdefault(key, []).append(note.note_id)

    return {
        "owner": owner,
        "topics": topics,
        "note_count": len(notes),
    }


def build_digest(
    store: MemoryStore | None = None,
    owner: str = "shared",
    budget_chars: int | None = None,
) -> dict:
    """
    The injected layer: the highest-salience notes within a hard
    character budget — small enough to preload into every answer.
    """
    store = store or get_memory_store()

    budget = budget_chars or MEMORY_DIGEST_CHARS

    notes = sorted(
        store.list_notes(owner),
        key=lambda note: note.salience(),
        reverse=True,
    )

    lines: list[str] = []
    used = 0
    included: list[str] = []

    for note in notes:
        created = note.created_at[:10]
        line = f"- [{note.kind}] {note.text} (noted {created})"

        if used + len(line) + 1 > budget:
            continue

        lines.append(line)
        included.append(note.note_id)
        used += len(line) + 1

    return {
        "owner": owner,
        "text": "\n".join(lines),
        "chars": used,
        "budget_chars": budget,
        "note_ids": included,
        "notes_available": len(notes),
    }
