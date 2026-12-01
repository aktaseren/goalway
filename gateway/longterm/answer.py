"""
Memory-aware conversation: remembering, recalling, forgetting.

This is the injected-context layer in action. On every chat request
(routed to the rag model) the gateway first asks the long-term
memory, in this order:

1. Is this an explicit "remember ..." instruction? -> write the note
2. Is this an explicit "forget ..." instruction? -> delete
3. Is this a question about the user ("who do I support?",
   "what do you know about me?")? -> answer from memory, with the
   note's provenance, instead of the news knowledge base
4. Otherwise -> None; the normal RAG flow answers from the
   knowledge base (world facts), not from memory.
"""

import logging

from gateway.config import MEMORY_DIGEST_CHARS
from gateway.longterm.extract import parse_remember
from gateway.longterm.store import get_memory_store

logger = logging.getLogger("goalway.longterm")

# A note must cover this much of the question's content terms to be
# recalled as the answer.
RECALL_THRESHOLD = 0.6


def _forget_target(message: str) -> str | None:
    lowered = message.lower().strip()

    for prefix in ("forget everything", "forget all about me",
                   "forget everything about me", "forget all"):
        if lowered.startswith(prefix):
            return "everything"

    if lowered.startswith("forget"):
        return lowered[len("forget"):].strip(" :.!")

    return None


def memory_interaction(
    message: str,
    owner: str,
    conversation_id: str,
) -> dict | None:
    """
    Handle memory intents. Returns an answer payload shaped like a
    chat completion, or None to continue with the RAG flow.
    """
    store = get_memory_store()

    # Remember the owner of this conversation so dreaming scopes
    # notes correctly.
    store.set_meta(f"conv_owner:{conversation_id}", owner)

    remember_text = parse_remember(message)

    if remember_text:
        from gateway.longterm.dream import consolidate_candidate
        from gateway.longterm.extract import extract_memories

        candidates = extract_memories(message)
        candidate = candidates[0] if candidates else {
            "text": remember_text,
            "kind": "fact",
            "topic": "",
            "confidence": 0.95,
        }

        outcome = consolidate_candidate(
            store,
            owner,
            candidate,
            source_conversation=conversation_id,
        )

        return _answer(
            f"Noted ({outcome}): {candidate['text']}",
            memory={
                "action": "remember",
                "outcome": outcome,
                "owner": owner,
            },
        )

    forget_target = _forget_target(message)

    if forget_target is not None:
        if forget_target == "everything":
            deleted = store.forget_all(owner)

            return _answer(
                f"Forgotten: {deleted} memories about you deleted.",
                memory={"action": "forget_all", "deleted": deleted},
            )

        notes = store.list_notes(owner)

        from gateway.rag.qa import content_coverage

        matched = [
            note
            for note in notes
            if content_coverage(
                forget_target,
                f"{note.text} {note.topic}",
            ) >= RECALL_THRESHOLD
            or content_coverage(
                f"{note.text} {note.topic}",
                forget_target,
            ) >= RECALL_THRESHOLD
        ]

        if not matched:
            return _answer(
                "I couldn't find a memory matching that.",
                memory={"action": "forget", "deleted": 0},
            )

        for note in matched:
            store.delete(note.note_id, owner)

        return _answer(
            "Forgotten: " + "; ".join(note.text for note in matched),
            memory={"action": "forget", "deleted": len(matched)},
        )

    # "What do you know about me?" -> the digest, verbatim
    lowered = message.lower()

    if "know about me" in lowered or "what do you remember" in lowered:
        from gateway.longterm.dream import build_digest

        digest = build_digest(store, owner)

        if not digest["text"]:
            return _answer(
                "I don't have any memories about you yet. Tell me "
                "something worth remembering (e.g. \"remember that "
                "I support Galatasaray\").",
                memory={"action": "digest", "notes": 0},
            )

        return _answer(
            "Here is what I remember about you:\n" + digest["text"],
            memory={
                "action": "digest",
                "notes": digest["notes_available"],
                "chars": digest["chars"],
            },
        )

    # Recall: does the question match a memorable note?
    from gateway.rag.qa import content_coverage

    notes = store.list_notes(owner)

    best_match = None
    best_score = 0.0

    for note in notes:
        score = content_coverage(message, note.text)

        if score > best_score:
            best_score = score
            best_match = note

    if best_match and best_score >= RECALL_THRESHOLD:
        store.touch(best_match.note_id)

        return _answer(
            f"From memory: {best_match.text}.",
            memory={
                "action": "recall",
                "note_id": best_match.note_id,
                "note": best_match.text,
                "kind": best_match.kind,
                "confidence": best_match.confidence,
                "noted_at": best_match.created_at,
                "provenance_conversation": best_match.source_conversation,
                "match": round(best_score, 3),
                "owner": owner,
            },
        )

    return None


def _answer(text: str, memory: dict) -> dict:
    """Shape a memory answer like an OpenAI chat completion."""
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": "stop",
            }
        ],
        "gateway": {
            "model": "rag",
            "memory": memory,
            "citations": [],
            "cache": "miss",
        },
    }
