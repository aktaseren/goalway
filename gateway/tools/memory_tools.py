"""
Long-term memory tools (write / search notes).

Exposed through the tool registry — MCP clients, chat tool calling
and agents share the same store. Notes are scoped by owner; the
default scope is "shared" for MCP/agent use, or pass an owner.
"""

from gateway.tools.registry import tool


@tool(
    name="memory_write",
    description=(
        "Remember a durable fact or preference about a user or team "
        "(e.g. 'supported team: Galatasaray'). Duplicates are merged; "
        "a new value for the same topic supersedes the old note."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The memory to store",
            },
            "kind": {
                "type": "string",
                "enum": ["preference", "fact", "rule", "event"],
                "description": "Memory kind (default fact)",
            },
            "topic": {
                "type": "string",
                "description": "Optional topic key for supersession (e.g. 'supported team')",
            },
            "owner": {
                "type": "string",
                "description": "Memory scope (default 'shared')",
            },
        },
        "required": ["text"],
    },
    required_permission="rag.search",
    read_only=False,
)
def memory_write(text, kind="fact", topic="", owner="shared"):
    from gateway.longterm.dream import consolidate_candidate
    from gateway.longterm.store import get_memory_store

    outcome = consolidate_candidate(
        get_memory_store(),
        owner,
        {
            "text": text,
            "kind": kind,
            "topic": topic,
            "confidence": 0.9,
        },
    )

    return {"status": outcome, "owner": owner, "text": text}


@tool(
    name="memory_search",
    description=(
        "Search long-term memory notes for a user scope. Returns the "
        "best-matching notes with provenance and salience."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look for",
            },
            "owner": {
                "type": "string",
                "description": "Memory scope (default 'shared')",
            },
        },
        "required": ["query"],
    },
    required_permission="rag.search",
)
def memory_search(query, owner="shared"):
    from gateway.longterm.store import get_memory_store
    from gateway.rag.qa import content_coverage

    notes = get_memory_store().list_notes(owner)

    scored = []

    for note in notes:
        score = content_coverage(query, note.text)

        if score > 0:
            scored.append((score, note))

    scored.sort(key=lambda item: item[0], reverse=True)

    return {
        "owner": owner,
        "results": [
            {
                "note_id": note.note_id,
                "text": note.text,
                "kind": note.kind,
                "match": round(score, 3),
                "created_at": note.created_at,
                "source_conversation": note.source_conversation,
            }
            for score, note in scored[:5]
        ],
    }
