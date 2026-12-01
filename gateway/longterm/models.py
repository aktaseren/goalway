"""
Long-term memory of the user, not of the world.

Notes capture what the agent learned from experience (conversations
with this user) and retains between sessions — distinct from the
knowledge base (world facts from news feeds) and from in-context
learning (a single conversation).

Each note keeps its provenance (source conversation) so dreaming can
check it against the transcript, and salience signals (confidence,
access count, recency) that decide what gets injected into every
answer.
"""

from dataclasses import dataclass, field
from typing import Literal

MemoryKind = Literal["preference", "fact", "rule", "event"]


@dataclass
class MemoryNote:
    note_id: str
    owner: str                      # user/api-key scope
    text: str                       # the remembered statement
    kind: MemoryKind = "fact"
    topic: str = ""                 # normalized subject ("favourite team")
    confidence: float = 0.8
    source_conversation: str = ""   # provenance: transcript to verify against
    source_turn: int = 0
    created_at: str = ""
    updated_at: str = ""
    access_count: int = 0
    last_accessed: str = ""
    superseded_by: str = ""         # set when a newer note replaces this

    def salience(self) -> float:
        """Ranking for the injected digest: confidence, usage,
        recentness. Simple and explainable."""
        from datetime import datetime, timezone

        base = self.confidence

        try:
            created = datetime.fromisoformat(self.created_at)

            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)

            age_days = (
                datetime.now(timezone.utc) - created
            ).total_seconds() / 86400

            recency = 1.0 / (1.0 + age_days / 30)
        except (TypeError, ValueError):
            recency = 0.5

        usage = min(1.0, self.access_count / 10)

        return round(
            0.5 * base + 0.3 * recency + 0.2 * usage,
            4,
        )
