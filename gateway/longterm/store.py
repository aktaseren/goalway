"""
SQLite-backed memory note store.

Notes are scoped by owner (the authenticated user / API key). The
schema keeps provenance, salience signals and supersession so a
forgotten or corrected memory never silently lingers in answers.
"""

import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from gateway.config import MEMORY_DB_PATH
from gateway.longterm.models import MemoryNote

logger = logging.getLogger("goalway.memory")

_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, db_path: str = ""):
        self.db_path = db_path or MEMORY_DB_PATH or ":memory:"

        # :memory: databases are per-connection: keep one shared
        # connection so the schema and data persist across calls.
        self._shared: sqlite3.Connection | None = None

        if self.db_path == ":memory:":
            self._shared = sqlite3.connect(
                ":memory:", check_same_thread=False
            )
            self._shared.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(
                parents=True, exist_ok=True
            )

        self._initialize()

    @contextmanager
    def _connect(self):
        if self._shared is not None:
            with _lock:
                yield self._shared
                self._shared.commit()

            return

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row

        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_notes (
                    note_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    text TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    topic TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.8,
                    source_conversation TEXT NOT NULL DEFAULT '',
                    source_turn INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed TEXT NOT NULL DEFAULT '',
                    superseded_by TEXT NOT NULL DEFAULT ''
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_owner
                ON memory_notes(owner, superseded_by)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )

    def _row_to_note(self, row: sqlite3.Row) -> MemoryNote:
        return MemoryNote(
            note_id=row["note_id"],
            owner=row["owner"],
            text=row["text"],
            kind=row["kind"],
            topic=row["topic"],
            confidence=row["confidence"],
            source_conversation=row["source_conversation"],
            source_turn=row["source_turn"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            access_count=row["access_count"],
            last_accessed=row["last_accessed"],
            superseded_by=row["superseded_by"],
        )

    def add(
        self,
        owner: str,
        text: str,
        kind: str = "fact",
        topic: str = "",
        confidence: float = 0.8,
        source_conversation: str = "",
        source_turn: int = 0,
    ) -> MemoryNote:
        text = text.strip()

        if not text:
            raise ValueError("memory text must not be empty")

        note = MemoryNote(
            note_id=f"mem-{uuid.uuid4().hex[:12]}",
            owner=owner,
            text=text,
            kind=kind,
            topic=topic,
            confidence=confidence,
            source_conversation=source_conversation,
            source_turn=source_turn,
            created_at=_now(),
            updated_at=_now(),
        )

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO memory_notes
                (note_id, owner, text, kind, topic, confidence,
                 source_conversation, source_turn, created_at,
                 updated_at, access_count, last_accessed,
                 superseded_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', '')
                """,
                (
                    note.note_id,
                    note.owner,
                    note.text,
                    note.kind,
                    note.topic,
                    note.confidence,
                    note.source_conversation,
                    note.source_turn,
                    note.created_at,
                    note.updated_at,
                ),
            )

        logger.info(
            "memory added owner=%s kind=%s note=%s",
            owner,
            kind,
            note.note_id,
        )

        return note

    def update_text(self, note_id: str, text: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE memory_notes
                SET text = ?, updated_at = ?
                WHERE note_id = ?
                """,
                (text.strip(), _now(), note_id),
            )

    def touch(self, note_id: str) -> None:
        """Mark a note as used (salience signal for the digest)."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE memory_notes
                SET access_count = access_count + 1,
                    last_accessed = ?
                WHERE note_id = ?
                """,
                (_now(), note_id),
            )

    def supersede(self, old_note_id: str, new_note_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE memory_notes
                SET superseded_by = ?, updated_at = ?
                WHERE note_id = ?
                """,
                (new_note_id, _now(), old_note_id),
            )

    def delete(self, note_id: str, owner: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM memory_notes
                WHERE note_id = ? AND owner = ?
                """,
                (note_id, owner),
            )

            return cursor.rowcount > 0

    def forget_all(self, owner: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memory_notes WHERE owner = ?",
                (owner,),
            )

            return cursor.rowcount

    def list_notes(
        self,
        owner: str,
        include_superseded: bool = False,
    ) -> list[MemoryNote]:
        query = "SELECT * FROM memory_notes WHERE owner = ?"

        if not include_superseded:
            query += " AND superseded_by = ''"

        query += " ORDER BY created_at DESC"

        with self._connect() as connection:
            rows = connection.execute(query, (owner,)).fetchall()

        return [self._row_to_note(row) for row in rows]

    def all_notes(self, include_superseded: bool = False) -> list[MemoryNote]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memory_notes ORDER BY created_at DESC"
            ).fetchall()

        notes = [self._row_to_note(row) for row in rows]

        if not include_superseded:
            notes = [note for note in notes if not note.superseded_by]

        return notes

    def get(self, note_id: str) -> MemoryNote | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM memory_notes WHERE note_id = ?",
                (note_id,),
            ).fetchone()

        return self._row_to_note(row) if row else None

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM memory_meta WHERE key = ?",
                (key,),
            ).fetchone()

        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO memory_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )


_default_store: MemoryStore | None = None


def get_memory_store() -> MemoryStore:
    global _default_store

    if _default_store is None:
        _default_store = MemoryStore()

    return _default_store
