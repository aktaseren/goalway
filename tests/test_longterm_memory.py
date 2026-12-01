"""Tests for long-term agent memory (notes, dreaming, recall)."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest

import gateway.api as api_module
import gateway.conversations as conversations_module
import gateway.longterm.store as longterm_store
from gateway.longterm.answer import memory_interaction
from gateway.longterm.dream import (
    build_digest,
    build_index,
    consolidate_candidate,
    dream,
    similarity,
)
from gateway.longterm.extract import extract_memories, parse_remember
from gateway.longterm.store import MemoryStore
from gateway.rag.models import DocumentChunk, SearchResult

from fastapi.testclient import TestClient

from gateway.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def fresh_memory_store():
    """Each test gets an isolated in-memory store."""
    store = MemoryStore(":memory:")
    longterm_store._default_store = store
    yield store
    longterm_store._default_store = None


# ---------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------

def test_parse_remember_variants():
    assert parse_remember(
        "remember that I support Galatasaray"
    ) == "I support Galatasaray"
    assert parse_remember(
        "please remember I prefer Turkish sources"
    ) == "I prefer Turkish sources"
    assert parse_remember("don't forget my favourite team is PSG") == (
        "my favourite team is PSG"
    )
    assert parse_remember("keep in mind that I live in London") == (
        "I live in London"
    )
    assert parse_remember("who won the last final?") is None


def test_extract_preference_patterns():
    candidates = extract_memories("I support Galatasaray")

    assert candidates[0]["kind"] == "preference"
    assert candidates[0]["topic"] == "supported team"
    assert "galatasaray" in candidates[0]["text"].lower()

    candidates = extract_memories("my favourite team is Real Madrid")
    assert candidates[0]["topic"] == "favourite team"

    assert extract_memories("what is the weather?") == []


# ---------------------------------------------------------------
# Store
# ---------------------------------------------------------------

def test_store_scoping(fresh_memory_store):
    store = fresh_memory_store

    store.add("alice", "supported team: Galatasaray", kind="preference")
    store.add("bob", "supported team: Fenerbahce", kind="preference")

    alice_notes = store.list_notes("alice")
    bob_notes = store.list_notes("bob")

    assert len(alice_notes) == 1
    assert len(bob_notes) == 1
    assert "Galatasaray" in alice_notes[0].text
    assert "Fenerbahce" in bob_notes[0].text


def test_store_delete_and_forget_all(fresh_memory_store):
    store = fresh_memory_store

    note = store.add("alice", "likes derbies")

    assert store.delete(note.note_id, "alice") is True
    assert store.delete(note.note_id, "alice") is False

    store.add("alice", "one")
    store.add("alice", "two")

    assert store.forget_all("alice") == 2
    assert store.list_notes("alice") == []


# ---------------------------------------------------------------
# Consolidation (dreaming core)
# ---------------------------------------------------------------

def test_consolidation_dedupes_and_supersedes(fresh_memory_store):
    store = fresh_memory_store

    candidate = {
        "text": "supported team: Galatasaray",
        "kind": "preference",
        "topic": "supported team",
        "confidence": 0.8,
    }

    assert consolidate_candidate(store, "alice", candidate) == "created"

    # same memory again -> duplicate, no second note
    assert consolidate_candidate(store, "alice", candidate) == "duplicate"
    assert len(store.list_notes("alice")) == 1

    # changed value for the same topic -> supersede
    changed = dict(candidate, text="supported team: Fenerbahce")

    assert consolidate_candidate(store, "alice", changed) == "superseded"

    active = store.list_notes("alice")

    assert len(active) == 1
    assert active[0].text == "supported team: Fenerbahce"

    all_notes = store.list_notes("alice", include_superseded=True)
    assert len(all_notes) == 2  # old one kept with superseded_by set


def test_similarity_helper():
    assert similarity("I support Galatasaray", "I support Galatasaray") == 1.0
    assert similarity(
        "I support Galatasaray", "who won the champions league"
    ) < 0.2


# ---------------------------------------------------------------
# Dreaming over transcripts
# ---------------------------------------------------------------

def test_dream_processes_transcripts(monkeypatch, fresh_memory_store):
    store = fresh_memory_store

    transcripts = {
        "conv-1": [
            {"role": "user", "content": "I support Galatasaray"},
            {"role": "assistant", "content": "Noted."},
        ],
        "conv-2": [
            {"role": "user", "content": "who won the last final?"},
            {"role": "assistant", "content": "PSG."},
        ],
    }

    store.set_meta("conv_owner:conv-1", "alice")
    store.set_meta("conv_owner:conv-2", "alice")

    monkeypatch.setattr(
        conversations_module, "list_conversations",
        lambda: list(transcripts),
    )
    monkeypatch.setattr(
        conversations_module, "get_conversation",
        lambda cid: transcripts.get(cid, []),
    )

    report = dream(store)

    assert report["created"] == 1
    assert report["notes_total"] == 1

    notes = store.list_notes("alice")
    assert notes[0].source_conversation == "conv-1"

    # second dream: nothing new to process
    report = dream(store)
    assert report["created"] == 0
    assert report["messages"] == 0


# ---------------------------------------------------------------
# Injected layer
# ---------------------------------------------------------------

def test_digest_respects_budget_and_salience(fresh_memory_store):
    store = fresh_memory_store

    for i in range(20):
        store.add(
            "alice",
            f"note number {i} " + "x" * 50,
            kind="fact",
        )

    digest = build_digest(store, "alice", budget_chars=300)

    assert digest["chars"] <= 300
    assert digest["notes_available"] == 20
    assert len(digest["note_ids"]) > 0
    assert len(digest["note_ids"]) < 20

    index = build_index(store, "alice")
    assert index["note_count"] == 20


# ---------------------------------------------------------------
# Memory-aware conversation
# ---------------------------------------------------------------

def test_remember_recall_forget_flow(fresh_memory_store):
    # explicit remember
    reply = memory_interaction(
        "remember that I support Galatasaray", "alice", "conv-1"
    )

    assert reply["gateway"]["memory"]["action"] == "remember"
    assert "Noted" in reply["choices"][0]["message"]["content"]

    # recall: a question about the user is answered from memory
    reply = memory_interaction("who do I support?", "alice", "conv-2")

    assert reply is not None
    assert reply["gateway"]["memory"]["action"] == "recall"
    assert "Galatasaray" in reply["choices"][0]["message"]["content"]

    # the digest question lists everything remembered
    reply = memory_interaction(
        "what do you know about me?", "alice", "conv-2"
    )
    assert "Galatasaray" in reply["choices"][0]["message"]["content"]

    # a world question falls through to the knowledge base
    assert memory_interaction(
        "who won the last champions league final", "alice", "conv-3"
    ) is None

    # forget
    reply = memory_interaction("forget my team", "alice", "conv-4")
    assert reply["gateway"]["memory"]["action"] == "forget"
    assert reply["gateway"]["memory"]["deleted"] == 1

    # now the recall falls through
    assert memory_interaction("who do I support?", "alice", "conv-5") is None


def test_memory_is_scoped_to_owner(fresh_memory_store):
    memory_interaction(
        "remember that I support Galatasaray", "alice", "conv-1"
    )

    assert memory_interaction(
        "who do I support?", "bob", "conv-2"
    ) is None


# ---------------------------------------------------------------
# API + chat integration
# ---------------------------------------------------------------

def test_memory_endpoints_scoped_by_api_key(fresh_memory_store):
    admin = {"X-API-Key": "redhat-demo-key"}
    team = {"X-API-Key": "team-user-key"}

    response = client.post(
        "/v1/memory", headers=admin,
        json={"text": "prefers Turkish sources", "kind": "preference"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "created"

    admin_notes = client.get("/v1/memory", headers=admin).json()
    team_notes = client.get("/v1/memory", headers=team).json()

    assert admin_notes["count"] == 1
    assert team_notes["count"] == 0  # scoped per user

    digest = client.get("/v1/memory/digest", headers=admin).json()
    assert "Turkish" in digest["text"]

    note_id = admin_notes["notes"][0]["note_id"]
    assert client.delete(
        f"/v1/memory/{note_id}", headers=admin
    ).status_code == 200
    assert client.get("/v1/memory", headers=admin).json()["count"] == 0


def test_chat_remembers_and_recalls(monkeypatch, fresh_memory_store):
    # chat goes through the rag model; no KB needed for these turns
    class FakeRAG:
        def search(self, query, top_k=5, **kwargs):
            return ([], None)

        def get_document(self, document_id):
            return []

    monkeypatch.setattr(api_module, "rag_service", FakeRAG())

    headers = {"X-API-Key": "redhat-demo-key"}

    response = client.post(
        "/v1/chat/completions", headers=headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "remember that I support Galatasaray"}],
        },
    )

    data = response.json()
    assert data["gateway"]["memory"]["action"] == "remember"

    response = client.post(
        "/v1/chat/completions", headers=headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "who do I support?"}],
        },
    )

    data = response.json()
    assert data["gateway"]["memory"]["action"] == "recall"
    assert "Galatasaray" in data["choices"][0]["message"]["content"]


def test_memory_tools_registered():
    from gateway.tools import get_tool_registry

    registry = get_tool_registry()

    assert registry.get("memory_write") is not None
    assert registry.get("memory_search") is not None
