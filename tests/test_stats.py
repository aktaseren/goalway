"""Tests for team statistics (ESPN standings, key-free)."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest

import gateway.stats.standings as standings_module
from gateway.stats.answer import stats_interaction
from gateway.stats.standings import (
    find_team,
    format_team_stats,
    get_standings,
    parse_standings,
)

STANDINGS_JSON = {
    "children": [
        {
            "standings": {
                "entries": [
                    {
                        "team": {"id": "1", "displayName": "Arsenal"},
                        "stats": [
                            {"name": "rank", "value": 1},
                            {"name": "gamesPlayed", "value": 14},
                            {"name": "wins", "value": 10},
                            {"name": "ties", "value": 3},
                            {"name": "losses", "value": 1},
                            {"name": "pointsFor", "value": 30},
                            {"name": "pointsAgainst", "value": 10},
                            {"name": "pointDifferential", "value": 20},
                            {"name": "points", "value": 33},
                        ],
                    },
                    {
                        "team": {"id": "2", "displayName": "Manchester United"},
                        "stats": [
                            {"name": "rank", "value": 19},
                            {"name": "gamesPlayed", "value": 14},
                            {"name": "wins", "value": 1},
                            {"name": "ties", "value": 5},
                            {"name": "losses", "value": 8},
                            {"name": "pointsFor", "value": 16},
                            {"name": "pointsAgainst", "value": 30},
                            {"name": "pointDifferential", "value": -14},
                            {"name": "points", "value": 8},
                        ],
                    },
                    {
                        "team": {"id": "3", "displayName": "Leeds United"},
                        "stats": [
                            {"name": "rank", "value": 20},
                            {"name": "gamesPlayed", "value": 14},
                            {"name": "wins", "value": 1},
                            {"name": "ties", "value": 4},
                            {"name": "losses", "value": 9},
                            {"name": "pointsFor", "value": 12},
                            {"name": "pointsAgainst", "value": 33},
                            {"name": "pointDifferential", "value": -21},
                            {"name": "points", "value": 7},
                        ],
                    },
                ]
            }
        }
    ]
}


def fake_standings(monkeypatch):
    standings_module.reset_cache()

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return STANDINGS_JSON

    def fake_get(*args, **kwargs):
        return FakeResponse()

    monkeypatch.setattr(standings_module.requests, "get", fake_get)


def test_parse_standings():
    table = parse_standings(STANDINGS_JSON)

    assert len(table) == 3
    assert table[0]["team"] == "Arsenal"
    assert table[0]["rank"] == 1
    assert table[0]["points"] == 33
    assert table[2]["team"] == "Leeds United"
    assert table[2]["goal_diff"] == -21


def test_find_team_matching():
    table = parse_standings(STANDINGS_JSON)

    assert find_team(table, "how is Manchester United doing?")["rank"] == 19
    assert find_team(table, "man utd")["rank"] == 19  # alias
    assert find_team(table, "Arsenal")["rank"] == 1

    # bare "united" is ambiguous between Manchester and Leeds
    assert find_team(table, "united") is None

    # unknown club
    assert find_team(table, "galatasaray") is None


def test_format_team_stats():
    table = parse_standings(STANDINGS_JSON)
    row = find_team(table, "manchester united")

    text = format_team_stats(row)

    assert "Manchester United are 19th" in text
    assert "1W 5D 8L" in text
    assert "8 points" in text
    assert "GD -14" in text


def test_stats_interaction_answers_team_question(monkeypatch):
    fake_standings(monkeypatch)

    reply = stats_interaction(
        "how is Manchester United this season in the premier league?"
    )

    assert reply is not None

    content = reply["choices"][0]["message"]["content"]

    assert "19th" in content
    assert "As of" in content
    assert "Leaders: Arsenal" in content

    stats = reply["gateway"]["stats"]

    assert stats["team"] == "Manchester United"
    assert stats["rank"] == 19
    assert stats["points"] == 8
    assert stats["kind"] == "team"


def test_stats_interaction_table_question(monkeypatch):
    fake_standings(monkeypatch)

    reply = stats_interaction("show me the premier league table")

    assert reply is not None

    content = reply["choices"][0]["message"]["content"]

    assert "Arsenal" in content
    assert "1." in content
    assert reply["gateway"]["stats"]["kind"] == "table"


def test_stats_interaction_ignores_news_questions(monkeypatch):
    fake_standings(monkeypatch)

    # a news question about a team is NOT a stats question
    assert stats_interaction(
        "any news about Manchester United?"
    ) is None

    # no team, no table intent
    assert stats_interaction("how are you?") is None

    # stats intent but unknown club -> falls through to news flow
    assert stats_interaction(
        "how is galatasaray doing this season?"
    ) is None


def test_standings_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from gateway.main import app

    fake_standings(monkeypatch)

    client = TestClient(app)

    response = client.get(
        "/v1/standings?team=manchester united",
        headers={"X-API-Key": "redhat-demo-key"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["team"]["rank"] == 19
    assert "19th" in data["summary"]
    assert len(data["table"]) == 3


def test_standings_cache(monkeypatch):
    calls = []

    standings_module.reset_cache()

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return STANDINGS_JSON

    def fake_get(*args, **kwargs):
        calls.append(1)
        return FakeResponse()

    monkeypatch.setattr(standings_module.requests, "get", fake_get)

    get_standings()
    get_standings()

    assert len(calls) == 1  # served from cache

    get_standings(force=True)
    assert len(calls) == 2

    standings_module.reset_cache()


def test_standings_tool_registered():
    from gateway.tools import get_tool_registry

    tool = get_tool_registry().get("team_standings")

    assert tool is not None
    assert tool.to_mcp()["name"] == "team_standings"


def test_stats_questions_route_to_rag():
    from gateway.model_selection import choose_model

    assert choose_model(
        "how is Manchester United doing this season"
    ) == "rag"
    assert choose_model("show me the premier league table") == "rag"
    assert choose_model("any news about Liverpool?") == "rag"
    # non-football chat still reaches a general model
    assert choose_model("write a poem about the ocean") == "tinyllama"
