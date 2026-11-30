"""Tests for the fixtures panel (ESPN scoreboard -> London week)."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import gateway.matches.fixtures as fixtures
from gateway.matches.fixtures import (
    _group_by_london_day,
    _parse_event,
    get_leagues,
)

LONDON = ZoneInfo("Europe/London")


def espn_event(date_iso, home, away, state="pre", hs=None, as_=None):
    competitors = [
        {
            "homeAway": "home",
            "team": {"displayName": home},
            "score": hs,
        },
        {
            "homeAway": "away",
            "team": {"displayName": away},
            "score": as_,
        },
    ]

    return {
        "date": date_iso,
        "name": f"{away} at {home}",
        "status": {"type": {"state": state, "shortDetail": "x"}},
        "competitions": [{"competitors": competitors}],
    }


def test_parse_event_london_time():
    # 20:00 UTC on a December evening -> 20:00 London (GMT)
    match = _parse_event(
        espn_event("2026-12-01T20:00Z", "Arsenal", "Chelsea"),
        "eng.1",
    )

    assert match["home"] == "Arsenal"
    assert match["away"] == "Chelsea"
    assert match["league"] == "eng.1"
    assert match["date_london"] == "2026-12-01"
    assert match["kickoff_london"] == "20:00"
    assert match["state"] == "pre"
    assert match["score"] is None


def test_parse_event_score_for_finished():
    match = _parse_event(
        espn_event(
            "2026-12-01T20:00Z",
            "Arsenal",
            "Chelsea",
            state="post",
            hs="2",
            as_="1",
        ),
        "eng.1",
    )

    assert match["state"] == "post"
    assert match["score"] == "2-1"


def test_group_by_london_day_labels():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=LONDON)

    matches = [
        _parse_event(
            espn_event("2026-12-01T20:00Z", "Arsenal", "Chelsea"),
            "eng.1",
        ),
        _parse_event(
            espn_event("2026-12-02T19:45Z", "Galatasaray", "Fenerbahce"),
            "tur.1",
        ),
        _parse_event(
            espn_event("2026-12-04T21:00Z", "Real Madrid", "Barcelona"),
            "esp.1",
        ),
    ]

    days = _group_by_london_day(matches, now, days=7)

    assert days[0]["label"] == "Today"
    assert days[1]["label"] == "Tomorrow"
    assert days[0]["date"] == "2026-12-01"
    assert len(days[0]["matches"]) == 1
    assert days[0]["matches"][0]["home"] == "Arsenal"

    # later weekday label
    friday = days[3]
    assert friday["matches"][0]["home"] == "Real Madrid"

    # empty days are still present (the UI filters them)
    assert len(days) == 7


def test_get_week_matches_caches(monkeypatch):
    fixtures.reset_cache()

    calls = []

    def fake_fetch_day(league_code, day):
        calls.append((league_code, day))
        return []

    monkeypatch.setattr(fixtures, "_fetch_day", fake_fetch_day)

    first = fixtures.get_week_matches(days=2)
    second = fixtures.get_week_matches(days=2)

    # second call served from cache
    assert len(calls) == len(get_leagues()) * 2
    assert first == second

    # force refetches
    fixtures.get_week_matches(days=2, force=True)
    assert len(calls) == len(get_leagues()) * 4

    fixtures.reset_cache()


def test_default_leagues_include_super_lig():
    assert "tur.1" in get_leagues()
    assert get_leagues()["eng.1"] == "Premier League"


def test_matches_endpoint_and_tool(monkeypatch):
    from fastapi.testclient import TestClient

    from gateway.main import app
    from gateway.tools import get_tool_registry

    fixtures.reset_cache()

    def fake_fetch_day(league_code, day):
        today_london = datetime.now(LONDON).date()

        if league_code != "eng.1" or day != today_london:
            return []

        kickoff = datetime.now(timezone.utc).replace(
            hour=20, minute=0, second=0, microsecond=0
        )

        return [
            _parse_event(
                espn_event(
                    kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "Arsenal",
                    "Chelsea",
                ),
                "eng.1",
            )
        ]

    monkeypatch.setattr(fixtures, "_fetch_day", fake_fetch_day)

    client = TestClient(app)

    response = client.get(
        "/v1/matches?days=2",
        headers={"X-API-Key": "redhat-demo-key"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["days"][0]["label"] == "Today"
    assert len(data["days"][0]["matches"]) == 1
    assert data["days"][0]["matches"][0]["home"] == "Arsenal"

    # the tool is registered for MCP / chat tool calling
    tool = get_tool_registry().get("matches_this_week")

    assert tool is not None
    assert "matches_this_week" == tool.to_mcp()["name"]

    fixtures.reset_cache()


def test_matches_endpoint_requires_auth():
    from fastapi.testclient import TestClient

    from gateway.main import app

    client = TestClient(app)

    response = client.get("/v1/matches")

    assert response.status_code == 401
