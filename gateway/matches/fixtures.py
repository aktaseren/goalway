"""
Football fixtures for the week (ESPN public scoreboard API).

Fetches match schedules per league per day from ESPN's public,
key-free scoreboard endpoint and groups them by LONDON date
(Europe/London — GMT in winter, BST in summer) for the UI's
matches panel: today, tomorrow and the rest of the week.

Results are cached in-process (fixtures change slowly); a full
refresh fans out one request per league per day through a small
thread pool.
"""

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from gateway.config import (
    MATCH_CACHE_MINUTES,
    NEWS_MAX_ITEMS,
    NEWS_TIMEOUT_SECONDS,
)

logger = logging.getLogger("goalway.matches")

ESPN_BASE = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer"
)

LONDON = ZoneInfo("Europe/London")

USER_AGENT = "goalway/1.0 (+fixtures panel)"

REQUEST_TIMEOUT_SECONDS = 10

# league code -> display name. Override with MATCH_LEAGUES (JSON).
DEFAULT_LEAGUES = {
    "eng.1": "Premier League",
    "uefa.champions": "Champions League",
    "uefa.europa": "Europa League",
    "esp.1": "La Liga",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
    "tur.1": "Süper Lig",
}

_cache_lock = threading.Lock()
_cache: dict = {"data": None, "fetched_at": 0.0}


def get_leagues() -> dict[str, str]:
    raw = os.getenv("MATCH_LEAGUES", "")

    if not raw:
        return dict(DEFAULT_LEAGUES)

    try:
        leagues = json.loads(raw)

        if isinstance(leagues, dict):
            return {str(k): str(v) for k, v in leagues.items()}
    except (json.JSONDecodeError, ValueError) as exc:
        logger.error("invalid MATCH_LEAGUES (%s), using defaults", exc)

    return dict(DEFAULT_LEAGUES)


def _fetch_day(league_code: str, day: date) -> list[dict]:
    """One league's matches for one day (empty on any failure)."""
    url = f"{ESPN_BASE}/{league_code}/scoreboard"

    try:
        response = requests.get(
            url,
            params={"dates": day.strftime("%Y%m%d")},
            timeout=REQUEST_TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()

        data = response.json()
    except Exception as exc:
        logger.debug("fixtures fetch failed %s %s: %s", league_code, day, exc)
        return []

    matches = []

    for event in data.get("events", []):
        try:
            matches.append(_parse_event(event, league_code))
        except (KeyError, ValueError, TypeError):
            continue

    return matches


def _parse_event(event: dict, league_code: str) -> dict:
    competition = event["competitions"][0]

    home = away = ""
    home_score = away_score = None

    for competitor in competition.get("competitors", []):
        team = competitor["team"]["displayName"]

        if competitor.get("homeAway") == "home":
            home = team
            home_score = competitor.get("score")
        else:
            away = team
            away_score = competitor.get("score")

    kickoff_utc = datetime.fromisoformat(
        event["date"].replace("Z", "+00:00")
    )

    state = event["status"]["type"]["state"]  # pre | in | post

    kickoff_london = kickoff_utc.astimezone(LONDON)

    score = None

    if state != "pre" and home_score is not None and away_score is not None:
        score = f"{home_score}-{away_score}"

    return {
        "league": league_code,
        "home": home,
        "away": away,
        "kickoff_utc": kickoff_utc.isoformat(),
        "kickoff_london": kickoff_london.strftime("%H:%M"),
        "date_london": kickoff_london.date().isoformat(),
        "state": state,
        "score": score,
    }


def _cache_ttl_seconds() -> float:
    return float(MATCH_CACHE_MINUTES) * 60


def get_week_matches(
    days: int = 7,
    force: bool = False,
) -> dict:
    """
    This week's matches grouped by London date.

    Returns {"fetched_at", "days": [{"date", "label", "matches"}]}
    with days ordered from today (London) and labeled Today /
    Tomorrow / weekday. Served from cache when fresh.
    """
    import time

    with _cache_lock:
        age = time.time() - _cache["fetched_at"]

        if (
            not force
            and _cache["data"] is not None
            and age < _cache_ttl_seconds()
        ):
            return _cache["data"]

    days = max(1, min(days, 14))

    now_london = datetime.now(LONDON)
    today = now_london.date()

    league_codes = list(get_leagues())

    jobs = [
        (league_code, today + timedelta(days=offset))
        for offset in range(days)
        for league_code in league_codes
    ]

    with ThreadPoolExecutor(max_workers=10) as executor:
        day_results = list(
            executor.map(lambda job: _fetch_day(*job), jobs)
        )

    matches = [m for day_matches in day_results for m in day_matches]

    data = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "days": _group_by_london_day(matches, now_london, days),
    }

    with _cache_lock:
        _cache["data"] = data
        _cache["fetched_at"] = time.time()

    return data


def _group_by_london_day(
    matches: list[dict],
    now_london: datetime,
    days: int,
) -> list[dict]:
    """Group matches by London date with Today/Tomorrow labels."""
    by_date: dict[str, list] = {}

    for match in matches:
        by_date.setdefault(match["date_london"], []).append(match)

    result = []

    for offset in range(days):
        day = (now_london + timedelta(days=offset)).date()

        day_matches = sorted(
            by_date.get(day.isoformat(), []),
            key=lambda m: (m["kickoff_utc"], m["league"]),
        )

        if offset == 0:
            label = "Today"
        elif offset == 1:
            label = "Tomorrow"
        else:
            label = day.strftime("%a %d %b")

        result.append(
            {
                "date": day.isoformat(),
                "label": label,
                "matches": day_matches,
            }
        )

    return result


def reset_cache() -> None:
    """For tests."""
    with _cache_lock:
        _cache["data"] = None
        _cache["fetched_at"] = 0.0
