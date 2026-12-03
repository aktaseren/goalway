"""
Premier League standings and team statistics.

Source: ESPN's public, key-free standings API — the same provider
the fixtures panel uses (no new dependency, no API key, no 100
requests/day ceiling).

Standings change every matchday, so this data is fetched LIVE and
cached for a short window (MATCH_CACHE_MINUTES, default 30) rather
than embedded into the knowledge base: a snapshot in the KB would
be stale within hours, while the answer stamps itself 'as of
<date>'. Memory is for things that persist (who you support); the
KB is for news; the table belongs here.
"""

import logging
import threading
import time
from datetime import datetime, timezone

import requests

from gateway.config import MATCH_CACHE_MINUTES

logger = logging.getLogger("goalway.stats")

STANDINGS_URL = (
    "https://site.api.espn.com/apis/v2/sports/soccer/{league}/standings"
)

REQUEST_TIMEOUT_SECONDS = 10
USER_AGENT = "goalway/1.0 (+standings)"

_cache_lock = threading.Lock()
_cache: dict = {}  # league -> {"entries": [...], "fetched_at": float}


def _num(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _find_standings_block(node):
    if isinstance(node, dict):
        if "standings" in node and isinstance(node["standings"], dict):
            return node["standings"]

        for value in node.values():
            found = _find_standings_block(value)

            if found:
                return found

    elif isinstance(node, list):
        for value in node:
            found = _find_standings_block(value)

            if found:
                return found

    return None


def parse_standings(data: dict) -> list[dict]:
    """ESPN standings JSON -> [{rank, team, ...stats}]."""
    block = _find_standings_block(data) or {}
    entries = block.get("entries", [])

    table = []

    for entry in entries:
        team = entry.get("team", {})
        stats = {
            stat.get("name"): stat.get("value", stat.get("displayValue"))
            for stat in entry.get("stats", [])
        }

        table.append(
            {
                "team": team.get("displayName")
                or team.get("name", "?"),
                "team_id": team.get("id", ""),
                "rank": _num(stats.get("rank")),
                "played": _num(stats.get("gamesPlayed")),
                "wins": _num(stats.get("wins")),
                "draws": _num(stats.get("ties")),
                "losses": _num(stats.get("losses")),
                "goals_for": _num(stats.get("pointsFor")),
                "goals_against": _num(stats.get("pointsAgainst")),
                "goal_diff": _num(stats.get("pointDifferential")),
                "points": _num(stats.get("points")),
            }
        )

    table.sort(key=lambda row: (row["rank"] or 999))

    return table


def get_standings(
    league: str = "eng.1",
    season: int | None = None,
    force: bool = False,
) -> dict:
    """
    Current table for a league, cached for MATCH_CACHE_MINUTES.

    Returns {"league", "season", "fetched_at", "table": [...]}.
    """
    ttl = MATCH_CACHE_MINUTES * 60

    with _cache_lock:
        cached = _cache.get(league)

        if (
            not force
            and cached is not None
            and time.time() - cached["fetched_at"] < ttl
        ):
            return cached["data"]

    params = {}

    if season:
        params["season"] = season

    response = requests.get(
        STANDINGS_URL.format(league=league),
        params=params or None,
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()

    data = {
        "league": league,
        "season": season or datetime.now(timezone.utc).year,
        "fetched_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "table": parse_standings(response.json()),
    }

    with _cache_lock:
        _cache[league] = {"data": data, "fetched_at": time.time()}

    return data


def reset_cache() -> None:
    with _cache_lock:
        _cache.clear()


# Aliases fans actually type -> canonical standings names.
TEAM_ALIASES = {
    "man utd": "manchester united",
    "man united": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "brighton": "brighton & hove albion",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "forest": "nottingham forest",
    "leeds": "leeds united",
}


def find_team(table: list[dict], query: str) -> dict | None:
    """
    Match a team mention against the table.

    Exact display-name match wins; otherwise token-overlap scoring
    (so "manchester united" beats "leeds united" for "united"), with
    a single clear best required — ambiguity returns None.
    """
    normalized = query.lower().strip()

    for alias, canonical in TEAM_ALIASES.items():
        if alias in normalized:
            normalized = normalized.replace(alias, canonical)

    query_tokens = {
        token for token in normalized.replace("-", " ").split()
        if len(token) > 2
    }

    best = None
    best_score = 0.0
    ambiguous = False

    for row in table:
        name_tokens = {
            token
            for token in row["team"].lower()
            .replace("-", " ")
            .replace("&", " ")
            .split()
            if len(token) > 2
        }

        if not name_tokens or not query_tokens:
            continue

        overlap = len(name_tokens & query_tokens)
        score = overlap / len(name_tokens)

        if score > best_score:
            best = row
            best_score = score
            ambiguous = False
        elif score == best_score and score > 0:
            ambiguous = True

    if best is None or best_score < 0.5 or ambiguous:
        return None

    return best


def format_team_stats(row: dict, league_name: str = "Premier League") -> str:
    """One compact paragraph with the numbers that matter."""
    gd = row["goal_diff"]
    gd_text = f"+{gd}" if gd > 0 else str(gd)

    return (
        f"{row['team']} are {_ordinal(row['rank'])} in the "
        f"{league_name} ({row['played']} played): "
        f"{row['wins']}W {row['draws']}D {row['losses']}L, "
        f"{row['points']} points, "
        f"{row['goals_for']} scored / {row['goals_against']} conceded "
        f"(GD {gd_text})."
    )


def _ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")

    return f"{number}{suffix}"
