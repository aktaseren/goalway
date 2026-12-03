"""
Team statistics questions: "how is Manchester United this season?".

Runs before the knowledge-base search in the rag chat flow — the
table is live data with a short cache, not a news article and not a
memory. Answers carry the numbers, the surrounding table context
and an explicit "as of" date so staleness is visible.
"""

import logging

from gateway.stats.standings import (
    find_team,
    format_team_stats,
    get_standings,
)

logger = logging.getLogger("goalway.stats")

LEAGUE_NAME = "Premier League"

STATS_TERMS = [
    "stats",
    "statistics",
    "table",
    "standings",
    "standing",
    "position",
    "rank",
    "ranking",
    "points",
    "record",
    "form",
    "how is",
    "how are",
    "doing",
    "this season",
    "season so far",
    "league position",
]


def _has_stats_intent(message: str) -> bool:
    lowered = message.lower()

    return any(term in lowered for term in STATS_TERMS)


def _table_answer(data: dict, limit: int = 8) -> str:
    lines = []

    for row in data["table"][:limit]:
        lines.append(
            f"{row['rank']:>2}. {row['team']}: {row['points']} pts "
            f"({row['wins']}W {row['draws']}D {row['losses']}L, "
            f"GD {row['goal_diff']:+d})"
        )

    return (
        f"{LEAGUE_NAME} table as of {data['fetched_at'][:10]}:\n"
        + "\n".join(lines)
    )


def stats_interaction(message: str) -> dict | None:
    """
    Answer a team-statistics or table question from live standings.

    Returns a chat-completion payload (with gateway.stats metadata)
    or None to continue with the knowledge-base flow.
    """
    if not _has_stats_intent(message):
        return None

    lowered = message.lower()

    try:
        data = get_standings()
    except Exception as exc:
        logger.warning("standings unavailable: %s", exc)
        return None

    table = data["table"]

    if not table:
        return None

    row = find_team(table, message)

    if row is None:
        # "show me the table" without a team -> the top of the table.
        if "table" in lowered or "standings" in lowered:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": _table_answer(data),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "gateway": {
                    "model": "rag",
                    "stats": {
                        "kind": "table",
                        "league": LEAGUE_NAME,
                        "as_of": data["fetched_at"][:10],
                        "rows": len(table),
                    },
                    "citations": [],
                    "cache": "miss",
                },
            }

        return None

    answer = format_team_stats(row, LEAGUE_NAME)

    # surrounding context: the team just above and below
    neighbours = [
        other
        for other in table
        if other["rank"] in (row["rank"] - 1, row["rank"] + 1)
    ]

    if neighbours:
        context = "; ".join(
            f"{other['rank']}. {other['team']} ({other['points']} pts)"
            for other in sorted(neighbours, key=lambda r: r["rank"])
        )
        answer += f" Around them: {context}."

    leader = table[0]
    answer += (
        f" Leaders: {leader['team']} ({leader['points']} pts)."
        f" As of {data['fetched_at'][:10]} (ESPN)."
    )

    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": answer,
                },
                "finish_reason": "stop",
            }
        ],
        "gateway": {
            "model": "rag",
            "stats": {
                "kind": "team",
                "league": LEAGUE_NAME,
                "as_of": data["fetched_at"][:10],
                "team": row["team"],
                "rank": row["rank"],
                "played": row["played"],
                "wins": row["wins"],
                "draws": row["draws"],
                "losses": row["losses"],
                "goals_for": row["goals_for"],
                "goals_against": row["goals_against"],
                "goal_diff": row["goal_diff"],
                "points": row["points"],
            },
            "citations": [],
            "cache": "miss",
        },
    }
