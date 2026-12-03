"""
Team statistics tools (live standings, key-free ESPN).

Registered in the shared tool registry — MCP clients, chat tool
calling and agents get the table; the rag model answers "how is
<team> this season" through the same cached data.
"""

from gateway.tools.registry import tool


@tool(
    name="team_standings",
    description=(
        "Premier League table (live, ESPN): with a team name returns "
        "that team's position, points, W/D/L, goals and goal "
        "difference; without one returns the current table."
    ),
    parameters={
        "type": "object",
        "properties": {
            "team": {
                "type": "string",
                "description": "Team name, e.g. 'Manchester United' (optional)",
            },
            "league": {
                "type": "string",
                "description": "League code (default eng.1 = Premier League)",
            },
        },
    },
    required_permission="rag.search",
)
def team_standings(team=None, league="eng.1"):
    from gateway.stats.standings import (
        find_team,
        format_team_stats,
        get_standings,
    )

    data = get_standings(league=league)

    if team:
        row = find_team(data["table"], team)

        if row is None:
            return {"error": f"Team not found: {team}"}

        return {
            "team": row,
            "summary": format_team_stats(row),
            "as_of": data["fetched_at"][:10],
        }

    return {
        "league": data["league"],
        "as_of": data["fetched_at"][:10],
        "table": data["table"][:10],
    }
