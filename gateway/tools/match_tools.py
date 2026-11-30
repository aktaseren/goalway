"""
Fixture tools (matches this week, London time).

Exposed through the tool registry: MCP, chat tool calling, and the
GET /v1/matches endpoint all serve the same cached data.
"""

from gateway.tools.registry import tool


@tool(
    name="matches_this_week",
    description=(
        "This week's football fixtures across the configured leagues "
        "(Premier League, Champions League, La Liga, Serie A, "
        "Bundesliga, Ligue 1, Süper Lig, Europa League), grouped by "
        "London date: today, tomorrow and the rest of the week."
    ),
    parameters={
        "type": "object",
        "properties": {
            "days": {
                "type": "integer",
                "description": "How many days ahead (default 7, max 14)",
                "minimum": 1,
                "maximum": 14,
            },
        },
    },
    required_permission="rag.search",
)
def matches_this_week(days=None):
    from gateway.matches import get_week_matches

    return get_week_matches(days=days or 7)
