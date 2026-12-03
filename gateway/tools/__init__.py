from gateway.tools.registry import (
    Tool,
    ToolRegistry,
    ToolResult,
    get_tool_registry,
)

# Import modules so tools register themselves
import gateway.tools.rag_tools  # noqa: F401
import gateway.tools.kubernetes  # noqa: F401
import gateway.tools.github  # noqa: F401
import gateway.tools.argocd  # noqa: F401
import gateway.tools.gateway_tools  # noqa: F401
import gateway.tools.news_tools  # noqa: F401
import gateway.tools.match_tools  # noqa: F401
import gateway.tools.memory_tools  # noqa: F401
import gateway.tools.stats_tools  # noqa: F401

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "get_tool_registry",
]
