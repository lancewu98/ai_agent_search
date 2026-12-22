from collections.abc import Sequence

from langchain_core.tools import BaseTool

from ai_agent_search.tools.export_tools import EXPORT_TOOLS
from ai_agent_search.tools.order_tools import ORDER_TOOLS


def build_tools(extra_tools: Sequence[BaseTool] | None = None) -> list[BaseTool]:
    """组合只读订单工具、人工确认的导出工具以及 MCP 等外部工具。"""
    return [*ORDER_TOOLS, *EXPORT_TOOLS, *(extra_tools or [])]


__all__ = ["build_tools"]
