from typing import Any


class MCPToolManager:
    """
    MCP (Model Context Protocol) 工具管理器：
    支持注册 stdio 模式的 MCP Server，统一管理和调用外部工具。
    工具名以 "{server_name}.{tool_name}" 格式存储，避免跨 server 命名冲突。
    """

    def __init__(self) -> None:
        """初始化工具注册表和会话表（mcp 库延迟导入，未安装时不影响主流程）。"""
        from mcp import ClientSession

        self._tools: dict[str, Any] = {}
        self._sessions: dict[str, ClientSession] = {}

    async def register_server(
        self,
        server_name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        """注册一个 stdio 模式的 MCP Server，发现并缓存其所有可用工具。返回工具全限定名列表。"""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server_params = StdioServerParameters(
            command=command,
            args=args or [],
            env=env or {},
        )

        read, write = await stdio_client(server_params).__aenter__()
        session = await ClientSession(read, write).__aenter__()
        await session.initialize()

        self._sessions[server_name] = session

        # 发现 server 暴露的所有工具并缓存元数据
        tools_result = await session.list_tools()
        tool_names = []
        for tool in tools_result.tools:
            qualified_name = f"{server_name}.{tool.name}"
            self._tools[qualified_name] = {
                "name": tool.name,
                "server": server_name,
                "description": tool.description,
                "input_schema": tool.inputSchema,
            }
            tool_names.append(qualified_name)
        return tool_names

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        """调用指定工具，传入参数并返回结果内容。"""
        if tool_name not in self._tools:
            raise ValueError(f"Tool {tool_name} not registered")

        tool_info = self._tools[tool_name]
        session = self._sessions[tool_info["server"]]

        result = await session.call_tool(tool_info["name"], arguments or {})
        return result.content

    def get_tool_descriptions(self) -> list[dict[str, str]]:
        """返回所有已注册工具的名称和描述，用于注入 LLM 上下文。"""
        return [
            {
                "name": name,
                "description": info["description"] or "",
            }
            for name, info in self._tools.items()
        ]

    async def close_all(self) -> None:
        """关闭所有 MCP Server 会话并清空工具注册表。"""
        for session in self._sessions.values():
            await session.__aexit__(None, None, None)
        self._sessions.clear()
        self._tools.clear()


# 模块级单例
mcp_tool_manager: MCPToolManager | None = None


def get_mcp_tool_manager() -> MCPToolManager:
    """获取 MCPToolManager 单例。"""
    global mcp_tool_manager
    if mcp_tool_manager is None:
        mcp_tool_manager = MCPToolManager()
    return mcp_tool_manager
