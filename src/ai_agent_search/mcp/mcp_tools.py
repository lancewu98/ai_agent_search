from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp import ClientSession


class MCPToolManager:
    def __init__(self) -> None:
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
        if tool_name not in self._tools:
            raise ValueError(f"Tool {tool_name} not registered")

        tool_info = self._tools[tool_name]
        session = self._sessions[tool_info["server"]]

        result = await session.call_tool(tool_info["name"], arguments or {})
        return result.content

    def get_tool_descriptions(self) -> list[dict[str, str]]:
        return [
            {
                "name": name,
                "description": info["description"] or "",
            }
            for name, info in self._tools.items()
        ]

    async def close_all(self) -> None:
        for session in self._sessions.values():
            await session.__aexit__(None, None, None)
        self._sessions.clear()
        self._tools.clear()


mcp_tool_manager: MCPToolManager | None = None


def get_mcp_tool_manager() -> MCPToolManager:
    global mcp_tool_manager
    if mcp_tool_manager is None:
        mcp_tool_manager = MCPToolManager()
    return mcp_tool_manager
