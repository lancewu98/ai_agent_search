import re
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import Field, create_model

_TYPE_MAP: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _safe_tool_name(name: str) -> str:
    """转换成适用于主流 LLM 工具调用接口的函数名。"""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


def _build_args_schema(tool_name: str, schema: dict[str, Any]) -> type:
    """把 MCP 工具的 JSON Schema 转换成 Pydantic 参数模型。"""
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    fields: dict[str, Any] = {}

    for field_name, property_schema in properties.items():
        value_type = _TYPE_MAP.get(property_schema.get("type"), str)
        description = property_schema.get("description", "")
        if field_name in required:
            fields[field_name] = (value_type, Field(..., description=description))
        else:
            fields[field_name] = (value_type | None, Field(default=None, description=description))

    return create_model(f"{_safe_tool_name(tool_name)}_Args", **fields)


class MCPToolManager:
    """
    MCP 客户端管理器：连接 stdio MCP Server，发现工具并转换成 LangChain 工具。
    """

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._tools: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, ClientSession] = {}

    async def register_server(
        self,
        server_name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        """启动并连接一个 stdio MCP Server，返回发现到的工具全限定名。"""
        # stdio 子进程模式：本示例启动本地 Python MCP Server，生产环境可换成远程 HTTP。
        params = StdioServerParameters(command=command, args=args or [], env=env)
        # AsyncExitStack 负责统一管理子进程和会话，close_all 时按逆序释放。
        read, write = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._sessions[server_name] = session

        # 运行时发现 MCP Server 暴露的工具，而不是在代码里写死工具清单。
        tools_result = await session.list_tools()
        registered: list[str] = []
        for remote_tool in tools_result.tools:
            qualified_name = f"{server_name}.{remote_tool.name}"
            langchain_name = _safe_tool_name(f"{server_name}_{remote_tool.name}")
            input_schema = remote_tool.inputSchema or {"type": "object", "properties": {}}
            self._tools[qualified_name] = {
                "remote_name": remote_tool.name,
                "server": server_name,
                "langchain_name": langchain_name,
                "description": remote_tool.description or remote_tool.name,
                "args_schema": _build_args_schema(langchain_name, input_schema),
            }
            registered.append(qualified_name)
        return registered

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        """调用已注册的 MCP 工具，并把返回内容整理成文本。"""
        if tool_name not in self._tools:
            raise ValueError(f"Tool {tool_name} not registered")

        info = self._tools[tool_name]
        session = self._sessions[info["server"]]
        result = await session.call_tool(info["remote_name"], arguments or {})
        return "\n".join(
            getattr(item, "text", None) or str(item)
            for item in result.content
        )

    def _build_langchain_tool(self, qualified_name: str) -> BaseTool:
        info = self._tools[qualified_name]

        async def call(**kwargs: Any) -> str:
            # 去掉模型未填写的 None 参数，避免传给外部工具产生脏参数。
            arguments = {key: value for key, value in kwargs.items() if value is not None}
            return await self.call_tool(qualified_name, arguments)

        return StructuredTool.from_function(
            coroutine=call,
            name=info["langchain_name"],
            description=info["description"],
            args_schema=info["args_schema"],
        )

    def as_langchain_tools(self) -> list[BaseTool]:
        """返回可直接绑定给 Agent 的 LangChain 工具列表。"""
        return [self._build_langchain_tool(name) for name in self._tools]

    async def close_all(self) -> None:
        """关闭所有 MCP Server 会话并清理工具注册表。"""
        await self._stack.aclose()
        self._stack = AsyncExitStack()
        self._sessions.clear()
        self._tools.clear()


_mcp_tool_manager: MCPToolManager | None = None


def get_mcp_tool_manager() -> MCPToolManager:
    """获取 MCP 工具管理器单例。"""
    global _mcp_tool_manager
    if _mcp_tool_manager is None:
        _mcp_tool_manager = MCPToolManager()
    return _mcp_tool_manager


async def close_mcp_tool_manager() -> None:
    """关闭全局 MCP 管理器，便于应用退出和重新创建。"""
    global _mcp_tool_manager
    if _mcp_tool_manager is not None:
        await _mcp_tool_manager.close_all()
        _mcp_tool_manager = None
