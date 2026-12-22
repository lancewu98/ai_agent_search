import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langchain_core.tools import BaseTool

from ai_agent_search.agents.graph import (
    build_search_response,
    compile_agent,
    make_thread_config,
    resume_agent_turn,
    run_agent_turn,
)
from ai_agent_search.core.models import ResumeRequest, SearchRequest, SearchResponse
from ai_agent_search.mcp.mcp_tools import close_mcp_tool_manager, get_mcp_tool_manager
from ai_agent_search.retrieval.es_client import close_es_client
from ai_agent_search.tools import build_tools

logger = logging.getLogger(__name__)
_app_graph = None


async def load_mcp_tools() -> list[BaseTool]:
    """启动本地模拟 ERP MCP Server；失败时降级为仅使用内置工具。"""
    manager = get_mcp_tool_manager()
    server_path = Path(__file__).parent / "mcp" / "erp_server.py"
    try:
        await manager.register_server("erp", sys.executable, [str(server_path)])
        return manager.as_langchain_tools()
    except Exception:
        logger.exception("Failed to start ERP MCP server; continuing without MCP tools")
        return []


async def create_app_graph():
    """创建应用使用的 Agent 图，供 FastAPI 和 CLI 共用。"""
    mcp_tools = await load_mcp_tools()
    return compile_agent(tools=build_tools(mcp_tools))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时创建 Agent，退出时关闭 MCP 和 Elasticsearch 连接。"""
    # 应用进程生命周期内只编译一次图，请求阶段只做 ainvoke，降低重复初始化成本。
    global _app_graph
    _app_graph = await create_app_graph()
    yield
    # 释放子进程和连接，避免退出时残留 MCP Server 或未关闭的 HTTP 会话。
    await close_mcp_tool_manager()
    await close_es_client()


app = FastAPI(
    title="ai-agent-search",
    description="基于 LangGraph 的企业级工具调用 Agent 学习项目",
    version="0.2.0",
    lifespan=lifespan,
)


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(request: SearchRequest):
    """执行一轮 Agent 查询；导出前需要用户确认时返回 waiting_user。"""
    # run_agent_turn 内部用 user_id:session_id 作为 thread_id，保证同会话共享记忆。
    output, _ = await run_agent_turn(
        _app_graph,
        request.query,
        request.user_id,
        request.session_id,
    )
    return build_search_response(output, request.query, request.session_id)


@app.post("/search/resume", response_model=SearchResponse)
async def resume_endpoint(request: ResumeRequest):
    """提交是否导出及导出目录，恢复同一会话中暂停的 Agent。"""
    # 必须使用与首次 /search 相同的 user_id 和 session_id，才能找到暂停的 checkpoint。
    config = make_thread_config(request.user_id, request.session_id)
    try:
        output = await resume_agent_turn(
            _app_graph,
            config,
            confirmed=request.confirmed,
            destination=request.destination,
            comment=request.comment,
        )
    except Exception as exc:
        raise HTTPException(status_code=409, detail="当前会话没有可恢复的导出确认请求") from exc
    return build_search_response(output, "", request.session_id)


@app.get("/health")
async def health_check():
    """健康检查端点。"""
    return {"status": "ok", "service": "ai-agent-search"}
