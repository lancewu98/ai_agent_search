from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from ai_agent_search.agents.graph import compile_workflow
from ai_agent_search.agents.state import SearchState
from ai_agent_search.core.models import SearchRequest, SearchResponse
from ai_agent_search.retrieval.es_client import close_es_client

# 全局工作流实例，在 lifespan 中初始化，避免每次请求重复编译
_app_workflow = None


def build_initial_state(
    query: str,
    user_id: str,
    session_id: str,
    page: int = 1,
    page_size: int = 10,
    filters: dict[str, Any] | None = None,
) -> SearchState:
    """根据请求参数构造 LangGraph 的初始状态（所有节点共享的上下文）。"""
    return {
        "query": query,
        "user_id": user_id,
        "session_id": session_id,
        "page": page,
        "page_size": page_size,
        "filters": filters or {},
        "auth_passed": False,
        "cache_hit": False,
        "intents": [],
        "candidate_documents": [],
        "final_documents": [],
        "answer": "",
        "total": 0,
        "error": None,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期管理：启动时编译工作流，关闭时释放 ES 连接。"""
    global _app_workflow
    _app_workflow = compile_workflow()
    yield
    await close_es_client()


app = FastAPI(
    title="ai-agent-search",
    description="基于LangGraph的企业级AI智能搜索Agent平台",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/search", response_model=SearchResponse)
async def search_endpoint(request: SearchRequest):
    """搜索接口：接收请求 → 构建初始状态 → 执行工作流 → 返回结构化响应。"""
    global _app_workflow

    initial_state = build_initial_state(
        query=request.query,
        user_id=request.user_id,
        session_id=request.session_id,
        page=request.page,
        page_size=request.page_size,
        filters=request.filters,
    )

    final_state = await _app_workflow.ainvoke(initial_state)

    return SearchResponse(
        query=request.query,
        query_type=final_state.get("query_type", "keyword_fallback"),
        intents=final_state.get("intents", []),
        documents=final_state.get("final_documents", []),
        total=final_state.get("total", 0),
        page=request.page,
        page_size=request.page_size,
        answer=final_state.get("answer", ""),
        cache_hit=final_state.get("cache_hit", False),
    )


@app.get("/health")
async def health_check():
    """健康检查端点。"""
    return {"status": "ok", "service": "ai-agent-search"}
