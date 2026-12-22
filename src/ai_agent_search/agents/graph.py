from langgraph.graph import END, START, StateGraph

from ai_agent_search.agents.coordinator import (
    dispatch_by_query_type,
    rag_answer_generator,
    route_after_auth,
)
from ai_agent_search.agents.state import SearchState
from ai_agent_search.agents.sub_agents.auth_agent import auth_agent
from ai_agent_search.agents.sub_agents.encoding_search_agent import encoding_search_agent
from ai_agent_search.agents.sub_agents.intent_recognition_agent import intent_recognition_agent
from ai_agent_search.agents.sub_agents.keyword_fallback_agent import keyword_fallback_agent
from ai_agent_search.agents.sub_agents.natural_language_agent import natural_language_agent
from ai_agent_search.agents.sub_agents.vertical_search_agent import vertical_search_agent


def build_search_workflow() -> StateGraph:
    """
    构建搜索工作流 DAG 图：
    START → auth → (鉴权条件路由) → intent_recognition → (查询类型路由)
    → 4种搜索Agent → rag_answer → END
    """
    workflow = StateGraph(SearchState)

    # 注册所有节点
    workflow.add_node("auth", auth_agent)
    workflow.add_node("intent_recognition", intent_recognition_agent)
    workflow.add_node("encoding_search", encoding_search_agent)
    workflow.add_node("vertical_search", vertical_search_agent)
    workflow.add_node("natural_language_search", natural_language_agent)
    workflow.add_node("keyword_fallback", keyword_fallback_agent)
    workflow.add_node("rag_answer", rag_answer_generator)

    # 固定入口：START → auth
    workflow.add_edge(START, "auth")

    # 鉴权条件边：未通过直接结束，通过后才进入意图识别
    workflow.add_conditional_edges(
        "auth",
        route_after_auth,
        {
            "intent_recognition": "intent_recognition",
            "end": END,
        },
    )

    # 条件边：根据意图识别结果路由到不同搜索 Agent
    workflow.add_conditional_edges(
        "intent_recognition",
        dispatch_by_query_type,
        {
            "encoding_search": "encoding_search",
            "vertical_search": "vertical_search",
            "natural_language_search": "natural_language_search",
            "keyword_fallback": "keyword_fallback",
        },
    )

    # 所有搜索 Agent 完成后统一进入 RAG 回答生成
    workflow.add_edge("encoding_search", "rag_answer")
    workflow.add_edge("vertical_search", "rag_answer")
    workflow.add_edge("natural_language_search", "rag_answer")
    workflow.add_edge("keyword_fallback", "rag_answer")
    workflow.add_edge("rag_answer", END)

    return workflow


def compile_workflow():
    """编译工作流，返回可执行的 CompiledGraph。"""
    workflow = build_search_workflow()
    return workflow.compile()
