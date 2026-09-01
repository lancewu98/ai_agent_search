from langgraph.graph import END, START, StateGraph

from ai_agent_search.agents.coordinator import dispatch_by_query_type, rag_answer_generator
from ai_agent_search.agents.state import SearchState
from ai_agent_search.agents.sub_agents.auth_agent import auth_agent
from ai_agent_search.agents.sub_agents.encoding_search_agent import encoding_search_agent
from ai_agent_search.agents.sub_agents.intent_recognition_agent import intent_recognition_agent
from ai_agent_search.agents.sub_agents.keyword_fallback_agent import keyword_fallback_agent
from ai_agent_search.agents.sub_agents.natural_language_agent import natural_language_agent
from ai_agent_search.agents.sub_agents.vertical_search_agent import vertical_search_agent


def build_search_workflow() -> StateGraph:
    workflow = StateGraph(SearchState)

    workflow.add_node("auth", auth_agent)
    workflow.add_node("intent_recognition", intent_recognition_agent)
    workflow.add_node("encoding_search", encoding_search_agent)
    workflow.add_node("vertical_search", vertical_search_agent)
    workflow.add_node("natural_language_search", natural_language_agent)
    workflow.add_node("keyword_fallback", keyword_fallback_agent)
    workflow.add_node("rag_answer", rag_answer_generator)

    workflow.add_edge(START, "auth")
    workflow.add_edge("auth", "intent_recognition")
    workflow.add_conditional_edges(
        "intent_recognition",
        dispatch_by_query_type,
        {
            "encoding_search": "encoding_search",
            "vertical_search": "vertical_search",
            "natural_language_search": "natural_language_search",
            "keyword_fallback": "keyword_fallback",
            "end": END,
        },
    )
    workflow.add_edge("encoding_search", "rag_answer")
    workflow.add_edge("vertical_search", "rag_answer")
    workflow.add_edge("natural_language_search", "rag_answer")
    workflow.add_edge("keyword_fallback", "rag_answer")
    workflow.add_edge("rag_answer", END)

    return workflow


def compile_workflow():
    workflow = build_search_workflow()
    return workflow.compile()
