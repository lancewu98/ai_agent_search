from ai_agent_search.agents.state import SearchState
from ai_agent_search.core.models import QueryType
from ai_agent_search.rag.rag_generator import generate_rag_answer


async def rag_answer_generator(state: SearchState) -> dict:
    """RAG 回答生成节点：有文档时调用 LLM 生成答案，无文档时返回兜底文本（省一次 LLM 调用）。"""
    query = state["query"]
    documents = state.get("final_documents", [])

    if not documents:
        return {
            "answer": f"未找到与查询【{query}】相关的结果。",
        }

    answer = await generate_rag_answer(query, documents)
    return {"answer": answer}


def route_after_auth(state: SearchState) -> str:
    """鉴权后条件路由：未通过直接结束，通过后进入意图识别。"""
    if not state.get("auth_passed", False):
        return "end"
    return "intent_recognition"


def dispatch_by_query_type(state: SearchState) -> str:
    """条件路由函数：根据 query_type 将请求分发到对应的搜索 Agent。"""
    query_type = state.get("query_type", QueryType.KEYWORD_FALLBACK)

    mapping = {
        QueryType.ENCODING: "encoding_search",
        QueryType.VERTICAL_SEARCH: "vertical_search",
        QueryType.NATURAL_LANGUAGE: "natural_language_search",
        QueryType.KEYWORD_FALLBACK: "keyword_fallback",
    }

    return mapping.get(query_type, "keyword_fallback")
